from __future__ import annotations

import os
import sys
import contextlib
import io
import copy

import torch
import torch.nn as nn
from pytorch_lightning import Trainer, LightningModule
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.utils.data import DataLoader
from typing import Callable, Any, Tuple
from captum.attr._utils.attribution import PerturbationAttribution
from captum.log import log_usage
from captum._utils.common import _format_baseline, _format_inputs, _format_output, _is_tuple, _validate_input
from captum._utils.typing import BaselineType, TargetType, TensorOrTupleOfTensorsGeneric
from tint.utils import TensorDataset, _add_temporal_mask, default_collate
from tint.models import RNN, MLP

from explainer.base import BaseExplainer, ExplainerConfig


class GateMaskNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_generator = None
        self.perturbation_net = None
        self.win_size = None
        self.sigma = None
        self.batch_size = None
        self.input_size = None
        self.n_epochs = None

    def init(self, input_size, batch_size=32, win_size=5, sigma=0.5, n_epochs=100):
        self.input_size = input_size
        self.batch_size = batch_size
        self.win_size = win_size
        self.sigma = sigma
        self.n_epochs = n_epochs

        # Create a network to generate masks based on input
        hidden_size = input_size[-1]
        self.mask_generator = nn.Sequential(
            RNN(
                input_size=input_size[-1],
                hidden_size=hidden_size,
                rnn="gru",
                bidirectional=True,
            ),
            MLP([2 * hidden_size, input_size[-1]]),
        )
        
        self.perturbation_net = nn.Sequential(
            RNN(
                input_size=input_size[-1],
                hidden_size=hidden_size,
                rnn="gru",
                bidirectional=True,
            ),
            MLP([2 * hidden_size, input_size[-1]]),
        )

    def forward(self, x, baseline=None):
        if baseline is None:
            baseline = torch.zeros_like(x)
        # Generate sample-specific masks
        mask = torch.sigmoid(self.mask_generator(x))
        perturbation = self.perturbation_net(x)
        perturbed = mask * x + (1 - mask) * perturbation
        return perturbed

    def representation(self, x):
        # Generate sample-specific masks
        mask = torch.sigmoid(self.mask_generator(x))
        return mask


class GateMaskNet(LightningModule):
    def __init__(self, forward_func):
        super().__init__()
        self.forward_func = forward_func
        self.net = GateMaskNetwork()
        self._loss = nn.MSELoss()

    def forward(self, x, baseline=None):
        return self.net(x, baseline)

    def training_step(self, batch, batch_idx):
        x, y, baseline, target, additional_args = batch
        perturbed = self(x, baseline)
        
        # Handle additional_args properly
        if additional_args is not None:
            # Check if additional_args is a tuple of None values (from dataset creation)
            if isinstance(additional_args, tuple) and all(arg is None for arg in additional_args):
                additional_args = None
            elif isinstance(additional_args, tuple) and len(additional_args) == 1:
                additional_args = additional_args[0]
        
        if additional_args is not None:
            original_pred = self.forward_func(x, additional_args)
            perturbed_pred = self.forward_func(perturbed, additional_args)
        else:
            original_pred = self.forward_func(x)
            perturbed_pred = self.forward_func(perturbed)

        if target is not None:
            if isinstance(target, torch.Tensor):
                if target.dim() == 0:
                    original_pred = original_pred[:, target]
                    perturbed_pred = perturbed_pred[:, target]
                else:
                    original_pred = original_pred.gather(
                        1, target.unsqueeze(1)
                    ).squeeze(1)
                    perturbed_pred = perturbed_pred.gather(
                        1, target.unsqueeze(1)
                    ).squeeze(1)
            else:
                original_pred = original_pred[:, target]
                perturbed_pred = perturbed_pred[:, target]
        pred_loss = self._loss(perturbed_pred, original_pred)
        # Generate mask from input x using the mask_generator
        mask = torch.sigmoid(self.net.mask_generator(x))
        sparsity_loss = mask.abs().mean()
        if len(mask.shape) > 1:  # For time series
            smoothness_loss = torch.abs(mask[:, 1:] - mask[:, :-1]).mean()
        else:
            smoothness_loss = 0.0
        loss = pred_loss + 0.1 * sparsity_loss + 0.2 * smoothness_loss
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.01)


class GateMask(PerturbationAttribution):
    """
    Extremal masks.

    This method extends the work of Fong et al. and Crabbé et al. by allowing
    the perturbation function to be learnt. This is in addition to the learnt
    mask. For instance, this perturbation function can be learnt with a RNN
    while Crabbé et al. only consider fixed perturbations: Gaussian blur
    and fade to moving average.

    Args:
        forward_func (callable): The forward function of the model or any
            modification of it.

    References:
        #. `Learning Perturbations to Explain Time Series Predictions <https://arxiv.org/abs/2305.18840>`_
        #. `Understanding Deep Networks via Extremal Perturbations and Smooth Masks <https://arxiv.org/abs/1910.08485>`_

    Examples:
        >>> import torch
        >>> from tint.attr import ExtremalMask
        >>> from tint.models import MLP
        <BLANKLINE>
        >>> inputs = torch.rand(8, 7, 5)
        >>> data = torch.rand(32, 7, 5)
        >>> mlp = MLP([5, 3, 1])
        <BLANKLINE>
        >>> explainer = ExtremalMask(mlp)
        >>> attr = explainer.attribute(inputs)
    """

    def __init__(self, forward_func: Callable) -> None:
        super().__init__(forward_func=forward_func)

    @log_usage()
    def attribute(
        self,
        inputs: TensorOrTupleOfTensorsGeneric,
        baselines: BaselineType = None,
        target: TargetType = None,
        additional_forward_args: Any = None,
        trainer: Trainer = None,
        mask_net: GateMaskNet = None,
        batch_size: int = 32,
        temporal_additional_forward_args: Tuple[bool] = None,
        return_temporal_attributions: bool = False,
        win_size: int = 5,
        sigma: float = 0.5,
    ) -> TensorOrTupleOfTensorsGeneric:

        # Keeps track whether original input is a tuple or not before
        # converting it into a tuple.
        is_inputs_tuple = _is_tuple(inputs)
        inputs = _format_inputs(inputs)

        # Format and validate baselines
        baselines = _format_baseline(baselines, inputs)
        _validate_input(inputs, baselines)

        # Init trainer if not provided
        if trainer is None:
            trainer = Trainer(max_epochs=100)
        else:
            trainer = copy.deepcopy(trainer)

        # Assert only one input, as the Retain only accepts one
        assert (
            len(inputs) == 1
        ), "Multiple inputs are not accepted for this method"
        data = inputs[0]
        baseline = baselines[0]

        # If return temporal attr, we expand the input data
        # and multiply it with a lower triangular mask
        if return_temporal_attributions:
            data, additional_forward_args, _ = _add_temporal_mask(
                inputs=data,
                additional_forward_args=additional_forward_args,
                temporal_additional_forward_args=temporal_additional_forward_args,
            )

        # Init MaskNet if not provided
        if mask_net is None:
            mask_net = GateMaskNet(forward_func=self.forward_func)

        # Init model
        mask_net.net.init(input_size=data.shape, batch_size=batch_size, win_size=win_size,
                          sigma=sigma, n_epochs=trainer.max_epochs)

        # Prepare data
        dataloader = DataLoader(
            TensorDataset(
                *(data, data, baseline, target, *additional_forward_args)
                if additional_forward_args is not None
                else (data, data, baseline, target, None)
            ),
            batch_size=batch_size,
            collate_fn=default_collate,
        )

        # Fit model
        trainer.fit(mask_net, train_dataloaders=dataloader)

        # Set model to eval mode and cast it to device
        mask_net.eval()
        mask_net.to(data.device)

        # Get attributions as mask representation
        attributions = mask_net.net.representation(data)
        # self.learn_sig = mask_net.net.refactor_mask(mask_net.net.mask, data)
        # self.no_sig = mask_net.net.mask+0.5

        # Reshape representation if temporal attributions
        if return_temporal_attributions:
            attributions = attributions.reshape(
                (-1, data.shape[1]) + data.shape[1:]
            )

        # Reshape as a tuple
        attributions = (attributions,)

        # Format attributions and return
        return _format_output(is_inputs_tuple, attributions)


class ContraLSP(BaseExplainer):
    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None
        self.trainer = None

        self.max_epochs = 20
        # self.max_epochs = 200
        self.win_size = 5
        self.sigma = 0.5
        self.hidden_size = None

        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        self.explainer = GateMask(self.base_model.predict)
        self.trainer = Trainer(
            max_epochs=self.max_epochs,
            accelerator="gpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )

    @contextlib.contextmanager
    def suppress_output(self):
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        os.environ["PL_DISABLE_PROGRESS_BAR"] = "1"
        os.environ["PYTORCH_ENABLE_PROGRESS_BAR"] = "0"

        original_rank_zero_only = rank_zero_only

        def silent_rank_zero_only(fn):
            def wrapped_fn(*args, **kwargs):
                return None
            return wrapped_fn

        rank_zero_only.__code__ = silent_rank_zero_only.__code__
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            rank_zero_only.__code__ = original_rank_zero_only.__code__

    def attribute(self, input) -> torch.Tensor:
        """
        Generate ContraLSP attributions for time series data.

        Args:
            input: A tuple containing (x, mask, timesteps) where:
                - x: Input tensor of shape (batch_size, time_steps, features)
                - mask: Mask tensor of same shape as x
                - timesteps: Timestep information

        Returns:
            Attribution scores as numpy array of same shape as input x
        """
        self.setup_attribution()

        x, mask = input[0], input[1]
        baseline = torch.zeros_like(x)

        with self.suppress_output():
            attributions = self.explainer.attribute(
                x,
                baselines=baseline,
                target=None,
                trainer=self.trainer,
                batch_size=x.shape[0],
                additional_forward_args=(mask,) if mask is not None else None,
                win_size=self.win_size,
                sigma=self.sigma,
            )

        self.cleanup_attribution()
        return attributions

    def _get_base_name(self) -> str:
        return "ContraLSP"