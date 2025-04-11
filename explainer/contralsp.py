from __future__ import annotations

import os
import sys
import contextlib
import io
import copy
from typing import Callable, Any, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import Trainer, LightningModule
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.utils.data import DataLoader

from captum.attr._utils.attribution import PerturbationAttribution
from captum.log import log_usage
from captum._utils.common import (
    _format_baseline,
    _format_inputs,
    _format_output,
    _is_tuple,
    _validate_input,
)
from captum._utils.typing import (
    BaselineType,
    TargetType,
    TensorOrTupleOfTensorsGeneric,
)

from tint.utils import TensorDataset, _add_temporal_mask, default_collate
from tint.models import RNN, MLP

from explainer.base import BaseExplainer, ExplainerConfig


# GateMaskNetwork implementation
class GateMaskNetwork(nn.Module):
    """
    Network for learning both a mask and a perturbation function.

    This network learns a mask that identifies important features and a
    perturbation function that replaces unimportant features.
    """

    def __init__(self):
        super().__init__()
        self.mask = None
        self.perturbation_net = None
        self.win_size = None
        self.sigma = None
        self.batch_size = None
        self.input_size = None
        self.n_epochs = None

    def init(self, input_size, batch_size=32, win_size=5, sigma=0.5, n_epochs=100):
        """
        Initialize the network.

        Args:
            input_size: Shape of the input data
            batch_size: Batch size for training
            win_size: Window size for the perturbation function
            sigma: Sigma parameter for the perturbation function
            n_epochs: Number of epochs for training
        """
        self.input_size = input_size
        self.batch_size = batch_size
        self.win_size = win_size
        self.sigma = sigma
        self.n_epochs = n_epochs

        # Initialize mask as learnable parameter
        self.mask = nn.Parameter(th.zeros(input_size[1:]))

        # Initialize perturbation network
        # Using a GRU for sequence modeling
        hidden_size = input_size[-1]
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
        """
        Forward pass.

        Args:
            x: Input data
            baseline: Baseline data (optional)

        Returns:
            Perturbed input
        """
        if baseline is None:
            baseline = th.zeros_like(x)

        # Apply sigmoid to mask for values between 0 and 1
        mask = th.sigmoid(self.mask)

        # Expand mask to match batch size
        expanded_mask = mask.expand_as(x)

        # Generate perturbation using the perturbation network
        perturbation = self.perturbation_net(x)

        # Apply mask: keep important features from x, replace unimportant ones with perturbation
        perturbed = expanded_mask * x + (1 - expanded_mask) * perturbation

        return perturbed

    def representation(self, x):
        """
        Get the attribution representation.

        Args:
            x: Input data

        Returns:
            Attribution mask
        """
        # The attribution is the sigmoid of the mask
        mask = th.sigmoid(self.mask)

        # Expand mask to match batch size
        expanded_mask = mask.expand_as(x)

        return expanded_mask


# GateMaskNet implementation
class GateMaskNet(LightningModule):
    """
    PyTorch Lightning module for GateMask.
    """

    def __init__(self, forward_func):
        super().__init__()
        self.forward_func = forward_func
        self.net = GateMaskNetwork()
        self._loss = nn.MSELoss()

    def forward(self, x, baseline=None):
        return self.net(x, baseline)

    def training_step(self, batch, batch_idx):
        # Unpack batch
        x, y, baseline, target, additional_args = batch

        # Generate perturbed input
        perturbed = self(x, baseline)

        # Get predictions for original and perturbed inputs
        if additional_args is not None:
            # Pass additional_args as a single argument, not unpacked
            original_pred = self.forward_func(x, additional_args)
            perturbed_pred = self.forward_func(perturbed, additional_args)
        else:
            original_pred = self.forward_func(x)
            perturbed_pred = self.forward_func(perturbed)

        # If target is provided, use it to select specific outputs
        if target is not None:
            if isinstance(target, th.Tensor):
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

        # Calculate prediction loss (we want perturbed to be close to original)
        pred_loss = self._loss(perturbed_pred, original_pred)

        # Calculate mask sparsity loss (L1 regularization)
        mask = th.sigmoid(self.net.mask)
        sparsity_loss = mask.abs().mean()

        # Calculate smoothness loss (total variation)
        if len(mask.shape) > 1:  # For time series
            smoothness_loss = th.abs(mask[1:] - mask[:-1]).mean()
        else:
            smoothness_loss = 0.0

        # Total loss
        loss = pred_loss + 0.1 * sparsity_loss + 0.2 * smoothness_loss

        self.log("train_loss", loss)
        self.log("pred_loss", pred_loss)
        self.log("sparsity_loss", sparsity_loss)
        self.log("smoothness_loss", smoothness_loss)

        return loss

    def configure_optimizers(self):
        return th.optim.Adam(self.parameters(), lr=0.01)


# GateMask implementation
class GateMask(PerturbationAttribution):
    """
    Gate masks for time series explanations.

    This method extends the work of Fong et al. and Crabbé et al. by allowing
    the perturbation function to be learnt. This is in addition to the learnt
    mask. For instance, this perturbation function can be learnt with a RNN
    while Crabbé et al. only consider fixed perturbations: Gaussian blur
    and fade to moving average.

    Args:
        forward_func (callable): The forward function of the model or any
            modification of it.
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
        """
        Attribute method.

        Args:
            inputs (tensor or tuple of tensors): Input for which attributions are computed.
            baselines (scalar, tensor, tuple of scalars or tensors, optional):
                Baselines define reference values which replace each feature when occluded.
            target (int, tuple, tensor or list, optional): Output indices for which
                difference is computed.
            additional_forward_args (any, optional): Additional arguments for forward function.
            trainer (Trainer): Pytorch Lightning trainer. If None, a default trainer will be provided.
            mask_net (GateMaskNet): A Mask model. If None, a default model will be provided.
            batch_size (int): Batch size for Mask training.
            temporal_additional_forward_args (tuple): Set each additional forward arg which is temporal.
            return_temporal_attributions (bool): Whether to return attributions for all times or not.
            win_size (int): Window size for the perturbation function.
            sigma (float): Sigma parameter for the perturbation function.

        Returns:
            attributions (tensor or tuple of tensors): The attributions with respect to each input feature.
        """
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

        # Assert only one input, as the method only accepts one
        assert len(inputs) == 1, "Multiple inputs are not accepted for this method"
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
        mask_net.net.init(
            input_size=data.shape,
            batch_size=batch_size,
            win_size=win_size,
            sigma=sigma,
            n_epochs=trainer.max_epochs,
        )

        # Prepare data
        dataloader = DataLoader(
            TensorDataset(
                *(
                    (data, data, baseline, target, *additional_forward_args)
                    if additional_forward_args is not None
                    else (data, data, baseline, target, None)
                )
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

        # Reshape representation if temporal attributions
        if return_temporal_attributions:
            attributions = attributions.reshape((-1, data.shape[1]) + data.shape[1:])

        # Reshape as a tuple
        attributions = (attributions,)

        # Format attributions and return
        return _format_output(is_inputs_tuple, attributions)


# ContraLSP implementation
class ContraLSP(BaseExplainer):
    """
    The explainer for ContraLSP (Contrastive Learning for Saliency Perturbations) method.
    ContraLSP learns both a mask and a perturbation function to identify important features in time series data.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None
        self.trainer = None

        # Default parameters
        self.max_epochs = 500
        self.batch_size = 100
        self.win_size = 5
        self.sigma = 0.5
        self.hidden_size = None  # Will be set based on input dimensions

        # Update parameters from config if available
        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        """Initialize the ContraLSP explainer and trainer"""
        self.explainer = GateMask(self.base_model.predict)

        # Create trainer once
        if self.device.type == "cuda":
            accelerator = "gpu"
            device_id = [self.device.index] if self.device.index is not None else [0]
        else:
            accelerator = "cpu"
            device_id = 1

        self.trainer = Trainer(
            max_epochs=self.max_epochs,
            accelerator=accelerator,
            devices=device_id,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )

    @contextlib.contextmanager
    def suppress_output(self):
        """Context manager to suppress all stdout and stderr output"""
        # Save original stdout/stderr
        old_stdout, old_stderr = sys.stdout, sys.stderr
        # Redirect to null device
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        # Set environment variables to disable PyTorch Lightning output
        os.environ["PL_DISABLE_PROGRESS_BAR"] = "1"
        os.environ["PYTORCH_ENABLE_PROGRESS_BAR"] = "0"

        # Save original rank_zero_only function
        original_rank_zero_only = rank_zero_only

        # Replace rank_zero_only with a version that does nothing
        def silent_rank_zero_only(fn):
            def wrapped_fn(*args, **kwargs):
                return None

            return wrapped_fn

        # Patch the rank_zero_only function
        rank_zero_only.__code__ = silent_rank_zero_only.__code__

        try:
            yield
        finally:
            # Restore stdout/stderr
            sys.stdout, sys.stderr = old_stdout, old_stderr
            # Restore original rank_zero_only
            rank_zero_only.__code__ = original_rank_zero_only.__code__

    def attribute(self, input) -> np.ndarray:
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

        # Unpack input
        x, mask = input[0], input[1]
        x = x.to(self.device)

        # Create baseline (zeros)
        baseline = th.zeros_like(x)

        # Create mask network
        mask_net = GateMaskNet(
            forward_func=self.base_model.predict,
        )

        # Generate attributions with suppressed output
        with self.suppress_output():
            attributions = self.explainer.attribute(
                x,
                baselines=baseline,
                target=None,
                trainer=self.trainer,
                mask_net=mask_net,
                batch_size=self.batch_size,
                additional_forward_args=(mask,) if mask is not None else None,
                win_size=self.win_size,
                sigma=self.sigma,
            )

        self.cleanup_attribution()

        return attributions.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "ContraLSP"
