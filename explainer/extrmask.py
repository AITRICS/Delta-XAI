from __future__ import annotations

import os
import sys
import contextlib
import io

import numpy as np
import torch.nn as nn
from pytorch_lightning import Trainer
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from tint.attr import ExtremalMask
from tint.attr.models import ExtremalMaskNet
from tint.models import RNN, MLP

from explainer.base import BaseExplainer, ExplainerConfig


class Extrmask(BaseExplainer):
    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None
        self.trainer = None

        self.max_epochs = 20
        self.lambda_1 = 1.0
        self.lambda_2 = 1.0
        self.loss = "cross_entropy"
        self.optim = "adam"
        self.lr = 0.01
        self.hidden_size = 128

        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        self.explainer = ExtremalMask(self.base_model.predict)
        self.trainer = Trainer(
            max_epochs=self.max_epochs,
            accelerator="gpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )

        self.mask_model = nn.Sequential(
            RNN(
                input_size=self.base_model.feature_size,
                rnn="gru",
                hidden_size=self.hidden_size,
                bidirectional=True,
            ),
            MLP([2 * self.hidden_size, self.base_model.feature_size]),
        )

        self.mask_net = ExtremalMaskNet(
            forward_func=self.base_model.predict,
            model=self.mask_model,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2,
            loss=self.loss,
            optim=self.optim,
            lr=self.lr,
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
            # Restore stdout/stderr
            sys.stdout, sys.stderr = old_stdout, old_stderr
            # Restore original rank_zero_only
            rank_zero_only.__code__ = original_rank_zero_only.__code__

    def attribute(self, input) -> np.ndarray:
        """
        Generate ExtremalMask attributions for time series data.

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
        with self.suppress_output():
            attributions = self.explainer.attribute(
                x,
                trainer=self.trainer,
                mask_net=self.mask_net,
                batch_size=x.shape[0],
                additional_forward_args=(mask,) if mask is not None else None,
            )

        self.cleanup_attribution()

        return attributions.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "Extrmask"
