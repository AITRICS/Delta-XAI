from __future__ import annotations

import os
import sys
import contextlib
import io

import numpy as np
from pytorch_lightning import Trainer
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from tint.attr import DynaMask

from explainer.base import BaseExplainer, ExplainerConfig


class Dynamask(BaseExplainer):
    """
    The explainer for Dynamask method using the tint library implementation.
    Dynamask learns a mask that identifies the most important features in time series data.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None
        self.trainer = None

        # Default parameters
        self.max_epochs = 1000
        self.keep_ratio = list(np.arange(0.1, 0.7, 0.1))
        self.size_reg_factor_init = 0.1
        self.size_reg_factor_dilation = 10000
        self.time_reg_factor = 0.0
        self.batch_size = 100
        self.return_best_ratio = True
        self.perturbation = "fade_moving_average"
        self.deletion_mode = True

        # Update parameters from config if available
        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        """Initialize the Dynamask explainer and trainer"""
        self.explainer = DynaMask(self.base_model.predict)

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
        Generate Dynamask attributions for time series data.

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

        # Generate attributions with suppressed output
        with self.suppress_output():
            attribution_result = self.explainer.attribute(
                x,
                trainer=self.trainer,
                batch_size=x.shape[0],
                additional_forward_args=(mask,),
                return_best_ratio=self.return_best_ratio,
            )

        # Handle return format (attributions, best_ratio) or just attributions
        if self.return_best_ratio and isinstance(attribution_result, tuple):
            attributions, best_ratio = attribution_result
        else:
            attributions = attribution_result

        self.cleanup_attribution()

        return attributions.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "Dynamask"
