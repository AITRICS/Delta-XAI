from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, Tuple
import logging
import pathlib
import pdb

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import (
    KernelShap,
    ShapleyValueSampling,
    DeepLift,
    IntegratedGradients,
    Lime,
    Attribution,
)

from winit.models import TorchModel
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.utils import resolve_device
from winit.config import NORMAL_VALUE, FEATURE_MAP
from winit.utils import resolve_device


class BaselineType(Enum):
    ZERO = "zero"
    CARRY_FORWARD = "carry_forward"


@dataclass
class ExplainerConfig:
    """Configuration for explainers"""

    device: Optional[str] = None
    n_samples: int = 50  # Default matches current usage in runner
    baseline_type: BaselineType = BaselineType.CARRY_FORWARD
    additional_args: Dict[str, Any] = None


class BaseExplainer(abc.ABC):
    """
    A base class for explainer.
    """

    def __init__(self, config: ExplainerConfig):
        self.base_model: Optional[TorchModel] = None
        self.device = resolve_device(config.device)
        self.config = config
        self.explainer: Optional[Attribution] = None

    def create_baseline(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create baseline with forward-backward filling using pandas.

        Args:
            x: Input tensor of shape (batch, time, features)
            mask: Binary mask tensor of same shape as x

        Returns:
            Tuple of (baseline_values, baseline_mask), both tensors of same shape as input
        """
        if self.config.baseline_type == BaselineType.ZERO:
            baseline = torch.zeros_like(x)
            baseline_mask = torch.ones_like(mask)
        else:
            baseline = x.clone()
            baseline_mask = mask.clone()

            # Carry forward previous timestep
            baseline[:, 1:, :] = x[:, :-1, :]
            baseline_mask[:, 1:, :] = mask[:, :-1, :]

        # Fill first timestep with normal values
        for feature, idx in FEATURE_MAP.items():
            baseline[:, 0, idx] = NORMAL_VALUE[feature]
            baseline_mask[:, 0, idx] = 1

        # if self.config.baseline_type == BaselineType.CARRY_FORWARD:
        #     # Reshape to 2D for pandas operations
        #     x_2d = baseline.reshape(-1, x.shape[1]).cpu().numpy()
        #     mask_2d = baseline_mask.reshape(-1, x.shape[1]).cpu().numpy().astype(bool)

        #     # Convert to pandas and mask invalid values
        #     df = pd.DataFrame(x_2d)
        #     df[~mask_2d] = np.nan

        #     # Forward fill then backward fill
        #     df = df.ffill(axis=1).bfill(axis=1)

        #     # Fill remaining NaNs with normal values and update mask
        #     for feature, idx in FEATURE_MAP.items():
        #         feature_rows = slice(idx, None, x.shape[2])
        #         remaining_nans = df.iloc[feature_rows].isna()
        #         df.iloc[feature_rows] = df.iloc[feature_rows].fillna(
        #             NORMAL_VALUE[feature]
        #         )
        #         # Set mask to 1 where we filled with normal values
        #         mask_2d[feature_rows] = ~remaining_nans | mask_2d[feature_rows]

        #     # Convert back to tensor with original dtype
        #     baseline = torch.from_numpy(df.to_numpy()).to(
        #         dtype=x.dtype, device=x.device
        #     )
        #     baseline = baseline.reshape(*x.shape)

        #     baseline_mask = torch.from_numpy(mask_2d).to(device=x.device)
        #     baseline_mask = baseline_mask.reshape(*x.shape)
        return baseline, baseline_mask

    def setup_attribution(self, x: torch.Tensor) -> None:
        """Common setup for attribution"""
        self.base_model.zero_grad()
        self.base_model.eval()
        self.orig_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

    def cleanup_attribution(self) -> None:
        """Common cleanup after attribution"""
        torch.backends.cudnn.enabled = self.orig_cudnn

    def set_model(self, model: TorchModel, set_eval: bool = True) -> None:
        """Set the model to explain"""
        self.base_model = model
        if set_eval:
            self.base_model.eval()
        self.base_model.to(self.device)
        self._initialize_explainer()

    @abc.abstractmethod
    def _initialize_explainer(self) -> None:
        """Initialize the specific explainer implementation"""

    @abc.abstractmethod
    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        """Compute attributions"""

    def get_name(self) -> str:
        """Return explainer name with baseline type"""
        return self._get_base_name()

    @abc.abstractmethod
    def _get_base_name(self) -> str:
        """Return base name of the explainer"""

    def train_generators(
        self, train_loader, valid_loader, num_epochs=300
    ) -> GeneratorTrainingResults | None:
        """
        If the explainer or attribution method needs a generator, this will train the generator.

        Args:
            train_loader:
                The dataloader for training
            valid_loader:
                The dataloader for validation.
            num_epochs:
                The number of epochs.

        Returns:
            The training results for the generator, if applicable. This includes the
            training curves.

        """
        return None

    def test_generators(self, test_loader) -> float | None:
        """
        If the explainer or attribution method needs a generator, this will return the performance
        of the generator on the test set.

        Args:
            test_loader:
                The dataloader for testing.

        Returns:
            The test result (MSE) for the generator, if applicable.

        """
        return None

    def load_generators(self) -> None:
        """
        If the explainer or attribution method needs a generator, this will load the generator from
        the disk.
        """


class MockExplainer(BaseExplainer):
    """
    Class for mock explainer. The mock explainer returns all the attributes to 0.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)

    def _initialize_explainer(self) -> None:
        pass

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        return np.zeros(x.shape)

    def _get_base_name(self) -> str:
        return "Mock"


class LIMEExplainer(BaseExplainer):
    """
    The explainer for LIME (Local Interpretable Model-agnostic Explanations).
    Uses Captum's implementation with a linear interpretable model.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        from captum._utils.models.linear_model import SkLearnLinearModel

        # Wrap the model to ensure output is in the expected format for LIME
        def wrapper_fn(*args, **kwargs):
            output = self.base_model.predict(*args, **kwargs)
            # Add an extra dimension to match Captum's expectations
            return output.unsqueeze(-1)

        self.explainer = Lime(
            forward_func=wrapper_fn,
            interpretable_model=SkLearnLinearModel("linear_model.Ridge", alpha=1.0),
        )

    def preprocess_tensor(self, x):
        """
        Reshape tensor and handle NaN values with forward and backward fill

        Args:
            x (torch.Tensor): Input tensor of shape [batch, time, features]
            device (torch.device): Target device

        Returns:
            torch.Tensor: Cleaned and reshaped tensor
        """
        # Reshape to 2D: [batch * time, features]
        x_reshaped = x.reshape(-1, x.shape[-1])
        x_np = x_reshaped.detach().cpu().numpy()

        df = pd.DataFrame(x_np)
        df_forward = df.ffill()
        df_backward = df_forward.bfill()

        x_cleaned = torch.tensor(df_backward.values, dtype=x.dtype)
        x_restored = x_cleaned.reshape(x.shape)
        return x_restored

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = self.preprocess_tensor(x).to(self.device)

        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            inputs=x,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
            n_samples=self.config.n_samples,
            perturbations_per_eval=1,
            show_progress=False,
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "LIME"


class ShapleyValueExplainer(BaseExplainer):
    """
    The explainer for Shapley Values using carry-forward as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
            show_progress=False,
        )

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "Shapley"


class KernelShapExplainer(BaseExplainer):
    """
    The explainer for KernelSHAP using zeros as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = KernelShap(self.base_model.predict)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "KernelSHAP"


class DeepLiftExplainer(BaseExplainer):
    """
    The explainer for the DeepLift method using zeros as the baseline and captum for the
    implementation.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        # Wrap the predict method in a module if it's a function
        class ModelWrapper(nn.Module):
            def __init__(self, predict_func):
                super().__init__()
                self.predict = predict_func

            def forward(self, x, mask, delta, static, *args, **kwargs):
                return self.predict(x, mask, delta, static, *args, **kwargs)

        wrapped_model = ModelWrapper(self.base_model.predict)
        self.explainer = DeepLift(wrapped_model)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        assert (
            self.base_model.num_states == 1
        ), "TODO: Implement retrospective for > 1 class"

        # Create baseline
        baseline, baseline_mask = self.create_baseline(x, mask)

        # Get model prediction for baseline
        with torch.no_grad():
            base_pred = self.base_model(baseline, mask, delta, static, None, False)
            base_value = base_pred[
                0, -1
            ].item()  # Get last timestep prediction for first instance

        # Get attributions
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
        )

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeepLIFT"


class IGExplainer(BaseExplainer):
    """
    The explainer for integrated gradients using configurable baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.setup_attribution(x)
        x = x.to(self.device)

        # Create baseline based on configuration
        baseline, baseline_mask = self.create_baseline(x, mask)

        # Get attributions
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "IG"


class FOExplainer(BaseExplainer):
    """
    The explainer for feature occlusion. The implementation is simplified from the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        pass

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x = x.to(self.device)
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(1, t_len):
            # Fixed order of arguments: x, mask, delta, static, timesteps
            p_y_t = self.base_model.predict(
                x[:, : t + 1, :],
                mask[:, : t + 1, :],
                delta[:, : t + 1, :],
                static,
                timesteps[:, : t + 1],
                return_all=False,
            )
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = 0
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        feature_name = [
                            k for k, v in FEATURE_MAP.items() if v == i
                        ][0]
                        x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 0  # Value doesn't exist
                
                y_hat_t = self.base_model.predict(
                    x_hat,
                    mask_hat,
                    delta[:, : t + 1, :],
                    static,
                    timesteps[:, : t + 1],
                    return_all=False,
                )
                kl = torch.abs(y_hat_t - p_y_t)
                kl_score = np.mean(kl.detach().cpu().numpy(), -1)
                score[:, t, i] = kl_score
        return score

    def _get_base_name(self) -> str:
        return "FO"


class AFOExplainer(BaseExplainer):
    """
    The explainer for augmented feature occlusion. The implementation is simplified from
    the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(self, config: ExplainerConfig, train_loader=None):
        super().__init__(config)
        if train_loader is not None:
            trainset = list(train_loader.dataset)
            self.data_distribution = torch.stack([x[0] for x in trainset])
        else:
            self.log.warning("No train_loader provided for AFO. Using zero baseline.")
            self.data_distribution = None

    def _initialize_explainer(self) -> None:
        """Initialize the AFO explainer."""
        pass

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x = x.to(self.device)
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(1, t_len):
            p_y_t = self.base_model.predict(
                x[:, : t + 1, :],
                mask[:, : t + 1, :],
                delta[:, : t + 1, :],
                static,
                timesteps[:, : t + 1],
                return_all=False,
            )
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = 0
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        feature_name = [
                            k for k, v in FEATURE_MAP.items() if v == i
                        ][0]
                        x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        # Carry forward the previous value
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    if self.data_distribution is not None:
                        feature_dist = np.array(
                            self.data_distribution[:, :, i]
                        ).reshape(-1)
                        x_hat[:, t, i] = torch.Tensor(
                            np.random.choice(feature_dist, size=(len(x),))
                        ).to(self.device)
                    else:
                        # Fallback to zero if no data distribution available
                        x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 1  # Value exists
                
                y_hat_t = self.base_model.predict(
                    x_hat,
                    mask_hat[:, : t + 1, :],
                    delta[:, : t + 1, :],
                    static,
                    timesteps[:, : t + 1],
                    return_all=False,
                )
                kl = torch.abs(y_hat_t - p_y_t)
                kl_score = np.mean(kl.detach().cpu().numpy(), -1)
                score[:, t, i] = kl_score
        return score

    def _get_base_name(self) -> str:
        return "AFO"


class ShapleyValueTimeExplainer(BaseExplainer):
    """
    The explainer for Shapley Value Sampling using carry-forward as the baseline and the captum
    implementation, calculating attributions timewise. Multiclass case is not implemented.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        # Calculate attribution for each timestep
        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 0  # Value doesn't exist

            timestep_score = self.explainer.attribute(
                x[:, : t + 1, :],
                n_samples=10,
                baselines=x_hat[:, : t + 1, :],
                additional_forward_args=(
                    mask[:, : t + 1, :],
                    delta[:, : t + 1, :],
                    static,
                    None,
                    False,
                ),
                show_progress=False,
            )
            score[:, t, :] = timestep_score.detach().cpu().numpy()[:, -1, :]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def _get_base_name(self) -> str:
        return "Shapley (Timewise)"


class DeepLiftTimeExplainer(BaseExplainer):
    """
    The explainer for DeepLift calculating attributions timewise.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        # Wrap the predict method in a module if it's a function
        class ModelWrapper(nn.Module):
            def __init__(self, predict_func):
                super().__init__()
                self.predict = predict_func

            def forward(self, x, mask, delta, static, *args, **kwargs):
                return self.predict(x, mask, delta, static, *args, **kwargs)

        wrapped_model = ModelWrapper(self.base_model.predict)
        self.explainer = DeepLift(wrapped_model)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 0  # Value doesn't exist

            timestep_score = self.explainer.attribute(
                x[:, : t + 1, :],
                baselines=x_hat[:, : t + 1, :],
                additional_forward_args=(
                    mask[:, : t + 1, :],
                    delta[:, : t + 1, :],
                    static,
                    None,
                    False,
                ),
            )
            score[:, t, :] = timestep_score.detach().cpu().numpy()[:, -1, :]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def _get_base_name(self) -> str:
        return "DeepLIFT (Timewise)"


class IGTimeExplainer(BaseExplainer):
    """
    The explainer for Integrated Gradients calculating attributions timewise.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
    ) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        # Calculate attribution for each timestep
        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 0  # Value doesn't exist

            # Calculate IG values comparing sequences up to current timestep
            timestep_score = self.explainer.attribute(
                x[:, : t + 1, :],
                baselines=x_hat[:, : t + 1, :],
                additional_forward_args=(
                    mask[:, : t + 1, :],
                    delta[:, : t + 1, :],
                    static,
                    None,
                    False,
                ),
            )
            score[:, t, :] = timestep_score.detach().cpu().numpy()[:, -1, :]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def _get_base_name(self) -> str:
        return "IG (Timewise)"


class ShapleyValueSamplingExplainer(BaseExplainer):
    def __init__(self, config, base, n_samples=10, **kwargs):
        super().__init__(config)
        # import pdb; pdb.set_trace()
        self.data_base = torch.tensor(base["data"]).type_as(torch.FloatTensor()).to(self.device)
        self.static_base = torch.tensor(base["age"]).type_as(torch.FloatTensor()).to(self.device)
        self.n_samples = n_samples
        if len(kwargs) > 0:
            log = logging.getLogger(ShapleyValueSamplingExplainer.__name__)
            log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    # # def attribute(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty, static):
    # def attribute(self, data_b, mask_b, data_a, mask_a, delta, static):
    #     self.base_model.eval()
    #     self.base_model.zero_grad()

    #     # Move all inputs to device
    #     data_b, mask_b, data_a, mask_a, delta, static = (
    #         data_b.to(self.device),
    #         mask_b.to(self.device),
    #         data_a.to(self.device),
    #         mask_a.to(self.device),
    #         delta.to(self.device),
    #         static.to(self.device),
    #     )
    #     if len(static.shape) == 1:
    #         static = static.unsqueeze(1)
    #     elif len(static.shape) == 2 and static.shape[1] != 1:
    #         static = static[:, 0].unsqueeze(1)

    #     batch_size, num_timesteps, feature_size = data_b.shape
    #     static_size = 1
    #     total_attrib = [
    #         torch.zeros(data_b.shape).to(self.device),
    #         torch.zeros(static.shape).to(self.device),
    #     ]

    #     with torch.no_grad():
    #         data = [data_b, static]  # data_b is already B x T x F
    #         base = [
    #             self.data_base.repeat(batch_size, num_timesteps, 1),  # Shape: B x T x F
    #             self.static_base.repeat(batch_size).unsqueeze(1),     # Shape: B x 1
    #         ]
    #         mask = [
    #             torch.arange(feature_size).to(self.device).repeat(batch_size, 1),  # Shape: B x F
    #             (feature_size + torch.arange(static_size))
    #             .to(self.device)
    #             .repeat(batch_size, 1),  # Shape: B x 1
    #         ]
    #         iter_c = 0

    #         # import pdb; pdb.set_trace()
    #         init_score = self.base_model(
    #             base[0],  # Shape: B x T x F
    #             mask_b,   # Shape: B x T x F
    #             data_a,
    #             mask_a,
    #             base[1]   # Shape: B x 1
    #         )

    #         for perm_list in self._perm_gen(feature_size, self.n_samples):
    #             pre_score = init_score
    #             iter_c += 1
    #             for perm_data, perm_mask in self._perm_data_mask_gen(
    #                 data, base, mask, perm_list
    #             ):
    #                 # perm_data[0] should now be B x T x F
    #                 cur_score = self.base_model(
    #                     perm_data[0],
    #                     mask_b,
    #                     data_a,
    #                     mask_a,
    #                     perm_data[1],
    #                 )
    #                 diff = cur_score - pre_score
    #                 if len(diff.shape) == 1:
    #                     diff = diff.unsqueeze(1)
                    
    #                 # Expand diff to match feature dimensions if needed
    #                 if len(diff.shape) == 2:  # B x 1
    #                     diff = diff.unsqueeze(2).expand(-1, num_timesteps, -1)  # B x T x 1
                    
    #                 cur_attrib = [diff * temp_mask for temp_mask in perm_mask]
    #                 total_attrib = [
    #                     total_attrib[idx] + cur_attrib[idx]
    #                     for idx in range(len(cur_attrib))
    #                 ]
    #                 pre_score = cur_score

    #         feature_attrib = (total_attrib[0].cpu() / iter_c).numpy()
    #         return feature_attrib

    # def _perm_gen(self, num_features: int, num_samples: int):
    #     for _ in range(num_samples):
    #         yield torch.randperm(num_features).tolist()

    def attribute(self, data_b, mask_b, data_a, mask_a, delta, static):
        self.base_model.eval()
        self.base_model.zero_grad()

        # Move all inputs to device
        data_b, mask_b, data_a, mask_a, delta, static = (
            data_b.to(self.device),
            mask_b.to(self.device),
            data_a.to(self.device),
            mask_a.to(self.device),
            delta.to(self.device),
            static.to(self.device),
        )
        if len(static.shape) == 1:
            static = static.unsqueeze(1)
        elif len(static.shape) == 2 and static.shape[1] != 1:
            static = static[:, 0].unsqueeze(1)

        batch_size, num_timesteps, feature_size = data_b.shape
        static_size = 1
        total_attrib = [
            torch.zeros(data_b.shape).to(self.device),
            torch.zeros(static.shape).to(self.device),
        ]

        with torch.no_grad():
            data = [data_b, static]  # data_b is already B x T x F
            base = [
                self.data_base.repeat(batch_size, num_timesteps, 1),  # Shape: B x T x F
                self.static_base.repeat(batch_size).unsqueeze(1),     # Shape: B x 1
            ]
            mask = [
                torch.arange(feature_size).to(self.device).repeat(batch_size, 1),  # Shape: B x F
                (feature_size + torch.arange(static_size))
                .to(self.device)
                .repeat(batch_size, 1),  # Shape: B x 1
            ]
            iter_c = 0

            init_score = self.base_model(
                base[0],  # Shape: B x T x F
                mask_b,   # Shape: B x T x F
                data_a,
                mask_a,
                base[1]   # Shape: B x 1
            )

            for perm_list in self._perm_gen(feature_size, self.n_samples):
                pre_score = init_score
                iter_c += 1
                for perm_data, perm_mask in self._perm_data_mask_gen(
                    data, base, mask, perm_list
                ):
                    # perm_data[0] should now be B x T x F
                    cur_score = self.base_model(
                        perm_data[0],
                        mask_b,
                        data_a,
                        mask_a,
                        perm_data[1],
                    )
                    diff = cur_score - pre_score
                    if len(diff.shape) == 1:
                        diff = diff.unsqueeze(1)
                    
                    # Ensure diff has the right shape for multiplication with masks
                    # If diff is [B, 1], we need to expand it to [B, T, 1] for proper broadcasting
                    if len(diff.shape) == 2:  # B x 1
                        diff_expanded = diff.unsqueeze(2).expand(-1, num_timesteps, 1)  # B x T x 1
                    else:
                        diff_expanded = diff
                    
                    # Apply attributions with proper shape handling
                    cur_attrib = []
                    for idx, temp_mask in enumerate(perm_mask):
                        if idx == 0:  # For time-series data
                            # Make sure the mask is compatible with the diff
                            # temp_mask is likely [B, T, F]
                            # We need diff to be broadcastable to [B, T, F]
                            # If diff is [B, 1], we expand it
                            if diff_expanded.shape != temp_mask.shape and len(temp_mask.shape) == 3:
                                # Expand diff_expanded to match the feature dimension of temp_mask
                                if diff_expanded.shape[2] == 1 and temp_mask.shape[2] > 1:
                                    diff_feat_expanded = diff_expanded.expand(-1, -1, temp_mask.shape[2])
                                    cur_attrib.append(diff_feat_expanded * temp_mask)
                                else:
                                    # If dimensions don't match and can't be easily expanded
                                    # Just use the mask for the last timestep
                                    last_temp_mask = temp_mask[:, -1:, :]  # Get just the last timestep, keeping dim
                                    cur_attrib.append(diff_expanded * last_temp_mask)
                            else:
                                cur_attrib.append(diff_expanded * temp_mask)
                        else:  # For static features
                            # Handle static features differently
                            if len(temp_mask.shape) == 2:  # [B, 1] or [B, F]
                                # If diff is [B, T, 1] and temp_mask is [B, 1]
                                # Just use diff[:, -1, :] (the last timestep) for computation
                                if len(diff_expanded.shape) == 3 and diff_expanded.shape[1] > 1:
                                    last_diff = diff_expanded[:, -1, :]  # [B, 1]
                                    cur_attrib.append(last_diff * temp_mask)
                                else:
                                    # diff is already [B, 1], use it directly
                                    cur_attrib.append(diff * temp_mask)
                            else:
                                # Fallback for any other shape
                                print(f"Unexpected mask shape: {temp_mask.shape}, diff shape: {diff.shape}")
                                # Just append zeros to maintain the list structure
                                cur_attrib.append(torch.zeros_like(temp_mask))
                    
                    # Update total attributions
                    total_attrib = [
                        total_attrib[idx] + cur_attrib[idx]
                        for idx in range(len(cur_attrib))
                    ]
                    pre_score = cur_score

            feature_attrib = (total_attrib[0].cpu() / iter_c).numpy()
            return feature_attrib

    def _perm_gen(self, num_features: int, num_samples: int):
        for _ in range(num_samples):
            yield torch.randperm(num_features).tolist()

    def _perm_data_mask_gen(self, data, base, mask, perm_list):
        cur_data = []
        for b in base:
            cur_data.append(b.clone())  # Use clone() instead of copy() for tensors
        
        batch_size, num_timesteps, _ = data[0].shape
        
        for i in range(len(perm_list)):
            feature_masks = []
            
            for m_idx, m in enumerate(mask):
                if m_idx == 0:  # Time-series data
                    # Create mask for the feature at index perm_list[i]
                    feature_mask = (m == perm_list[i])  # [B, F]
                    
                    # Create mask tensor for all timesteps
                    expanded_mask = torch.zeros(
                        (batch_size, num_timesteps, feature_mask.size(1)),
                        dtype=torch.bool, 
                        device=feature_mask.device
                    )
                    
                    # Only set the mask for the last timestep
                    for b in range(batch_size):
                        expanded_mask[b, -1, :] = feature_mask[b]
                    
                    feature_masks.append(expanded_mask)
                else:  # Static features
                    feature_mask = (m == perm_list[i])
                    feature_masks.append(feature_mask)
            
            # Apply masks to create new data
            new_data = []
            for d_idx, (d, cur) in enumerate(zip(data, cur_data)):
                mask_tensor = feature_masks[d_idx]
                
                # Handle different dimensions appropriately
                if d_idx == 0:  # Time-series data
                    # Both d and mask_tensor should be [B, T, F]
                    new_d = cur.clone()
                    # Apply mask only at the last timestep to avoid shape issues
                    new_d[:, -1, :] = cur[:, -1, :] * (~mask_tensor[:, -1, :]).to(cur.dtype) + \
                                    d[:, -1, :] * mask_tensor[:, -1, :].to(d.dtype)
                else:  # Static features
                    # Both should be [B, 1]
                    new_d = cur * (~mask_tensor).to(cur.dtype) + d * mask_tensor.to(d.dtype)
                
                new_data.append(new_d)
            
            cur_data = new_data
            yield (cur_data, feature_masks)

    def _get_base_name(self) -> str:
        return "shapley_value_sampling_explainer"
