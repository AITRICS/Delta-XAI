from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, Tuple
import logging
import pdb

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import (
    Attribution,
    Lime,
    ShapleyValueSampling,
    KernelShap,
    DeepLiftShap,
    GradientShap,
    IntegratedGradients,
    DeepLift,
)

from winit.models import TorchModel
from winit.explainer.generator.generator import GeneratorTrainingResults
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

    def create_baseline(self, x, mask) -> Tuple:
        """Create baseline with forward-backward filling using pandas.

        Args:
            input_list: List of input tensors of shape (batch, time, features)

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

            # # Fill first timestep with normal values
            # for feature, idx in FEATURE_MAP.items():
            #     baseline[:, 0, idx] = NORMAL_VALUE[feature]
            #     baseline_mask[:, 0, idx] = 1
        return baseline, baseline_mask

    def setup_attribution(self) -> None:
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
    def attribute(self, x) -> np.ndarray:
        """Compute attributions"""

    @abc.abstractmethod
    def _get_base_name(self) -> str:
        """Return base name of the explainer"""

    def get_name(self) -> str:
        """Return the full name of the explainer, including baseline type"""
        return self._get_base_name()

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

    def attribute(self, x) -> np.ndarray:
        return np.zeros(x.shape)

    def _get_base_name(self) -> str:
        return "Mock"


class RandomExplainer(BaseExplainer):
    """
    Class for random explainer. The random explainer returns random attributes.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)

    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, x) -> np.ndarray:
        return np.random.randn(*x.shape)

    def _get_base_name(self) -> str:
        return "Random"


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

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        x = self.preprocess_tensor(x).to(self.device)

        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            inputs=x,
            baselines=baseline,
            additional_forward_args=(mask, ),
            # n_samples=self.config.n_samples,
            # perturbations_per_eval=1,
            show_progress=False,
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "LIME"


class ShapExplainer(BaseExplainer):
    """
    The explainer for Shapley Values using carry-forward as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask, ),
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

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            # n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, ),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "KernelSHAP"


class DeepLiftShapExplainer(BaseExplainer):
    """
    The explainer for DeepLiftSHAP using zeros as the baseline and the captum
    implementation. Multiclass case is not implemented.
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

            def forward(self, x, mask, *args, **kwargs):
                return self.predict(x, mask, *args, **kwargs)

        wrapped_model = ModelWrapper(self.base_model.predict)
        self.explainer = DeepLiftShap(wrapped_model)

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            # n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, ),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeepLiftSHAP"


class GradientShapExplainer(BaseExplainer):
    """
    The explainer for GradientSHAP using zeros as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = GradientShap(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            # n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, ),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "GradientSHAP"


class IGExplainer(BaseExplainer):
    """
    The explainer for integrated gradients using configurable baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()
        x, mask, _ = input
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask, ),
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "IG"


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

            def forward(self, x, mask, *args, **kwargs):
                return self.predict(x, mask, *args, **kwargs)

        wrapped_model = ModelWrapper(self.base_model.predict)
        self.explainer = DeepLift(wrapped_model)

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        assert (
            self.base_model.num_states == 1
        ), "TODO: Implement retrospective for > 1 class"

        # Create baseline
        x, mask, _ = input
        baseline, baseline_mask = self.create_baseline(x, mask)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask, ),
        )

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeepLIFT"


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

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x, mask, _ = input
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(t_len):
            # Fixed order of arguments: x, mask, delta, static, timesteps
            p_y_t = self.base_model.predict(
                x[:, : t + 1, :],
                mask[:, : t + 1, :],
                timesteps[:, : t + 1],
            )
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = 0
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        # feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        # x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        x_hat[:, t, i] = 0
                        mask_hat[:, t, i] = 0  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = 0
                    mask_hat[:, t, i] = 0  # Value doesn't exist

                y_hat_t = self.base_model.predict(
                    x_hat,
                    mask_hat,
                    timesteps[:, : t + 1],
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

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x, mask, _ = input
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(t_len):
            p_y_t = self.base_model.predict(
                x[:, : t + 1, :],
                mask[:, : t + 1, :],
                timesteps[:, : t + 1],
            )
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = 0
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        # feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        # x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        x_hat[:, t, i] = 0
                        mask_hat[:, t, i] = 0  # Value exists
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

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(x.shape[0], 1)
        )
        # Calculate attribution for each timestep
        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        # feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        # x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        x_hat[:, t, i] = 0
                        mask_hat[:, t, i] = 1  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 0  # Value doesn't exist

            timestep_score = self.explainer.attribute(
                x[:, : t + 1, :],
                # n_samples=10,
                baselines=x_hat[:, : t + 1, :],
                additional_forward_args=(
                    mask[:, : t + 1, :],
                    timesteps[:, : t + 1],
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

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(x.shape[0], 1)
        )
        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        # feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        # x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        x_hat[:, t, i] = 0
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
                    timesteps[:, : t + 1],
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

    def attribute(self, input) -> np.ndarray:
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x, mask, _ = input
        _, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(x.shape[0], 1)
        )
        # Calculate attribution for each timestep
        for t in range(t_len):
            x_hat = x.clone()
            mask_hat = mask.clone()
            for i in range(n_features):
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        # Set first timestep to normal/median value for this feature
                        # feature_name = [k for k, v in FEATURE_MAP.items() if v == i][0]
                        # x_hat[:, t, i] = NORMAL_VALUE[feature_name]
                        x_hat[:, t, i] = 0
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
                    timesteps[:, : t + 1],
                ),
            )
            score[:, t, :] = timestep_score.detach().cpu().numpy()[:, -1, :]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def _get_base_name(self) -> str:
        return "IG (Timewise)"
