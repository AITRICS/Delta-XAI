from __future__ import annotations

import abc
import time

import numpy as np
import torch
from captum.attr import (
    IntegratedGradients,
    DeepLift,
    KernelShap,
    ShapleyValueSampling,
)

from winit.models import TorchModel
from winit.utils import resolve_device
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.explainer.masker import NORMAL_VALUE, FEATURE_MAP


class BaseExplainer(abc.ABC):
    """
    A base class for explainer.
    """

    def __init__(self, device=None, args=None):
        self.base_model: TorchModel | None = None
        self.device = resolve_device(device)
        self.args = args

    @abc.abstractmethod
    def attribute(self, x, mask, delta, static):
        """
        The attribution method that the explainer will give.
        Args:
            x:
                The input tensor.

        Returns:
            The attribution with respect to x. The shape should be the same as x, or it could
            be one dimension greater than x if there is aggregation needed.

        """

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

    def set_model(self, model, set_eval=True) -> None:
        """
        Set the base model the explainer wish to explain.

        Args:
            model:
                The base model.
            set_eval:
                Indicating whether we set to eval mode for the explainer. Note that in some cases
                like Dynamask or FIT, they do not set the model to eval mode.
        """
        self.base_model = model
        if set_eval:
            self.base_model.eval()
        self.base_model.to(self.device)

    @abc.abstractmethod
    def get_name(self):
        """
        Return the name of the explainer.
        """


class MockExplainer(BaseExplainer):
    """
    Class for mock explainer. The mock explainer returns all the attributes to 0.
    """

    def __init__(self):
        super().__init__()

    def attribute(self, x, mask, delta, static):
        return np.zeros(x.shape)

    def get_name(self):
        return "mock"


class FOExplainer(BaseExplainer):
    """
    The explainer for feature occlusion. The implementation is simplified from the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(self, device, p, use_carryforward_baseline=True):
        super().__init__(device)
        self.p = p
        self.use_carryforward_baseline = use_carryforward_baseline

    def attribute(self, x, mask, delta, static):
        self.base_model.eval()
        self.base_model.zero_grad()

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(1, t_len):
            # Fixed order of arguments: x, mask, delta, static, timesteps
            p_y_t = self.base_model.predict(
                x[:, :, : t + 1],
                mask[:, :, : t + 1],
                delta[:, : t + 1],
                static,
                timesteps[:, : t + 1],
                return_all=False,
            )
            for i in range(n_features):
                x_hat = x[:, :, 0 : t + 1].clone()
                mask_hat = mask[:, :, 0 : t + 1].clone()
                kl_all = []
                for _ in range(10):
                    if self.use_carryforward_baseline:
                        if t == 0:
                            # Set first timestep to normal/median value for this feature
                            feature_name = [
                                k for k, v in FEATURE_MAP.items() if v == i
                            ][0]
                            x_hat[:, i, t] = NORMAL_VALUE[feature_name]
                            mask_hat[:, i, t] = 1  # Value exists
                        else:
                            x_hat[:, i, t] = x_hat[:, i, t - 1]
                            mask_hat[:, i, t] = mask_hat[:, i, t - 1]
                    else:
                        x_hat[:, i, t] = torch.zeros_like(x_hat[:, i, t])
                        mask_hat[:, i, t] = 0  # Value doesn't exist
                    y_hat_t = self.base_model.predict(
                        x_hat,
                        mask_hat,
                        delta[:, : t + 1],
                        static,
                        timesteps[:, : t + 1],
                        return_all=False,
                    )
                    kl = torch.abs(y_hat_t - p_y_t)
                    kl_all.append(np.mean(kl.detach().cpu().numpy(), -1))
                E_kl = np.mean(np.array(kl_all), axis=0)
                score[:, i, t] = E_kl
        return score

    def get_name(self):
        baseline_str = "_carryforward" if self.use_carryforward_baseline else ""
        return f"fo{baseline_str}"


class AFOExplainer(BaseExplainer):
    """
    The explainer for augmented feature occlusion. The implementation is simplified from
    the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(self, device, train_loader, p, use_carryforward_baseline=True):
        super().__init__(device)
        trainset = list(train_loader.dataset)
        self.data_distribution = torch.stack([x[0] for x in trainset])
        self.p = p
        self.use_carryforward_baseline = use_carryforward_baseline

    def attribute(self, x, mask, delta, static):
        self.base_model.eval()
        self.base_model.zero_grad()

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(1, t_len):
            p_y_t = self.base_model.predict(
                x[:, :, : t + 1],
                mask[:, :, : t + 1],
                delta,
                static,
                timesteps[:, : t + 1],
                return_all=False,
            )
            for i in range(n_features):
                feature_dist = np.array(self.data_distribution[:, i, :]).reshape(-1)
                x_hat = x[:, :, 0 : t + 1].clone()
                mask_hat = mask[:, :, 0 : t + 1].clone()
                kl_all = []
                for _ in range(10):
                    if self.use_carryforward_baseline:
                        if t == 0:
                            # Set first timestep to normal/median value for this feature
                            feature_name = [
                                k for k, v in FEATURE_MAP.items() if v == i
                            ][0]
                            x_hat[:, i, t] = NORMAL_VALUE[feature_name]
                            mask_hat[:, i, t] = 1  # Value exists
                        else:
                            # Carry forward the previous value
                            x_hat[:, i, t] = x_hat[:, i, t - 1]
                            mask_hat[:, i, t] = mask_hat[:, i, t - 1]
                    else:
                        feature_dist = np.array(
                            self.data_distribution[:, i, :]
                        ).reshape(-1)
                        x_hat[:, i, t] = torch.Tensor(
                            np.random.choice(feature_dist, size=(len(x),))
                        ).to(self.device)
                        mask_hat[:, i, t] = 1  # Value exists
                    y_hat_t = self.base_model.predict(
                        x_hat,
                        mask_hat[:, :, : t + 1],
                        delta,
                        static,
                        timesteps[:, : t + 1],
                        return_all=False,
                    )
                    kl = torch.abs(y_hat_t - p_y_t)
                    kl_all.append(kl.detach().cpu().numpy())
                E_kl = np.mean(np.array(kl_all), axis=0)
                # Fix broadcasting issue by squeezing extra dimensions
                score[:, i, t] = E_kl.squeeze()
        return score

    def get_name(self):
        baseline_str = "_carryforward" if self.use_carryforward_baseline else ""
        return f"afo{baseline_str}"


class LIMEExplainer(BaseExplainer):
    """
    The explainer for LIME (Local Interpretable Model-agnostic Explanations).
    Uses Captum's implementation with a linear interpretable model.
    """

    def __init__(self, device, n_samples=50, use_carryforward_baseline=False):
        super().__init__(device)
        self.n_samples = n_samples
        self.use_carryforward_baseline = use_carryforward_baseline
        self.explainer = None

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        from captum.attr import Lime
        from captum._utils.models.linear_model import SkLearnLinearModel

        # Wrap the model to ensure output is in the expected format for LIME
        def wrapper_fn(*args, **kwargs):
            output = self.base_model(*args, **kwargs)
            # Add an extra dimension to match Captum's expectations
            return output.unsqueeze(-1)

        self.explainer = Lime(
            forward_func=wrapper_fn,
            interpretable_model=SkLearnLinearModel("linear_model.Ridge", alpha=1.0),
        )

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        feature_mask = (
            torch.arange(x.shape[1] * x.shape[2])
            .reshape(1, x.shape[1], x.shape[2])
            .to(self.device)
        )

        if self.use_carryforward_baseline:
            baseline = x.clone()
            # Set first timestep to normal values
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]
            # Carry forward for remaining timesteps
            for t in range(1, x.shape[2]):
                baseline[:, :, t] = x[:, :, t - 1]
        else:
            baseline = None

        score = self.explainer.attribute(
            x,
            n_samples=self.n_samples,
            feature_mask=feature_mask,
            perturbations_per_eval=1,
            show_progress=False,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def get_name(self):
        baseline_str = "_carryforward" if self.use_carryforward_baseline else ""
        return f"lime_samples_{self.n_samples}{baseline_str}"


class DeepLiftExplainer(BaseExplainer):
    """
    The explainer for the DeepLIFT method using zeros as the baseline and captum for the
    implementation.
    """

    def __init__(self, device, p, use_carryforward_baseline=True):
        super().__init__(device)
        self.explainer = None
        self.p = p
        self.use_carryforward_baseline = use_carryforward_baseline

    def set_model(self, model, set_eval=True):
        super().set_model(model)
        self.explainer = DeepLift(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        assert (
            self.base_model.num_states == 1
        ), "TODO: Implement retrospective for > 1 class"

        # Create baseline
        if self.use_carryforward_baseline:
            baseline = x.clone()
            # Set first timestep to normal values
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]
            # Carry forward for remaining timesteps
            for t in range(1, x.shape[2]):
                baseline[:, :, t] = x[:, :, t - 1]
        else:
            baseline = torch.zeros_like(x)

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

        # Create directory
        import os
        os.makedirs('plots/waterfall', exist_ok=True)
        
        # Set up matplotlib with minimal settings
        import matplotlib.pyplot as plt
        plt.switch_backend('agg')
        
        # Create SHAP explanation object
        import shap
        explanation = shap.Explanation(
            values=score[0, :, -1].detach().cpu().numpy(),
            base_values=base_value,
            data=x[0, :, -1].detach().cpu().numpy(),
            feature_names=[f"Feature {i}" for i in range(score.shape[1])]
        )
        
        # Close any existing plots and create new one with fixed size
        plt.close('all')
        plt.figure(figsize=(8, 6))
        
        # Create and save waterfall plot
        shap.plots.waterfall(explanation, show=False, max_display=10)
        plt.savefig('plots/waterfall/feature_contributions.png', dpi=72)
        plt.close()

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def get_name(self):
        baseline_str = "_carryforward" if self.use_carryforward_baseline else ""
        return f"deeplift{baseline_str}"


class IGExplainer(BaseExplainer):
    """
    The explainer for integrated gradients using zeros as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, device, p, use_carryforward_baseline=True):
        super().__init__(device)
        self.explainer = None
        self.p = p
        self.use_carryforward_baseline = use_carryforward_baseline

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        # Store attributions for each timestep
        attributions = []

        # For each timestep
        for t in range(x.shape[2]):
            # Get input up to current timestep
            curr_x = x[:, :, :t + 1]
            curr_mask = mask[:, :t + 1] if mask is not None else None
            curr_delta = delta[:, :t + 1] if delta is not None else None

            if self.use_carryforward_baseline:
                baseline = curr_x.clone()
                # Set first timestep to normal values
                for feature, idx in FEATURE_MAP.items():
                    baseline[:, idx, 0] = NORMAL_VALUE[feature]
                # Carry forward for remaining timesteps
                for ts in range(1, t + 1):
                    baseline[:, :, ts] = curr_x[:, :, ts - 1]
            else:
                baseline = torch.zeros_like(curr_x)

            # Get attributions for each timestep
            score = self.explainer.attribute(
                curr_x,
                baselines=baseline,
                additional_forward_args=(curr_mask, curr_delta, static, None, False),
            )
            # Store only the last timestep attribution for each feature
            attributions.append(score[:, :, -1].detach().cpu().numpy())

        torch.backends.cudnn.enabled = orig_cudnn_setting
        # Stack all timestep attributions
        return np.stack(attributions, axis=2)  # Shape: (batch_size, n_features, n_timesteps)

    def get_name(self):
        return "ig"


class KernelShapExplainer(BaseExplainer):
    """
    The explainer for KernelSHAP using zeros as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, device, p, use_carryforward_baseline=True):
        super().__init__(device)
        self.explainer = None
        self.p = p
        self.use_carryforward_baseline = use_carryforward_baseline

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = KernelShap(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        if self.use_carryforward_baseline:
            baseline = x.clone()
            # Set first timestep to normal values
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]
            # Carry forward for remaining timesteps
            for t in range(1, x.shape[2]):
                baseline[:, :, t] = x[:, :, t - 1]
        else:
            baseline = torch.zeros_like(x)

        score = self.explainer.attribute(
            x,
            n_samples=10,  # More samples for KernelSHAP
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
        )
        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def get_name(self):
        baseline_str = "_carryforward" if self.use_carryforward_baseline else ""
        return f"kernelshap{baseline_str}"


class ShapleyValueExplainer(BaseExplainer):
    """
    The explainer for Shapley Values using carry-forward as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, device, p):
        super().__init__(device)
        self.explainer = None
        self.p = p

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        print(f"Input shape: {x.shape}")
        start_time = time.time()

        # Create carry-forward baseline
        baseline = x.clone()
        for t in range(1, x.shape[2]):
            baseline[:, :, t] = x[:, :, t - 1]
        # Set first timestep to normal values for each feature
        for feature, idx in FEATURE_MAP.items():
            baseline[:, idx, 0] = NORMAL_VALUE[feature]

        # Calculate Shapley values for the entire sequence
        score = self.explainer.attribute(
            x,
            n_samples=10,
            baselines=baseline,
            additional_forward_args=(mask, delta, static, None, False),
            show_progress=False,
        )

        elapsed = time.time() - start_time
        print(f"Total Shapley computation time: {elapsed:.4f} seconds")
        print(f"Average time per timestep: {elapsed/t_len:.4f} seconds")

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def get_name(self):
        return "shapley_carryforward"  # Updated name to reflect baseline choice


class ShapleyValueTimeExplainer(BaseExplainer):
    """
    The explainer for Shapley Value Sampling using carry-forward as the baseline and the captum
    implementation, calculating attributions timewise. Multiclass case is not implemented.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, device, p):
        super().__init__(device)
        self.explainer = None
        self.p = p

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        # Save and restore cudnn enabled
        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        print(f"t_len: {t_len}")
        # Calculate attribution for each timestep
        for t in range(t_len):
            if t == 0:
                continue

            # Create carry-forward baseline for all timesteps up to t
            baseline = x[:, :, : t + 1].clone()
            for i in range(1, t + 1):
                baseline[:, :, i] = x[:, :, i - 1]
            # Set first timestep to normal values for each feature
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]

            # Calculate Shapley values comparing sequences up to current timestep
            timestep_score = self.explainer.attribute(
                x[:, :, : t + 1],  # Include all timesteps up to t
                n_samples=10,
                baselines=baseline,  # Baseline with carry-forward values
                additional_forward_args=(
                    mask[:, :, : t + 1],
                    delta[:, : t + 1],
                    static,
                    None,
                    False,
                ),
                show_progress=False,
            )
            score[:, :, t] = timestep_score.detach().cpu().numpy()[:, :, -1]

            print(f"Timestep {t}: {x[:, :, :t+1].shape}")

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def get_name(self):
        return "shapley_time_carryforward"


class DeepLiftTimeExplainer(BaseExplainer):
    """
    The explainer for DeepLIFT calculating attributions timewise.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, device, p):
        super().__init__(device)
        self.explainer = None
        self.p = p

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = DeepLift(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        # Calculate attribution for each timestep
        for t in range(t_len):
            if t == 0:
                continue

            # Create carry-forward baseline for all timesteps up to t
            baseline = x[:, :, : t + 1].clone()
            for i in range(1, t + 1):
                baseline[:, :, i] = x[:, :, i - 1]
            # Set first timestep to normal values for each feature
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]

            # Calculate DeepLIFT values comparing sequences up to current timestep
            timestep_score = self.explainer.attribute(
                x[:, :, : t + 1],
                baselines=baseline,
                additional_forward_args=(
                    mask[:, :, : t + 1],
                    delta[:, : t + 1],
                    static,
                    None,
                    False,
                ),
            )
            score[:, :, t] = timestep_score.detach().cpu().numpy()[:, :, -1]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def get_name(self):
        return "deeplift_time_carryforward"


class IGTimeExplainer(BaseExplainer):
    """
    The explainer for Integrated Gradients calculating attributions timewise.
    For each timestep t, calculates attribution by comparing prediction with and without features at t,
    where "without" means using values from t-1.
    """

    def __init__(self, device, p):
        super().__init__(device)
        self.explainer = None
        self.p = p

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(self, x, mask, delta, static):
        self.base_model.zero_grad()
        self.base_model.eval()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        score = np.zeros(x.shape)

        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

        # Calculate attribution for each timestep
        for t in range(t_len):
            if t == 0:
                continue

            # Create carry-forward baseline for all timesteps up to t
            baseline = x[:, :, : t + 1].clone()
            for i in range(1, t + 1):
                baseline[:, :, i] = x[:, :, i - 1]
            # Set first timestep to normal values for each feature
            for feature, idx in FEATURE_MAP.items():
                baseline[:, idx, 0] = NORMAL_VALUE[feature]

            # Calculate IG values comparing sequences up to current timestep
            timestep_score = self.explainer.attribute(
                x[:, :, : t + 1],
                baselines=baseline,
                additional_forward_args=(
                    mask[:, :, : t + 1],
                    delta[:, : t + 1],
                    static,
                    None,
                    False,
                ),
            )
            score[:, :, t] = timestep_score.detach().cpu().numpy()[:, :, -1]

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score

    def get_name(self):
        return "ig_time_carryforward"
