import numpy as np
import torch
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


# class IH(BaseExplainer):
#     def _initialize_explainer(self) -> None:
#         self.explainer = IntegratedGradients(self.base_model.single_model.predict)

#     def attribute(self, input) -> np.ndarray:
#         self.setup_attribution()

#         x, mask = input[0].to(self.device), input[1].to(self.device)
#         prev_x = x.clone()
#         prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
#         baseline = self.create_baseline(x)

#         # First-order IG-based temporal delta
#         score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,))
#         score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,))
#         score = score_now - score_prev

#         # Second-order local time interaction approximation
#         interaction = self._estimate_local_time_interaction(x, mask, epsilon=1e-3)

#         self.cleanup_attribution()
#         return (score + interaction).detach().cpu().numpy()

#     def _estimate_local_time_interaction(self, x: torch.Tensor, mask: torch.Tensor, epsilon: float = 1e-3):
#         x = x.clone().detach()
#         B, T, D = x.shape
#         device = x.device

#         interaction = torch.zeros_like(x)

#         for offset in [-1, 1]:
#             if offset == -1:
#                 valid_range = range(1, T)
#             else:
#                 valid_range = range(0, T - 1)

#             for t in valid_range:
#                 # Create perturbations for same-feature, adjacent time steps
#                 x_pp = x.clone()
#                 x_pm = x.clone()
#                 x_mp = x.clone()
#                 x_mm = x.clone()

#                 x_pp[:, t, :] += epsilon
#                 x_pp[:, t + offset, :] += epsilon

#                 x_pm[:, t, :] += epsilon
#                 x_pm[:, t + offset, :] -= epsilon

#                 x_mp[:, t, :] -= epsilon
#                 x_mp[:, t + offset, :] += epsilon

#                 x_mm[:, t, :] -= epsilon
#                 x_mm[:, t + offset, :] -= epsilon

#                 # Run predictions
#                 f_pp = self.base_model.predict(x_pp, mask).view(B)
#                 f_pm = self.base_model.predict(x_pm, mask).view(B)
#                 f_mp = self.base_model.predict(x_mp, mask).view(B)
#                 f_mm = self.base_model.predict(x_mm, mask).view(B)

#                 # Second-order interaction approximation
#                 hess = (f_pp - f_pm - f_mp + f_mm) / (4 * epsilon**2)  # shape: [B]

#                 # Assign same value to all features at time t (diagonal only)
#                 interaction[:, t, :] += hess.view(B, 1).expand(-1, D)

#         return interaction

#     def _get_base_name(self) -> str:
#         return "IH"


class IH(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0].to(self.device), input[1].to(self.device)
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        baseline = self.create_baseline(x)

        # First-order IG-based temporal delta
        score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,))
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,))
        score = score_now - score_prev  # shape: [B, T, D]

        # First-order approximation of temporal interaction
        interaction = self._estimate_local_time_interaction_ig(x, mask, baseline)

        self.cleanup_attribution()
        return (score + interaction).detach().cpu().numpy()

    def _estimate_local_time_interaction_ig(self, x: torch.Tensor, mask: torch.Tensor, baseline: torch.Tensor):
        """
        First-order Hessian proxy: difference in IG at x vs time-shifted x
        Only for same-feature, ±1 time steps. Returns shape [B, T, D]
        """
        B, T, D = x.shape
        interaction = torch.zeros_like(x)

        for offset in [-1, 1]:
            shifted_x = x.clone()
            if offset == -1:
                shifted_x[:, 1:, :] = x[:, :-1, :]
            elif offset == 1:
                shifted_x[:, :-1, :] = x[:, 1:, :]

            # Compute IG at shifted input
            ig_shifted = self.explainer.attribute(shifted_x, baselines=baseline, additional_forward_args=(mask,))
            ig_original = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,))

            # Use IG difference as first-order proxy for curvature
            interaction += ig_original - ig_shifted  # shape: [B, T, D]

        return interaction

    def _get_base_name(self) -> str:
        return "IH"
