import numpy as np
import cvxpy as cp
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


class NashIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.predict)

    def compute_utilities(self, x, baseline, mask, steps=50):
        """Compute IG-based predictive utilities."""
        ig_scores = self.explainer.attribute(
            x.unsqueeze(0),
            baselines=baseline.unsqueeze(0),
            additional_forward_args=(mask,),
            n_steps=steps,
        ).detach().squeeze(0)  # shape: (features,)

        feature_diff = (x - baseline).abs()
        utilities = (ig_scores * feature_diff).cpu().numpy()
        return utilities

    def compute_nash_attribution(self, utilities, correlation_matrix, total_diff):
        """Solve Nash equilibrium attribution explicitly."""
        D = len(utilities)
        payoff_matrix = np.outer(utilities, utilities) * correlation_matrix

        # Nash equilibrium attribution optimization
        phi = cp.Variable(D)
        objective = cp.quad_form(phi, payoff_matrix)
        constraints = [cp.sum(phi) == total_diff]  # Constant-sum constraint

        prob = cp.Problem(cp.Maximize(objective), constraints)
        prob.solve(solver=cp.SCS)

        return phi.value

    def attribute(self, input_data, correlation_matrix, steps=50) -> np.ndarray:
        self.setup_attribution()
        x_curr, mask = input_data[0], input_data[1]

        # Create explicit baseline (previous timestep or carry-forward)
        baseline = self.create_baseline(x_curr)

        # Compute utilities explicitly based on IG
        utilities = self.compute_utilities(x_curr, baseline, mask, steps)

        # Compute total prediction difference explicitly
        total_diff = (
            self.base_model.predict(x_curr.unsqueeze(0), mask).item()
            - self.base_model.predict(baseline.unsqueeze(0), mask).item()
        )

        # Compute Nash equilibrium attribution explicitly
        nash_attr = self.compute_nash_attribution(
            utilities, correlation_matrix, total_diff
        )

        self.cleanup_attribution()
        return nash_attr

    def _get_base_name(self) -> str:
        return "NashIG"