import numpy as np
import torch
from captum.attr import ShapleyValueSampling

from explainer.base import BaseExplainer, ExplainerConfig


class SHAP(BaseExplainer):
    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        x = x.to(self.device)
        assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"
        baseline = self.create_baseline(x)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask,),
            n_samples=self.config.n_samples,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "SHAP"