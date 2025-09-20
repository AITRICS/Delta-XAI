import numpy as np
import torch
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


class IG(BaseExplainer):
    """
    The explainer for integrated gradients using configurable baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        # baseline = self.create_baseline(x)
        baseline = torch.zeros_like(x)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask,),
        )
        # print(f"{self.base_model.predict(x, mask).reshape(-1)=}")
        # print(f"{self.base_model.predict(baseline, mask).reshape(-1)=}")
        # print(f"{score.sum(dim=(1, 2)).reshape(-1)=}")

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "IG"