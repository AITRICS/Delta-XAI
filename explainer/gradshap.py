import numpy as np
from captum.attr import GradientShap

from explainer.base import BaseExplainer, ExplainerConfig


class GradSHAP(BaseExplainer):
    """
    The explainer for GradientSHAP using carry-forward as the baseline and the captum
    implementation. Multiclass case is not implemented.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        self.explainer = GradientShap(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        x = x.to(self.device)
        baseline = self.create_baseline(x)
        score = self.explainer.attribute(
            x,
            baselines=baseline,
            additional_forward_args=(mask,),
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "GradSHAP"