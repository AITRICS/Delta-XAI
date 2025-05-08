import numpy as np
import torch
from captum.attr import Lime
from captum._utils.models.linear_model import SkLearnLinearModel

from explainer.base import BaseExplainer


class LIME(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = Lime(
            forward_func=lambda *args, **kwargs: self.base_model.predict(*args, **kwargs).unsqueeze(-1),
            interpretable_model=SkLearnLinearModel("linear_model.Ridge", alpha=1.0),
        )

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        baseline = torch.zeros_like(x)
        score = self.explainer.attribute(inputs=x, baselines=baseline, additional_forward_args=(mask,), show_progress=False)

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "LIME"