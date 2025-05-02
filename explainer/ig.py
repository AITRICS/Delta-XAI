import numpy as np
import torch
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


class IG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        # self.explainer = IntegratedGradients(self.base_model.predict)
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        baseline = self.create_baseline(x)

        score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,)) # n_steps=50)
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,),) # n_steps=50)
        score = score_now - score_prev

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "IG"