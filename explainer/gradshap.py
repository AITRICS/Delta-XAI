import numpy as np
import torch
from captum.attr import GradientShap

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class GradSHAP(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = GradientShap(self.base_model.single_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()
        x, mask = input[0], input[1]

        cur_x, prev_x = create_cur_and_prev_input(x, self.base_model.window_size, self.base_model.td)
        cur_mask, prev_mask = create_cur_and_prev_input(mask, self.base_model.window_size, self.base_model.td)
        cur_baseline, prev_baseline = torch.cat([cur_x * 0, cur_x * 1]), torch.cat([prev_x * 0, prev_x * 1])
 
        score = torch.zeros_like(x)
        score[:, -self.base_model.window_size:, :] += self.explainer.attribute(cur_x, baselines=cur_baseline, additional_forward_args=(cur_mask,))
        score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] += -self.explainer.attribute(prev_x, baselines=prev_baseline, additional_forward_args=(prev_mask,))

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "GradSHAP"