import numpy as np
import torch.nn as nn
from captum.attr import DeepLift

from explainer.base import BaseExplainer


class DeepLIFT(BaseExplainer):
    def _initialize_explainer(self) -> None:
        class ModelWrapper(nn.Module):
            def __init__(self, predict_func):
                super().__init__()
                self.predict = predict_func

            def forward(self, x, mask, *args, **kwargs):
                return self.predict(x, mask, *args, **kwargs)

        wrapped_model = ModelWrapper(self.base_model.single_model.predict)
        self.explainer = DeepLift(wrapped_model)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        baseline = self.create_baseline(x)

        score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,))
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,))
        score = score_now - score_prev

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeepLIFT"