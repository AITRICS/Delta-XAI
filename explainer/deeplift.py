import numpy as np
import torch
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

        wrapped_model = ModelWrapper(self.base_model.predict)
        self.explainer = DeepLift(wrapped_model)

    def attribute(self, input) -> torch.Tensor:
        self.setup_attribution()
        x, mask = input[0], input[1]
        baseline = torch.zeros_like(x)
        
        predictions = self.base_model.predict(x, mask)
        target_classes = predictions.argmax(dim=1)
        score = self.explainer.attribute(x, baselines=baseline, target=target_classes, additional_forward_args=(mask,))

        self.cleanup_attribution()
        return score

    def _get_base_name(self) -> str:
        return "DeepLIFT"