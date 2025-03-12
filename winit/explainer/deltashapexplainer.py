import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from winit.models import TorchModel
from winit.explainer.explainers import BaseExplainer
from captum.attr import GradientShap


class ScoreDeltaWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, last_data, rest_data, last_mask, rest_mask):
        data = torch.cat([last_data, rest_data], dim=1)
        mask = torch.cat([last_mask, rest_mask], dim=1)
        return self.base_model(data, mask)

    def predict(self, **kwargs):
        return F.sigmoid(self.forward(**kwargs))


class DeltaShapExplainer(BaseExplainer):
    def __init__(self, config, base_model, **kwargs):
        super().__init__(config)
        self.base_model = ScoreDeltaWrapper(base_model)

    def _initialize_explainer(self) -> None:
        self.explainer = GradientShap(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        data, mask, _ = input
        score = torch.zeros(*data.shape)
        last_data, rest_data = data[:, -1, :].unsqueeze(1), data[:, :-1, :]
        last_mask, rest_mask = mask[:, -1, :].unsqueeze(1), mask[:, :-1, :]

        last_baseline, last_baseline_mask = self.create_baseline(last_data, last_mask)
        attribution = self.explainer.attribute(
            last_data,
            baselines=last_baseline,
            additional_forward_args=(last_mask, rest_data, rest_mask),
        )
        score[:, -1, :] = attribution.squeeze(1)

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeltaSHAP"
