import itertools
import math
import warnings
from typing import Callable, cast, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import dtype, Size, Tensor
from torch.futures import collect_all, Future
from captum.attr import GradientShap
# from captum.attr import GradientShap, ShapleyValueSampling
from captum.attr._utils.attribution import PerturbationAttribution
from captum._utils.typing import BaselineType, TargetType, TensorOrTupleOfTensorsGeneric
from captum.log import log_usage
from captum._utils.common import (
    _expand_additional_forward_args,
    _expand_target,
    _format_additional_forward_args,
    _format_output,
    _format_tensor_into_tuples,
    _is_tuple,
)
from captum._utils.progress import progress
from captum.attr._utils.common import (
    _find_output_mode_and_verify,
    _format_input_baseline,
    _tensorize_baseline,
)

from winit.models import TorchModel
from winit.explainer.explainers import BaseExplainer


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


class ShapleyValueSampling(PerturbationAttribution):
    """
    Fully batched Shapley Value Sampling with a single forward pass.
    """

    def __init__(self, forward_func):
        PerturbationAttribution.__init__(self, forward_func)

    def attribute(
        self,
        inputs,
        baselines=None,
        target=None,
        additional_forward_args=None,
        feature_mask=None,
        n_samples=25,
    ):
        """
        Batched Shapley Value Sampling attribution.
        """
        if baselines is None:
            baselines = torch.zeros_like(inputs)
        additional_forward_args = _format_additional_forward_args(additional_forward_args)

        # Handle feature mask
        if feature_mask is None:
            feature_indices = torch.arange(inputs.shape[-1], device=inputs.device)
            feature_mask = feature_indices.expand(inputs.shape)

        with torch.no_grad():
            device = inputs.device
            
            total_features = feature_mask.max().item() + 1
            all_permutations = torch.arange(total_features, device=device).expand(n_samples, total_features).clone()
            
            for i in range(total_features - 1):
                j = torch.randint(i, total_features, (n_samples,), device=device)
                rows = torch.arange(n_samples, device=device)
                
                # Store temporary values
                temp = all_permutations[rows, i].clone()
                all_permutations[rows, i] = all_permutations[rows, j].clone()
                all_permutations[rows, j] = temp

            feature_masks_expanded = torch.stack([(feature_mask == f) for f in range(total_features)]).to(device)
            feature_diff = inputs - baselines
            
            input_shape = baselines.shape
            cumulative_masks = torch.zeros((n_samples, total_features + 1, *input_shape), device=device)
            
            expanded_baseline = baselines.unsqueeze(0).expand(n_samples, *input_shape)
            cumulative_masks[:, 0] = expanded_baseline  # Start with baseline
            
            current_tensor = expanded_baseline.clone()
            
            for pos in range(total_features):
                feat_indices = all_permutations[:, pos]
                
                current_tensor = current_tensor + feature_masks_expanded[feat_indices] * feature_diff.expand_as(current_tensor)
                cumulative_masks[:, pos + 1] = current_tensor
            
            batch_size = baselines.shape[0]
            seq_len = baselines.shape[1]
            feature_dim = baselines.shape[2]
            all_batched_inputs = cumulative_masks.reshape(-1, seq_len, feature_dim)

            forward_args = [all_batched_inputs]
            if additional_forward_args is not None:
                for arg in additional_forward_args:
                    if isinstance(arg, torch.Tensor):
                        repeat_factor = all_batched_inputs.shape[0] // arg.shape[0]
                        forward_args.append(arg.repeat_interleave(repeat_factor, dim=0))
                    else:
                        forward_args.append(arg)            
            all_outputs = self._run_forward(self.forward_func, forward_args, target)

            if not isinstance(all_outputs, torch.Tensor):
                all_outputs = torch.tensor(all_outputs, dtype=torch.float, device=device)
            if all_outputs.dim() == 0:
                all_outputs = all_outputs.unsqueeze(0)
            
            all_outputs = all_outputs.view(n_samples, total_features + 1, -1)
            marginal_contributions = all_outputs[:, 1:] - all_outputs[:, :-1]
            feature_masks = feature_masks_expanded[all_permutations]
            marginal_contributions = marginal_contributions.unsqueeze(-1).unsqueeze(-1)
            attribution_tensor = (marginal_contributions * feature_masks).sum(dim=(0, 1)) / n_samples
            return attribution_tensor

    def _run_forward(self, forward_func, args, target=None):
        """Run forward function with unpacked arguments."""
        result = forward_func(*args)
        if target is not None:
            return result[target]
        return result


class DeltaShapExplainer(BaseExplainer):
    def __init__(self, config, base_model, **kwargs):
        super().__init__(config)
        self.base_model = ScoreDeltaWrapper(base_model)

    def _initialize_explainer(self) -> None:
        # self.explainer = GradientShap(self.base_model.predict)
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        orig_cudnn_setting = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        data, mask, _ = input
        score = torch.zeros(*data.shape)
        last_data, rest_data = data[:, -1, :].unsqueeze(1), data[:, :-1, :]
        last_mask, rest_mask = mask[:, -1, :].unsqueeze(1), mask[:, :-1, :]

        baseline, _ = self.create_baseline(data, mask)
        last_baseline = baseline[:, -1, :].unsqueeze(1)
        attribution = self.explainer.attribute(
            last_data,
            baselines=last_baseline,
            n_samples=25,
            additional_forward_args=(last_mask, rest_data, rest_mask),
        )
        score[:, -1, :] = attribution.squeeze(1)

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeltaSHAP"
