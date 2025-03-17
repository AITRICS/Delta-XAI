import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import GradientShap
# from captum.attr import GradientShap, ShapleyValueSampling
from captum.attr._utils.attribution import PerturbationAttribution
from captum._utils.common import _format_additional_forward_args

from winit.explainer.explainers import BaseExplainer


class ScoreDeltaWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, last_data, last_mask, rest_data, rest_mask):
        data = torch.cat([last_data, rest_data], dim=1)
        mask = torch.cat([last_mask, rest_mask], dim=1)
        return self.base_model(data, mask)

    def predict(self, **kwargs):
        return F.sigmoid(self.forward(**kwargs))


class ShapleyValueSampling(PerturbationAttribution):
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
        if baselines is None:
            baselines = torch.zeros_like(inputs)
        additional_forward_args = _format_additional_forward_args(additional_forward_args)

        import time
        start_time = time.time()
        if feature_mask is None:
            feature_indices = torch.arange(inputs.shape[-1], device=inputs.device)
            feature_mask = feature_indices.expand(inputs.shape)

        with torch.no_grad():
            device = inputs.device
            batch_size, seq_len, feature_dim = inputs.shape
            last_mask = additional_forward_args[0]
            observed_mask = last_mask.squeeze(1).bool()
            
            feature_counts = observed_mask.sum(dim=1)
            max_features = feature_counts.max().item()
            
            if max_features == 0:
                return torch.zeros_like(inputs)
            
            observed_indices = torch.full((batch_size, max_features), -1, dtype=torch.long, device=device)
            for b in range(batch_size):
                features = torch.nonzero(observed_mask[b]).squeeze(-1)
                if features.dim() == 0:
                    features = features.unsqueeze(0)
                num_features = feature_counts[b].item()
                if num_features > 0:
                    observed_indices[b, :num_features] = features
            
            end_time = time.time()
            print(f"Time taken to compute observed_indices: {end_time - start_time} seconds")

            start_time = time.time()

            permutation_indices = torch.zeros((batch_size, n_samples, max_features), dtype=torch.long, device=device)
            for b in range(batch_size):
                num_features = feature_counts[b].item()
                if num_features == 0:
                    continue
                features = observed_indices[b, :num_features]
                for s in range(n_samples):
                    permutation_indices[b, s, :num_features] = features[torch.randperm(num_features, device=device)]

            end_time = time.time()
            print(f"Time taken to compute permutation_indices: {end_time - start_time} seconds")

            start_time = time.time()

            feature_inclusion_mask = torch.zeros((batch_size, n_samples, max_features + 1, feature_dim), dtype=torch.bool, device=device)
            for b in range(batch_size):
                num_features = feature_counts[b].item()
                if num_features == 0:
                    continue
                for s in range(n_samples):
                    for f in range(num_features):
                        feat_idx = permutation_indices[b, s, f].item()
                        feature_inclusion_mask[b, s, f + 1:, feat_idx] = True
            feature_inclusion_flat = feature_inclusion_mask.view(-1, feature_dim)

            end_time = time.time()
            print(f"Time taken to compute feature_inclusion_mask: {end_time - start_time} seconds")

            start_time = time.time()

            expanded_inputs = inputs.repeat_interleave(n_samples * (max_features + 1), dim=0)
            expanded_baselines = baselines.repeat_interleave(n_samples * (max_features + 1), dim=0)
            expanded_last_mask = last_mask.repeat_interleave(n_samples * (max_features + 1), dim=0)
            interpolated_inputs = torch.where(feature_inclusion_flat.unsqueeze(1), expanded_inputs, expanded_baselines)
            interpolated_masks = torch.where(feature_inclusion_flat.unsqueeze(1), expanded_last_mask, torch.zeros_like(expanded_last_mask))

            rest_data = additional_forward_args[1]
            rest_mask = additional_forward_args[2]
            expanded_rest_data = rest_data.repeat_interleave(n_samples * (max_features + 1), dim=0)
            expanded_rest_mask = rest_mask.repeat_interleave(n_samples * (max_features + 1), dim=0)
            forward_args = [interpolated_inputs, interpolated_masks, expanded_rest_data, expanded_rest_mask]

            outputs = self._run_forward(self.forward_func, forward_args, target)
            if not isinstance(outputs, torch.Tensor):
                outputs = torch.tensor(outputs, dtype=torch.float, device=device)
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
            outputs = outputs.view(batch_size, n_samples, max_features + 1)

            end_time = time.time()
            print(f"Time taken to compute outputs: {end_time - start_time} seconds")

            start_time = time.time()

            marginal_contributions = outputs[:, :, 1:] - outputs[:, :, :-1]
            attribution_tensor = torch.zeros_like(inputs)
            for b in range(batch_size):
                num_features = feature_counts[b].item()
                if num_features == 0:
                    continue
                
                for f in range(num_features):
                    feat_idx = observed_indices[b, f].item()
                    
                    feature_positions = torch.zeros(n_samples, dtype=torch.long, device=device)
                    for s in range(n_samples):
                        positions = (permutation_indices[b, s, :num_features] == feat_idx).nonzero()
                        feature_positions[s] = positions.item()
                    
                    contributions = marginal_contributions[b, torch.arange(n_samples, device=device), feature_positions]
                    attribution_tensor[b, 0, feat_idx] = contributions.mean()

            end_time = time.time()
            print(f"Time taken to compute attribution_tensor: {end_time - start_time} seconds")

            return attribution_tensor

    def _run_forward(self, forward_func, args, target=None):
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

        baseline, baseline_mask = self.create_baseline(data, mask)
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
