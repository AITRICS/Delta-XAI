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
            batch_size, seq_len, feature_dim = inputs.shape
            
            last_mask = additional_forward_args[0]
            observed_mask = last_mask.squeeze(1).bool()
            
            feature_counts = observed_mask.sum(dim=1)
            max_features = feature_counts.max().item()
            
            if max_features == 0:
                return torch.zeros_like(inputs)
            
            observed_indices = torch.full((batch_size, max_features), -1, dtype=torch.long, device=device)            
            feature_indices = torch.arange(feature_dim, device=device).unsqueeze(0).expand(batch_size, -1)
            valid_features = torch.nonzero(observed_mask, as_tuple=True)
            
            feature_positions = torch.zeros(batch_size, feature_dim, dtype=torch.long, device=device)
            feature_positions[valid_features] = torch.arange(valid_features[0].size(0), device=device)
            feature_positions = feature_positions.masked_fill(~observed_mask, max_features+1)
            
            sorted_positions, sorted_indices = torch.sort(feature_positions, dim=1)
            valid_mask = sorted_positions < max_features
            batch_indices_flat = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, feature_dim)[valid_mask]
            position_indices_flat = sorted_positions[valid_mask]
            feature_indices_flat = sorted_indices[valid_mask]
            observed_indices[batch_indices_flat, position_indices_flat] = feature_indices_flat
            
            permutation_indices = torch.zeros((batch_size, n_samples, max_features), dtype=torch.long, device=device)
            valid_features_mask = torch.arange(max_features, device=device).unsqueeze(0) < feature_counts.unsqueeze(1)
            
            for s in range(n_samples):
                random_values = torch.rand(batch_size, max_features, device=device)
                masked_random = random_values.masked_fill(~valid_features_mask, 2.0)
                _, sort_indices = torch.sort(masked_random, dim=1)
                
                for b in range(batch_size):
                    num_features = feature_counts[b].item()
                    if num_features > 0:
                        sorted_indices = sort_indices[b, :num_features]
                        permutation_indices[b, s, :num_features] = observed_indices[b, sorted_indices]
            feature_inclusion_mask = torch.zeros((batch_size, n_samples, max_features + 1, feature_dim), dtype=torch.bool, device=device)
            
            for f in range(max_features):
                valid_batch_mask = f < feature_counts
                if not valid_batch_mask.any():
                    continue
                
                valid_batches = torch.nonzero(valid_batch_mask).squeeze(-1)
                for s in range(n_samples):
                    feat_indices = permutation_indices[valid_batches, s, f]
                    for pos in range(f+1, max_features+1):
                        feature_inclusion_mask[valid_batches, s, pos, feat_indices] = True

            feature_inclusion_flat = feature_inclusion_mask.view(-1, feature_dim)
            expanded_inputs = inputs.repeat_interleave(n_samples * (max_features + 1), dim=0)
            expanded_baselines = baselines.repeat_interleave(n_samples * (max_features + 1), dim=0)
            interpolated_inputs = torch.where(feature_inclusion_flat.unsqueeze(1), expanded_inputs, expanded_baselines)
            expanded_last_mask = last_mask.repeat_interleave(n_samples * (max_features + 1), dim=0)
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
            marginal_contributions = outputs[:, :, 1:] - outputs[:, :, :-1]
            
            attribution_tensor = torch.zeros_like(inputs)
            valid_features_mask = observed_mask
            feature_indices = torch.arange(feature_dim, device=device)
            valid_batch_indices, valid_feature_indices = torch.nonzero(valid_features_mask, as_tuple=True)
            if len(valid_batch_indices) > 0:
                positions = feature_positions[valid_batch_indices, :, valid_feature_indices]
                sample_indices = torch.arange(n_samples, device=device).unsqueeze(0).expand(len(valid_batch_indices), -1)
                valid_positions_mask = positions > 0
                mean_contributions = torch.zeros(len(valid_batch_indices), device=device)
                for i in range(len(valid_batch_indices)):
                    batch_idx = valid_batch_indices[i]
                    valid_samples = valid_positions_mask[i]
                    if valid_samples.any():
                        feat_positions = positions[i, valid_samples]
                        sample_idx = sample_indices[i, valid_samples]
                        contribs = marginal_contributions[batch_idx, sample_idx, feat_positions]
                        mean_contributions[i] = contribs.mean()
                attribution_tensor[valid_batch_indices, 0, valid_feature_indices] = mean_contributions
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
