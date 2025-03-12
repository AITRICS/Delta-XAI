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
# from captum.attr import GradientShap, ShapleyValueSampling
from captum.attr import GradientShap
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
from captum._utils.typing import BaselineType, TargetType, TensorOrTupleOfTensorsGeneric
from captum.attr._utils.attribution import PerturbationAttribution
from captum.attr._utils.common import (
    _find_output_mode_and_verify,
    _format_input_baseline,
    _tensorize_baseline,
)
from captum.log import log_usage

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
    Fully batched Shapley Value Sampling with direct combination sampling per batch element.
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
        # Format inputs
        is_inputs_tuple = _is_tuple(inputs)
        inputs_tuple, baselines = _format_input_baseline(inputs, baselines)
        additional_forward_args = _format_additional_forward_args(additional_forward_args)

        import time
        start_time = time.time()
        # Handle feature mask
        if feature_mask is None:
            # Create a simple mask where each element is its own feature
            feature_masks = []
            for input_tensor in inputs_tuple:
                mask = torch.arange(input_tensor.numel(), device=input_tensor.device)
                mask = mask.reshape(input_tensor.shape)
                feature_masks.append(mask)
        else:
            # Use provided feature mask
            feature_masks = _format_feature_mask(feature_mask, inputs_tuple)

        end_time = time.time()
        print(f"Feature mask time: {end_time - start_time} seconds")
        
        start_time = time.time()
        with torch.no_grad():
            device = inputs_tuple[0].device
            baselines = _tensorize_baseline(inputs_tuple, baselines)
            
            # Determine total features (max index + 1)
            total_features = 0
            for mask in feature_masks:
                total_features = max(total_features, mask.max().item() + 1)
            
            input_tensor = inputs_tuple[0]  # First input tensor for reference
            batch_size = input_tensor.shape[0]
            
            # Create binary masks for all features
            feature_masks_expanded = []
            for feature_mask in feature_masks:
                masks = torch.stack([(feature_mask == f) for f in range(total_features)]).to(device)
                feature_masks_expanded.append(masks)
            
            end_time = time.time()
            print(f"Feature mask time: {end_time - start_time} seconds")

            start_time = time.time()
            # Calculate feature differences for all inputs
            feature_diffs = []
            for input_tensor, baseline in zip(inputs_tuple, baselines):
                feature_diffs.append(input_tensor - baseline)

            end_time = time.time()
            print(f"Feature diff time: {end_time - start_time} seconds")

            start_time = time.time()
            # For each sample, we'll sample different combinations for each batch element
            all_batched_inputs = []
            all_sample_combinations = []
            
            import pdb; pdb.set_trace()
            
            # For each input in the tuple, prepare n_samples combinations
            for input_idx, (feature_mask_exp, feature_diff, baseline) in enumerate(zip(feature_masks_expanded, feature_diffs, baselines)):
                # Store combinations for this input
                input_combinations = []
                
                # Always include baseline and full input
                all_batched_inputs.append(baseline)
                all_batched_inputs.append(inputs_tuple[input_idx])
                input_combinations.append(torch.zeros((batch_size, total_features), dtype=torch.bool, device=device))
                input_combinations.append(torch.ones((batch_size, total_features), dtype=torch.bool, device=device))
                
                # Generate all samples at once [n_samples, batch_size, total_features]
                feature_inclusions = torch.randint(0, 2, (n_samples, batch_size, total_features), 
                                                dtype=torch.bool, device=device)
                
                # Create n_samples copies of baseline [n_samples, batch_size, ...]
                batch_inputs = baseline.unsqueeze(0).expand(n_samples, -1, *baseline.shape[1:]).clone()
                
                # Print input shapes for debugging
                print(f"baseline shape: {baseline.shape}")
                print(f"feature_inclusions shape: {feature_inclusions.shape}")
                print(f"feature_mask_exp shape: {feature_mask_exp.shape}")
                print(f"feature_diff shape: {feature_diff.shape}")
                
                # Reshape feature_inclusions to align with feature_mask_exp dimensions
                # [n_samples, batch_size, total_features] -> [n_samples, total_features, batch_size]
                inclusions_expanded = feature_inclusions.permute(0, 2, 1)
                
                # Add dimensions to match feature_mask_exp
                inclusions_expanded = inclusions_expanded.unsqueeze(-1)  # Add dim for 1
                inclusions_expanded = inclusions_expanded.unsqueeze(-1)  # Add dim for 42
                
                # Prepare feature_diff with correct dimensions
                feature_diff_expanded = feature_diff.unsqueeze(0).unsqueeze(1)  # [1, 1, batch_size, ...]
                
                # Calculate all feature contributions at once
                feature_contributions = feature_mask_exp * feature_diff_expanded
                
                print(f"feature_contributions shape: {feature_contributions.shape}")
                print(f"inclusions_expanded shape before expand: {inclusions_expanded.shape}")
                
                # Reshape feature_mask_exp if needed
                if feature_mask_exp.shape[1] == 840 and feature_mask_exp.shape[-1] == 42:
                    # Reshape to combine the duplicated dimensions
                    new_shape = [1, 20, 20, 1, 42]  # Target shape
                    feature_mask_exp = feature_mask_exp.reshape(new_shape)
                    feature_contributions = feature_contributions.reshape(new_shape)
                    inclusions_expanded = inclusions_expanded.reshape(n_samples, 20, 20, 1, 42)
                
                # Ensure inclusions_expanded matches feature_contributions shape
                target_shape = feature_contributions.shape
                print(f"target shape for expansion: {target_shape}")
                
                # Expand feature_contributions to match n_samples
                feature_contributions = feature_contributions.expand(n_samples, *target_shape[1:]).clone()
                
                # Apply inclusion mask and sum across features
                selected_features = (feature_contributions * inclusions_expanded).sum(dim=(1, 2))  # Sum over both 20s
                
                # Transpose selected_features to match batch_inputs shape
                selected_features = selected_features.transpose(0, 1)  # [batch_size, n_samples, ...]
                batch_inputs = batch_inputs.transpose(0, 1)  # [batch_size, n_samples, ...]
                batch_inputs += selected_features
                batch_inputs = batch_inputs.transpose(0, 1)  # Back to [n_samples, batch_size, ...]
                
                # Add all samples to the lists
                all_batched_inputs.extend([x.clone() for x in batch_inputs])
                input_combinations.append(feature_inclusions)
                
                all_sample_combinations.append(input_combinations)
            
            end_time = time.time()
            print(f"Input combinations time: {end_time - start_time} seconds")

            start_time = time.time()
            # Stack all batched inputs for all input positions
            batched_inputs_per_position = []
            for i in range(len(inputs_tuple)):
                position_inputs = torch.cat([all_batched_inputs[i * (n_samples + 2) + j] for j in range(n_samples + 2)], dim=0)
                batched_inputs_per_position.append(position_inputs)

            end_time = time.time()
            print(f"Batched inputs time: {end_time - start_time} seconds")

            start_time = time.time()

            # Prepare forward args
            forward_args = batched_inputs_per_position.copy()
            
            if additional_forward_args is not None:
                for arg in additional_forward_args:
                    if isinstance(arg, torch.Tensor):
                        repeat_factor = batched_inputs_per_position[0].shape[0] // arg.shape[0]
                        forward_args.append(arg.repeat_interleave(repeat_factor, dim=0))
                    else:
                        forward_args.append(arg)
            
            # Run single forward pass with all inputs
            all_outputs = self._run_forward(self.forward_func, forward_args, target)
            
            # Process the outputs
            if not isinstance(all_outputs, torch.Tensor):
                all_outputs = torch.tensor(all_outputs, dtype=torch.float, device=device)
            if all_outputs.dim() == 0:
                all_outputs = all_outputs.unsqueeze(0)
            if all_outputs.dim() == 1:
                all_outputs = all_outputs.unsqueeze(-1)
            
            # Split the outputs for each input position and combination
            outputs_per_position = []
            samples_per_input = batch_size * (n_samples + 2)
            
            for i in range(len(inputs_tuple)):
                start_idx = i * samples_per_input
                end_idx = start_idx + samples_per_input
                position_outputs = all_outputs[start_idx:end_idx]
                position_outputs = position_outputs.reshape(n_samples + 2, batch_size, -1)
                outputs_per_position.append(position_outputs)
            
            # Initialize attributions list
            attributions = []
            
            # Process all inputs and batches simultaneously
            for input_idx, (input_tensor, feature_mask_exp) in enumerate(zip(inputs_tuple, feature_masks_expanded)):
                input_outputs = outputs_per_position[input_idx]
                sample_combinations = torch.stack(all_sample_combinations[input_idx])
                
                attribution_tensor = torch.zeros_like(input_tensor)
                
                X = sample_combinations.transpose(0, 1).float()
                ones = torch.ones(X.shape[0], X.shape[1], 1, device=device)
                X = torch.cat([ones, X], dim=2)
                
                y = input_outputs.transpose(0, 1)
                
                XtX = torch.bmm(X.transpose(1, 2), X)
                
                ridge_lambda = 1e-6
                identity = torch.eye(XtX.shape[-1], device=device).unsqueeze(0).expand(XtX.shape[0], -1, -1)
                XtX_reg = XtX + ridge_lambda * identity
                
                XtX_inv = torch.linalg.inv(XtX_reg)
                Xty = torch.bmm(X.transpose(1, 2), y)
                coefficients = torch.bmm(XtX_inv, Xty)
                
                feature_coefficients = coefficients[:, 1:]
                
                for feat_idx in range(total_features):
                    coef = feature_coefficients[:, feat_idx]
                    feature_mask = feature_mask_exp[feat_idx]
                    
                    while coef.dim() < feature_mask.dim():
                        coef = coef.unsqueeze(-1)
                    
                    attribution_tensor += coef * feature_mask
                
                attributions.append(attribution_tensor)
            
            if not is_inputs_tuple:
                return attributions[0]
            return tuple(attributions)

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
        # self.explainer = ShapleyValueSampling(self.base_model.predict)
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
            n_samples=25,
            additional_forward_args=(last_mask, rest_data, rest_mask),
        )
        score[:, -1, :] = attribution.squeeze(1)

        torch.backends.cudnn.enabled = orig_cudnn_setting
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "DeltaSHAP"

def _format_feature_mask(feature_mask, inputs):
    """
    Format feature mask to match input shape.
    """
    if feature_mask is None:
        return tuple([torch.tensor([1]).to(input.device) for input in inputs])
    if not isinstance(feature_mask, tuple):
        feature_mask = (feature_mask,)
    return feature_mask

def _shape_feature_mask(feature_mask, inputs):
    """
    Shape feature mask to match input dimensions.
    """
    formatted_mask = []
    for inp, mask in zip(inputs, feature_mask):
        if mask is None:
            mask = torch.tensor([1]).to(inp.device)
        if len(mask.shape) == 1:
            mask = mask.reshape(1, -1)
        formatted_mask.append(mask)
    return tuple(formatted_mask)
