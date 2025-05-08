import numpy as np
import torch
from typing import Tuple, List, Optional

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class SWING(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.path_explainer = MultiPathIG(self.config)
        self.path_explainer.base_model = self.base_model

    def attribute(self, model_input) -> np.ndarray:
        self.setup_attribution()

        features, attention_mask = model_input[0], model_input[1]
        current_features, previous_features = create_cur_and_prev_input(
            features, self.base_model.window_size, self.base_model.td
        )
        current_mask, previous_mask = create_cur_and_prev_input(
            attention_mask, self.base_model.window_size, self.base_model.td
        )
        
        # First baseline
        _, baseline_features = create_cur_and_prev_input(
            features, self.base_model.window_size, self.base_model.td + 1
        )
        
        # Second baseline
        _, second_baseline = create_cur_and_prev_input(
            features, self.base_model.window_size, 1
        )

        # Generate intermediate points for first attribution
        path_points = []
        for time_step in range(self.base_model.td, 0, -1):
            _, intermediate_features = create_cur_and_prev_input(
                features, self.base_model.window_size, time_step
            )
            path_points.append(intermediate_features)
        intermediate_path = torch.stack(path_points) if path_points else None

        # Second intermediate path 
        second_path_points = []
        for time_step in range(2, self.base_model.td):
            _, intermediate_features = create_cur_and_prev_input(
                features, self.base_model.window_size, time_step
            )
            second_path_points.append(intermediate_features)
        second_intermediate_path = torch.stack(second_path_points) if second_path_points else None

        # Get model predictions and target classes
        predictions = self.base_model.predict(features, attention_mask)
        target_classes = predictions.argmax(dim=1)

        # Process attributions separately but efficiently
        # First attribution pair
        current_attribution = self.path_explainer.attribute(
            (current_features, current_mask), 
            baselines=baseline_features, 
            targets=target_classes,
            intermediate_points=intermediate_path
        )
        
        previous_attribution = self.path_explainer.attribute(
            (previous_features, previous_mask), 
            baselines=baseline_features, 
            targets=target_classes,
            intermediate_points=None
        )
        
        # Second attribution pair
        current_attribution2 = self.path_explainer.attribute(
            (current_features, current_mask), 
            baselines=second_baseline, 
            targets=target_classes,
            intermediate_points=None
        )
        
        previous_attribution2 = self.path_explainer.attribute(
            (previous_features, previous_mask), 
            baselines=second_baseline, 
            targets=target_classes,
            intermediate_points=second_intermediate_path
        )

        score = torch.zeros_like(features)
        score[:, -self.base_model.window_size:, :] += (current_attribution + current_attribution2) / 2
        score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= (previous_attribution + previous_attribution2) / 2

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "SWING"


class MultiPathIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(
        self,
        model_input,
        baselines: torch.Tensor,
        targets: torch.Tensor = None,
        intermediate_points: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.setup_attribution()

        features, attention_mask = model_input[0], model_input[1]
        features = features.to(self.device)
        baselines = baselines.to(self.device)
        
        samples_count = getattr(self.config, 'n_samples', 50)
        attribution_scores = self._attribute_multi_path_integrated_gradients(
            inputs=features,
            baselines=baselines,
            targets=targets,
            additional_forward_args=(attention_mask, None, False),
            n_samples=samples_count,
            intermediate_points=intermediate_points,
        )

        self.cleanup_attribution()
        return attribution_scores

    def _attribute_multi_path_integrated_gradients(
        self,
        inputs: torch.Tensor,
        baselines: torch.Tensor,
        targets: torch.Tensor,
        additional_forward_args=None,
        n_samples: int = 50,
        intermediate_points: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute attributions using multi-path integrated gradients using a single model call.
        
        This implementation makes a single call to the model by creating a batched input
        of all interpolation points, then carefully reshapes the gradients back to match
        the original input dimensions.
        """
        device = inputs.device
        attention_mask, timesteps, _ = additional_forward_args
        batch_size = inputs.size(0)
        
        # Ensure all tensors are on the correct device
        inputs = inputs.to(device)
        baselines = baselines.to(device)
        if targets is not None:
            targets = targets.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Setup path points
        if intermediate_points is not None:
            intermediate_points = intermediate_points.to(device)
            path_points = [baselines] + [intermediate_points[i] for i in range(intermediate_points.shape[0])] + [inputs]
        else:
            path_points = [baselines, inputs]

        # Sample n_samples points along the full path
        segment_count = len(path_points) - 1
        sample_positions = torch.linspace(0, segment_count, steps=n_samples, device=device)
        
        # Create all interpolated inputs at once
        interpolated_inputs = []
        for i, position in enumerate(sample_positions):
            segment_index = min(int(torch.floor(position).item()), segment_count - 1)
            interpolation_factor = position - segment_index
            segment_start = path_points[segment_index]
            segment_end = path_points[segment_index + 1]
            
            # Create interpolated point
            interpolated_input = segment_start + interpolation_factor * (segment_end - segment_start)
            interpolated_inputs.append(interpolated_input)
        
        # Stack all interpolated inputs along a new first dimension
        # Shape: [n_samples, batch_size, ...]
        stacked_inputs = torch.stack(interpolated_inputs)
        
        # Reshape for single forward pass
        # Reshape from [n_samples, batch_size, ...] to [n_samples * batch_size, ...]
        input_shape = inputs.shape
        flattened_shape = (n_samples * batch_size,) + input_shape[1:]
        flattened_inputs = stacked_inputs.reshape(flattened_shape)
        flattened_inputs.requires_grad_(True)
        
        # Repeat attention mask accordingly
        if attention_mask is not None:
            repeated_mask = attention_mask.repeat(n_samples, 1, 1)
        else:
            repeated_mask = None
        
        # Forward pass with all interpolated inputs at once
        all_predictions = self.base_model.predict(flattened_inputs, mask=repeated_mask)
        
        # Reshape predictions to [n_samples, batch_size, num_classes]
        num_classes = all_predictions.shape[1]
        reshaped_predictions = all_predictions.reshape(n_samples, batch_size, num_classes)
        
        # Get target predictions for each sample point and target class
        # Expand targets to match prediction shape for gathering
        expanded_targets = targets.unsqueeze(0).expand(n_samples, -1).unsqueeze(-1)
        target_predictions = reshaped_predictions.gather(dim=2, index=expanded_targets).squeeze(-1)
        
        # Sum predictions across batch dimension for each sample point
        summed_predictions = target_predictions.sum(dim=1)
        
        # Calculate gradients of the summed predictions with respect to flattened inputs
        gradients = torch.autograd.grad(outputs=summed_predictions.sum(), inputs=flattened_inputs)[0]
        
        # Reshape gradients back to [n_samples, batch_size, ...]
        gradients = gradients.reshape(n_samples, batch_size, *input_shape[1:])
        
        # Apply trapezoidal rule weights
        weights = torch.ones(n_samples, device=device)
        weights[0] = weights[-1] = 0.5
        
        # Apply weights to gradients - shape: [n_samples, batch_size, ...]
        weighted_gradients = gradients * weights.view(-1, 1, 1, 1)
        
        # Average weighted gradients across samples - shape: [batch_size, ...]
        avg_gradients = weighted_gradients.sum(dim=0) / (n_samples - 1)
        
        # Multiply by input-baseline delta
        attributions = avg_gradients * (inputs - baselines)
        
        return attributions

    def _get_base_name(self) -> str:
        return "MultiPathIG"