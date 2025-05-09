import numpy as np
import torch
from typing import Tuple, List, Optional

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class SWING(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        current_x, previous_x = create_cur_and_prev_input(x, self.base_model.window_size, self.base_model.td)
        current_mask, previous_mask = create_cur_and_prev_input(mask, self.base_model.window_size, self.base_model.td)
        _, previous_baseline = create_cur_and_prev_input(x, self.base_model.window_size, self.base_model.td + 1)
        _, current_baseline = create_cur_and_prev_input(x, self.base_model.window_size, 1)

        path_points = []
        for time_step in range(self.base_model.td, 0, -1):
            _, intermediate_x = create_cur_and_prev_input(x, self.base_model.window_size, time_step)
            path_points.append(intermediate_x)
        intermediate_path = torch.stack(path_points) if path_points else None

        second_path_points = []
        for time_step in range(2, self.base_model.td):
            _, intermediate_x = create_cur_and_prev_input(x, self.base_model.window_size, time_step)
            second_path_points.append(intermediate_x)
        second_intermediate_path = torch.stack(second_path_points) if second_path_points else None

        predictions = self.base_model.predict(x, mask)
        target_classes = predictions.argmax(dim=1)

        score = torch.zeros_like(x)
        batch_size = x.size(0)
        
        combined_x = torch.cat([current_x, previous_x, current_x, previous_x], dim=0)
        combined_mask = torch.cat([current_mask, previous_mask, current_mask, previous_mask], dim=0)
        combined_targets = target_classes.repeat(4)

        current_from_previous_path = torch.cat([previous_baseline.unsqueeze(0), intermediate_path], dim=0) if intermediate_path is not None else previous_baseline.unsqueeze(0)
        previous_from_previous_path = previous_baseline.unsqueeze(0)
        current_from_current_path = current_baseline.unsqueeze(0)
        previous_from_current_path = torch.cat([current_baseline.unsqueeze(0), second_intermediate_path], dim=0) if second_intermediate_path is not None else current_baseline.unsqueeze(0)
        all_paths = [current_from_previous_path, previous_from_previous_path, current_from_current_path, previous_from_current_path]

        all_attributions = self._attribute_multi_path_batch(combined_x, combined_mask, combined_targets, all_paths)

        current_attribution_from_current, previous_attribution_from_current, current_attribution_from_previous, previous_attribution_from_previous = all_attributions.split(batch_size)
        score[:, -self.base_model.window_size:, :] += (current_attribution_from_current + current_attribution_from_previous) / 2
        score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= (previous_attribution_from_current + previous_attribution_from_previous) / 2

        self.cleanup_attribution()
        return score

    def _attribute_multi_path_batch(
        self,
        inputs: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor,
        path_list: List[torch.Tensor],
        n_samples: int = 50,
    ) -> torch.Tensor:
        device = inputs.device
        batch_size_per_case = inputs.size(0) // len(path_list)
        num_cases = len(path_list)
        
        # Prepare storage for all interpolated inputs
        all_interpolated_inputs = []
        all_batch_indices = []
        
        for case_idx, path_points in enumerate(path_list):
            start_idx = case_idx * batch_size_per_case
            end_idx = start_idx + batch_size_per_case
            case_inputs = inputs[start_idx:end_idx]
            
            path_points = torch.cat([path_points, case_inputs.unsqueeze(0)], dim=0)
            
            segment_count = path_points.size(0) - 1
            
            sample_positions = torch.linspace(0, segment_count, steps=n_samples, device=device)
            
            segment_indices = torch.clamp(sample_positions.floor().to(torch.long), max=segment_count - 1)
            interpolation_factors = sample_positions - segment_indices
            
            segment_starts = path_points[segment_indices]
            segment_ends = path_points[segment_indices + 1]
            
            interpolation_factors_expanded = interpolation_factors.view(-1, 1, 1, 1)
            case_interpolated = segment_starts + interpolation_factors_expanded * (segment_ends - segment_starts)
            
            all_interpolated_inputs.append(case_interpolated)
            for i in range(n_samples):
                all_batch_indices.extend(list(range(start_idx, end_idx)))
        
        stacked_interpolated = torch.cat(all_interpolated_inputs, dim=0)
        input_shape = inputs.shape[1:]
        
        flattened_inputs = stacked_interpolated.reshape(-1, *input_shape)
        flattened_inputs.requires_grad_(True)
        
        batch_indices = torch.tensor(all_batch_indices, device=device)
        repeated_mask = mask[batch_indices]
        
        all_predictions = self.base_model.predict(flattened_inputs, mask=repeated_mask)
        
        if all_predictions.dim() == 1:
            all_predictions = all_predictions.unsqueeze(1)

        expanded_targets = targets[batch_indices].unsqueeze(1)
        target_predictions = all_predictions.gather(dim=1, index=expanded_targets).squeeze(1)
        gradients = torch.autograd.grad(
            outputs=target_predictions.sum(),
            inputs=flattened_inputs,
        )[0]
        
        baselines = torch.cat([path[0] for path in path_list], dim=0)
        
        processed_gradients = []
        
        position = 0
        for case_idx in range(num_cases):
            start_idx = case_idx * batch_size_per_case
            end_idx = start_idx + batch_size_per_case
            
            # Extract only the gradients for this case
            case_gradients = []
            for i in range(n_samples):
                gradient_slice = gradients[position:position+batch_size_per_case]
                case_gradients.append(gradient_slice)
                position += batch_size_per_case
            
            # Stack into [n_samples, batch_size_per_case, ...]
            case_gradients_stacked = torch.stack(case_gradients)
            
            # Apply trapezoidal rule weights
            weights = torch.ones(n_samples, device=device)
            weights[0] = weights[-1] = 0.5
            weighted_gradients = case_gradients_stacked * weights.view(-1, 1, 1, 1)
            
            # Get path length for scaling
            path_length = path_list[case_idx].size(0)
            segment_count = path_length - 1 + 1  # +1 for the input appended
            
            # Average weighted gradients for this case
            avg_gradients = weighted_gradients.sum(dim=0) * segment_count / (n_samples - 1)
            
            # Get case-specific inputs and baseline
            case_inputs = inputs[start_idx:end_idx]
            case_baseline = baselines[start_idx:end_idx]
            
            # Calculate attributions
            case_attributions = avg_gradients * (case_inputs - case_baseline)
            processed_gradients.append(case_attributions)
        
        # Concatenate all processed gradients
        all_attributions = torch.cat(processed_gradients, dim=0)
        
        return all_attributions

    def get_name(self):
        return "SWING"

    def _get_base_name(self) -> str:
        return "SWING"