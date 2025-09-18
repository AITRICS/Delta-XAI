import numpy as np
import torch
from typing import List, Optional

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class SWING(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.path_explainer = MultiPathIG(self.config)
        self.path_explainer.base_model = self.base_model

        self.swing_overall_path = self.config.additional_args['swing_overall_path'] # overall path
        self.swing_baseline = self.config.additional_args['swing_baseline']
        self.swing_path = self.config.additional_args['swing_path'] # intermediate path
        self.swing_n_samples = self.config.additional_args['swing_n_samples']
        self.swing_td = self.config.additional_args['swing_td']

    def attribute(self, model_input) -> np.ndarray:
        self.setup_attribution()

        features, attention_mask = model_input[0], model_input[1]
        current_features, previous_features = create_cur_and_prev_input(features, self.base_model.window_size, self.base_model.td)
        current_mask, previous_mask = create_cur_and_prev_input(attention_mask, self.base_model.window_size, self.base_model.td)
        _, baseline_features = create_cur_and_prev_input(features, self.base_model.window_size, self.base_model.td + self.swing_td)
        _, second_baseline = create_cur_and_prev_input(features, self.base_model.window_size, self.swing_td)
        if self.swing_baseline == "zero":
            baseline_features = torch.zeros_like(baseline_features)
            second_baseline = torch.zeros_like(second_baseline)

        path_points = []
        for time_step in range(self.base_model.td, 0, -1):
            _, intermediate_features = create_cur_and_prev_input(features, self.base_model.window_size, time_step)
            path_points.append(intermediate_features)
        intermediate_path = torch.stack(path_points) if path_points else None
        if self.swing_path == "linear" or self.swing_path == "new":
            intermediate_path = None

        second_path_points = []
        for time_step in range(2, self.base_model.td):
            _, intermediate_features = create_cur_and_prev_input(features, self.base_model.window_size, time_step)
            second_path_points.append(intermediate_features)
        second_intermediate_path = torch.stack(second_path_points) if second_path_points else None
        if self.swing_path == "linear" or self.swing_path == "old":
            second_intermediate_path = None

        predictions = self.base_model.predict(features, attention_mask)
        target_classes = predictions.argmax(dim=1)

        current_attribution = self.path_explainer.attribute(
            (current_features, current_mask),
            baselines=baseline_features,
            targets=target_classes,
            intermediate_points=intermediate_path,
            n_samples=self.swing_n_samples
        )
        previous_attribution = self.path_explainer.attribute(
            (previous_features, previous_mask),
            baselines=baseline_features,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples
        )
        current_attribution2 = self.path_explainer.attribute(
            (current_features, current_mask),
            baselines=second_baseline,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples
        )
        previous_attribution2 = self.path_explainer.attribute(
            (previous_features, previous_mask),
            baselines=second_baseline,
            targets=target_classes,
            intermediate_points=second_intermediate_path,
            n_samples=self.swing_n_samples
        )

        # import pdb; pdb.set_trace()

        score = torch.zeros_like(features)
        if self.swing_overall_path == "near":
            score[:, -self.base_model.window_size:, :] += current_attribution2
            score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= previous_attribution2
        elif self.swing_overall_path == "far":
            score[:, -self.base_model.window_size:, :] += current_attribution
            score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= previous_attribution
        else:
            score[:, -self.base_model.window_size:, :] += (current_attribution + current_attribution2) / 2
            score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= (previous_attribution + previous_attribution2) / 2

        ####################################################################################################
        ### Debugging code (commented out)
        current_probs = self.base_model.single_model.predict(current_features, current_mask)
        previous_probs = self.base_model.single_model.predict(previous_features, previous_mask)
        current_target_probs = current_probs.gather(dim=1, index=target_classes.unsqueeze(1)).squeeze(1)
        previous_target_probs = previous_probs.gather(dim=1, index=target_classes.unsqueeze(1)).squeeze(1)
        expected_swing_sum = current_target_probs - previous_target_probs

        print(f"Expected SWING sum (f(current) - f(previous)): {expected_swing_sum[:5]}")
        print(f"{predictions.squeeze()[:5]=}")
        print(f"{score.sum(dim=(1,2))[:5]=}")
        print("\n\n\n\n\n")
        ####################################################################################################

        self.cleanup_attribution()
        return score

    # def attribute(self, model_input) -> np.ndarray:
    #     self.setup_attribution()

    #     features, attention_mask = model_input[0], model_input[1]
    #     current_features, previous_features = create_cur_and_prev_input(features, self.base_model.window_size, self.base_model.td)
    #     current_mask, previous_mask = create_cur_and_prev_input(attention_mask, self.base_model.window_size, self.base_model.td)
    #     _, baseline_features = create_cur_and_prev_input(features, self.base_model.window_size, self.base_model.td + self.swing_td)
    #     _, second_baseline = create_cur_and_prev_input(features, self.base_model.window_size, self.swing_td)
    #     if self.swing_baseline == "zero":
    #         baseline_features = torch.zeros_like(baseline_features)
    #         second_baseline = torch.zeros_like(second_baseline)

    #     import pdb; pdb.set_trace()

    #     path_points = []
    #     for time_step in range(self.base_model.td, 0, -1):
    #         _, intermediate_features = create_cur_and_prev_input(features, self.base_model.window_size, time_step)
    #         path_points.append(intermediate_features)
    #     intermediate_path = torch.stack(path_points) if path_points else None
    #     if self.swing_path == "linear" or self.swing_path == "new":
    #         intermediate_path = None

    #     second_path_points = []
    #     for time_step in range(2, self.base_model.td):
    #         _, intermediate_features = create_cur_and_prev_input(features, self.base_model.window_size, time_step)
    #         second_path_points.append(intermediate_features)
    #     second_intermediate_path = torch.stack(second_path_points) if second_path_points else None
    #     if self.swing_path == "linear" or self.swing_path == "old":
    #         second_intermediate_path = None

    #     predictions = self.base_model.predict(features, attention_mask)
    #     target_classes = predictions.argmax(dim=1)

    #     current_attribution = self.path_explainer.attribute(
    #         (current_features, current_mask),
    #         baselines=baseline_features,
    #         targets=target_classes,
    #         intermediate_points=intermediate_path,
    #         n_samples=self.swing_n_samples
    #     )
    #     previous_attribution = self.path_explainer.attribute(
    #         (previous_features, previous_mask),
    #         baselines=baseline_features,
    #         targets=target_classes,
    #         intermediate_points=None,
    #         n_samples=self.swing_n_samples
    #     )
    #     current_attribution2 = self.path_explainer.attribute(
    #         (current_features, current_mask),
    #         baselines=second_baseline,
    #         targets=target_classes,
    #         intermediate_points=None,
    #         n_samples=self.swing_n_samples
    #     )
    #     previous_attribution2 = self.path_explainer.attribute(
    #         (previous_features, previous_mask),
    #         baselines=second_baseline,
    #         targets=target_classes,
    #         intermediate_points=second_intermediate_path,
    #         n_samples=self.swing_n_samples
    #     )

    #     score = torch.zeros_like(features)
    #     if self.swing_overall_path == "near":
    #         score[:, -self.base_model.window_size:, :] += current_attribution2
    #         score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= previous_attribution2
    #     elif self.swing_overall_path == "far":
    #         score[:, -self.base_model.window_size:, :] += current_attribution
    #         score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= previous_attribution
    #     else:
    #         score[:, -self.base_model.window_size:, :] += (current_attribution + current_attribution2) / 2
    #         score[:, -self.base_model.window_size - self.base_model.td:-self.base_model.td, :] -= (previous_attribution + previous_attribution2) / 2

    #     ####################################################################################################
    #     ### Debugging code (commented out)
    #     current_probs = self.base_model.single_model.predict(current_features, current_mask)
    #     previous_probs = self.base_model.single_model.predict(previous_features, previous_mask)
    #     current_target_probs = current_probs.gather(dim=1, index=target_classes.unsqueeze(1)).squeeze(1)
    #     previous_target_probs = previous_probs.gather(dim=1, index=target_classes.unsqueeze(1)).squeeze(1)
    #     expected_swing_sum = current_target_probs - previous_target_probs

    #     print(f"Expected SWING sum (f(current) - f(previous)): {expected_swing_sum[:5]}")
    #     print(f"{predictions.squeeze()[:5]=}")
    #     print(f"{score.sum(dim=(1,2))[:5]=}")
    #     print("\n\n\n\n\n")
    #     ####################################################################################################

    #     self.cleanup_attribution()
    #     return score

    # def attribute(self, model_input) -> np.ndarray:
    #     self.setup_attribution()

    #     features, attention_mask = model_input[0], model_input[1]
    #     B, T, F = features.shape

    #     # Create full-sequence baseline (swing_td steps back)
    #     baseline_near = torch.zeros_like(features)
    #     if T > self.swing_td:
    #         baseline_near[:, self.swing_td:, :] = features[:, :-self.swing_td, :]
        
    #     baseline_mask_near = torch.zeros_like(attention_mask)
    #     if T > self.swing_td:
    #         baseline_mask_near[:, self.swing_td:, :] = attention_mask[:, :-self.swing_td, :]

    #     # Handle zero baseline option
    #     if self.swing_baseline == "zero":
    #         baseline_near = torch.zeros_like(baseline_near)
    #         baseline_mask_near = torch.zeros_like(baseline_mask_near)

    #     # Create intermediate path points for full sequences
    #     path_points = []
    #     for time_step in range(self.base_model.td, 0, -1):
    #         waypoint = torch.zeros_like(features)
    #         if T > time_step:
    #             waypoint[:, time_step:, :] = features[:, :-time_step, :]
    #         path_points.append(waypoint)
        
    #     intermediate_path = torch.stack(path_points) if path_points else None
    #     if self.swing_path == "linear" or self.swing_path == "new":
    #         intermediate_path = None

    #     # Get targets from wrapper prediction
    #     predictions = self.base_model.predict(features, attention_mask)
    #     target_classes = predictions.argmax(dim=1)

    #     # Two IG calls: direct path and piecewise path with same baseline
        
    #     # Path 1: Direct path
    #     score_direct = self.path_explainer.attribute(
    #         (features, attention_mask),
    #         baselines=baseline_near,
    #         targets=target_classes,
    #         intermediate_points=None,
    #         n_samples=self.swing_n_samples
    #     )
        
    #     # # Path 2: Piecewise path with intermediate points
    #     # score_piecewise = self.path_explainer.attribute(
    #     #     (features, attention_mask),
    #     #     baselines=baseline_near,
    #     #     targets=target_classes,
    #     #     intermediate_points=intermediate_path,
    #     #     n_samples=self.swing_n_samples
    #     # )
        
    #     # Average both paths
    #     score = score_direct
        
    #     # Completeness check
    #     baseline_pred = self.base_model.predict(baseline_near, baseline_mask_near)
    #     expected_diff = predictions.gather(1, target_classes.unsqueeze(1)).squeeze(1) - \
    #                    baseline_pred.gather(1, target_classes.unsqueeze(1)).squeeze(1)
        
    #     actual_sum_direct = score_direct.sum(dim=(1,2))
    #     # actual_sum_piecewise = score_piecewise.sum(dim=(1,2))
        
    #     print(f"Direct path completeness - Expected: {expected_diff[:5]}, Actual: {actual_sum_direct[:5]}")
    #     # print(f"Average completeness: {actual_sum_avg[:5]}")

    #     self.cleanup_attribution()
    #     return score

    # def attribute(self, model_input) -> np.ndarray:
    #     self.setup_attribution()

    #     features, attention_mask = model_input[0], model_input[1]
    #     B, T, F = features.shape

    #     # Create carry-forward baseline: each timestep gets the previous timestep's value
    #     baseline_full = torch.zeros_like(features)
    #     baseline_full[:, 0, :] = 0  # first timestep baseline is zero (no previous)
    #     baseline_full[:, 1:, :] = features[:, :-1, :]  # carry forward previous values
        
    #     # Carry forward the mask as well
    #     baseline_mask = torch.zeros_like(attention_mask)
    #     baseline_mask[:, 0, :] = 0  # first timestep mask is zero
    #     baseline_mask[:, 1:, :] = attention_mask[:, :-1, :]

    #     # Get targets from wrapper prediction
    #     predictions = self.base_model.predict(features, attention_mask)
    #     target_classes = predictions.argmax(dim=1)

    #     # Create intermediate waypoints for piecewise integration
    #     intermediate_waypoints = []
    #     for lag in range(1, min(self.swing_td + 1, T)):  # Create waypoints at different lags
    #         waypoint = torch.zeros_like(features)
    #         waypoint[:, 0:lag, :] = 0  # Early timesteps are zero
    #         waypoint[:, lag:, :] = features[:, :-lag, :]  # Carry forward with lag
    #         intermediate_waypoints.append(waypoint)
        
    #     # Convert list to tensor if waypoints exist
    #     if intermediate_waypoints:
    #         intermediate_points = torch.stack(intermediate_waypoints, dim=0)  # [num_waypoints, B, T, F]
    #     else:
    #         intermediate_points = None

    #     # Dual-path integration: compute two different paths and combine
        
    #     # Path 1: Direct path (baseline -> input)
    #     score_direct = self.path_explainer.attribute(
    #         (features, attention_mask),
    #         baselines=baseline_full,
    #         targets=target_classes,
    #         intermediate_points=None,  # Direct linear path
    #         n_samples=self.swing_n_samples
    #     )
        
    #     # Path 2: Piecewise path (baseline -> waypoints -> input)
    #     score_piecewise = self.path_explainer.attribute(
    #         (features, attention_mask),
    #         baselines=baseline_full,
    #         targets=target_classes,
    #         intermediate_points=intermediate_points,  # Use tensor, not list
    #         n_samples=self.swing_n_samples
    #     )
        
    #     # Combine paths based on swing_overall_path setting
    #     if self.swing_overall_path == "near":
    #         score = score_direct  # Use direct path
    #     elif self.swing_overall_path == "far":
    #         score = score_piecewise  # Use piecewise path
    #     else:
    #         score = (score_direct + score_piecewise) / 2  # Average both paths
        
    #     # Completeness check (should hold for both paths individually)
    #     baseline_pred = self.base_model.predict(baseline_full, baseline_mask)
    #     expected_diff = predictions.gather(1, target_classes.unsqueeze(1)).squeeze(1) - \
    #                    baseline_pred.gather(1, target_classes.unsqueeze(1)).squeeze(1)
    #     actual_sum = score.sum(dim=(1,2))
    #     print(f"Completeness check - Expected: {expected_diff[:5]}, Actual: {actual_sum[:5]}")
        
    #     # Additional completeness checks for individual paths
    #     actual_direct = score_direct.sum(dim=(1,2))
    #     actual_piecewise = score_piecewise.sum(dim=(1,2))
    #     print(f"Direct path sum: {actual_direct[:5]}")
    #     print(f"Piecewise path sum: {actual_piecewise[:5]}")

    #     self.cleanup_attribution()
    #     return score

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
        n_samples: int = 50,
    ) -> torch.Tensor:
        self.setup_attribution()

        features, attention_mask = model_input[0], model_input[1]
        features = features.to(self.device)
        baselines = baselines.to(self.device)
        
        attribution_scores = self._attribute_multi_path_integrated_gradients(
            inputs=features,
            baselines=baselines,
            targets=targets,
            additional_forward_args=(attention_mask, None, False),
            n_samples=n_samples,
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

        # import pdb; pdb.set_trace()
        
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


class SWINGParallel(BaseExplainer):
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
        return "SWINGParallel"

    def _get_base_name(self) -> str:
        return "SWINGParallel"
