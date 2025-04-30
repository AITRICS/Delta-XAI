from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


class Masker:
    """
    A class used to compute performance drop using different masking methods.
    """

    def __init__(
        self,
        top: int | float,
        absolutize: bool,
        num_last_timesteps: int | None = None,
    ):
        self.top = top
        self.absolutize = absolutize
        self.num_last_timesteps = num_last_timesteps
        self.select_top = True
        self.mask_value = 0

        self.start_masked_count = None
        self.all_masked_count = None
        self.feature_masked = None

    def get_name(self):
        if self.num_last_timesteps is not None:
            last_ts_suffix = f"_last{self.num_last_timesteps}"
        else:
            last_ts_suffix = "_allts"

        return f"top{self.top}{last_ts_suffix}"

    # def mask(
    #     self,
    #     x: np.ndarray,
    #     mask: np.ndarray,
    #     importances: Dict[int, np.ndarray],
    # ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    #     new_xs = {}
    #     new_masks = {}
    #     importance_masks = {}
    #     self.start_masked_count = {}
    #     self.all_masked_count = {}

    #     if isinstance(x, torch.Tensor):
    #         x = x.cpu().numpy()
    #     if isinstance(mask, torch.Tensor):
    #         mask = mask.cpu().numpy()

    #     batch_size, seq_len, feat_dim = x.shape
    #     for cv, importance_scores in importances.items():
    #         new_x = x.copy()
    #         new_mask = mask.copy()
    #         full_importance_mask = np.zeros((batch_size, seq_len, feat_dim))
    #         if self.num_last_timesteps is not None:
    #             timesteps = []
    #             for i in range(min(self.num_last_timesteps, seq_len)):
    #                 timesteps.append(seq_len - 1 - i)
    #             if not timesteps:
    #                 timesteps = [seq_len - 1]
    #         else:
    #             timesteps = list(range(seq_len))

    #         observed_mask_all = mask[:, timesteps, :] > 0
    #         observed_points_count_all = np.sum(observed_mask_all, axis=(1, 2))

    #         all_ts_scores = importance_scores[:, timesteps, :]
    #         if self.absolutize:
    #             all_ts_scores = np.abs(all_ts_scores)

    #         flattened_scores = all_ts_scores.reshape(batch_size, -1)
    #         flattened_observed = observed_mask_all.reshape(batch_size, -1)

    #         for b in range(batch_size):
    #             instance_scores = flattened_scores[b].copy()
    #             instance_observed = flattened_observed[b]
                
    #             if self.select_top:
    #                 # Original logic for masking top points
    #                 valid_scores = instance_scores[instance_observed]
    #                 valid_indices = np.where(instance_observed)[0]
    #                 if len(valid_scores) == 0:
    #                     continue

    #                 if isinstance(self.top, float):
    #                     max_to_mask = np.ceil(self.top * len(valid_scores)).astype(int)
    #                 else:
    #                     max_to_mask = self.top
    #                 max_to_mask = min(max_to_mask, len(valid_scores))

    #                 sorted_indices = np.argsort(-valid_scores)
    #                 to_mask_indices = valid_indices[sorted_indices[:max_to_mask]]
    #             else:
    #                 missing_indices = np.where(~instance_observed)[0]
    #                 valid_scores = instance_scores[instance_observed]
    #                 valid_indices = np.where(instance_observed)[0]
    #                 if len(valid_scores) > 0:  # Only if we have observed points
    #                     if isinstance(self.top, float):
    #                         num_to_mask = np.ceil(self.top * len(valid_scores)).astype(int)
    #                     else:
    #                         num_to_mask = self.top
    #                     num_to_mask = min(num_to_mask, len(valid_scores))
                        
    #                     sorted_indices = np.argsort(valid_scores)  # Sort in ascending order
    #                     lowest_observed_indices = valid_indices[sorted_indices[:num_to_mask]]
                        
    #                     # Combine missing and lowest observed indices
    #                     to_mask_indices = np.concatenate([missing_indices, lowest_observed_indices])
    #                 else:
    #                     to_mask_indices = missing_indices

    #             for idx in to_mask_indices:
    #                 t_idx = timesteps[idx // feat_dim]
    #                 f_idx = idx % feat_dim

    #                 if t_idx == 0:
    #                     new_x[b, 0, f_idx] = self.mask_value
    #                 else:
    #                     new_x[b, t_idx, f_idx] = new_x[b, t_idx - 1, f_idx]

    #                 new_mask[b, t_idx, f_idx] = 0
    #                 full_importance_mask[b, t_idx, f_idx] = 1

    #         new_xs[cv] = new_x
    #         new_masks[cv] = new_mask
    #         importance_masks[cv] = full_importance_mask

    #         self.start_masked_count[cv] = full_importance_mask
    #         self.all_masked_count[cv] = full_importance_mask

    #     return new_xs, new_masks, importance_masks

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Optimized version of the mask function that uses vectorized operations
        and parallel processing for batch items to significantly improve performance.
        """
        # Convert torch tensors to numpy if needed
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        batch_size, seq_len, feat_dim = x.shape
        
        # Initialize result dictionaries
        new_xs = {}
        new_masks = {}
        importance_masks = {}
        self.start_masked_count = {}
        self.all_masked_count = {}

        # Pre-calculate timesteps once (outside the loop)
        if self.num_last_timesteps is not None:
            timesteps = list(range(max(0, seq_len - self.num_last_timesteps), seq_len))
            if not timesteps:
                timesteps = [seq_len - 1]
        else:
            timesteps = list(range(seq_len))
        
        timesteps_array = np.array(timesteps)
        
        # Process each importance score set
        for cv, importance_scores in importances.items():
            # Create copies only once
            new_x = x.copy()
            new_mask = mask.copy()
            full_importance_mask = np.zeros((batch_size, seq_len, feat_dim), dtype=bool)
            
            # Extract the relevant timesteps for observed mask and scores
            observed_mask_all = mask[:, timesteps, :] > 0
            all_ts_scores = importance_scores[:, timesteps, :]
            
            if self.absolutize:
                all_ts_scores = np.abs(all_ts_scores)
            
            # Reshape for easier batch processing
            flattened_scores = all_ts_scores.reshape(batch_size, -1)
            flattened_observed = observed_mask_all.reshape(batch_size, -1)
            
            # Function to process a single batch item
            def process_batch_item(b):
                instance_scores = flattened_scores[b]
                instance_observed = flattened_observed[b]
                
                # Return empty arrays if no observed points
                if not np.any(instance_observed):
                    return [], [], [], np.zeros((seq_len, feat_dim), dtype=bool)
                
                valid_indices = np.where(instance_observed)[0]
                valid_scores = instance_scores[valid_indices]
                
                # Calculate how many points to mask
                if isinstance(self.top, float):
                    num_to_mask = int(np.ceil(self.top * len(valid_scores)))
                else:
                    num_to_mask = min(self.top, len(valid_scores))
                
                # Determine indices to mask based on strategy
                if self.select_top:
                    # Select highest importance scores
                    sorted_indices = np.argsort(-valid_scores)
                    to_mask_flat_indices = valid_indices[sorted_indices[:num_to_mask]]
                else:
                    # Select lowest importance scores and include missing points
                    missing_indices = np.where(~instance_observed)[0]
                    
                    if len(valid_scores) > 0:
                        sorted_indices = np.argsort(valid_scores)  # Ascending order
                        lowest_observed_indices = valid_indices[sorted_indices[:num_to_mask]]
                        to_mask_flat_indices = np.concatenate([missing_indices, lowest_observed_indices])
                    else:
                        to_mask_flat_indices = missing_indices
                
                # Convert flat indices to time and feature indices
                t_indices = timesteps_array[to_mask_flat_indices // feat_dim]
                f_indices = to_mask_flat_indices % feat_dim
                
                # Create batch indices array
                batch_indices = np.full(len(t_indices), b, dtype=int)
                
                # Create importance mask for this batch item
                batch_importance_mask = np.zeros((seq_len, feat_dim), dtype=bool)
                for t_idx, f_idx in zip(t_indices, f_indices):
                    batch_importance_mask[t_idx, f_idx] = True
                    
                return batch_indices, t_indices, f_indices, batch_importance_mask
            
            # Process all batch items in parallel
            from concurrent.futures import ThreadPoolExecutor
            
            # Use ThreadPoolExecutor for parallelization
            # Note: ProcessPoolExecutor could be used for CPU-bound tasks, but has more overhead for serialization
            with ThreadPoolExecutor() as executor:
                results = list(executor.map(process_batch_item, range(batch_size)))
            
            # Unpack results and combine them
            all_batch_indices = []
            all_time_indices = []
            all_feat_indices = []
            
            for b, (batch_indices, t_indices, f_indices, batch_importance_mask) in enumerate(results):
                all_batch_indices.extend(batch_indices)
                all_time_indices.extend(t_indices)
                all_feat_indices.extend(f_indices)
                full_importance_mask[b] = batch_importance_mask
            
            # Vectorized masking using collected indices
            if all_batch_indices:  # Only proceed if we have points to mask
                batch_indices = np.array(all_batch_indices)
                time_indices = np.array(all_time_indices)
                feat_indices = np.array(all_feat_indices)
                
                # Set mask values to 0 in one operation
                new_mask[batch_indices, time_indices, feat_indices] = 0
                
                # Handle the x values - special case for t_idx=0
                zero_time_mask = time_indices == 0
                if np.any(zero_time_mask):
                    # For t_idx=0, set to mask_value
                    zero_b = batch_indices[zero_time_mask]
                    zero_f = feat_indices[zero_time_mask]
                    new_x[zero_b, 0, zero_f] = self.mask_value
                
                # For t_idx>0, use values from previous timestep
                nonzero_time_mask = ~zero_time_mask
                if np.any(nonzero_time_mask):
                    nonzero_b = batch_indices[nonzero_time_mask]
                    nonzero_t = time_indices[nonzero_time_mask]
                    nonzero_f = feat_indices[nonzero_time_mask]
                    new_x[nonzero_b, nonzero_t, nonzero_f] = new_x[nonzero_b, nonzero_t - 1, nonzero_f]
            
            # Store results
            new_xs[cv] = new_x
            new_masks[cv] = new_mask
            importance_masks[cv] = full_importance_mask
            
            self.start_masked_count[cv] = full_importance_mask
            self.all_masked_count[cv] = full_importance_mask
        
        return new_xs, new_masks, importance_masks