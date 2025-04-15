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
        mask_method: str,
        top: int | float,
        balanced: bool,
        seed: int,
        absolutize: bool,
        aggregate_method: str = "mean",
        num_last_timesteps: int | None = None,
        instance_wise: bool = False,
        p_percent: float | None = None,
    ):
        self.mask_method = mask_method
        self.top = top
        self.balanced = balanced
        self.seed = seed
        self.local = isinstance(top, int)
        min_time_dict = {"std": 1, "end": 1, "end_fit": 10, "mam": 1, "point": 1}
        self.min_time = min_time_dict[self.mask_method]
        self.importance_threshold = -1000
        self.absolutize = absolutize
        self.aggregate_method = aggregate_method
        self.num_last_timesteps = num_last_timesteps
        self.select_top = True  # Default to selecting top features
        self.mask_value = 0  # Add this line - default mask value is 0
        self.instance_wise = instance_wise
        self.p_percent = p_percent
        # assert not balanced or self.local and mask_method in ["std", "end"]

        self.start_masked_count = None
        self.all_masked_count = None
        self.feature_masked = None

    def get_name(self):
        if self.num_last_timesteps is not None:
            last_ts_suffix = f"_last{self.num_last_timesteps}"
        else:
            last_ts_suffix = "_allts"

        if self.local:
            if self.balanced:
                return f"bal{int(self.top)}_{self.mask_method}_{self.aggregate_method}{last_ts_suffix}"
            return f"top{int(self.top)}_{self.mask_method}_{self.aggregate_method}{last_ts_suffix}"
        return f"globaltop{int(self.top * 100)}_{self.mask_method}_{self.aggregate_method}{last_ts_suffix}"

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        new_xs = {}
        new_masks = {}
        importance_masks = {}
        self.start_masked_count = {}
        self.all_masked_count = {}

        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        batch_size, seq_len, feat_dim = x.shape
        for cv, importance_scores in importances.items():
            new_x = x.copy()
            new_mask = mask.copy()
            full_importance_mask = np.zeros((batch_size, seq_len, feat_dim))
            if self.num_last_timesteps is not None:
                timesteps = []
                for i in range(min(self.num_last_timesteps, seq_len)):
                    timesteps.append(seq_len - 1 - i)
                if not timesteps:
                    timesteps = [seq_len - 1]
            else:
                timesteps = list(range(seq_len))

            observed_mask_all = mask[:, timesteps, :] > 0
            observed_points_count_all = np.sum(observed_mask_all, axis=(1, 2))

            all_ts_scores = importance_scores[:, timesteps, :]
            if self.absolutize:
                all_ts_scores = np.abs(all_ts_scores)

            flattened_scores = all_ts_scores.reshape(batch_size, -1)
            flattened_observed = observed_mask_all.reshape(batch_size, -1)

            for b in range(batch_size):
                num_observed_all = observed_points_count_all[b]
                if num_observed_all == 0:
                    continue

                instance_scores = flattened_scores[b].copy()
                instance_observed = flattened_observed[b]

                valid_scores = instance_scores[instance_observed]
                valid_indices = np.where(instance_observed)[0]
                if len(valid_scores) == 0:
                    continue

                if self.instance_wise and self.p_percent is not None:
                    max_to_mask = np.ceil(self.p_percent * num_observed_all).astype(int)
                else:
                    max_to_mask = np.ceil(0.01 * self.top * num_observed_all).astype(
                        int
                    )
                max_to_mask = min(max_to_mask, len(valid_scores))

                if self.select_top:
                    sorted_indices = np.argsort(-valid_scores)
                    to_mask_indices = valid_indices[sorted_indices[:max_to_mask]]
                else:
                    sorted_indices = np.argsort(valid_scores)
                    if self.instance_wise:
                        max_to_mask = np.ceil(self.p_percent * num_observed_all).astype(
                            int
                        )
                    else:
                        max_to_mask = np.ceil(
                            0.01 * self.top * num_observed_all
                            + (flattened_scores.shape[1] - num_observed_all)
                        ).astype(int)
                    max_to_mask = min(max_to_mask, len(valid_scores))
                    to_mask_indices = valid_indices[sorted_indices[:max_to_mask]]

                for idx in to_mask_indices:
                    t_idx = timesteps[idx // feat_dim]
                    f_idx = idx % feat_dim

                    if t_idx == 0:
                        new_x[b, 0, f_idx] = self.mask_value
                    else:
                        new_x[b, t_idx, f_idx] = new_x[b, t_idx - 1, f_idx]

                    new_mask[b, t_idx, f_idx] = 0
                    full_importance_mask[b, t_idx, f_idx] = 1

            new_xs[cv] = new_x
            new_masks[cv] = new_mask
            importance_masks[cv] = full_importance_mask

            self.start_masked_count[cv] = full_importance_mask
            self.all_masked_count[cv] = full_importance_mask

        return new_xs, new_masks, importance_masks

    def _generate_arg_sort(self, scores, randomize_ties=True):
        """
        Returns a list of coordinates that is the argument of the sorting. In descending order.
        If local is True, the list of coordinates will be sorted within each sample. i.e.,
        the first (num_features * num_times) coordinates would always correspond to the first
        sample, the next (num_features * num_times) coordinates would correspond to the second
        sample, etc.

        Args:
            scores:
               Importance scores of shape (num_samples, num_features, num_times)
            min_time:
               The minimum timesteps to sort.
            local:
               Indicates whether the sorting is local or global. i.e. along all axes, or just the
               feature and time axes.
            randomize_ties:
               If there is a tie in the scores (which happens very often in Dynamask), we randomly
               permute the coordinates across the tie.

        Returns:
            A array of shape (all_coordinate_length, 3), for each row is the coordinate.
        """
        truncated_scores = scores[:, :, self.min_time :]
        if self.local:
            flattened_scores = truncated_scores.reshape(scores.shape[0], -1)
            argsorted_ravel_local = np.argsort(flattened_scores)[:, ::-1]
            if randomize_ties:
                self._shuffle_ties(argsorted_ravel_local, flattened_scores)
            feature_index = argsorted_ravel_local // truncated_scores.shape[2]
            time_index = (
                argsorted_ravel_local % truncated_scores.shape[2]
            ) + self.min_time
            arange = (
                np.arange(scores.shape[0])
                .reshape(-1, 1)
                .repeat(feature_index.shape[1], 1)
            )
            coordinate_list = np.stack([arange, feature_index, time_index]).reshape(
                3, -1
            )  # (3, all_coordinate_length)
            return coordinate_list.transpose()
        else:
            flattened_scores = truncated_scores.ravel()
            argsorted_ravel_global = np.argsort(flattened_scores)[::-1]
            if randomize_ties:
                self._shuffle_ties_global(argsorted_ravel_global, flattened_scores)
            coordinate_list = np.stack(
                np.unravel_index(argsorted_ravel_global, truncated_scores.shape)
            )  # (3, all_coordinate_length)
            coordinate_list[2, :] += self.min_time
            return coordinate_list.transpose()

    def _shuffle_ties_global(self, argsorted_ravel_global, flattened_scores):
        sorted_scores = flattened_scores[argsorted_ravel_global]
        repeated = np.r_[False, sorted_scores[1:] == sorted_scores[:-1]]
        indices = np.where(np.diff(repeated))[0]
        if len(indices) % 2 == 1:
            indices = np.r_[indices, len(sorted_scores) - 1]
        indices = indices.reshape(-1, 2)
        indices[:, 1] += 1
        rng = np.random.default_rng(self.seed)
        for repeated_index in indices:
            from_index, to_index = repeated_index
            rng.shuffle(argsorted_ravel_global[from_index:to_index])

    def _shuffle_ties(self, argsorted_ravel_local, flattened_scores):
        sorted_scores = np.take_along_axis(
            flattened_scores, argsorted_ravel_local, axis=1
        )
        repeated = np.concatenate(
            [
                np.zeros((len(sorted_scores), 1), dtype=bool),
                sorted_scores[:, 1:] == sorted_scores[:, :-1],
            ],
            axis=1,
        )
        indices = np.where(np.diff(repeated, axis=1))
        previous_sample_id = -1
        left = -1
        rng = np.random.default_rng(self.seed)
        for sample_id, x in zip(*indices):
            if sample_id != previous_sample_id:
                # new sample seen
                if left != -1:
                    # still have right bound left.
                    right = sorted_scores.shape[1]
                    rng.shuffle(argsorted_ravel_local[previous_sample_id, left:right])
                left = x
            else:
                # same sample
                if left != -1:
                    rng.shuffle(argsorted_ravel_local[previous_sample_id, left : x + 1])
                    left = -1
                else:
                    left = x
            previous_sample_id = sample_id
        if left != -1:
            right = sorted_scores.shape[1]
            rng.shuffle(argsorted_ravel_local[previous_sample_id, left:right])

    def _carry_forward(self, timestep, time_series, mask):
        assert len(time_series.shape) == 1
        ts_length = time_series.shape[0]

        assert timestep != 0, "Carry forward is not defined at index 0"

        if mask == "std":
            threshold = np.std(time_series)
            old = time_series[timestep]
            segment = np.abs(time_series[timestep:] - old) > threshold
            over = np.where(segment)[0]
            new_timestep = ts_length if len(over) == 0 else over[0] + timestep
        elif mask == "end":
            new_timestep = ts_length
        else:
            raise NotImplementedError(
                f"Mask method {mask} not recognized for carry forward"
            )

        time_series[timestep:new_timestep] = time_series[timestep - 1]
        return new_timestep, time_series
