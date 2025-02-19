from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from winit.utils import aggregate_scores

FEATURE_MAP = {
    "PULSE": 0,
    "RESP": 1,
    "SBP": 2,
    "DBP": 3,
    "TEMP": 4,
    "SpO2": 5,
    "GCS": 6,
    "BILIRUBIN": 7,
    "LACTATE": 8,
    "CREATININE": 9,
    "PLATELET": 10,
    "APH": 11,
    "SODIUM": 12,
    "POTASSIUM": 13,
    "HEMATOCRIT": 14,
    "WBC": 15,
    "HCO3": 16,
    "CRP": 17,
}

FEATURE_RANGE = {
    "PULSE": (0, 300),
    "RESP": (0, 120),
    "SBP": (0, 300),
    "DBP": (0, 300),
    "TEMP": (25, 50),
    "SpO2": (0, 100),  # Changed from SPO2 to SpO2
    "GCS": (3, 15),
    "BILIRUBIN": (0, 75),
    "LACTATE": (0, 20),
    "CREATININE": (0, 20),
    "PLATELET": (0, 1000),
    "APH": (0, 14),  # Changed from PH to APH
    "SODIUM": (0, 500),
    "POTASSIUM": (0, 15),
    "HEMATOCRIT": (0, 100),
    "WBC": (0, 100),
    "HCO3": (0, 100),
    "CRP": (0, 900),
}

# Normalize the normal values using feature ranges
NORMAL_VALUE = {
    feature: (value - FEATURE_RANGE[feature][0])
    / (FEATURE_RANGE[feature][1] - FEATURE_RANGE[feature][0])
    for feature, value in {
        "PULSE": 80,  # Median of 60-100 bpm
        "RESP": 16,  # Median of 12-20 breaths/min
        "SBP": 105,  # Median of 90-120 mmHg
        "DBP": 70,  # Median of 60-80 mmHg
        "TEMP": 37,  # Median of 36.5-37.5°C
        "SpO2": 100.0,
        "GCS": 15,
        "BILIRUBIN": 0.6,
        "LACTATE": 0.7,
        "CREATININE": 0.8,
        "PLATELET": 300,
        "APH": 7.4,
        "SODIUM": 140,
        "POTASSIUM": 4.2,
        "HEMATOCRIT": 45,
        "WBC": 7,
        "HCO3": 24,
        "CRP": 1.5,
    }.items()
}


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
    ):
        """
        Constructor

        Args:
            mask_method:
                The masking method. Must be "end", "std" or "end_fit". Note that "end" will
                mask the all subsequent observations if the observation is deemed important. "std"
                will mask all subsequent observations until the value changed by 1 STD of the
                feature distribution. "end_fit" is like "end", but with the code of the original
                FIT repository and started masking when t >= 10.
            top:
               If int, it will mask the top `top` observations of each time series. If float, it
               will mask the top `top*100` percent of the observations for all time series.
            balanced:
               If True, the number of masked will be balanced std. It is used for the STD-BAL
               masking method in the paper.
            seed:
               The random seed.
            absolutize:
               Indicate whether we should absolutize the feature importance for determining the
               top features.
            aggregate_method:
               For features that contain a window size, i.e. WinIT, this describes the aggregation
               method. It can be "absmax", "max", "mean".
        """
        # if mask_method not in ["end", "std", "end_fit", "mam"]:
        #     raise NotImplementedError(f"Mask method {mask_method} unrecognized")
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
        self.select_top = True  # Default to selecting top features
        self.mask_value = 0  # Add this line - default mask value is 0
        # assert not balanced or self.local and mask_method in ["std", "end"]

        self.start_masked_count = None
        self.all_masked_count = None
        self.feature_masked = None

    def get_name(self):
        return self.mask_method

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Mask the input based on importance scores by carrying forward previous values.
        """
        new_xs = {}
        new_masks = {}
        importance_masks = {}
        self.start_masked_count = {}
        self.all_masked_count = {}

        for cv, importance_scores in importances.items():
            # Get indices of points to mask
            importance_scores = importance_scores.reshape(len(x), -1)
            if self.select_top:
                indices = np.argsort(-importance_scores, axis=1)  # Descending order
            else:
                indices = np.argsort(importance_scores, axis=1)  # Ascending order

            k = int(importance_scores.shape[1] * self.top / 100)
            selected_indices = indices[:, :k]

            # Create masks
            importance_mask = np.zeros_like(importance_scores, dtype=bool)
            np.put_along_axis(importance_mask, selected_indices, True, axis=1)
            importance_mask = importance_mask.reshape(len(x), x.shape[1], -1)

            # Apply masking with carry forward
            new_x = x.copy()
            new_mask = mask.copy()  # Create a copy of the original mask to modify

            for b in range(len(x)):  # For each batch
                for f in range(x.shape[1]):  # For each feature
                    feature_name = list(FEATURE_MAP.keys())[f]
                    for t in range(x.shape[2]):  # For each timestep
                        if importance_mask[b, f, t]:
                            if t == 0:
                                new_x[b, f, t] = NORMAL_VALUE[feature_name]
                            else:
                                new_x[b, f, t] = new_x[b, f, t - 1]
                            new_mask[b, f, t] = 0  # Set mask to 0 for masked values

            new_xs[cv] = new_x
            new_masks[cv] = new_mask  # Store the updated mask
            importance_masks[cv] = importance_mask

            self.start_masked_count[cv] = importance_mask
            self.all_masked_count[cv] = importance_mask

        return new_xs, new_masks, importance_masks

    def missing_aware_mask(self, x_test, mask_test, importance_scores):
        """
        Missing-aware masking implementation with carry forward.
        Groups consecutive values and masks them together until the next valid point.
        """
        new_xs = {}
        new_masks = {}
        maskeds = {}
        start_masked_count = {}
        all_masked_count = {}
        feature_masked = {}
        batch_size, num_features, num_times = x_test.shape

        for cv, importance_score in importance_scores.items():
            importance_score = aggregate_scores(importance_score, self.aggregate_method)
            if self.absolutize:
                importance_score = np.abs(importance_score)

            new_x = x_test.copy()
            new_mask = mask_test.copy()
            masked = np.zeros_like(new_x, dtype=bool)
            start_masked = np.zeros_like(new_x, dtype=bool)

            for b in range(batch_size):
                # Calculate total number of valid points that can be masked
                total_valid_points = np.sum(mask_test[b] == 1)
                max_points_to_mask = (
                    int(total_valid_points * self.top)
                    if isinstance(self.top, float)
                    else self.top
                )
                points_masked = 0

                # For each feature, find valid points and their importance scores
                feature_scores = []
                for f in range(num_features):
                    valid_indices = np.where(mask_test[b, f] == 1)[0]
                    if len(valid_indices) > 0:
                        for idx in valid_indices:
                            score = importance_score[b, f, idx]
                            feature_scores.append((score, f, idx))

                # Sort all points by importance score
                feature_scores.sort(reverse=True)

                # Mask points in order of importance
                for score, f, t in feature_scores:
                    if points_masked >= max_points_to_mask:
                        break

                    feature_name = list(FEATURE_MAP.keys())[f]

                    # Find the next valid point
                    next_valid = t + 1
                    while next_valid < num_times and mask_test[b, f, next_valid] == 0:
                        next_valid += 1

                    # Mask from t until next valid point (or end)
                    end = next_valid if next_valid < num_times else num_times

                    # Apply masking
                    if t == 0:
                        carry_value = NORMAL_VALUE[feature_name]
                    else:
                        carry_value = new_x[b, f, t - 1]

                    new_x[b, f, t:end] = carry_value
                    new_mask[b, f, t:end] = 0
                    masked[b, f, t:end] = True
                    start_masked[b, f, t] = True
                    points_masked += 1  # Only count the valid point we're masking

            # Update counters
            start_masked_count[cv] = np.sum(start_masked, axis=0)
            all_masked_count[cv] = np.sum(masked, axis=0)
            feature_masked[cv] = np.sum(np.sum(start_masked, axis=1) > 0, axis=0)

            new_xs[cv] = new_x
            new_masks[cv] = new_mask
            maskeds[cv] = masked

        self.start_masked_count = start_masked_count
        self.all_masked_count = all_masked_count
        self.feature_masked = feature_masked

        return new_xs, new_masks, maskeds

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

    def get_name(self) -> str:
        if self.local:
            if self.balanced:
                return f"bal{int(self.top)}_{self.mask_method}_{self.aggregate_method}"
            return f"top{int(self.top)}_{self.mask_method}_{self.aggregate_method}"
        return (
            f"globaltop{int(self.top * 100)}_{self.mask_method}_{self.aggregate_method}"
        )
