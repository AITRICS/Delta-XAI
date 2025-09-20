from __future__ import annotations

from typing import Dict, Tuple, List

import numpy as np
import pandas as pd


class Masker:
    def __init__(
        self,
        top_points: int | float,
        top_ratio: int | float,
        use_top_points: bool,
        absolutize: bool,
        substitution: str = "carry_forward",
    ):
        self.top_points     = top_points
        self.top_ratio      = top_ratio
        self.use_top_points = use_top_points
        self.absolutize     = absolutize
        self.substitution   = substitution  # "carry_forward", "zero", or "mean"
        self.select_top     = True
        self.mask_value     = 0

        print(f"{substitution=}")

        # to be filled by precompute_rankings()
        self.inst_rankings_top: Dict[int, np.ndarray] = {}
        self.inst_rankings_bottom: Dict[int, np.ndarray] = {}

        # patient‐level rankings if you use macro_mask
        self.macro_rankings_top: Dict[int, Dict[int, np.ndarray]] = {}
        self.macro_rankings_bottom: Dict[int, Dict[int, np.ndarray]] = {}

        # tracking how many were masked
        self.start_masked_count: Dict[int, np.ndarray] = {}
        self.all_masked_count:   Dict[int, np.ndarray] = {}

    def get_name(self) -> str:
        return f"top{self.top_points}_{self.top_ratio}_{self.use_top_points}"

    def precompute_rankings(
        self,
        importances: Dict[int, np.ndarray],
        x: np.ndarray,
        mask: np.ndarray,
        pids: np.ndarray,
        intervals: np.ndarray,
        select_top: bool,
    ) -> None:
        B, T, F = x.shape
        N = T * F

        # --------- k selection (unchanged) ---------
        if self.use_top_points:
            max_k = min(int(self.top_points), N)
        else:
            max_k = int(np.ceil(self.top_ratio * N))

        # ============================================================
        # INSTANCE‐LEVEL partial‐sort (AS-IS — unchanged logic)
        # ============================================================
        for cv, imp in importances.items():
            scores = np.abs(imp) if self.absolutize else imp.copy()
            observed = mask > 0

            if not select_top:
                scores = -scores
                # Set unobserved points to -inf to exclude them from top rankings
                scores[~observed] = float("-inf")

            flat = scores.reshape(B, -1)  # (B, N)
            # pick top‐max_k unsorted
            idx_unsorted = np.argpartition(-flat, max_k - 1, axis=1)[:, :max_k]  # (B, max_k)
            # now sort those top‐max_k
            topk_scores = np.take_along_axis(flat, idx_unsorted, axis=1)
            order = np.argsort(-topk_scores, axis=1)

            if select_top:
                self.inst_rankings_top[cv] = np.take_along_axis(idx_unsorted, order, axis=1)
            else:
                self.inst_rankings_bottom[cv] = np.take_along_axis(idx_unsorted, order, axis=1)

        # ============================================================
        # NEW MACRO RANKINGS (per prediction point, aggregated per pid)
        #   - vectorized: no loops over B
        #   - aggregate mean over overlapping (pid, absolute-time) points
        #   - project aggregated means back to each (b,t), then rank per-instance
        # ============================================================
        intervals_int = np.floor(intervals).astype(int)        # (B,)
        t_idx = np.arange(T)[None, :]                          # (1, T)
        abs_time = intervals_int[:, None] - (T - 1 - t_idx)    # (B, T), can be negative; that's fine

        # Flatten keys for grouping by (pid, abs_time)
        BT = B * T
        pids_flat = np.repeat(pids.astype(np.int64), T)        # (BT,)
        abs_flat = abs_time.ravel().astype(np.int64)           # (BT,)
        keys_flat = np.stack([pids_flat, abs_flat], axis=1)    # (BT, 2)

        # import pdb; pdb.set_trace()

        # Unique groups and inverse map: group_id[b*t + t] in [0..G-1]
        unique_keys, group_id = np.unique(keys_flat, axis=0, return_inverse=True)  # group_id: (BT,)
        G = unique_keys.shape[0]

        for cv, imp in importances.items():
            # Base scores (optionally absolutized)
            scores = np.abs(imp) if self.absolutize else imp.copy()   # (B, T, F)
            observed = (mask > 0)                                     # (B, T, F)

            # Exclude unobserved and exact zeros (to match prior "exclude zeros" behavior)
            scores_flat = scores.reshape(BT, F).astype(float)         # (BT, F)
            observed_flat = observed.reshape(BT, F)
            valid_flat = observed_flat & np.isfinite(scores_flat)
            if True:  # keep this branch if you want zeros excluded
                valid_flat &= (scores_flat != 0)

            # Prepare values: set invalid entries to 0 for accumulation
            values_flat = np.where(valid_flat, scores_flat, 0.0)

            # --------- Aggregate sums and counts per (group_id, feature) WITHOUT looping over B ---------
            sums = np.zeros((G, F), dtype=float)
            cnts = np.zeros((G, F), dtype=float)

            # Add values per group row-wise (each row adds its feature vector)
            np.add.at(sums, group_id, values_flat)
            np.add.at(cnts, group_id, valid_flat.astype(float))

            # import pdb; pdb.set_trace()

            # Means per (group, feature)
            with np.errstate(invalid='ignore', divide='ignore'):
                means = sums / cnts   # NaN where cnt==0

            # --------- Project pid-level means back to each (b,t) by group_id ---------
            means_bt = means[group_id, :]                  # (BT, F)
            cnts_bt  = cnts[group_id, :]                   # (BT, F)
            aggregated = means_bt.reshape(B, T, F)         # (B, T, F)
            counts_agg = cnts_bt.reshape(B, T, F)          # (B, T, F)

            # Valid macro positions: observed in this instance and aggregated count > 0 and finite mean
            valid_macro = (mask > 0) & (counts_agg > 0) & np.isfinite(aggregated)

            # --------- Per-instance macro top/bottom-k on aggregated scores ---------
            flat_vals = aggregated.reshape(B, -1)          # (B, N)
            flat_valid = valid_macro.reshape(B, -1)        # (B, N)
            vals = flat_vals.copy()

            if select_top:
                vals[~flat_valid] = -np.inf
                idx_unsorted = np.argpartition(-vals, max_k - 1, axis=1)[:, :max_k]
                picked = np.take_along_axis(vals, idx_unsorted, axis=1)
                order = np.argsort(-picked, axis=1)
                self.macro_rankings_top[cv] = np.take_along_axis(idx_unsorted, order, axis=1)
            else:
                vals[~flat_valid] = np.inf
                idx_unsorted = np.argpartition(vals, max_k - 1, axis=1)[:, :max_k]
                picked = np.take_along_axis(vals, idx_unsorted, axis=1)
                order = np.argsort(picked, axis=1)
                self.macro_rankings_bottom[cv] = np.take_along_axis(idx_unsorted, order, axis=1)

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
        macro=False,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Instance‐level masking using only the precomputed top‐k indices,
        and pandas for carry‐forward fill.
        """
        B, T, F = x.shape
        N = T * F

        # pre‐allocate scratch buffers
        new_x    = x.astype(float)             # single copy
        new_m    = mask.copy()                 # single copy
        fm       = np.zeros((B, T, F), bool)

        # precompute per‐sample means if needed
        if self.substitution == "mean":
            obs   = mask > 0
            tmp   = np.where(obs, x, np.nan)
            means = np.nanmean(tmp, axis=1)      # (B, F)
            means = np.nan_to_num(means, nan=self.mask_value)

        out_xs, out_ms, out_fm = {}, {}, {}

        for cv, imp in importances.items():
            # Initialize drop mask
            drop = np.zeros((B, T, F), bool)
            
            # When select_top is False, first mask all unobserved points
            if not self.select_top:
                drop = mask == 0
            
            # Then apply masking to observed points based on importance rankings
            if macro:
                if self.select_top:
                    ranked = self.macro_rankings_top[cv]       # (B, max_k)
                else:
                    ranked = self.macro_rankings_bottom[cv]    # (B, max_k)
            else:
                if self.select_top:
                    ranked = self.inst_rankings_top[cv]       # (B, max_k)
                else:
                    ranked = self.inst_rankings_bottom[cv]    # (B, max_k)
                
            # Compute total number of points to mask
            if self.use_top_points:
                k = min(int(self.top_points), N)
            else:
                k = int(np.ceil(self.top_ratio * N))
            
            if k > 0:
                # Apply topk to each sample
                topk = ranked[:, :k]  # (B, k)
                # Convert to indices in 3D space
                b_indices = np.repeat(np.arange(B)[:, None], topk.shape[1], axis=1)
                t_indices = (topk // F) 
                f_indices = (topk % F)
                drop[b_indices, t_indices, f_indices] = True

            # Apply mask
            new_m[:] = mask
            new_m[drop] = 0
            fm[:]      = drop
            new_x[:]   = x
            
            if self.substitution == "carry_forward":
                # mark masked as nan
                new_x[drop] = np.nan
                # efficient pandas forward‐fill: reshape to (B*F, T) for batch processing
                x_reshaped = new_x.transpose(0, 2, 1).reshape(-1, T)  # (B*F, T)
                df = pd.DataFrame(x_reshaped)
                filled = df.ffill(axis=1).fillna(self.mask_value).values
                new_x[:] = filled.reshape(B, F, T).transpose(0, 2, 1)

            elif self.substitution == "zero":
                new_x[:] = x
                new_x[drop] = self.mask_value

            elif self.substitution == "mean":
                new_x[:] = x
                mexp = means[:, None, :]
                new_x[drop] = mexp[drop]

            else:
                raise ValueError(f"Unknown substitution: {self.substitution}")

            # 4) store results
            out_xs[cv] = new_x.copy().astype(x.dtype)
            out_ms[cv] = new_m.copy().astype(mask.dtype)
            out_fm[cv] = fm.copy().astype(int)
            self.start_masked_count[cv] = out_fm[cv].copy()
            self.all_masked_count[cv]   = out_fm[cv].copy()

        return out_xs, out_ms, out_fm
