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

        # compute the largest k we'll ever need - this should be invariant to select_top
        if self.use_top_points:
            max_k = min(int(self.top_points), N)
        else:
            max_k = int(np.ceil(self.top_ratio * N))

        # INSTANCE‐LEVEL partial‐sort
        for cv, imp in importances.items():
            scores = np.abs(imp) if self.absolutize else imp.copy()
            
            # Create a mask for observed points
            observed = mask > 0
            
            if not select_top:
                scores = -scores
                # Set unobserved points to -inf to exclude them from bottom rankings
                scores[~observed] = float("-inf")

            flat = scores.reshape(B, -1)                        # (B, N)
            # pick top‐max_k unsorted
            idx_unsorted = np.argpartition(-flat, max_k - 1, axis=1)[:, :max_k]  # (B, max_k)
            # now sort those top‐max_k
            topk_scores = np.take_along_axis(flat, idx_unsorted, axis=1)
            order       = np.argsort(-topk_scores, axis=1)
            
            # Store in appropriate dictionary
            if select_top:
                self.inst_rankings_top[cv] = np.take_along_axis(idx_unsorted, order, axis=1)
            else:
                self.inst_rankings_bottom[cv] = np.take_along_axis(idx_unsorted, order, axis=1)

        intervals_int = np.floor(intervals).astype(int)
        idx = np.arange(T)[None, :]
        rel_time = np.clip(intervals_int[:, None] - (T - 1 - idx), 0, None).astype(int)

        for cv, imp in importances.items():
            pid_dict: Dict[int, np.ndarray] = {}
            scores = np.abs(imp) if self.absolutize else imp.copy()
            
            # Create a mask for observed points
            observed = mask > 0
            
            if not select_top:
                scores = -scores
                # Set unobserved points to -inf to exclude them from bottom rankings
                scores[~observed] = float("-inf")

            for pid in np.unique(pids):
                bidx = np.where(pids == pid)[0]
                if bidx.size == 0:
                    continue

                # accumulate (bin,feature) attributions
                vals_list, bin_list = [], []
                for b in bidx:
                    rt = rel_time[b]
                    vt = np.nonzero(rt >= 0)[0]
                    if vt.size == 0:
                        continue
                    sl = scores[b, vt, :].astype(float)
                    # Only consider non-inf values (observed points)
                    sl[sl == float("-inf")] = np.nan
                    sl[sl == 0] = np.nan
                    vals_list.append(sl)
                    bin_list.append(rt[vt])

                if not vals_list:
                    continue

                vals = np.vstack(vals_list)         # (M, F)
                bins = np.concatenate(bin_list)     # (M,)
                uniq_r = np.unique(bins)
                bin_imp = np.zeros((uniq_r.size, F), float)

                # per‐bin mean excluding zeros and -inf
                for j, r in enumerate(uniq_r):
                    sel = bins == r
                    m   = vals[sel]
                    m[m == 0] = np.nan
                    m[m == float("-inf")] = np.nan
                    avg = np.nanmean(m, axis=0)
                    bin_imp[j] = np.nan_to_num(avg)

                flat_bin = bin_imp.reshape(-1)
                L = flat_bin.size

                # how many to keep
                if self.use_top_points:
                    k = min(int(self.top_points), L)
                else:
                    k = int(np.ceil(self.top_ratio * L))

                if k <= 0:
                    continue

                # Only consider finite values for bottom rankings
                valid_indices = np.isfinite(flat_bin)
                if not select_top:
                    # If we're looking for bottom rankings, ensure we only consider valid values
                    valid_flat_bin = flat_bin[valid_indices]
                    if valid_flat_bin.size == 0:
                        continue
                    
                    # Get indices of valid values
                    valid_idx = np.where(valid_indices)[0]
                    
                    # Get top k from valid values
                    k = min(k, valid_flat_bin.size)
                    if k <= 0:
                        continue
                    
                    idx_uns_valid = np.argpartition(-valid_flat_bin, k - 1)[:k]
                    topk_scores_valid = valid_flat_bin[idx_uns_valid]
                    order_valid = np.argsort(-topk_scores_valid)
                    
                    # Map back to original indices
                    pid_dict[pid] = valid_idx[idx_uns_valid[order_valid]]
                else:
                    # For top rankings, proceed as before
                    idx_uns = np.argpartition(-flat_bin, k - 1)[:k]
                    topk_scores = flat_bin[idx_uns]
                    order = np.argsort(-topk_scores)
                    pid_dict[pid] = idx_uns[order]

            # Store in appropriate dictionary
            if select_top:
                self.macro_rankings_top[cv] = pid_dict
            else:
                self.macro_rankings_bottom[cv] = pid_dict

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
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
        drop_flat= np.zeros((B, N),  bool)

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
                
                # If select_top=False, adjust for unobserved points
                # if not self.select_top:
                #     # Only add to mask if point is observed
                #     observed = mask[b_indices, t_indices, f_indices] > 0
                #     drop[b_indices[observed], t_indices[observed], f_indices[observed]] = True
                # else:
                #     # Apply mask directly
                #     drop[b_indices, t_indices, f_indices] = True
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

    def macro_mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
        pids: np.ndarray,
        intervals: np.ndarray,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Patient‐level masking using precomputed rankings and pandas forward‐fill.
        """
        B, T, F = x.shape
        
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

        # Process each CV
        for cv, imp in importances.items():
            # Get appropriate macro rankings
            if self.select_top:
                macro_rankings = self.macro_rankings_top[cv]
            else:
                macro_rankings = self.macro_rankings_bottom[cv]

            # Initialize drop mask
            drop = np.zeros((B, T, F), bool)
            
            # When select_top is False, first mask all unobserved points
            if not self.select_top:
                drop = mask == 0
            
            # Process each patient
            idx = np.arange(T)[None, :]
            intervals_int = np.floor(intervals).astype(int)
            rel_time = np.clip(intervals_int[:, None] - (T - 1 - idx), 0, None).astype(int)
            
            for pid in np.unique(pids):
                bidx = np.where(pids == pid)[0]
                if bidx.size == 0 or pid not in macro_rankings:
                    continue
                
                # Get precomputed rankings for this patient
                rankings = macro_rankings[pid]
                
                # For each sample belonging to this patient - we need this loop
                for b in bidx:
                    rt = rel_time[b]
                    vt = np.nonzero(rt >= 0)[0]
                    if vt.size == 0:
                        continue
                    
                    # Get number of points to mask
                    if self.use_top_points:
                        k = min(int(self.top_points), len(rankings))
                    else:
                        k = int(np.ceil(self.top_ratio * len(rankings)))
                    
                    if k <= 0:
                        continue
                    
                    # # For select_top=False, adjust k to account for already masked unobserved points
                    # if not self.select_top:
                    #     # Count unobserved points for this patient
                    #     unobs_count = np.sum(mask[b] == 0)
                    #     # Adjust k to account for unobserved points
                    #     k_remaining = max(0, k - unobs_count)
                        
                    #     # If we've already masked enough points with unobserved ones
                    #     if k_remaining <= 0:
                    #         continue
                            
                    #     # Use reduced k for the remaining points
                    #     k = k_remaining
                    
                    # Get top k indices from precomputed rankings
                    topk_flat = rankings[:k]
                    
                    # Convert flat indices to (bin, feature) indices
                    n_bins = rt[vt].max() + 1 if vt.size > 0 else 0
                    if n_bins <= 0:
                        continue
                    
                    bin_indices = topk_flat // F
                    feature_indices = topk_flat % F
                    
                    # For each bin, find all valid times at once
                    for bin_idx in np.unique(bin_indices):
                        if bin_idx >= n_bins:
                            continue
                        
                        # Find all features for this bin
                        bin_mask = bin_indices == bin_idx
                        feat_indices = feature_indices[bin_mask]
                        
                        if len(feat_indices) == 0:
                            continue
                            
                        # Find all valid time points for this bin
                        valid_times = vt[rt[vt] == bin_idx]
                        
                        # Apply mask to all matching time-feature combinations
                        for fi in feat_indices:
                            # Check which times are observed
                            observed_mask = mask[b, valid_times, fi] > 0
                            observed_times = valid_times[observed_mask]
                            
                            # Apply mask to observed points
                            if len(observed_times) > 0:
                                drop[b, observed_times, fi] = True

            # Apply the substitution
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

            # 5) store results
            out_xs[cv] = new_x.copy().astype(x.dtype)
            out_ms[cv] = new_m.copy().astype(mask.dtype)
            out_fm[cv] = fm.copy().astype(int)
            self.start_masked_count[cv] = out_fm[cv].copy()
            self.all_masked_count[cv]   = out_fm[cv].copy()

        return out_xs, out_ms, out_fm