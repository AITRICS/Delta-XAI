from __future__ import annotations
from typing import Dict, Tuple, Union
import numpy as np
import pandas as pd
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
        substitution: str = "carry_forward",
    ):
        self.top = top
        self.absolutize = absolutize
        self.num_last_timesteps = num_last_timesteps
        self.substitution = substitution  # one of "carry_forward", "zero", "mean"
        self.select_top = True
        self.mask_value = 0

        self.start_masked_count: Dict[int, np.ndarray] = {}
        self.all_masked_count: Dict[int, np.ndarray] = {}
        self.feature_masked: Dict[int, np.ndarray] = {}

    def get_name(self) -> str:
        if self.num_last_timesteps is not None:
            last_ts_suffix = f"_last{self.num_last_timesteps}"
        else:
            last_ts_suffix = "_allts"
        return f"top{self.top}{last_ts_suffix}"

    def mask(
        self,
        x: np.ndarray | torch.Tensor,
        mask: np.ndarray | torch.Tensor,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        # → convert to numpy
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        if not self.select_top:
            importances = {cv: -importance for cv, importance in importances.items()}

        # remember original dtypes for casting back
        orig_x_dtype = x.dtype
        orig_mask_dtype = mask.dtype


        B, T, F = x.shape
        new_xs: Dict[int, np.ndarray] = {}
        new_masks: Dict[int, np.ndarray] = {}
        importance_masks: Dict[int, np.ndarray] = {}

        # Precompute per-sample×feature means if needed
        if self.substitution == "mean":
            observed_mask = mask > 0  # shape (B, T, F)
            tmp = np.where(observed_mask, x, np.nan)
            means = np.nanmean(tmp, axis=1)  # shape (B, F)
            means = np.where(np.isnan(means), self.mask_value, means)

        for cv, imp in importances.items():
            new_x = x.copy().astype(float)  # for NaN support
            new_mask = mask.copy()
            full_imp_mask = np.zeros_like(new_x, dtype=int)

            # select all timesteps
            ts = list(range(T))

            # get and optionally absolutize scores
            scores = imp[:, ts, :]
            if self.absolutize:
                scores = np.abs(scores)
            if not self.select_top:
                scores = -scores

            # flatten (B, T*F)
            flat_scores = scores.reshape(B, -1)

            # determine which positions to remove
            to_remove = np.zeros_like(flat_scores, dtype=bool)
            total_positions = flat_scores.shape[1]

            if isinstance(self.top, float):
                k = int(np.ceil(self.top * total_positions))
                for b in range(B):
                    if k > 0:
                        idxs = np.argpartition(-flat_scores[b], k - 1)[:k]
                        to_remove[b, idxs] = True
            else:
                k = min(int(self.top), total_positions)
                idxs = np.argpartition(-flat_scores, k - 1, axis=1)[:, :k]
                rows = np.arange(B)[:, None]
                to_remove[rows, idxs] = True

            # reshape back to (B, T, F)
            to_remove_3d = to_remove.reshape(B, len(ts), F)
            full_drop = np.zeros((B, T, F), dtype=bool)
            full_drop[:, ts, :] = to_remove_3d

            # update mask and record importance mask
            new_mask[full_drop] = 0
            full_imp_mask[full_drop] = 1

            # apply substitution
            if self.substitution == "carry_forward":
                new_x[full_drop] = np.nan
                arr = new_x.transpose(0, 2, 1).reshape(B * F, T)
                df = pd.DataFrame(arr).ffill(axis=1).fillna(self.mask_value, axis=1)
                new_x = df.values.reshape(B, F, T).transpose(0, 2, 1)

            elif self.substitution == "zero":
                new_x[full_drop] = self.mask_value

            elif self.substitution == "mean":
                mean_exp = means[:, None, :]  # (B,1,F)
                new_x[full_drop] = mean_exp[full_drop]

            else:
                raise ValueError(f"Unknown substitution: {self.substitution}")

            # cast back to original dtypes
            new_x = new_x.astype(orig_x_dtype)
            new_mask = new_mask.astype(orig_mask_dtype)

            # store
            new_xs[cv] = new_x
            new_masks[cv] = new_mask
            importance_masks[cv] = full_imp_mask
            self.start_masked_count[cv] = full_imp_mask.copy()
            self.all_masked_count[cv] = full_imp_mask.copy()

        return new_xs, new_masks, importance_masks

    def macro_mask(
        self,
        x: np.ndarray | torch.Tensor,
        mask: np.ndarray | torch.Tensor,
        importances: Dict[int, np.ndarray],
        pids: np.ndarray,
        intervals: np.ndarray,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Patient‐level masking:
        • Align time by `intervals` into integer relative‐time bins r≥0
        • For each patient and each (r, f), average attributions across instances at that r,
            EXCLUDING any zero attributions when computing that mean
        • Flatten to length |uniq_r|*F and pick top‐n_points := ceil(top * |uniq_r| * F)
        • Mask exactly those (r, f) across all timesteps & instances of that patient
        """

        # 1) to numpy & remember dtypes
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        orig_x_dtype, orig_mask_dtype = x.dtype, mask.dtype

        B, T, F = x.shape
        new_xs: Dict[int, np.ndarray] = {}
        new_masks: Dict[int, np.ndarray] = {}
        imp_masks: Dict[int, np.ndarray] = {}

        # precompute per‐sample means if needed
        if self.substitution == "mean":
            obs   = mask > 0
            tmp   = np.where(obs, x, np.nan)
            means = np.nanmean(tmp, axis=1)           # (B, F)
            means = np.where(np.isnan(means), self.mask_value, means)

        # compute integer relative‐time bins
        intervals_int = np.floor(intervals).astype(int)
        idx           = np.arange(T)[None, :]       # (1, T)
        rel_time      = intervals_int[:, None] - (T - 1 - idx)
        rel_time      = np.clip(rel_time, 0, None).astype(int)  # (B, T)

        unique_pids = np.unique(pids)

        for cv, imp in importances.items():
            new_x         = x.copy().astype(float)
            new_mask      = mask.copy()
            full_imp_mask = np.zeros_like(new_x, dtype=int)

            # optionally absolutize
            scores = np.abs(imp) if self.absolutize else imp  # (B, T, F)
            if not self.select_top:
                scores = -scores

            # build per‐patient bins of shape (|uniq_r|, F)
            pat_bins: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for pid in unique_pids:
                bidx    = np.where(pids == pid)[0]
                imp_pid = scores[bidx]      # (n_pid, T, F)
                rt_pid  = rel_time[bidx]    # (n_pid, T)

                imp_flat = imp_pid.reshape(-1, F)   # (n_pid*T, F)
                rt_flat  = rt_pid.reshape(-1)       # (n_pid*T,)

                # keep only valid bins
                valid    = rt_flat >= 0
                imp_v    = imp_flat[valid]          # (N_valid, F)
                rt_v     = rt_flat[valid]           # (N_valid,)

                uniq_r   = np.unique(rt_v)          # sorted list of bins
                bin_imp  = np.zeros((len(uniq_r), F), dtype=float)

                # compute per‐bin means excluding zeros
                for j, r in enumerate(uniq_r):
                    sel      = (rt_v == r)
                    imp_sel  = imp_v[sel]           # (n_bin, F)
                    # replace zeros with nan so np.nanmean skips them
                    imp_sel_nz = imp_sel.copy()
                    imp_sel_nz[imp_sel_nz == 0] = np.nan
                    mean_vals  = np.nanmean(imp_sel_nz, axis=0)
                    # any feature all‐zero → nan → set to 0
                    mean_vals  = np.where(np.isnan(mean_vals), 0.0, mean_vals)
                    bin_imp[j] = mean_vals

                pat_bins[pid] = (uniq_r, bin_imp)

            # 4) pick top‐n_points in each (|uniq_r|*F)
            to_mask_by_pid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for pid, (uniq_r, bin_imp) in pat_bins.items():
                LF       = len(uniq_r) * F
                n_points = (
                    int(self.top)
                    if isinstance(self.top, int)
                    else int(np.ceil(self.top * LF))
                )
                flat     = bin_imp.reshape(-1)
                idxs     = np.argpartition(-flat, n_points - 1)[:n_points]
                mask2d   = np.zeros_like(bin_imp, dtype=bool)
                rows     = idxs // F
                cols     = idxs % F
                mask2d[rows, cols] = True
                to_mask_by_pid[pid] = (uniq_r, mask2d)

            # 5) build full_drop mask (B, T, F)
            full_drop = np.zeros((B, T, F), dtype=bool)
            for b in range(B):
                pid, (uniq_r, mask2d) = pids[b], to_mask_by_pid[pids[b]]
                bin_idx = np.searchsorted(uniq_r, rel_time[b])
                full_drop[b] = mask2d[bin_idx]

            # 6) apply mask & record
            new_mask[full_drop]       = 0
            full_imp_mask[full_drop]  = 1

            # 7) substitution
            if self.substitution == "carry_forward":
                new_x[full_drop] = np.nan
                arr = new_x.transpose(0,2,1).reshape(B*F, T)
                df  = pd.DataFrame(arr).ffill(axis=1).fillna(self.mask_value, axis=1)
                new_x = df.values.reshape(B, F, T).transpose(0,2,1)

            elif self.substitution == "zero":
                new_x[full_drop] = self.mask_value

            elif self.substitution == "mean":
                new_x[full_drop] = means[:, None, :][full_drop]

            else:
                raise ValueError(f"Unknown substitution: {self.substitution}")

            # 8) cast back to original dtypes
            new_x    = new_x.astype(orig_x_dtype)
            new_mask = new_mask.astype(orig_mask_dtype)

            # 9) store
            new_xs[cv]        = new_x
            new_masks[cv]     = new_mask
            imp_masks[cv]     = full_imp_mask
            self.start_masked_count[cv] = full_imp_mask.copy()
            self.all_masked_count[cv]   = full_imp_mask.copy()

        return new_xs, new_masks, imp_masks