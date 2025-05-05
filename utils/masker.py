from __future__ import annotations

from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader


class Masker:
    """
    A class used to compute instance‐ and patient‐level masking efficiently
    by precomputing full importance rankings once per CV.
    """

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
        self.inst_rankings: Dict[int, np.ndarray] = {}
        self.macro_rankings: Dict[int, Dict[int, np.ndarray]] = {}

        # to be filled by precompute_rankings()
        self.inst_rankings: Dict[int, np.ndarray] = {}
        # patient‐level rankings if you use macro_mask
        self.macro_rankings: Dict[int, Dict[int, np.ndarray]] = {}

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
    ) -> None:
        """
        Precompute only the top‐max_k instance‐level indices instead of a full argsort.
        """

        B, T, F = x.shape
        N = T * F

        # → figure out the largest k you'll ever need
        if self.use_top_points:
            max_k = min(int(self.top_points), N)
        else:
            max_k = int(np.ceil(self.top_ratio * N))

        # INSTANCE‐LEVEL: partial sort once per CV
        self.inst_rankings = {}
        for cv, imp in importances.items():
            # optionally absolutize/invert
            scores = np.abs(imp) if self.absolutize else imp.copy()
            if not self.select_top:
                scores = -scores

            flat = scores.reshape(B, -1)  # (B, N)
            # get the top‐max_k indices in each row (unsorted)
            topk_unsorted = np.argpartition(-flat, max_k - 1, axis=1)[:, :max_k]  # (B, max_k)

            # now sort *only* those topk entries
            topk_scores = np.take_along_axis(flat, topk_unsorted, axis=1)         # (B, max_k)
            order       = np.argsort(-topk_scores, axis=1)                        # descending
            ranked      = np.take_along_axis(topk_unsorted, order, axis=1)        # (B, max_k)

            self.inst_rankings[cv] = ranked

        # MACRO‐LEVEL: do the same idea per‐patient
        # (this code assumes intervals→rel_time as before)
        intervals_int = np.floor(intervals).astype(int)
        idx = np.arange(T)[None, :]
        rel_time = np.clip(intervals_int[:, None] - (T - 1 - idx), 0, None).astype(int)

        self.macro_rankings = {}
        for cv, imp in importances.items():
            scores = np.abs(imp) if self.absolutize else imp.copy()
            if not self.select_top:
                scores = -scores

            pid_dict: Dict[int, np.ndarray] = {}
            for pid in np.unique(pids):
                bidx = np.where(pids == pid)[0]
                if not bidx.size:
                    continue

                # build bin_imp as before
                vals, bins = [], []
                for b in bidx:
                    rt = rel_time[b]
                    vt = np.nonzero(rt >= 0)[0]
                    if not vt.size: continue
                    sl = scores[b, vt, :].astype(float)
                    sl[sl == 0] = np.nan
                    vals.append(sl); bins.append(rt[vt])
                if not vals: 
                    continue

                vals = np.vstack(vals)      # (M, F)
                bins = np.concatenate(bins) # (M,)
                uniq_r = np.unique(bins)
                bin_imp = np.zeros((uniq_r.size, F), float)

                for j, r in enumerate(uniq_r):
                    sel      = bins == r
                    m        = vals[sel]
                    m[m == 0] = np.nan
                    avg      = np.nanmean(m, axis=0)
                    bin_imp[j] = np.nan_to_num(avg)

                flat_bin = bin_imp.reshape(-1)  # length = uniq_r.size * F
                L = flat_bin.size

                # how many to keep?
                if self.use_top_points:
                    k = min(int(self.top_points), L)
                else:
                    k = int(np.ceil(self.top_ratio * L))
                if k <= 0:
                    continue

                # partial sort
                topk_unsorted = np.argpartition(-flat_bin, k - 1)[:k]
                # sort them
                topk_scores    = flat_bin[topk_unsorted]
                order          = np.argsort(-topk_scores)
                pid_dict[pid]  = topk_unsorted[order]

            self.macro_rankings[cv] = pid_dict

    def mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Instance‐level masking via slicing precomputed rankings.
        """
        B, T, F = x.shape
        new_xs, new_masks, imp_masks = {}, {}, {}

        import time
        start_time = time.time()

        # per‐sample means for "mean"
        if self.substitution == "mean":
            obs   = mask > 0
            tmp   = np.where(obs, x, np.nan)
            means = np.nanmean(tmp, axis=1)            # (B, F)
            means = np.nan_to_num(means, nan=self.mask_value)

        end_time = time.time()
        print(f"Precompute per-sample means: {end_time - start_time} seconds")
        start_time = time.time()

        for cv, imp in importances.items():
            ranked = self.inst_rankings.get(cv)
            if ranked is None:
                raise KeyError(f"No precomputed inst_rankings for CV={cv}")

            flat_scores = imp.reshape(B, -1)
            if self.absolutize:
                flat_scores = np.abs(flat_scores)
            if not self.select_top:
                flat_scores = -flat_scores

            NF = T * F
            if self.use_top_points:
                k = min(int(self.top_points), NF)
            else:
                k = int(np.ceil(self.top_ratio * NF))

            if k > 0:
                topk = ranked[:, :k]                # (B, k)
                rows = np.arange(B)[:, None]
                drop_flat = np.zeros((B, NF), bool)
                drop_flat[rows, topk] = True
                drop = drop_flat.reshape(B, T, F)
            else:
                drop = np.zeros((B, T, F), bool)

            new_x = x.copy().astype(float)
            new_m = mask.copy()
            new_m[drop] = 0
            fm = drop

            end_time = time.time()
            print(f"Instance-level masking: {end_time - start_time} seconds")
            start_time = time.time()

            # substitution
            if self.substitution == "carry_forward":
                new_x[fm] = np.nan
                arr = new_x.transpose(0,2,1).reshape(B*F, T)
                df  = pd.DataFrame(arr).ffill(axis=1).fillna(self.mask_value, axis=1)
                new_x = df.values.reshape(B, F, T).transpose(0,2,1)
            elif self.substitution == "zero":
                new_x[fm] = self.mask_value
            elif self.substitution == "mean":
                mexp = means[:, None, :]
                new_x[fm] = mexp[fm]
            else:
                raise ValueError(self.substitution)

            new_xs[cv]        = new_x.astype(x.dtype)
            new_masks[cv]     = new_m.astype(mask.dtype)
            imp_masks[cv]     = fm.astype(int)
            self.start_masked_count[cv] = fm.copy().astype(int)
            self.all_masked_count[cv]   = fm.copy().astype(int)

            end_time = time.time()
            print(f"Instance-level masking: {end_time - start_time} seconds")
            start_time = time.time()

        return new_xs, new_masks, imp_masks

    def macro_mask(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        importances: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Patient‐level masking via slicing precomputed macro_rankings.
        """
        B, T, F = x.shape
        new_xs, new_masks, imp_masks = {}, {}, {}

        import time
        start_time = time.time()

        if self.substitution == "mean":
            obs   = mask > 0
            tmp   = np.where(obs, x, np.nan)
            means = np.nanmean(tmp, axis=1)
            means = np.nan_to_num(means, nan=self.mask_value)

        intervals_int = np.floor(intervals).astype(int)
        idx = np.arange(T)[None, :]
        rel_time = np.clip(intervals_int[:, None] - (T - 1 - idx), 0, None).astype(int)

        for cv, imp in importances.items():
            pid_ranks = self.macro_rankings.get(cv, {})
            new_x = x.copy().astype(float)
            new_m = mask.copy()
            fm    = np.zeros((B, T, F), bool)

            for pid, ranked in pid_ranks.items():
                n_pts = (min(int(self.top_points), ranked.size)
                         if self.use_top_points
                         else int(np.ceil(self.top_ratio * ranked.size)))
                sel   = ranked[:n_pts]
                rows  = sel // F
                cols  = sel % F
                uniq_r = np.unique(rel_time[pids == pid])  # align bins

                bidx = np.where(pids == pid)[0]
                for b in bidx:
                    rt = rel_time[b]
                    for r_i, f_i in zip(rows, cols):
                        # map r_i→actual bin value
                        if r_i < uniq_r.size:
                            r_val = uniq_r[r_i]
                            ts = np.nonzero(rt == r_val)[0]
                            new_m[b, ts, f_i] = 0
                            fm[b, ts, f_i]    = True

            end_time = time.time()
            print(f"Patient-level masking: {end_time - start_time} seconds")
            start_time = time.time()

            if self.substitution == "carry_forward":
                new_x[fm] = np.nan
                arr = new_x.transpose(0,2,1).reshape(B*F, T)
                df  = pd.DataFrame(arr).ffill(axis=1).fillna(self.mask_value, axis=1)
                new_x = df.values.reshape(B, F, T).transpose(0,2,1)
            elif self.substitution == "zero":
                new_x[fm] = self.mask_value
            elif self.substitution == "mean":
                mexp = means[:, None, :]
                new_x[fm] = mexp[fm]
            else:
                raise ValueError(self.substitution)

            new_xs[cv]    = new_x.astype(x.dtype)
            new_masks[cv] = new_m.astype(mask.dtype)
            imp_masks[cv] = fm.astype(int)
            self.start_masked_count[cv] = fm.copy().astype(int)
            self.all_masked_count[cv]   = fm.copy().astype(int)

            end_time = time.time()
            print(f"Patient-level masking: {end_time - start_time} seconds")
            start_time = time.time()

        return new_xs, new_masks, imp_masks
