from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, Tuple
import logging
import pdb

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import (
    KernelShap,
    ShapleyValueSampling,
    DeepLift,
    IntegratedGradients,
    Lime,
    Attribution,
)

from winit.models import TorchModel
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.config import NORMAL_VALUE, FEATURE_MAP
from winit.utils import resolve_device


class ScoreDeltaModel(TorchModel):
    def __init__(self, ModelA, ModelB, device):
        super().__init__()
        self.ModelA = ModelA
        self.ModelB = ModelB
        self.median_list = [1.0, 1.0, 0.008, 0.035, 0.04, 0.3, 0.52857143, 0.28, 0.28, 0.45, 0.07, 0.24, 0.00166667]
        self.device = device

    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        prev_score, curr_score = self.ModelA(prev_data, age), self.ModelB(curr_data, age)
        return curr_score - prev_score, prev_score, curr_score


class ScoreDeltaEnsembleModel(TorchModel):
    def __init__(self, feature_size, num_timesteps, num_states, model_list, device):
        super().__init__(feature_size, num_states, 64, device)
        self.model_list = model_list
        self.median_list = [1.0, 1.0, 0.008, 0.035, 0.04, 0.3, 0.52857143, 0.28, 0.28, 0.45, 0.07, 0.24, 0.00166667]
        self.device = device

    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        delta_list = []
        prev_score_list = []
        curr_score_list = []

        for model in self.model_list:
            curr_score = model(curr_data, age)
            prev_score = model(prev_data, age)
            delta = curr_score - prev_score
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)

        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))

        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))

        return curr_scores

    def predict(self, curr_data, curr_mask, prev_data, prev_mask, age):
        return self.activation(
            self.forward(curr_data, curr_mask, prev_data, prev_mask, age)
        )

    # TODO: change this
    def encoding(self, curr_data, curr_mask, prev_data, prev_mask, age):
        # DataA, DataB = self.convert2arr(
        #     last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty
        # )
        delta_list = []
        prev_score_list = []
        curr_score_list = []
        for model in self.model_list:
            delta, prev_score, curr_score = model(
                curr_data, curr_mask, prev_data, prev_mask, age
            )
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)

        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))

        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))

        # return deltas, prev_scores, curr_scores
        return curr_scores


class ScoreDeltaModel(TorchModel):
    def __init__(self, ModelA, ModelB, device):
        super().__init__()
        self.ModelA = ModelA
        self.ModelB = ModelB
        self.median_list = [
            1.0,
            1.0,
            0.008,
            0.035,
            0.04,
            0.3,
            0.52857143,
            0.28,
            0.28,
            0.45,
            0.07,
            0.24,
            0.00166667,
        ]
        self.device = device

    # def forward(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty, age):
    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        prev_score, curr_score = self.ModelA(prev_data, age), self.ModelB(
            curr_data, age
        )
        return curr_score - prev_score, prev_score, curr_score


class ScoreDeltaEnsembleModel(TorchModel):
    def __init__(self, feature_size, num_timesteps, num_states, model_list, device):
        super().__init__(feature_size, num_states, 64, device)

        self.model_list = model_list
        self.median_list = [
            1.0,
            1.0,
            0.008,
            0.035,
            0.04,
            0.3,
            0.52857143,
            0.28,
            0.28,
            0.45,
            0.07,
            0.24,
            0.00166667,
        ]
        self.device = device

    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        delta_list = []
        prev_score_list = []
        curr_score_list = []

        for model in self.model_list:
            curr_score = model(curr_data, age)
            prev_score = model(prev_data, age)
            delta = curr_score - prev_score
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)

        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))

        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))

        return curr_scores

    def predict(self, curr_data, curr_mask, prev_data, prev_mask, age):
        return self.activation(
            self.forward(curr_data, curr_mask, prev_data, prev_mask, age)
        )

    # TODO: change this
    def encoding(self, curr_data, curr_mask, prev_data, prev_mask, age):
        # DataA, DataB = self.convert2arr(
        #     last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty
        # )
        delta_list = []
        prev_score_list = []
        curr_score_list = []
        for model in self.model_list:
            delta, prev_score, curr_score = model(
                curr_data, curr_mask, prev_data, prev_mask, age
            )
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)

        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))

        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))

        # return deltas, prev_scores, curr_scores
        return curr_scores


class ShapleyValueSamplingExplainer(BaseExplainer):
    def __init__(self, config, base, n_samples=10, **kwargs):
        super().__init__(config)
        # import pdb; pdb.set_trace()
        self.data_base = (
            torch.tensor(base["data"]).type_as(torch.FloatTensor()).to(self.device)
        )
        self.static_base = (
            torch.tensor(base["age"]).type_as(torch.FloatTensor()).to(self.device)
        )
        self.n_samples = n_samples
        if len(kwargs) > 0:
            log = logging.getLogger(ShapleyValueSamplingExplainer.__name__)
            log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _initialize_explainer(self) -> None:
        self.explainer = ShapleyValueSampling(self.base_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        # Move all inputs to device
        data_b, mask_b, data_a, mask_a, delta, static = input
        if len(static.shape) == 1:
            static = static.unsqueeze(1)
        elif len(static.shape) == 2 and static.shape[1] != 1:
            static = static[:, 0].unsqueeze(1)

        batch_size, num_timesteps, feature_size = data_b.shape
        static_size = 1
        total_attrib = [
            torch.zeros(data_b.shape).to(self.device),
            torch.zeros(static.shape).to(self.device),
        ]

        with torch.no_grad():
            data = [data_b, static]  # data_b is already B x T x F
            base = [
                self.data_base.repeat(batch_size, num_timesteps, 1),  # Shape: B x T x F
                self.static_base.repeat(batch_size).unsqueeze(1),  # Shape: B x 1
            ]
            mask = [
                torch.arange(feature_size)
                .to(self.device)
                .repeat(batch_size, 1),  # Shape: B x F
                (feature_size + torch.arange(static_size))
                .to(self.device)
                .repeat(batch_size, 1),  # Shape: B x 1
            ]
            iter_c = 0

            init_score = self.base_model(
                base[0],  # Shape: B x T x F
                mask_b,  # Shape: B x T x F
                data_a,
                mask_a,
                base[1],  # Shape: B x 1
            )

            # Generate all permutations at once
            all_perm_lists = self._parallel_perm_gen(feature_size, self.n_samples)

            # Generate all data and masks in parallel
            all_data, all_masks = self._parallel_data_mask_gen(
                data, base, mask, all_perm_lists
            )

            # Process all permutations
            for perm_data, perm_masks in zip(all_data, all_masks):
                pre_score = init_score
                iter_c += 1

                # Process each permutation's data
                cur_score = self.base_model(
                    perm_data[0],
                    mask_b,
                    data_a,
                    mask_a,
                    perm_data[1],
                )

                # Rest of the attribution calculation remains the same
                diff = cur_score - pre_score
                if len(diff.shape) == 1:
                    diff = diff.unsqueeze(1)

                # Apply attributions with proper shape handling
                cur_attrib = []
                for idx, temp_mask in enumerate(perm_masks):
                    if idx == 0:  # For time-series data
                        # Make sure the mask is compatible with the diff
                        # temp_mask is likely [B, T, F]
                        # We need diff to be broadcastable to [B, T, F]
                        # If diff is [B, 1], we expand it
                        if diff.shape != temp_mask.shape and len(temp_mask.shape) == 3:
                            # Expand diff to match the feature dimension of temp_mask
                            if diff.shape[2] == 1 and temp_mask.shape[2] > 1:
                                diff_feat_expanded = diff.expand(
                                    -1, -1, temp_mask.shape[2]
                                )
                                cur_attrib.append(diff_feat_expanded * temp_mask)
                            else:
                                # If dimensions don't match and can't be easily expanded
                                # Just use the mask for the last timestep
                                last_temp_mask = temp_mask[
                                    :, -1:, :
                                ]  # Get just the last timestep, keeping dim
                                cur_attrib.append(diff * last_temp_mask)
                        else:
                            cur_attrib.append(diff * temp_mask)
                    else:  # For static features
                        # Handle static features differently
                        if len(temp_mask.shape) == 2:  # [B, 1] or [B, F]
                            # If diff is [B, T, 1] and temp_mask is [B, 1]
                            # Just use diff[:, -1, :] (the last timestep) for computation
                            if len(diff.shape) == 3 and diff.shape[1] > 1:
                                last_diff = diff[:, -1, :]  # [B, 1]
                                cur_attrib.append(last_diff * temp_mask)
                            else:
                                # diff is already [B, 1], use it directly
                                cur_attrib.append(diff * temp_mask)
                        else:
                            # Fallback for any other shape
                            print(
                                f"Unexpected mask shape: {temp_mask.shape}, diff shape: {diff.shape}"
                            )
                            # Just append zeros to maintain the list structure
                            cur_attrib.append(torch.zeros_like(temp_mask))

                # Update total attributions
                total_attrib = [
                    total_attrib[idx] + cur_attrib[idx]
                    for idx in range(len(cur_attrib))
                ]
                pre_score = cur_score

            feature_attrib = (total_attrib[0].cpu() / iter_c).numpy()
            return feature_attrib

    def _parallel_perm_gen(self, num_features: int, num_samples: int):
        # Generate all permutations at once using parallel torch operations
        all_perms = torch.stack(
            [torch.randperm(num_features) for _ in range(num_samples)]
        )
        return all_perms.tolist()

    def _parallel_data_mask_gen(self, data, base, mask, all_perm_lists):
        batch_size, num_timesteps, _ = data[0].shape
        num_perms = len(all_perm_lists)

        # Pre-allocate tensors for all permutations
        all_data = []
        all_masks = []

        # Process all permutations in parallel
        for perm_list in all_perm_lists:
            cur_data = [b.clone() for b in base]

            for i in range(len(perm_list)):
                feature_masks = []

                # Process time-series and static features in parallel
                for m_idx, m in enumerate(mask):
                    if m_idx == 0:  # Time-series data
                        feature_mask = m == perm_list[i]  # [B, F]
                        expanded_mask = torch.zeros(
                            (batch_size, num_timesteps, feature_mask.size(1)),
                            dtype=torch.bool,
                            device=feature_mask.device,
                        )
                        expanded_mask[:, -1, :] = (
                            feature_mask  # Set last timestep for all batches at once
                        )
                        feature_masks.append(expanded_mask)
                    else:  # Static features
                        feature_mask = m == perm_list[i]
                        feature_masks.append(feature_mask)

                # Apply masks to create new data in parallel
                new_data = []
                for d_idx, (d, cur) in enumerate(zip(data, cur_data)):
                    mask_tensor = feature_masks[d_idx]

                    if d_idx == 0:  # Time-series data
                        new_d = cur.clone()
                        new_d[:, -1, :] = cur[:, -1, :] * (~mask_tensor[:, -1, :]).to(
                            cur.dtype
                        ) + d[:, -1, :] * mask_tensor[:, -1, :].to(d.dtype)
                    else:  # Static features
                        new_d = cur * (~mask_tensor).to(cur.dtype) + d * mask_tensor.to(
                            d.dtype
                        )

                    new_data.append(new_d)

                cur_data = new_data

            all_data.append(cur_data)
            all_masks.append(feature_masks)

        return all_data, all_masks

    def _get_base_name(self) -> str:
        return "shapley_value_sampling_explainer"
