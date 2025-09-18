import numpy as np
import torch
from typing import List, Optional

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class SWINGPATHFIXSED(BaseExplainer):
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

    def _get_base_name(self) -> str:
        return "SWINGPATHFIXSED"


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
        
        print(f"{self.base_model=}")
        
        attribution_scores = self._attribute_multi_path_integrated_gradients(
            inputs=features,
            baselines=baselines,
            targets=targets,
            mask=attention_mask,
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
        mask: tuple = None,
        n_samples: int = 50,
        intermediate_points: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Total number of segments across the FULL piecewise path equals n_samples.
        We therefore create n_samples+1 nodes (including endpoints), evaluate grads
        at those nodes once, and integrate with the trapezoid rule along the chain.
        """
        device = inputs.device
        B = inputs.size(0)

        # ---- Build path breakpoints: [baseline, (optional intermediates...), input] ----
        if intermediate_points is not None:
            intermediate_points = intermediate_points.to(device)
            if intermediate_points.dim() == inputs.dim():
                # one tensor shaped like inputs
                path_points = [baselines, intermediate_points, inputs]
            else:
                # stack along "waypoints" dimension
                path_points = [baselines] + [intermediate_points[i] for i in range(intermediate_points.shape[0])] + [inputs]
        else:
            path_points = [baselines, inputs]

        S = len(path_points) - 1  # original piecewise segments
        if S <= 0:
            return torch.zeros_like(inputs)

        # ---- Build exactly n_samples segments (n_samples+1 nodes) over the WHOLE path ----
        # positions in [0, S], e.g. 0, S/n, 2S/n, ... , S  (n_samples+1 nodes)
        node_positions = torch.linspace(0.0, float(S), steps=n_samples + 1, device=device)

        # Interpolate a node for each position by mapping to its owning original segment
        nodes = []
        for pos in node_positions:
            seg_idx = int(torch.clamp(torch.floor(pos), 0, S - 1).item())
            alpha = pos - float(seg_idx)  # local interpolation 0..1 within that original segment
            start = path_points[seg_idx]
            end = path_points[seg_idx + 1]
            node = start + alpha * (end - start)        # shape: [B, ...]
            nodes.append(node)

        # Stack nodes: [n_nodes, B, ...] with n_nodes = n_samples+1
        nodes = torch.stack(nodes, dim=0)
        input_shape = inputs.shape[1:]

        # ---- Single forward/grad pass over all nodes ----
        flat_inputs = nodes.reshape(-1, *input_shape).requires_grad_(True)

        # Repeat mask per node
        if mask is not None:
            rep_mask = mask.repeat(nodes.shape[0], 1, 1)
        else:
            rep_mask = None


        logits = self.base_model.predict(flat_inputs, mask=rep_mask)          # [n_nodes*B, C]
        print(f"{logits=}")
        print(f"{targets=}")
        print(f"{logits.shape=} {targets.shape=}")
        if targets is None:
            # pick max per row if no explicit target
            with torch.no_grad():
                targets = logits.reshape(nodes.shape[0], B, -1).argmax(dim=2)[-1]  # use final node class
        # gather target scores
        tgt = targets.view(1, B).expand(nodes.shape[0], -1).reshape(-1, 1)    # [n_nodes*B, 1]
        scores = logits.gather(dim=1, index=tgt).squeeze(1)                   # [n_nodes*B]

        grads = torch.autograd.grad(scores.sum(), flat_inputs, create_graph=False)[0]
        grads = grads.reshape(nodes.shape[0], B, *input_shape)                # [n_nodes, B, ...]

        # ---- Trapezoid along the resampled chain (path-correct + complete) ----
        # dX: [n_samples, B, ...], Gavg: [n_samples, B, ...]
        dX = nodes[1:] - nodes[:-1]
        Gavg = 0.5 * (grads[1:] + grads[:-1])

        # sum over the n_samples segments
        attributions = (Gavg * dX).sum(dim=0)                                 # [B, ...]
        return attributions

    def _get_base_name(self) -> str:
        return "MultiPathIG"