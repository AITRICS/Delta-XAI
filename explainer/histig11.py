import numpy as np
import torch
from captum.attr import IntegratedGradients
from explainer.base import BaseExplainer


class HistIG11(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)
        self.multi_path_explainer = MultiPathIG(self.config)
        self.multi_path_explainer.base_model = self.base_model

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]

        cur_x = x[:, -self.base_model.window_size:, :]
        cur_mask = mask[:, -self.base_model.window_size:, :]

        prev_x = x.clone()
        # prev_x = x[:, - self.base_model.window_size -self.base_model.td:-self.base_model.td, :]
        prev_x[:, :self.base_model.td, :] = x[:, self.base_model.td, :].unsqueeze(1).repeat(1, self.base_model.td, 1)

        # Construct baseline and intermediate points
        baseline = x.clone()
        baseline[:, self.base_model.td + 1:, :] = x[:, :-(self.base_model.td + 1), :]
        # baseline[:, :self.base_model.td + 1, :] = x[:, self.base_model.td + 1, :].unsqueeze(1).repeat(1, self.base_model.td + 1, 1)

        intermediate_points = []
        for td in range(self.base_model.td, 0, -1):
            inter_x = x.clone()
            inter_x[:, td:, :] = x[:, td:, :]
            inter_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)
            intermediate_points.append(inter_x)
        if len(intermediate_points) > 0:
            intermediate_points = torch.stack(intermediate_points)
        else:
            intermediate_points = None

        # Compute targets once
        predictions = self.base_model.predict(x, mask=mask)
        targets = predictions.argmax(dim=1)

        # Compute attributions on the full piecewise-linear path
        score_now = self.multi_path_explainer.attribute((x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate_points)
        score_prev = self.multi_path_explainer.attribute((prev_x, mask), baselines=baseline, targets=targets, intermediate_points=None)

        # Construct baseline and intermediate points
        baseline = x.clone()
        baseline[:, 1:, :] = x[:, :-1, :]
        baseline[:, :1, :] = x[:, 1, :].unsqueeze(1).repeat(1, 1, 1)

        intermediate_points2 = []
        for td in range(2, self.base_model.td):
            inter_x = x.clone()
            inter_x[:, td:, :] = x[:, td:, :]
            inter_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)
            intermediate_points2.append(inter_x)
        if len(intermediate_points2) > 0:
            intermediate_points2 = torch.stack(intermediate_points2)
        else:
            intermediate_points2 = None

        score_now2 = self.multi_path_explainer.attribute((x, mask), baselines=baseline, targets=targets, intermediate_points=None)
        score_prev2 = self.multi_path_explainer.attribute((prev_x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate_points2)

        score = (score_now - score_prev + score_now2 - score_prev2) / 2

        self.cleanup_attribution()
        # return score.detach().cpu().numpy()
        return score

    def _get_base_name(self) -> str:
        return "HistIG11"


class MultiPathIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(
        self,
        input,
        baselines: torch.Tensor,
        targets: torch.Tensor = None,
        intermediate_points: torch.Tensor = None,
    ) -> torch.Tensor:
        self.setup_attribution()

        x, mask = input[0], input[1]
        x = x.to(self.device)
        baselines = baselines.to(self.device)

        n_samples = getattr(self.config, 'n_samples', 50)
        score = self._attribute_multi_path_integrated_gradients(
            inputs=x,
            baselines=baselines,
            targets=targets,
            additional_forward_args=(mask, None, False),
            n_samples=n_samples,
            intermediate_points=intermediate_points,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _attribute_multi_path_integrated_gradients(
        self,
        inputs: torch.Tensor,
        baselines: torch.Tensor,
        targets: torch.Tensor,
        additional_forward_args=None,
        n_samples: int = 50,
        intermediate_points: torch.Tensor = None,
    ) -> torch.Tensor:

        device = inputs.device
        mask, timesteps, return_all = additional_forward_args

        # Build the piecewise-linear path
        if intermediate_points is not None:
            intermediate_points = intermediate_points.to(device)
            path_points = [baselines] + [intermediate_points[i] for i in range(intermediate_points.shape[0])] + [inputs]
        else:
            path_points = [baselines, inputs]

        # Sample n_samples points along the full path
        num_segments = len(path_points) - 1
        path_positions = torch.linspace(0, num_segments, steps=n_samples, device=device)
        grads = []
        for pos in path_positions:
            seg_idx = min(int(torch.floor(pos).item()), num_segments - 1)
            local_alpha = pos - seg_idx
            start = path_points[seg_idx]
            end = path_points[seg_idx + 1]
            x_k = start + local_alpha * (end - start)

            x_k = x_k.detach().requires_grad_(True)
            preds = self.base_model.predict(x_k, mask=mask, timesteps=timesteps)
            if preds.dim() == 1:
                preds = preds.unsqueeze(1)
            gathered = preds.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
            grad = torch.autograd.grad(outputs=torch.sum(gathered), inputs=x_k, retain_graph=True)[0]
            grads.append(grad)

        # Compute integrated gradient once, then multiply by (inputs - baselines)
        grads = torch.stack(grads)  # [n_samples, B, T, D]
        weights = torch.ones(n_samples, device=device)
        weights[0] = weights[-1] = 0.5
        avg_gradients = torch.sum(weights.view(-1, 1, 1, 1) * grads, dim=0) / (n_samples - 1)

        # Multiply by the total delta (inputs - baselines)
        total_delta = inputs - baselines
        return avg_gradients * total_delta

    def _get_base_name(self) -> str:
        return "MultiPathIG"
