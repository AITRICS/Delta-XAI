import numpy as np
import torch
from captum.attr import IntegratedGradients
from explainer.base import BaseExplainer

class HistIG4(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)
        self.multi_path_explainer = MultiPathIG(self.config)
        self.multi_path_explainer.base_model = self.base_model

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        prev_x[:, :self.base_model.td, :] = x[:, self.base_model.td, :].unsqueeze(1).repeat(1, self.base_model.td, 1)

        # Construct baseline and intermediate points
        baseline = x.clone()
        baseline[:, self.base_model.td + 1:, :] = x[:, :-(self.base_model.td + 1), :]
        baseline[:, :self.base_model.td + 1, :] = x[:, self.base_model.td + 1, :].unsqueeze(1).repeat(1, self.base_model.td + 1, 1)
        intermediate_points = []
        for td in range(self.base_model.td, 0, -1):
            inter_x = x.clone()
            inter_x[:, td:, :] = x[:, td:, :]
            inter_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)
            intermediate_points.append(inter_x)
        intermediate_points = torch.stack(intermediate_points)

        # Compute targets once
        predictions = self.base_model.predict(x, mask=mask)
        targets = predictions.argmax(dim=1)

        # Compute attributions on the full piecewise-linear path
        score_now = self.multi_path_explainer.attribute(
            (x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate_points
        )
        score_prev = self.multi_path_explainer.attribute(
            (prev_x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate_points
        )

        score = score_now - score_prev
        self.cleanup_attribution()
        return score

    def _get_base_name(self) -> str:
        return "HistIG3"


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

        B, T, D = inputs.shape
        device = inputs.device
        mask, timesteps, return_all = additional_forward_args

        # Build the piecewise-linear path
        if intermediate_points is not None:
            intermediate_points = intermediate_points.to(device)
            path_points = [baselines] + [intermediate_points[i] for i in range(intermediate_points.shape[0])] + [inputs]
        else:
            path_points = [baselines, inputs]
        num_segments = len(path_points) - 1

        # Sample n_samples points along the full path
        path_positions = torch.linspace(0, num_segments, steps=n_samples, device=device)
        x_samples = []
        for pos in path_positions:
            # Determine which segment and local alpha
            seg_idx = int(torch.floor(pos).item())
            seg_idx = min(seg_idx, num_segments - 1)
            local_alpha = pos - seg_idx
            start = path_points[seg_idx]
            end = path_points[seg_idx + 1]
            x_k = start + local_alpha * (end - start)
            x_samples.append(x_k)

        # Compute gradients at each sample point
        grads = []
        for x_k in x_samples:
            x_k = x_k.detach().requires_grad_(True)
            preds = self.base_model.predict(x_k, mask=mask, timesteps=timesteps)
            if preds.dim() == 1:
                preds = preds.unsqueeze(1)
            gathered = preds.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
            grad = torch.autograd.grad(outputs=torch.sum(gathered), inputs=x_k, retain_graph=True)[0]
            grads.append(grad)

        # Approximate the path integral via trapezoidal rule
        total_attr = torch.zeros_like(inputs)
        for i in range(n_samples - 1):
            delta = x_samples[i + 1] - x_samples[i]
            avg_grad = 0.5 * (grads[i] + grads[i + 1])
            total_attr += avg_grad * delta

        return total_attr

    def _get_base_name(self) -> str:
        return "MultiPathIG"