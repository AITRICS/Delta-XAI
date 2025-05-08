import numpy as np
import torch
from captum.attr import IntegratedGradients
from explainer.base import BaseExplainer

class HistIG2(BaseExplainer):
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

        predictions = self.base_model.predict(x, mask=mask)
        targets = predictions.argmax(dim=1)

        score_now = self.multi_path_explainer._attribute_multi_path_integrated_gradients(
            inputs=x,
            baselines=baseline,
            targets=targets,
            additional_forward_args=(mask, None, False),
            intermediate_points=intermediate_points,
        )
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,),)

        # score_prev = self.multi_path_explainer.attribute(
        #     (prev_x, mask),
        #     baselines=baseline,
        #     targets=targets,
        #     intermediate_points=intermediate_points
        # )

        score = score_now - score_prev

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "HistIG"


class MultiPathIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input, baselines, targets=None, intermediate_points=None) -> torch.Tensor:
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

        if intermediate_points is None:
            path_points = [baselines, inputs]
        else:
            intermediate_points = intermediate_points.to(device)
            path_points = [baselines] + [intermediate_points[i] for i in range(intermediate_points.shape[0])] + [inputs]

        num_segments = len(path_points) - 1
        total_attributions = torch.zeros_like(inputs)

        for i in range(num_segments):
            start_points = path_points[i]
            end_points = path_points[i + 1]

            alphas = torch.linspace(0, 1, n_samples, device=device)
            segment_gradients = []

            for alpha in alphas:
                interpolated_inputs = start_points + alpha * (end_points - start_points)
                interpolated_inputs.requires_grad_(True)

                predictions = self.base_model.predict(interpolated_inputs, mask=mask, timesteps=timesteps)
                gathered = predictions.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)

                gradients = torch.autograd.grad(torch.sum(gathered), interpolated_inputs, retain_graph=False)[0]
                segment_gradients.append(gradients)

            segment_gradients = torch.stack(segment_gradients)

            weights = torch.ones(n_samples, device=device)
            weights[0] = weights[-1] = 0.5

            avg_gradients = torch.sum(weights.view(-1, 1, 1, 1) * segment_gradients, dim=0) / (n_samples - 1)
            segment_attributions = avg_gradients * (end_points - start_points)

            total_attributions += segment_attributions

        return total_attributions

    def _get_base_name(self) -> str:
        return "MultiPathIG"
