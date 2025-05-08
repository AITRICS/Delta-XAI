import numpy as np
import torch
from captum.attr import IntegratedGradients
from explainer.base import BaseExplainer


class HistIG9(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)
        self.multi_path_explainer = MultiPathIG(self.config)
        self.multi_path_explainer.base_model = self.base_model
        # Add alpha parameter for exponential weighting
        self.alpha = getattr(self.config, 'alpha', 0.5)  # Default value of 0.7

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        batch_size, seq_len, feat_dim = x.shape
        
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        prev_x[:, :self.base_model.td, :] = x[:, self.base_model.td, :].unsqueeze(1).repeat(1, self.base_model.td, 1)

        # Create exponentially weighted combination of shifted baselines
        baseline = torch.zeros_like(x)
        
        # Number of shifts to consider
        max_shifts = min(self.base_model.td + 10, seq_len - 1)  # Avoid too many shifts
        
        # Calculate normalization factor for weights
        weight_sum = 0
        for i in range(1, max_shifts + 1):
            weight_sum += self.alpha ** i
            
        # Create each shifted baseline and combine with exponential weights
        for i in range(1, max_shifts + 1):
            shift = self.base_model.td + i
            
            # Skip if shift is too large for the sequence
            if shift >= seq_len:
                continue
                
            # Create this shifted baseline
            baseline_i = x.clone()
            baseline_i[:, shift:, :] = x[:, :-shift, :]
            baseline_i[:, :shift, :] = x[:, shift, :].unsqueeze(1).repeat(1, shift, 1)
            
            # Add to weighted sum
            weight = (self.alpha ** i) / weight_sum
            baseline += weight * baseline_i
            
        # Handle edge case where no valid shifts were found
        if max_shifts == 0 or weight_sum == 0:
            # Fallback to original baseline
            baseline = x.clone()
            baseline[:, self.base_model.td + 1:, :] = x[:, :-(self.base_model.td + 1), :]
            baseline[:, :self.base_model.td + 1, :] = x[:, self.base_model.td + 1, :].unsqueeze(1).repeat(1, self.base_model.td + 1, 1)

        # Keep the original intermediate points logic
        intermediate_points = []
        for td in range(self.base_model.td, 0, -1):
            inter_x = x.clone()
            inter_x[:, td:, :] = x[:, :-td, :]  # Fixed dimension issue
            inter_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)
            intermediate_points.append(inter_x)
        
        if intermediate_points:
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
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "HistIG9"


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
        x, mask = input[0].to(self.device), input[1]
        baselines = baselines.to(self.device)

        n_samples = getattr(self.config, 'n_samples', 50)
        path_pts = [baselines]
        if intermediate_points is not None:
            path_pts += [p.to(self.device) for p in intermediate_points]
        path_pts.append(x)

        total_attr = torch.zeros_like(x)
        # trapezoidal IG along full piecewise-linear path
        for i in range(len(path_pts)-1):
            start, end = path_pts[i], path_pts[i+1]
            alphas = torch.linspace(0,1,n_samples,device=self.device)
            grads = []
            for a in alphas:
                xk = (start + a*(end-start)).detach().requires_grad_(True)
                preds = self.base_model.predict(xk, mask=mask)
                if preds.dim()>1:
                    gathered = preds.gather(1, targets.unsqueeze(1)).squeeze(1)
                else:
                    gathered = preds
                grad = torch.autograd.grad(torch.sum(gathered), xk, retain_graph=True)[0]
                grads.append(grad)
            grads = torch.stack(grads)
            w = torch.ones(n_samples,device=self.device)
            w[0]=w[-1]=0.5
            avg = torch.sum(w.view(-1,1,1,1)*grads,dim=0)/(n_samples-1)
            total_attr += avg*(end-start)

        self.cleanup_attribution()
        return total_attr

    def _get_base_name(self) -> str:
        return "MultiPathIG"