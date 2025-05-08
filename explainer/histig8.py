import numpy as np
import torch
from captum.attr import IntegratedGradients
from explainer.base import BaseExplainer


class HistIG8(BaseExplainer):
    """
    Integrated Gradients over piecewise-linear history, with a baseline
    that only differs at the last time-step (prev→current) to preserve completeness.
    """
    def _initialize_explainer(self) -> None:
        self.multi_path_explainer = MultiPathIG(self.config)
        self.multi_path_explainer.base_model = self.base_model

    def attribute(self, input) -> torch.Tensor:
        self.setup_attribution()

        x, mask = input[0], input[1]  # [B, T, D]
        td = self.base_model.td
        # Build prev_x for last-step shift
        prev_x = x.clone()
        prev_x[:, td:, :] = x[:, :-td, :]
        prev_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)

        # Baseline equals input except last time-step replaced with prev_x
        baseline = x.clone()
        baseline[:, :-1, :] = x[:, :-1, :]
        baseline[:, -1, :] = prev_x[:, -1, :]

        # Build intermediate sliding-history points as before
        intermediate_points = []
        for h in range(td, 0, -1):
            tmp = x.clone()
            tmp[:, h:, :] = x[:, h:, :]
            tmp[:, :h, :] = x[:, h, :].unsqueeze(1).repeat(1, h, 1)
            # ensure last step in tmp is previous for shifting baseline consistency
            tmp[:, -1, :] = prev_x[:, -1, :]
            intermediate_points.append(tmp)
        intermediate = torch.stack(intermediate_points)

        # Compute target class
        with torch.no_grad():
            preds = self.base_model.predict(x, mask=mask)
            targets = preds.argmax(dim=1) if preds.dim()>1 else None

        # Attribution on piecewise path with last-step baseline
        attr_now = self.multi_path_explainer.attribute(
            (x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate
        )
        attr_prev = self.multi_path_explainer.attribute(
            (prev_x, mask), baselines=baseline, targets=targets, intermediate_points=intermediate
        )

        attributions = attr_now - attr_prev
        self.cleanup_attribution()
        return attributions.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "HistIG8"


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
            w = torch.ones(n_samples,device=self.device);
            w[0]=w[-1]=0.5
            avg = torch.sum(w.view(-1,1,1,1) * grads,dim=0)/(n_samples-1)
            total_attr += avg*(end-start)

        self.cleanup_attribution()
        return total_attr

    def _get_base_name(self) -> str:
        return "MultiPathIG"
