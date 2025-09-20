import torch

from explainer.base import BaseExplainer


class FO(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input) -> torch.Tensor:
        x, mask, _ = input[0], input[1], input[2]
        batch_size, t_len, n_features = x.shape
        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        
        feature_sums = torch.sum(x * mask, dim=1)
        mask_sums = torch.sum(mask, dim=1)
        feature_avgs = torch.zeros_like(feature_sums)
        non_zero_mask = mask_sums > 0
        feature_avgs[non_zero_mask] = feature_sums[non_zero_mask] / mask_sums[non_zero_mask]
        
        score = torch.zeros_like(x)
        for t in range(t_len):
            p_y_t = self.base_model.predict(x, mask, timesteps)
            for i in range(n_features):
                x_hat = x.clone()
                mask_hat = mask.clone()
                t_hat = timesteps.clone()

                x_hat[:, t, i] = feature_avgs[:, i]
                mask_hat[:, t, i] = 0

                p_y_hat_t = self.base_model.predict(x_hat, mask_hat, t_hat)
                kl = torch.abs(p_y_hat_t - p_y_t)
                kl_score = torch.mean(kl.detach(), -1)
                score[:, t, i] = kl_score
        return score

    def _get_base_name(self) -> str:
        return "FO"