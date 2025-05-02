import numpy as np
import torch

from explainer.base import BaseExplainer, ExplainerConfig, BaselineType


class FO(BaseExplainer):
    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input) -> np.ndarray:
        x, mask = input[0], input[1]
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        
        for t in range(t_len):
            p_y_t = self.base_model.predict(x[:, : t + 1, :], mask[:, : t + 1, :], timesteps[:, : t + 1])
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = x_hat[:, t, i] = mask_hat[:, t, i] = 0

                y_hat_t = self.base_model.predict(x_hat, mask_hat, timesteps[:, : t + 1])
                kl = torch.abs(y_hat_t - p_y_t)
                kl_score = np.mean(kl.detach().cpu().numpy(), -1)
                score[:, t, i] = kl_score
        return score

    def _get_base_name(self) -> str:
        return "FO"