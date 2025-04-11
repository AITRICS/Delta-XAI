import logging
import numpy as np
import torch

from explainer.base import BaseExplainer, ExplainerConfig, BaselineType


class AFO(BaseExplainer):
    """
    The explainer for augmented feature occlusion. The implementation is simplified from
    the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(self, config: ExplainerConfig, train_loader=None):
        super().__init__(config)
        self.log = logging.getLogger(AFO.__name__)
        if train_loader is not None:
            trainset = list(train_loader.dataset)
            self.data_distribution = torch.stack([x[0] for x in trainset])
        else:
            self.log.warning("No train_loader provided for AFO. Using zero baseline.")
            self.data_distribution = None

    def _initialize_explainer(self) -> None:
        """Initialize the AFO explainer."""
        pass

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x, mask = input[0], input[1]
        batch_size, t_len, n_features = x.shape
        score = np.zeros(x.shape)

        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        for t in range(t_len):
            p_y_t = self.base_model.predict(
                x[:, : t + 1, :],
                mask[:, : t + 1, :],
                timesteps[:, : t + 1],
            )
            for i in range(n_features):
                x_hat = x[:, : t + 1, :].clone()
                mask_hat = mask[:, : t + 1, :].clone()
                kl_score = 0
                if self.config.baseline_type == BaselineType.CARRY_FORWARD:
                    if t == 0:
                        x_hat[:, t, i] = 0
                        mask_hat[:, t, i] = 0  # Value exists
                    else:
                        x_hat[:, t, i] = x_hat[:, t, i - 1]
                        mask_hat[:, t, i] = mask_hat[:, t, i - 1]
                else:
                    if self.data_distribution is not None:
                        feature_dist = np.array(
                            self.data_distribution[:, :, i]
                        ).reshape(-1)
                        x_hat[:, t, i] = torch.Tensor(
                            np.random.choice(feature_dist, size=(len(x),))
                        ).to(self.device)
                    else:
                        x_hat[:, t, i] = torch.zeros_like(x_hat[:, t, i])
                    mask_hat[:, t, i] = 1  # Value exists

                y_hat_t = self.base_model.predict(
                    x_hat,
                    mask_hat[:, : t + 1, :],
                    timesteps[:, : t + 1],
                    return_all=False,
                )
                kl = torch.abs(y_hat_t - p_y_t)
                kl_score = np.mean(kl.detach().cpu().numpy(), -1)
                score[:, t, i] = kl_score
        return score

    def _get_base_name(self) -> str:
        return "AFO"