from __future__ import annotations

import logging
import pathlib

import numpy as np
import torch

from winit.explainer.explainers import BaseExplainer


class FITCFExplainer(BaseExplainer):
    """
    The explainer for FIT. The implementation is modified from the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(
        self,
        device,
        feature_size: int,
        data_name: str,
        path: pathlib.Path,
        num_samples: int = 1,
        **kwargs,
    ):
        """
        Constructor.

        Args:
            device:
                The torch device.
            feature_size:
                The total number of features.
            data_name:
                The name of the data.
            path:
                The path where the generator state dict are saved.
            num_samples:
                The number of samples for counterfactual generations.
            **kwargs:
                There should be no additional kwargs.
        """
        super().__init__(device)
        self.feature_size = feature_size
        self.n_samples = num_samples
        self.data_name = data_name
        self.path = path
        self.log = logging.getLogger(FITCFExplainer.__name__)
        if len(kwargs) > 0:
            self.log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _model_predict(self, x, mask=None, delta=None, static=None):
        """
        Run predict on base model. If the output is binary, i.e. num_class = 1, we will make it
        into a probability distribution by append (p, 1-p) to it.
        """
        p = self.base_model.predict(x, mask, delta, static, return_all=False)
        if self.base_model.num_states == 1:
            # Create a 'probability distribution' (p, 1 - p)
            prob_distribution = torch.cat((p, 1 - p), dim=1)
            return prob_distribution
        return p

    def attribute(self, x, mask=None, static=None):
        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape

        score = np.zeros(list(x.shape))
        for t in range(1, t_len):
            p_y_t = self._model_predict(
                x[:, :, : t + 1],
                mask,
                static,
            )
            p_tm1 = self._model_predict(x[:, :, 0:t], mask, static)

            for i in range(n_features):
                x_hat = x[:, :, : t + 1].unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                last_observation = x[:, :, t - 1]  # Shape: [batch_size, n_features]
                x_hat[:, :, :, t] = last_observation.unsqueeze(0).repeat(
                    self.n_samples, 1, 1
                )
                x_hat = x_hat.reshape(-1, n_features, t + 1)

                y_hat_t = self._model_predict(x_hat, mask, static)
                y_hat_t = y_hat_t.reshape(self.n_samples, -1, y_hat_t.shape[-1])

                first_term = torch.sum(
                    torch.nn.KLDivLoss(reduction="none")(torch.log(p_tm1), p_y_t), -1
                )
                p_y_t_expanded = p_y_t.unsqueeze(0).expand(self.n_samples, -1, -1)
                second_term = torch.sum(
                    torch.nn.KLDivLoss(reduction="none")(
                        torch.log(y_hat_t), p_y_t_expanded
                    ),
                    -1,
                )
                div = first_term.unsqueeze(0) - second_term
                E_div = torch.mean(div, dim=0).detach().cpu().numpy()

                score[:, i, t] = 2.0 / (1 + np.exp(-5 * E_div)) - 1

        self.log.info("attribute done")
        return score

    def get_name(self):
        if self.n_samples == 10:
            return "fit"

        return f"fit_sample_{self.n_samples}"
