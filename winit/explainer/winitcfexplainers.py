from __future__ import annotations

import logging
import pathlib
from time import time

import numpy as np
import torch

from winit.explainer.explainers import BaseExplainer


class WinITCFExplainer(BaseExplainer):
    """
    The explainer for WinIT using carry-forward instead of generators
    """

    def __init__(
        self,
        device,
        num_features: int,
        data_name: str,
        path: pathlib.Path,
        window_size: int = 10,
        num_samples: int = 1,
        metric: str = "pd",
        **kwargs,
    ):
        super().__init__(device)
        self.window_size = window_size
        self.num_samples = num_samples
        self.num_features = num_features
        self.data_name = data_name
        self.metric = metric
        self.path = path

        self.log = logging.getLogger(WinITCFExplainer.__name__)
        if len(kwargs):
            self.log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _model_predict(self, x, mask=None, delta=None, static=None):
        """
        Run predict on base model. If the output is binary, i.e. num_class = 1, we will make it
        into a probability distribution by append (p, 1-p) to it.
        """
        p = self.base_model.predict(x, mask, delta, static, return_all=False)
        # if self.base_model.num_states == 1:
        #     prob_distribution = torch.cat((p, 1 - p), dim=-1)
        #     return prob_distribution
        return p

    def attribute(self, x, mask=None, delta=None, static=None):
        """
        Compute the WinIT attribution using carry-forward.
        Args:
            x: Input tensor
            mask: Optional mask tensor
            delta: Optional delta tensor
            static: Optional static tensor
        """
        self.base_model.eval()
        self.base_model.zero_grad()

        with torch.no_grad():
            tic = time()

            batch_size, num_features, num_timesteps = x.shape

            scores = []
            for t in range(num_timesteps):
                window_size = min(t, self.window_size)
                if t == 0:
                    scores.append(
                        np.zeros((batch_size, num_features, self.window_size))
                    )
                    continue

                p_y = self._model_predict(
                    x[:, :, : t + 1],
                    mask=mask,
                    delta=delta[:, :, : t + 1] if delta is not None else None,
                    static=static,
                )
                iS_array = np.zeros(
                    (num_features, window_size, batch_size), dtype=float
                )

                for n in range(window_size):
                    time_past = t - n
                    time_forward = n + 1

                    for f in range(num_features):
                        x_hat_in = (
                            x[:, :, : t + 1]
                            .unsqueeze(0)
                            .repeat(self.num_samples, 1, 1, 1)
                        )
                        last_observation = x[:, :, time_past - 1]

                        last_val = last_observation[:, f].unsqueeze(1).unsqueeze(0)
                        repeated_val = last_val.repeat(
                            self.num_samples, 1, time_forward
                        )

                        x_hat_in[:, :, f, time_past : t + 1] = repeated_val

                        p_y_exp = (
                            p_y.unsqueeze(0)
                            .repeat(self.num_samples, 1, 1)
                            .reshape(self.num_samples * batch_size, -1)
                        )
                        p_y_hat = self._model_predict(
                            x_hat_in.reshape(
                                self.num_samples * batch_size, num_features, t + 1
                            ),
                            mask=mask,
                            delta=delta[:, :, : t + 1] if delta is not None else None,
                            static=static,
                        )
                        iSab_sample = self._compute_metric(p_y_exp, p_y_hat).reshape(
                            self.num_samples, batch_size
                        )
                        iSab = torch.mean(iSab_sample, dim=0).detach().cpu().numpy()
                        iSab = np.clip(iSab, -1e6, 1e6)
                        iS_array[f, n, :] = iSab

                # Compute the I(S) array
                b = iS_array[:, 1:, :] - iS_array[:, :-1, :]
                iS_array[:, 1:, :] = b

                score = iS_array[:, ::-1, :].transpose(2, 0, 1)
                if score.shape[2] < self.window_size:
                    score = np.pad(
                        score, ((0, 0), (0, 0), (self.window_size - score.shape[2], 0))
                    )
                scores.append(score)

            self.log.info(f"Batch done: Time elapsed: {(time() - tic):.4f}")

            scores = np.stack(scores).transpose((1, 2, 0, 3))
            return scores

    def _compute_metric(
        self, p_y_exp: torch.Tensor, p_y_hat: torch.Tensor
    ) -> torch.Tensor:
        if self.metric == "kl":
            return torch.sum(
                torch.nn.KLDivLoss(reduction="none")(torch.log(p_y_hat), p_y_exp), -1
            )
        if self.metric == "js":
            average = (p_y_hat + p_y_exp) / 2
            lhs = torch.nn.KLDivLoss(reduction="none")(torch.log(average), p_y_hat)
            rhs = torch.nn.KLDivLoss(reduction="none")(torch.log(average), p_y_exp)
            return torch.sum((lhs + rhs) / 2, -1)
        if self.metric == "pd":
            diff = torch.abs(p_y_hat - p_y_exp)
            return torch.sum(diff, -1)
        raise Exception(f"unknown metric. {self.metric}")

    def get_name(self):
        builder = ["winitcf", "window", str(self.window_size)]
        if self.num_samples != 1:
            builder.extend(["samples", str(self.num_samples)])
        builder.append(self.metric)
        return "_".join(builder)
