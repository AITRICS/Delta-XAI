from __future__ import annotations

import logging
import pathlib

import numpy as np
import torch

from explainer.explainers import BaseExplainer
from models.generator import GeneratorTrainingResults
from models.jointgenerator import JointFeatureGenerator


class FIT(BaseExplainer):
    def __init__(
        self,
        config,
        device,
        feature_size: int,
        data_name: str,
        path: pathlib.Path,
        num_samples: int = 10,
        counterfactual_strategy: str = "generator",
        feature_strategies: dict = None,
        **kwargs,
    ):
        super().__init__(config)
        self.generator = None
        self.feature_size = feature_size
        self.n_samples = num_samples
        self.data_name = data_name
        self.path = path
        self.device = device
        self.log = logging.getLogger(FIT.__name__)
        
        # self.counterfactual_strategy = "carry_forward" if path is None and counterfactual_strategy == "generator" else counterfactual_strategy
        self.counterfactual_strategy = "carry_forward"
        if feature_strategies is None:
            self.feature_strategies = {
                i: self.counterfactual_strategy for i in range(feature_size)
            }
        else:
            valid_strategies = {"generator", "carry_forward", "zero"}
            for i, strategy in feature_strategies.items():
                if strategy not in valid_strategies:
                    raise ValueError(f"Invalid strategy '{strategy}' for feature {i}")
            self.feature_strategies = feature_strategies
        if len(kwargs) > 0:
            self.log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _initialize_explainer(self) -> None:
        pass

    def _model_predict(self, x, mask=None, timesteps=None):
        p = self.base_model.predict(x, mask, timesteps, return_all=False)
        # if self.base_model.num_states == 1:
        #     prob_distribution = torch.cat((1 - p, p), dim=1)
        #     return prob_distribution
        return p

    def _init_generators(self):
        gen_path = self.path / "joint_generator"
        gen_path.mkdir(parents=True, exist_ok=True)
        self.generator = JointFeatureGenerator(
            self.feature_size,
            self.device,
            gen_path,
            hidden_size=self.feature_size * 3,
            data=self.data_name,
        )

    def train_generators(
        self, train_loader, valid_loader, num_epochs=300
    ) -> GeneratorTrainingResults:
        self._init_generators()
        return self.generator.train_generator(
            train_loader, valid_loader, num_epochs, lr=0.001, weight_decay=0
        )

    def test_generators(self, test_loader) -> float:
        test_loss = self.generator.test_generator(test_loader)
        self.log.info(f"Joint Generator Test MSE Loss: {test_loss}")
        return test_loss

    def load_generators(self):
        self._init_generators()
        # self.generator.load_generator()

    def _generate_counterfactuals(
        self, x_in: torch.Tensor, x_current: torch.Tensor = None
    ) -> torch.Tensor:
        batch_size, num_time, _ = x_in.shape
        counterfactuals = torch.zeros((self.feature_size, self.n_samples, batch_size, 1), device=self.device)
        if num_time <= 1:
            return counterfactuals

        last_observation = x_in[:, -1, :] if num_time > 0 else None
        for f in range(self.feature_size):
            counterfactuals[f, :, :, 0] = (
                last_observation[:, f]
                .unsqueeze(0)
                .repeat(self.n_samples, 1)
            )

        return counterfactuals

    def attribute(self, input):
        x, mask = input[0], input[1]
        x, mask = x.to(self.device), mask.to(self.device)
        batch_size, t_len, n_features = x.shape
        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        score = np.zeros(list(x.shape))

        for t in range(1, t_len):
            p_y_t = self._model_predict(x[:, :t+1, :], mask[:, :t+1, :] if mask is not None else None, timesteps[:, :t+1] if timesteps is not None else None)
            p_y_tm1 = self._model_predict(x[:, :t, :], mask[:, :t, :] if mask is not None else None, timesteps[:, :t] if timesteps is not None else None)

            first_term = torch.sum(torch.nn.KLDivLoss(reduction="none")(torch.log(p_y_tm1), p_y_t), -1)
            counterfactuals = self._generate_counterfactuals(x[:, :t, :], x[:, t:t+1, :])

            for i in range(n_features):
                x_hat = x[:, :t+1, :].clone().unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                for j in range(n_features):
                    if j != i:
                        x_hat[:, :, t, j] = counterfactuals[j, :, :, 0]
                x_hat = x_hat.reshape(self.n_samples * batch_size, t+1, n_features)
                mask_hat = mask[:, :t+1, :].unsqueeze(0).repeat(self.n_samples, 1, 1, 1).reshape(self.n_samples * batch_size, t+1, n_features)
                time_hat = timesteps[:, :t+1].unsqueeze(0).repeat(self.n_samples, 1, 1).reshape(self.n_samples * batch_size, t+1)

                y_hat_t = self._model_predict(x_hat, mask_hat, time_hat).reshape(self.n_samples, batch_size, -1)
                p_y_t_expanded = p_y_t.unsqueeze(0).expand(self.n_samples, -1, -1)
                second_term = torch.sum(torch.nn.KLDivLoss(reduction="none")(torch.log(y_hat_t), p_y_t_expanded), -1)
                
                div = first_term.unsqueeze(0) - second_term
                E_div = torch.mean(div, dim=0).detach().cpu().numpy()
                
                score[:, t, i] = 2.0 / (1 + np.exp(-5 * E_div)) - 1
        return score

    def get_name(self) -> str:
        return "FIT"
    
    def _get_base_name(self) -> str:
        return "FIT"