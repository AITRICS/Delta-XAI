from __future__ import annotations

import logging
import pathlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from explainer.explainers import BaseExplainer
from models.generator import (
    FeatureGenerator,
    BaseFeatureGenerator,
    GeneratorTrainingResults,
)
from models.jointgenerator import JointFeatureGenerator


class WinIT(BaseExplainer):
    """
    The explainer for our method WinIT
    """

    def __init__(
        self,
        device,
        num_features: int,
        data_name: str,
        path: pathlib.Path,
        train_loader: DataLoader | None = None,
        window_size: int = 10,
        num_samples: int = 3,
        conditional: bool = False,
        joint: bool = False,
        metric: str = "pd",
        random_state: int | None = None,
        counterfactual_strategy: str = "zero",
        feature_strategies: dict = None,
        aggregate_method: str = "mean",
        args=None,
        **kwargs,
    ):
        super().__init__(device)

        # Initialize logger first
        self.log = logging.getLogger(WinIT.__name__)

        # Basic attributes
        self.window_size = window_size
        self.num_samples = num_samples
        self.num_features = num_features
        self.data_name = data_name
        self.joint = joint
        self.conditional = conditional
        self.metric = metric
        self.args = args
        self.rng = np.random.default_rng(random_state)
        self.aggregate_method = aggregate_method

        # Set counterfactual strategy
        if path is None and counterfactual_strategy == "generator":
            counterfactual_strategy = "carry_forward"
        self.counterfactual_strategy = counterfactual_strategy

        # Set counterfactual strategies per feature
        if feature_strategies is None:
            # Use same strategy for all features
            self.feature_strategies = {
                i: self.counterfactual_strategy for i in range(num_features)
            }
        else:
            # Validate and use provided strategies, filling in missing features with default strategy
            valid_strategies = {"generator", "carry_forward", "zero"}
            self.feature_strategies = {}
            for i in range(num_features):
                if i in feature_strategies:
                    strategy = feature_strategies[i]
                    if strategy not in valid_strategies:
                        raise ValueError(
                            f"Invalid strategy '{strategy}' for feature {i}"
                        )
                    self.feature_strategies[i] = strategy
                else:
                    self.feature_strategies[i] = self.counterfactual_strategy

        # Set first timestep strategies
        self.first_timestep_strategies = {}
        for f in range(num_features):
            strategy = self.feature_strategies[f]
            if strategy in ["generator", "zero"]:
                self.first_timestep_strategies[f] = "zero"
            elif strategy == "carry_forward":
                self.first_timestep_strategies[f] = "normal"

        self.generators: BaseFeatureGenerator | None = None
        self.path = path
        if train_loader is not None:
            self.data_distribution = (
                torch.stack([x[0] for x in train_loader.dataset]).detach().cpu().numpy()
            )
        else:
            self.data_distribution = None

        if len(kwargs):
            self.log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _initialize_explainer(self):
        self.window_indices = None
        self.importance_scores = None
        self.feature_importance = None
        pass

    def _model_predict(self, x, mask=None, timesteps=None):
        p = self.base_model.predict(x, mask, timesteps, return_all=False)
        # print(f"{self.base_model.num_states=}")
        # if self.base_model.num_states == 1:
        #     prob_distribution = torch.cat((1 - p, p), dim=1)
        #     return prob_distribution
        return p

    def attribute(self, input) -> np.ndarray:
        x, mask = input[0], input[1]
        batch_size, num_timesteps, num_features = x.shape
        score = np.zeros((batch_size, num_features, num_timesteps))

        timesteps = torch.linspace(0, 1, num_timesteps, device=x.device).unsqueeze(0).repeat(batch_size, 1)

        scores = []
        for t in range(num_timesteps):
            window_size = min(t, self.window_size)
            if t == 0:
                scores.append(np.zeros((batch_size, num_features, self.window_size)))
                continue

            p_y = self._model_predict(x[:, : t + 1, :], mask[:, : t + 1, :], timesteps[:, : t + 1])
            iS_array = np.zeros((num_features, window_size, batch_size), dtype=float)
            for n in range(window_size):
                time_past = t - n
                time_forward = n + 1
                counterfactuals = self._generate_counterfactuals(time_forward, x[:, :time_past, :], x[:, time_past : t + 1, :])

                for f in range(num_features):
                    x_hat_in = x[:, : t + 1, :].unsqueeze(0).repeat(self.num_samples, 1, 1, 1)
                    x_hat_in[:, :, time_past : t + 1, f] = counterfactuals[f, :, :, :]

                    mask_hat_in = mask[:, : t + 1, :].unsqueeze(0).repeat(self.num_samples, 1, 1, 1)
                    mask_hat_in[:, :, time_past : t + 1, f] = 0

                    time_hat_in = timesteps[:, : t + 1].unsqueeze(0).repeat(self.num_samples, 1, 1)

                    p_y_hat = self._model_predict(x_hat_in.reshape(self.num_samples * batch_size, t + 1, num_features), mask_hat_in.reshape(self.num_samples * batch_size, t + 1, num_features), time_hat_in.reshape(self.num_samples * batch_size, t + 1))
                    p_y_exp = p_y.unsqueeze(0).repeat(self.num_samples, 1, 1).reshape(self.num_samples * batch_size, p_y.shape[-1])

                    iSab_sample = self._compute_metric(p_y_exp, p_y_hat).reshape(self.num_samples, batch_size)
                    iSab = torch.mean(iSab_sample, dim=0).detach().cpu().numpy()
                    iSab = np.clip(iSab, -1e6, 1e6)
                    iS_array[f, n, :] = iSab

            b = iS_array[:, 1:, :] - iS_array[:, :-1, :]
            iS_array[:, 1:, :] = b

            score = iS_array[:, ::-1, :].transpose(2, 0, 1)
            if score.shape[2] < self.window_size:
                score = np.pad(score, ((0, 0), (0, 0), (self.window_size - score.shape[2], 0)))
            scores.append(score)

        scores = np.stack(scores).transpose((1, 0, 2, 3))
        return self.aggregate_scores(scores, self.aggregate_method)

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

    def _init_generators(self):
        if self.joint:
            gen_path = self.path / "joint_generator"
            gen_path.mkdir(parents=True, exist_ok=True)
            self.generators = JointFeatureGenerator(self.num_features, self.device, gen_path, hidden_size=self.num_features * 3, prediction_size=self.window_size, data=self.data_name)
        else:
            gen_path = self.path / "feature_generator"
            gen_path.mkdir(parents=True, exist_ok=True)
            self.generators = FeatureGenerator(self.num_features, self.device, gen_path, hidden_size=50, prediction_size=self.window_size, conditional=self.conditional, data=self.data_name)

    def train_generators(
        self, train_loader, valid_loader, num_epochs=300
    ) -> GeneratorTrainingResults:
        self._init_generators()
        return self.generators.train_generator(train_loader, valid_loader, num_epochs)

    def test_generators(self, test_loader) -> float:
        test_loss = self.generators.test_generator(test_loader)
        return test_loss

    def load_generators(self) -> None:
        self._init_generators()
        self.generators.load_generator()

    def _generate_counterfactuals(
        self, time_forward: int, x_in: torch.Tensor, x_current: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x_in: Input tensor of shape (batch_size, time_steps, features)
            time_forward: Number of timesteps to generate counterfactuals for
            x_current: Optional current state tensor of shape (batch_size, time_steps, features)
        Returns:
            Counterfactuals tensor of shape (features, n_samples, batch_size, time_forward)
        """
        batch_size, num_time, _ = x_in.shape
        counterfactuals = torch.zeros((self.num_features, self.num_samples, batch_size, time_forward), device=self.device)
        if num_time <= 1:
            return counterfactuals

        generator_features = [f for f, s in self.feature_strategies.items() if s == "generator"]
        if generator_features and self.generators is not None:
            x_in_gen = x_in
            x_current_gen = x_current if x_current is not None else None

            if isinstance(self.generators, FeatureGenerator):
                mu, std = self.generators.forward(x_current_gen, x_in_gen, deterministic=True)
                mu = mu[:, :time_forward, :]
                std = std[:, :time_forward, :]

                samples = mu.unsqueeze(0) + torch.randn(self.num_samples, batch_size, time_forward, self.num_features, device=self.device) * std.unsqueeze(0)
                counterfactuals = samples.permute(3, 0, 1, 2)

            elif isinstance(self.generators, JointFeatureGenerator):
                for f in generator_features:
                    mu_z, std_z = self.generators.get_z_mu_std(x_in_gen)
                    gen_out, _ = self.generators.forward_conditional_multisample_from_z_mu_std(x_in_gen, x_current_gen, list(set(range(self.num_features)) - {f}), mu_z, std_z, self.num_samples)
                    if gen_out is None:
                        self.feature_strategies[f] = "carry_forward"
                        continue
                    counterfactuals[f, :, :, :] = gen_out[:, :, :, f]
            else:
                raise ValueError(f"Unknown generator type: {type(self.generators)}")

        last_observation = x_in[:, -1, :]
        is_timestep_zero = num_time == 1
        for f, strategy in self.feature_strategies.items():
            if strategy == "carry_forward" and not is_timestep_zero:
                counterfactuals[f, :, :, :] = (
                    last_observation[:, f]
                    .unsqueeze(0)
                    .unsqueeze(-1)
                    .repeat(self.num_samples, 1, time_forward)
                )
        return counterfactuals

    def aggregate_scores(self, scores: np.ndarray, aggregate_method: str | None = None) -> np.ndarray:
        if aggregate_method is None:
            aggregate_method = self.aggregate_method

        if scores.ndim == 3:
            return scores

        num_samples, num_features, num_times, window_size = scores.shape
        aggregated_scores = np.zeros((num_samples, num_features, num_times))

        for t in range(num_times):
            relevant_windows = np.arange(t, min(t + window_size, num_times))
            relevant_obs = -relevant_windows + t - 1
            relevant_scores = scores[:, :, relevant_windows, relevant_obs]
            relevant_scores = np.nan_to_num(relevant_scores)

            if aggregate_method == "absmax":
                score_max = relevant_scores.max(axis=-1)
                score_min = relevant_scores.min(axis=-1)
                aggregated_scores[:, :, t] = np.where(-score_min > score_max, score_min, score_max)
            elif aggregate_method == "max":
                aggregated_scores[:, :, t] = relevant_scores.max(axis=-1)
            elif aggregate_method == "mean":
                aggregated_scores[:, :, t] = relevant_scores.mean(axis=-1)
            else:
                raise NotImplementedError(f"Aggregation method {aggregate_method} unrecognized")

        return aggregated_scores

    def get_name(self):
        return "WinIT"

    def _get_base_name(self) -> str:
        return "WinIT"
