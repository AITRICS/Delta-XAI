from __future__ import annotations

import logging
import pathlib

import numpy as np
import torch

from winit.explainer.explainers import BaseExplainer
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.explainer.generator.jointgenerator import JointFeatureGenerator


class FITExplainer(BaseExplainer):
    """
    The explainer for FIT. The implementation is modified from the FIT repository.
    https://github.com/sanatonek/time_series_explainability/blob/master/TSX/explainers.py
    """

    def __init__(
        self,
        config,
        device,
        feature_size: int,
        data_name: str,
        path: pathlib.Path,
        num_samples: int = 10,
        counterfactual_strategy: str = "zero",
        feature_strategies: dict = None,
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
            counterfactual_strategy: Default strategy if feature_strategies not provided.
            feature_strategies: Dict mapping feature indices to strategies.
                Each strategy must be one of ["generator", "carry_forward", "zero"].
                If None, uses counterfactual_strategy for all features.
            **kwargs:
                There should be no additional kwargs.
        """
        # Create a config object for BaseExplainer
        super().__init__(config)

        # Initialize logger first
        self.log = logging.getLogger(FITExplainer.__name__)

        self.generator: JointFeatureGenerator | None = None
        self.feature_size = feature_size
        self.n_samples = num_samples
        self.data_name = data_name
        self.path = path

        # Set counterfactual strategy
        self.counterfactual_strategy = (
            "carry_forward"
            if path is None and counterfactual_strategy == "generator"
            else counterfactual_strategy
        )

        # Set counterfactual strategies per feature
        if feature_strategies is None:
            # Use same strategy for all features
            self.feature_strategies = {
                i: counterfactual_strategy for i in range(feature_size)
            }
        else:
            # Validate and use provided strategies
            valid_strategies = {"generator", "carry_forward", "zero"}
            for i, strategy in feature_strategies.items():
                if strategy not in valid_strategies:
                    raise ValueError(f"Invalid strategy '{strategy}' for feature {i}")
            self.feature_strategies = feature_strategies

        if len(kwargs) > 0:
            self.log.warning(f"kwargs is not empty. Unused kwargs={kwargs}")

    def _get_base_name(self) -> str:
        return "FIT"

    def _initialize_explainer(self) -> None:
        """Initialize any required components for the explainer."""
        # No initialization needed for FIT explainer
        pass

    def _model_predict(self, x, mask=None, timesteps=None):
        """
        Run predict on base model. If the output is binary, i.e. num_class = 1, we will make it
        into a probability distribution by append (p, 1-p) to it.
        """

        p = self.base_model.predict(x, mask, timesteps, return_all=False)
        if self.base_model.num_states == 1:
            prob_distribution = torch.cat((1 - p, p), dim=1)
            return prob_distribution
        return p

    def _init_generators(self):
        """Initialize generators if using generator strategy."""
        # Only initialize if any feature uses generator strategy
        # import pdb; pdb.set_trace()
        
        if "generator" not in self.feature_strategies.values():
            return

        if self.path is None:
            self.log.warning(
                "Path not provided for generator strategy. Falling back to carry_forward."
            )
            # Update all generator strategies to carry_forward
            self.feature_strategies = {
                f: "carry_forward" if s == "generator" else s
                for f, s in self.feature_strategies.items()
            }
            return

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
        """Train generators if using generator strategy."""
        if "generator" not in self.feature_strategies.values():
            return None
        self._init_generators()
        return self.generator.train_generator(train_loader, valid_loader, num_epochs)

    def test_generators(self, test_loader) -> float:
        """Test generators if using generator strategy."""
        if "generator" not in self.feature_strategies.values():
            return 0.0
        test_loss = self.generator.test_generator(test_loader)
        self.log.info(f"Joint Generator Test MSE Loss: {test_loss}")
        return test_loss

    def load_generators(self):
        """Load generators if using generator strategy."""
        if "generator" not in self.feature_strategies.values():
            return
        self._init_generators()
        if self.generator is not None:  # Add check before calling load_generator
            self.generator.load_generator()

    def attribute(self, batch):
        """
        Compute feature attributions for a batch of data.

        Args:
            batch: A tuple/list containing:
                - x: Input tensor of shape (batch_size, time_steps, features)
                - mask: Mask tensor of same shape as x
                - static: Static features tensor
                - y: Target tensor

        Returns:
            numpy.ndarray: Feature importance scores of shape (batch_size, time_steps, features)
        """
        if self.generator is not None:
            self.generator.eval()
            self.generator.to(self.device)

        x, mask, _ = batch
        x = x.to(self.device)
        mask = mask.to(self.device)
        batch_size, t_len, n_features = x.shape
        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)

        score = np.zeros(list(x.shape))  # Will be B x T x F

        # Handle t=0 using appropriate imputation strategy
        p_y_t = self._model_predict(x[:, :1, :], mask[:, :1, :], timesteps[:, :1])
        for i in range(n_features):
            if self.config.last_timestep_only and i != n_features - 1:
                continue

            # Create baseline for t=0 using counterfactuals
            counterfactuals = self._generate_counterfactuals(
                1, x[:, :1, :], x[:, 1 : 2, :]
            )  # Changed indexing order
            x_hat = x[:, :1, :].clone().unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
            x_hat = x_hat.reshape(
                self.n_samples * batch_size, 1, n_features
            )  # Changed shape order
            counterfactuals_reshaped = counterfactuals[i].reshape(
                self.n_samples * batch_size, 1
            )
            x_hat[:, 0, i] = counterfactuals_reshaped[:, 0]  # Changed indexing order

            mask_hat = None
            if mask is not None:
                # import pdb; pdb.set_trace()
                mask_hat = (
                    mask[:, :1, :].unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                )  # Changed indexing order
                mask_hat[:, 0, :, i] = 1  # Changed indexing order
                mask_hat = mask_hat.reshape(-1, 1, n_features)  # Changed shape order

            time_hat = timesteps[:, :1].unsqueeze(0).repeat(self.n_samples, 1, 1)
            time_hat = time_hat.reshape(-1, 1)

            y_hat_t = self._model_predict(x_hat, mask_hat, time_hat)
            y_hat_t = y_hat_t.reshape(self.n_samples, batch_size, y_hat_t.shape[-1])

            p_y_t_expanded = p_y_t.unsqueeze(0).expand(self.n_samples, -1, -1)
            diff = torch.sum(
                torch.nn.KLDivLoss(reduction="none")(
                    torch.log(y_hat_t), p_y_t_expanded
                ),
                -1,
            )
            E_diff = torch.mean(diff, dim=0).detach().cpu().numpy()
            score[:, 0, i] = (
                2.0 / (1 + np.exp(-5 * E_diff)) - 1
            )  # Changed indexing order

        # Original attribution for t > 0
        for t in range(1, t_len):
            if self.config.last_timestep_only and t != t_len - 1:
                continue

            p_y_t = self._model_predict(
                x[:, : t + 1, :], mask[:, : t + 1, :], timesteps[:, : t + 1]
            )
            p_tm1 = self._model_predict(x[:, :t, :], mask[:, :t, :], timesteps[:, :t])

            for i in range(n_features):
                counterfactuals = self._generate_counterfactuals(
                    1, x[:, :t, :], x[:, t : t + 1, :]
                )  # Changed indexing order
                x_hat = x[:, : t + 1, :].clone().unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                x_hat = x_hat.reshape(self.n_samples * batch_size, t + 1, n_features)
                counterfactuals_reshaped = counterfactuals[i].reshape(
                    self.n_samples * batch_size, 1
                )
                x_hat[:, t, i] = counterfactuals_reshaped[
                    :, 0
                ]  # Changed indexing order

                mask_hat = None
                if mask is not None:
                    mask_hat = (
                        mask[:, : t + 1, :].unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                    )  # Changed indexing order
                    mask_hat[:, :, t, i] = 1  # Changed indexing order
                    mask_hat = mask_hat.reshape(
                        -1, t + 1, n_features
                    )  # Changed shape order

                time_hat = (
                    timesteps[:, : t + 1].unsqueeze(0).repeat(self.n_samples, 1, 1)
                )
                time_hat = time_hat.reshape(-1, t + 1)

                y_hat_t = self._model_predict(x_hat, mask_hat, time_hat)
                y_hat_t = y_hat_t.reshape(self.n_samples, batch_size, y_hat_t.shape[-1])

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

                score[:, t, i] = (
                    2.0 / (1 + np.exp(-5 * E_div)) - 1
                )  # Changed indexing order

        self.log.info("attribute done")
        return score

    def get_name(self) -> str:
        """Get the full name of the explainer including strategies."""
        base_name = self._get_base_name()

        # For compatibility, use the most common strategy as the main strategy
        strategy_counts = {"generator": 0, "carry_forward": 0, "zero": 0}
        for strategy in self.feature_strategies.values():
            strategy_counts[strategy] += 1

        main_strategy = max(strategy_counts.items(), key=lambda x: x[1])[0]
        return f"{base_name}_{main_strategy}"

    def _generate_counterfactuals(
        self, time_forward: int, x_in: torch.Tensor, x_current: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x_in: Input tensor of shape (batch_size, time_steps, features)
        Returns:
            Counterfactuals tensor of shape (features, n_samples, batch_size, time_forward)
        """
        batch_size, num_time, _ = x_in.shape
        counterfactuals = torch.zeros(
            (self.feature_size, self.n_samples, batch_size, time_forward),
            device=self.device,
        )

        # For t=0 or single timestep, use zero strategy
        if num_time <= 1:
            self.log.info("Using zero strategy for t=0 or single timestep")
            return counterfactuals

        # Generate generator-based counterfactuals
        generator_features = [
            f for f, s in self.feature_strategies.items() if s == "generator"
        ]
        if generator_features and self.generator is not None:
            self.log.info(f"x_in shape: {x_in.shape}")
            self.log.info(f"num_time: {num_time}")
            
            x_in_gen = x_in
            x_current_gen = x_current if x_current is not None else None
            
            self.log.info(f"x_in_gen shape: {x_in_gen.shape}")
            
            mu_z, std_z = self.generator.get_z_mu_std(x_in_gen)
            x_hat_t, _ = self.generator.forward_conditional_multisample_from_z_mu_std(
                x_in_gen, x_current_gen, generator_features, mu_z, std_z, self.n_samples
            )
            
            if x_hat_t is None:
                self.log.warning("x_hat_t is None! Falling back to carry_forward strategy")
                for f in generator_features:
                    self.feature_strategies[f] = "carry_forward"
            else:
                self.log.info(f"x_hat_t shape: {x_hat_t.shape}")
                if len(x_hat_t.shape) == 2:
                    x_hat_t = x_hat_t.unsqueeze(0).repeat(self.n_samples, 1, 1)
                    self.log.info(f"Reshaped x_hat_t shape: {x_hat_t.shape}")
                
                for f in generator_features:
                    try:
                        x_hat_feature = x_hat_t[:, :, f]
                        if x_hat_feature.shape != counterfactuals[f, :, :, 0].shape:
                            x_hat_feature = x_hat_feature.transpose(0, 1)
                        #     self.log.info(f"Transposed feature shape: {x_hat_feature.shape}")
                        counterfactuals[f, :, :, 0] = x_hat_feature
                        if time_forward > 1:
                            counterfactuals[f, :, :, 1:] = x_hat_feature.unsqueeze(-1).repeat(1, 1, time_forward-1)
                    except Exception as e:
                        self.log.error(f"Error assigning feature {f}: {str(e)}")
                        self.log.error(f"x_hat_t shape: {x_hat_t.shape}")
                        self.log.error(f"counterfactuals shape: {counterfactuals.shape}")
                        raise

        # Handle carry_forward and zero features
        last_observation = x_in[:, -1, :]
        is_timestep_zero = num_time == 1

        for f, strategy in self.feature_strategies.items():
            if strategy == "carry_forward" and not is_timestep_zero:
                counterfactuals[f, :, :, :] = (
                    last_observation[:, f]
                    .unsqueeze(0)
                    .unsqueeze(-1)
                    .repeat(self.n_samples, 1, time_forward)
                )

        return counterfactuals
