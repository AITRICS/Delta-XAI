from __future__ import annotations

import logging
import pathlib

import numpy as np
import torch

from winit.explainer.explainers import BaseExplainer
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.explainer.generator.jointgenerator import JointFeatureGenerator
from winit.config import FEATURE_MAP, NORMAL_VALUE


class FITExplainer(BaseExplainer):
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
        counterfactual_strategy: str = "carry_forward",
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
        config = type('Config', (), {'device': device})()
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
            "carry_forward" if path is None and counterfactual_strategy == "generator"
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

    def _model_predict(self, x, mask=None, timesteps=None, static=None):
        """
        Run predict on base model. If the output is binary, i.e. num_class = 1, we will make it
        into a probability distribution by append (p, 1-p) to it.
        """
        # Expand static to match batch size if needed
        if static is not None:
            batch_size = x.shape[0]
            if len(static.shape) == 1:  # If static is 1D
                static = static[0].repeat(batch_size)  # Take first value and repeat
            else:  # If static is already batched
                static = static[0].repeat(batch_size)  # Take first value and repeat

        p = self.base_model.predict(
            x, 
            mask, 
            None,
            static,  # Use static as age
            timesteps=timesteps,
            return_all=False
        )
        if self.base_model.num_states == 1:
            prob_distribution = torch.cat((1 - p, p), dim=1)
            return prob_distribution
        return p

    def _init_generators(self):
        """Initialize generators if using generator strategy."""
        # Only initialize if any feature uses generator strategy
        if "generator" not in self.feature_strategies.values():
            return

        if self.path is None:
            self.log.warning("Path not provided for generator strategy. Falling back to carry_forward.")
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

    def attribute(self, x, mask=None, delta=None, static=None):
        """
        Args:
            x: Input tensor
            mask: Optional mask tensor
            delta: Optional delta tensor (unused)
            static: Optional static tensor (unused)
        """
        if self.generator is not None:
            self.generator.eval()
            self.generator.to(self.device)

        x = x.to(self.device)
        batch_size, n_features, t_len = x.shape
        timesteps = (
            torch.linspace(0, 1, t_len, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )

        score = np.zeros(list(x.shape))
        
        # Handle t=0 using appropriate imputation strategy
        p_y_t = self._model_predict(
            x[:, :, :1],
            mask[:, :, :1] if mask is not None else None,
            timesteps[:, :1],
            static=static
        )
        
        for i in range(n_features):
            # Create baseline for t=0 using counterfactuals
            counterfactuals = self._generate_counterfactuals(1, x[:, :, :1], None)
            x_hat = x[:, :, :1].clone().unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
            x_hat = x_hat.reshape(self.n_samples * batch_size, n_features, 1)
            counterfactuals_reshaped = counterfactuals[i].reshape(self.n_samples * batch_size, 1)
            x_hat[:, i, 0] = counterfactuals_reshaped[:, 0]
            
            mask_hat = None
            if mask is not None:
                mask_hat = mask[:, :, :1].unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                mask_hat[:, :, i, 0] = 1
                mask_hat = mask_hat.reshape(-1, n_features, 1)
            
            time_hat = timesteps[:, :1].unsqueeze(0).repeat(self.n_samples, 1, 1)
            time_hat = time_hat.reshape(-1, 1)
            
            y_hat_t = self._model_predict(
                x_hat,
                mask_hat,
                time_hat,
                static=static
            )
            y_hat_t = y_hat_t.reshape(self.n_samples, batch_size, y_hat_t.shape[-1])
            
            p_y_t_expanded = p_y_t.unsqueeze(0).expand(self.n_samples, -1, -1)
            diff = torch.sum(
                torch.nn.KLDivLoss(reduction="none")(
                    torch.log(y_hat_t), p_y_t_expanded
                ),
                -1,
            )
            E_diff = torch.mean(diff, dim=0).detach().cpu().numpy()
            score[:, i, 0] = 2.0 / (1 + np.exp(-5 * E_diff)) - 1

        # Original attribution for t > 0
        for t in range(1, t_len):
            p_y_t = self._model_predict(
                x[:, :, : t + 1],
                mask[:, :, : t + 1] if mask is not None else None,
                timesteps[:, : t + 1],
                static=static
            )
            p_tm1 = self._model_predict(
                x[:, :, :t],
                mask[:, :, :t] if mask is not None else None,
                timesteps[:, :t],
                static=static
            )

            for i in range(n_features):
                counterfactuals = self._generate_counterfactuals(1, x[:, :, :t], x[:, :, t:t+1])
                x_hat = x[:, :, : t + 1].clone().unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                x_hat = x_hat.reshape(self.n_samples * batch_size, n_features, t + 1)
                counterfactuals_reshaped = counterfactuals[i].reshape(self.n_samples * batch_size, 1)
                x_hat[:, i, t] = counterfactuals_reshaped[:, 0]

                mask_hat = None
                if mask is not None:
                    mask_hat = mask[:, :, : t + 1].unsqueeze(0).repeat(self.n_samples, 1, 1, 1)
                    mask_hat[:, :, i, t] = 1
                    mask_hat = mask_hat.reshape(-1, n_features, t + 1)

                time_hat = timesteps[:, : t + 1].unsqueeze(0).repeat(self.n_samples, 1, 1)
                time_hat = time_hat.reshape(-1, t + 1)

                y_hat_t = self._model_predict(x_hat, mask_hat, time_hat, static=static)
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

                score[:, i, t] = 2.0 / (1 + np.exp(-5 * E_div)) - 1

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
        self, 
        time_forward: int, 
        x_in: torch.Tensor, 
        x_current: torch.Tensor = None
    ) -> torch.Tensor:
        """Generate counterfactuals using different strategies for different features."""
        batch_size, _, num_time = x_in.shape
        counterfactuals = torch.zeros(
            (self.feature_size, self.n_samples, batch_size, time_forward),
            device=self.device,
        )

        # Generate generator-based counterfactuals for all features that need it
        generator_features = [f for f, s in self.feature_strategies.items() if s == "generator"]
        if generator_features and self.generator is not None:
            mu_z, std_z = self.generator.get_z_mu_std(x_in)
            x_hat_t, _ = self.generator.forward_conditional_multisample_from_z_mu_std(
                x_in, x_current, generator_features, mu_z, std_z, self.n_samples
            )
            for f in generator_features:
                counterfactuals[f, :, :, :] = x_hat_t[:, :, f, :]

        # Handle carry_forward and zero features
        last_observation = x_in[:, :, -1]
        is_timestep_zero = num_time == 1
        
        # Create reverse mapping from index to feature name
        index_to_feature = {idx: name for name, idx in FEATURE_MAP.items()}
        
        for f, strategy in self.feature_strategies.items():
            if strategy == "carry_forward":
                if is_timestep_zero:
                    # Get feature name and its normal value
                    feature_name = index_to_feature.get(f)
                    if feature_name in NORMAL_VALUE:
                        normal_value = NORMAL_VALUE[feature_name]
                        counterfactuals[f, :, :, :] = torch.full_like(
                            counterfactuals[f, :, :, :], 
                            normal_value, 
                            device=self.device
                        )
                    else:
                        # Fallback to zero if feature not found
                        counterfactuals[f, :, :, :] = 0
                else:
                    counterfactuals[f, :, :, :] = last_observation[:, f].unsqueeze(0).unsqueeze(-1).repeat(
                        self.n_samples, 1, time_forward
                    )
            elif strategy == "zero":
                counterfactuals[f, :, :, :] = 0

        return counterfactuals
