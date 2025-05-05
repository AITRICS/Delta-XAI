import numpy as np
import torch
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


class IG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        # self.explainer = IntegratedGradients(self.base_model.predict)
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        baseline = self.create_baseline(x)

        score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,)) # n_steps=50)
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,),) # n_steps=50)
        score = score_now - score_prev

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "IG"


class NaiveIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        """No separate explainer initialization needed for Naive Integrated Gradients"""
        pass

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        x = x.to(self.device)
        baseline = self.create_baseline(x)

        # Default parameters from config or use defaults
        n_samples = self.config.n_samples if hasattr(self.config, 'n_samples') else 50

        # Get additional parameters from config if available
        if hasattr(self.config, 'additional_args') and self.config.additional_args:
            n_samples = self.config.additional_args.get("n_samples", n_samples)

        # Get prediction class indices if not provided
        targets = None
        score = self._attribute_naive_integrated_gradients(
            inputs=x,
            baselines=baseline,
            targets=targets,
            additional_forward_args=(mask, None, False),
            n_samples=n_samples,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _attribute_naive_integrated_gradients(
        self,
        inputs: torch.Tensor,  # [B, T, D]
        baselines: torch.Tensor,  # [B, T, D]
        targets: torch.Tensor = None,  # [B]
        additional_forward_args=None,
        n_samples: int = 50,
    ):
        """
        Implements Naive Integrated Gradients attribution method.
        
        This method computes attributions along a straight-line path from the baseline
        to the input, without any intermediate points.
        
        Steps:
        1) Interpolate between baseline and input using n_samples alpha steps
        2) Compute gradients at each interpolated point
        3) Approximate the integral using the trapezoidal rule
        
        Args:
            inputs: Input tensor of shape [B, T, D]
            baselines: Baseline tensor of shape [B, T, D]
            targets: Target classes for attribution, shape [B]
            additional_forward_args: Additional arguments for forward pass (mask, timesteps, return_all)
            n_samples: Number of samples for path integration
            
        Returns:
            Attribution scores of shape [B, T, D]
        """
        if inputs.shape != baselines.shape:
            raise ValueError("Inputs and baselines must have the same shape.")

        B, T, D = inputs.shape
        device = inputs.device

        mask, timesteps, return_all = additional_forward_args

        # Generate interpolation steps (naive IG uses a single straight path)
        alphas = torch.linspace(0, 1, n_samples, device=device)
        
        # Initialize gradients storage
        all_gradients = []
        
        for alpha in alphas:
            # Interpolate between baseline and input
            interpolated_inputs = baselines + alpha * (inputs - baselines)
            interpolated_inputs = interpolated_inputs.detach().requires_grad_(True)
            
            # Forward pass
            predictions = self.base_model.predict(
                interpolated_inputs,
                mask=mask if mask is not None else None,
                timesteps=timesteps if timesteps is not None else None,
            )
            
            if predictions.dim() == 1:
                predictions = predictions.unsqueeze(-1)
                
            # Use targets if provided, otherwise use predicted class
            if targets is None:
                targets = predictions.argmax(dim=1)
                
            gathered = predictions.gather(
                dim=1, index=targets.unsqueeze(1)
            ).squeeze(1)
            
            # Zero out previous gradients
            if interpolated_inputs.grad is not None:
                interpolated_inputs.grad.zero_()
            
            # Check if gradients can flow
            try:
                gradients = torch.autograd.grad(
                    outputs=torch.sum(gathered),
                    inputs=interpolated_inputs,
                    create_graph=False,
                    retain_graph=False,
                )[0]
            except RuntimeError:
                # If gradient computation fails, try to detach-clone-requires_grad the input
                interpolated_inputs_fresh = interpolated_inputs.detach().clone().requires_grad_(True)
                
                # Recompute the forward pass
                predictions = self.base_model.predict(
                    interpolated_inputs_fresh,
                    mask=mask if mask is not None else None,
                    timesteps=timesteps if timesteps is not None else None,
                )
                
                if predictions.dim() == 1:
                    predictions = predictions.unsqueeze(-1)
                    
                # Regather predictions
                if targets is None:
                    targets = predictions.argmax(dim=1)
                gathered = predictions.gather(
                    dim=1, index=targets.unsqueeze(1)
                ).squeeze(1)
                
                # Try gradient computation again
                gradients = torch.autograd.grad(
                    outputs=torch.sum(gathered),
                    inputs=interpolated_inputs_fresh,
                    create_graph=False,
                    retain_graph=False,
                )[0]
            
            all_gradients.append(gradients)
        
        # Stack all gradients
        all_gradients = torch.stack(all_gradients)  # [n_samples, B, T, D]
        
        # Approximate the integral using the trapezoidal rule
        # First and last terms get weight 1/2, middle terms get weight 1
        weights = torch.ones(n_samples, device=device)
        weights[0] = weights[-1] = 0.5
        
        # Compute average gradients
        avg_gradients = torch.sum(weights.view(-1, 1, 1, 1) * all_gradients, dim=0) / (n_samples - 1)
        
        # Multiply by the difference between input and baseline
        attributions = avg_gradients * (inputs - baselines)
        
        return attributions
    
    def _get_base_name(self) -> str:
        return "NaiveIG"