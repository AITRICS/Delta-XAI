import numpy as np
import torch
from captum.attr import IntegratedGradients

from explainer.base import BaseExplainer


class HistIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = IntegratedGradients(self.base_model.single_model.predict)
        self.multi_path_explainer = MultiPathIG(self.config)
        self.multi_path_explainer.base_model = self.base_model

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        prev_x = x.clone()
        prev_x[:, self.base_model.td:, :] = x[:, :-self.base_model.td, :]
        prev_x[:, :self.base_model.td, :] = x[:, self.base_model.td, :].unsqueeze(1).repeat(1, self.base_model.td, 1)

        baseline = x.clone()
        baseline[:, self.base_model.td + 1:, :] = x[:, :-(self.base_model.td + 1), :]
        baseline[:, :self.base_model.td + 1, :] = x[:, self.base_model.td + 1, :].unsqueeze(1).repeat(1, self.base_model.td + 1, 1)

        intermediate_points = []
        for td in range(self.base_model.td, 0, -1):
            inter_x = x.clone()
            inter_x[:, td:, :] = x[:, td:, :]
            inter_x[:, :td, :] = x[:, td, :].unsqueeze(1).repeat(1, td, 1)
            intermediate_points.append(inter_x)
        intermediate_points = torch.stack(intermediate_points)

        score_now = self.multi_path_explainer._attribute_multi_path_integrated_gradients(x, baselines=baseline, additional_forward_args=(mask, None, False), intermediate_points=intermediate_points)
        # score_now = self.explainer.attribute(x, baselines=baseline, additional_forward_args=(mask,),) # n_steps=50)
        score_prev = self.explainer.attribute(prev_x, baselines=baseline, additional_forward_args=(mask,),) # n_steps=50)
        score = score_now - score_prev

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "HistIG"


class MultiPathIG(BaseExplainer):
    def _initialize_explainer(self) -> None:
        """No separate explainer initialization needed for Multi-Path Integrated Gradients"""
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
            # Get intermediate points if provided (optional)
            intermediate_points = self.config.additional_args.get("intermediate_points", None)
        else:
            intermediate_points = None

        # Get prediction class indices if not provided
        targets = None
        score = self._attribute_multi_path_integrated_gradients(
            inputs=x,
            baselines=baseline,
            targets=targets,
            additional_forward_args=(mask, None, False),
            n_samples=n_samples,
            intermediate_points=intermediate_points,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _attribute_multi_path_integrated_gradients(
        self,
        inputs: torch.Tensor,  # [B, T, D]
        baselines: torch.Tensor,  # [B, T, D]
        targets: torch.Tensor = None,  # [B]
        additional_forward_args=None,
        n_samples: int = 50,
        intermediate_points: torch.Tensor = None,  # [P, B, T, D] where P is the number of intermediate points
    ):
        """
        Implements Multi-Path Integrated Gradients attribution method with arbitrary intermediate points.
        
        Steps:
        1) Create path segments using intermediate points if provided
        2) For each path segment:
           a) Interpolate between segment start and end using n_samples alpha steps
           b) Compute gradients at each interpolated point
           c) Approximate the integral for this segment using the trapezoidal rule
        3) Sum attributions across all path segments
        
        Args:
            inputs: Input tensor of shape [B, T, D]
            baselines: Baseline tensor of shape [B, T, D]
            targets: Target classes for attribution, shape [B]
            additional_forward_args: Additional arguments for forward pass (mask, timesteps, return_all)
            n_samples: Number of samples for each path segment
            intermediate_points: Optional tensor of intermediate points along the path, shape [P, B, T, D]
            
        Returns:
            Attribution scores of shape [B, T, D]
        """
        if inputs.shape != baselines.shape:
            raise ValueError("Inputs and baselines must have the same shape.")

        B, T, D = inputs.shape
        device = inputs.device

        mask, timesteps, return_all = additional_forward_args

        # If no intermediate points provided, use standard IG (baseline → input)
        if intermediate_points is None:
            path_points = [baselines, inputs]
        else:
            # Ensure intermediate_points is on the correct device
            intermediate_points = intermediate_points.to(device)
            
            # Create full path: baseline → intermediate points → input
            path_points = [baselines]
            path_points.extend([intermediate_points[i] for i in range(intermediate_points.shape[0])])
            path_points.append(inputs)

        # Total number of path segments
        num_segments = len(path_points) - 1
        
        # Initialize total attributions
        total_attributions = torch.zeros_like(inputs)
        
        # Process each path segment
        for i in range(num_segments):
            start_points = path_points[i]
            end_points = path_points[i + 1]
            
            # Generate interpolation steps for this segment
            alphas = torch.linspace(0, 1, n_samples, device=device)
            
            # Compute segment attributions
            segment_gradients = []
            
            for alpha in alphas:
                # Interpolate between segment start and end points
                interpolated_inputs = start_points + alpha * (end_points - start_points)
                interpolated_inputs = interpolated_inputs.detach().requires_grad_(True)
                
                # Forward pass
                predictions = self.base_model.predict(
                    interpolated_inputs,
                    mask=mask if mask is not None else None,
                    timesteps=timesteps if timesteps is not None else None,
                )
                
                if predictions.dim() == 1:
                    predictions = predictions.unsqueeze(-1)
                    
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
                    # This creates a fresh tensor with gradients enabled that maintains the computation graph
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
                
                segment_gradients.append(gradients)
                
            # Stack segment gradients
            segment_gradients = torch.stack(segment_gradients)  # [n_samples, B, T, D]
            
            # Approximate the integral using the trapezoidal rule
            # First and last terms get weight 1/2, middle terms get weight 1
            weights = torch.ones(n_samples, device=device)
            weights[0] = weights[-1] = 0.5
            
            # Compute average gradients along the segment
            avg_gradients = torch.sum(weights.view(-1, 1, 1, 1) * segment_gradients, dim=0) / (n_samples - 1)
            
            # Multiply by the difference between segment end and start points
            segment_attributions = avg_gradients * (end_points - start_points)
            
            # Add to total attributions
            total_attributions += segment_attributions
        
        return total_attributions
            
    def _get_base_name(self) -> str:
        return "MultiPathIG"