import numpy as np
import pandas as pd
import torch
from captum.attr import Lime

from explainer.base import BaseExplainer, ExplainerConfig


class LIME(BaseExplainer):
    """
    The explainer for LIME (Local Interpretable Model-agnostic Explanations).
    Uses Captum's implementation with a linear interpretable model.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.explainer = None

    def _initialize_explainer(self) -> None:
        from captum._utils.models.linear_model import SkLearnLinearModel

        # Wrap the model to ensure output is in the expected format for LIME
        def wrapper_fn(*args, **kwargs):
            output = self.base_model.predict(*args, **kwargs)
            # Add an extra dimension to match Captum's expectations
            return output.unsqueeze(-1)

        self.explainer = Lime(
            forward_func=wrapper_fn,
            interpretable_model=SkLearnLinearModel("linear_model.Ridge", alpha=1.0),
        )

    def preprocess_tensor(self, x):
        """
        Reshape tensor and handle NaN values with forward and backward fill

        Args:
            x (torch.Tensor): Input tensor of shape [batch, time, features]
            device (torch.device): Target device

        Returns:
            torch.Tensor: Cleaned and reshaped tensor
        """
        # Reshape to 2D: [batch * time, features]
        x_reshaped = x.reshape(-1, x.shape[-1])
        x_np = x_reshaped.detach().cpu().numpy()

        df = pd.DataFrame(x_np)
        df_forward = df.ffill()
        df_backward = df_forward.bfill()

        x_cleaned = torch.tensor(df_backward.values, dtype=x.dtype)
        x_restored = x_cleaned.reshape(x.shape)
        return x_restored

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        x = self.preprocess_tensor(x).to(self.device)
        baseline = self.create_baseline(x)
        score = self.explainer.attribute(
            inputs=x,
            baselines=baseline,
            additional_forward_args=(mask,),
            # n_samples=self.config.n_samples,
            # perturbations_per_eval=1,
            show_progress=False,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "LIME"