import numpy as np
import pandas as pd
import torch
from captum.attr import Lime
from captum._utils.models.linear_model import SkLearnLinearModel

from explainer.base import BaseExplainer, ExplainerConfig


class LIME(BaseExplainer):
    def _initialize_explainer(self) -> None:
        self.explainer = Lime(
            forward_func=lambda *args, **kwargs: self.base_model.single_model.predict(*args, **kwargs).unsqueeze(-1),
            interpretable_model=SkLearnLinearModel("linear_model.Ridge", alpha=1.0),
        )

    # def preprocess_tensor(self, x):
    #     x_reshaped = x.reshape(-1, x.shape[-1])
    #     x_np = x_reshaped.detach().cpu().numpy()

    #     df = pd.DataFrame(x_np)
    #     df_forward = df.ffill()
    #     df_backward = df_forward.bfill()

    #     x_cleaned = torch.tensor(df_backward.values, dtype=x.dtype)
    #     x_restored = x_cleaned.reshape(x.shape)
    #     return x_restored

    def attribute(self, input) -> np.ndarray:
        self.setup_attribution()

        x, mask = input[0], input[1]
        # x = self.preprocess_tensor(x).to(self.device)
        baseline = self.create_baseline(x)
        score = self.explainer.attribute(
            inputs=x,
            baselines=baseline,
            additional_forward_args=(mask,),
            show_progress=False,
        )

        self.cleanup_attribution()
        return score.detach().cpu().numpy()

    def _get_base_name(self) -> str:
        return "LIME"