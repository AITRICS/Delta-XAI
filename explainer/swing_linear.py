import torch

from explainer.swing import SWING, MultiPathIG
from utils.utils import create_cur_and_prev_input


class SWING_linear(SWING):
    """SWING with linear IG paths (no temporal intermediate waypoints).

    Always uses carry_forward baselines and averages near+far attributions.
    """

    def _initialize_explainer(self) -> None:
        self.path_explainer = MultiPathIG(self.config)
        self.path_explainer.base_model = self.base_model.single_model
        self.swing_n_samples = self.config.additional_args['swing_n_samples']
        self.swing_td = self.config.additional_args['swing_td']

    def attribute(self, model_input) -> torch.Tensor:
        self.setup_attribution()

        feature, mask = model_input[0], model_input[1]
        current_feature, previous_feature = create_cur_and_prev_input(
            feature, self.base_model.window_size, self.base_model.td
        )
        current_mask, previous_mask = create_cur_and_prev_input(
            mask, self.base_model.window_size, self.base_model.td
        )

        _, far_baseline = create_cur_and_prev_input(
            feature, self.base_model.window_size, self.base_model.td + self.swing_td
        )
        _, near_baseline = create_cur_and_prev_input(
            feature, self.base_model.window_size, self.swing_td
        )

        predictions = self.base_model.predict(feature, mask)
        target_classes = predictions.argmax(dim=1)

        current_attr_far = self.path_explainer.attribute(
            (current_feature, current_mask),
            baselines=far_baseline,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples,
        )
        previous_attr_far = self.path_explainer.attribute(
            (previous_feature, previous_mask),
            baselines=far_baseline,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples,
        )
        current_attr_near = self.path_explainer.attribute(
            (current_feature, current_mask),
            baselines=near_baseline,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples,
        )
        previous_attr_near = self.path_explainer.attribute(
            (previous_feature, previous_mask),
            baselines=near_baseline,
            targets=target_classes,
            intermediate_points=None,
            n_samples=self.swing_n_samples,
        )

        window_size = self.base_model.window_size
        td = self.base_model.td
        swing_attribution = torch.zeros_like(feature)
        swing_attribution[:, -window_size:, :] += (current_attr_far + current_attr_near) / 2
        swing_attribution[:, -window_size - td:-td, :] -= (previous_attr_far + previous_attr_near) / 2

        self.cleanup_attribution()
        return swing_attribution

    def _get_base_name(self) -> str:
        return "SWING_linear"
