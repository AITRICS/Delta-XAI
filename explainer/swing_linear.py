from explainer.swing import SWING


class SWING_linear(SWING):
    """SWING with linear (no intermediate waypoints) integration path."""

    def _initialize_explainer(self) -> None:
        super()._initialize_explainer()
        self.swing_path = "linear"

    def _get_base_name(self) -> str:
        return "SWING_linear"
