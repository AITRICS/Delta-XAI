from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any

import numpy as np
import torch
from captum.attr import Attribution

from models.base import TorchModel
from models.generator import GeneratorTrainingResults
from utils.utils import resolve_device


class BaselineType(Enum):
    ZERO = "zero"
    TIME_DELTA = "time_delta"
    CARRY_FORWARD = "carry_forward"


@dataclass
class ExplainerConfig:
    device: Optional[str] = None
    n_samples: int = 50  # Default matches current usage in runner
    baseline_type: BaselineType = BaselineType.CARRY_FORWARD
    window_size: int = 48
    time_difference: int = 1
    additional_args: Dict[str, Any] = None


class BaseExplainer(abc.ABC):
    """
    A base class for explainer.
    """

    def __init__(self, config: ExplainerConfig):
        self.base_model: Optional[TorchModel] = None
        self.device = resolve_device(config.device)
        self.config = config
        self.explainer: Optional[Attribution] = None

    def create_baseline(self, x) -> torch.Tensor:
        if self.config.baseline_type == BaselineType.ZERO:
            baseline = torch.zeros_like(x)
        elif self.config.baseline_type == BaselineType.TIME_DELTA:
            time_delta = self.config.time_difference
            baseline = x.clone()
            baseline[:, :-time_delta, :] = x[:, :-time_delta, :]
            baseline[:, -time_delta:, :] = x[:, -time_delta - 1 : -1, :]
        else:
            baseline = x.clone()
            baseline[:, 1:, :] = x[:, :-1, :]
        return baseline

    def setup_attribution(self) -> None:
        """Common setup for attribution"""
        self.base_model.zero_grad()
        self.base_model.eval()
        self.orig_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        # assert self.base_model.num_states == 1, "TODO: Implement for > 1 class"

    def cleanup_attribution(self) -> None:
        """Common cleanup after attribution"""
        torch.backends.cudnn.enabled = self.orig_cudnn

    def set_model(self, model: TorchModel, set_eval: bool = True) -> None:
        """Set the model to explain"""
        self.base_model = model
        if set_eval:
            self.base_model.eval()
        self.base_model.to(self.device)
        self._initialize_explainer()

    @abc.abstractmethod
    def _initialize_explainer(self) -> None:
        """Initialize the specific explainer implementation"""

    @abc.abstractmethod
    def attribute(self, x) -> torch.Tensor:
        """Compute attributions"""

    @abc.abstractmethod
    def _get_base_name(self) -> str:
        """Return base name of the explainer"""

    def get_name(self) -> str:
        """Return the full name of the explainer, including baseline type"""
        base_name = self._get_base_name()
        baseline_suffix = (
            f"_{self.config.baseline_type.value}" if self.config.baseline_type else ""
        )
        return f"{base_name}{baseline_suffix}"

    def train_generators(
        self, train_loader, valid_loader, num_epochs=300
    ) -> GeneratorTrainingResults | None:
        """
        If the explainer or attribution method needs a generator, this will train the generator.

        Args:
            train_loader:
                The dataloader for training
            valid_loader:
                The dataloader for validation.
            num_epochs:
                The number of epochs.

        Returns:
            The training results for the generator, if applicable. This includes the
            training curves.

        """
        return None

    def test_generators(self, test_loader) -> float | None:
        """
        If the explainer or attribution method needs a generator, this will return the performance
        of the generator on the test set.

        Args:
            test_loader:
                The dataloader for testing.

        Returns:
            The test result (MSE) for the generator, if applicable.

        """
        return None

    def load_generators(self) -> None:
        """
        If the explainer or attribution method needs a generator, this will load the generator from
        the disk.
        """


class MockExplainer(BaseExplainer):
    """
    Class for mock explainer. The mock explainer returns all the attributes to 0.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)

    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, x) -> torch.Tensor:
        return torch.zeros_like(x)

    def _get_base_name(self) -> str:
        return "Mock"


class RandomExplainer(BaseExplainer):
    """
    Class for random explainer. The random explainer returns random attributes.
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)

    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, x) -> torch.Tensor:
        return torch.randn_like(x)

    def _get_base_name(self) -> str:
        return "Random"
