import torch
import torch.nn as nn

from models.base import TorchModel


class ConvClassifier(TorchModel):
    def __init__(self, feature_size, num_states, hidden_size, kernel_size, device):
        super().__init__(feature_size, num_states, hidden_size, device)

        if kernel_size % 2 != 0:
            raise Exception("Odd kernel size")
        padding = kernel_size // 2

        # Input to torch Conv
        self.regressor = nn.Sequential(
            torch.nn.Conv1d(
                in_channels=feature_size,
                out_channels=self.hidden_size,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode="replicate",
            ),
            torch.nn.ReLU(),
            torch.nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode="replicate",
            ),
            torch.nn.ReLU(),
            torch.nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode="replicate",
            ),
            torch.nn.ReLU(),
            torch.nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.num_states,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode="replicate",
            ),
        )

    def forward(self, input, mask=None, timesteps=None, return_all=True):
        """
        Specify the forward function for this torch.nn.Module. The forward function should not
        include the activation function at the end. i.e. the output should be in logit space.

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the output of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_states, num_times) if return_all is True. Otherwise,
            a tensor of shape (num_samples, num_states) is returned.
        """
        num_samples, _, num_times = input.shape
        self.regressor.to(self.device)
        input = input.to(self.device)
        regressor = self.regressor(input)
        if return_all:
            return regressor[:, :, -num_times:]  # (num_samples, nstate, num_times)
        else:
            return regressor[:, :, -1]  # (num_samples, nstate)
