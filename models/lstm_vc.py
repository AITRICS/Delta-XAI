import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import TorchModel


class LSTMVC(TorchModel):
    def __init__(self, feature_size, num_timesteps, num_states, device):
        super().__init__(feature_size, num_states, 64, device)

        self.num_timesteps = num_timesteps

        self.lstm = nn.LSTM(feature_size, 10, 1, batch_first=True, bidirectional=True)

        self.input_att = nn.Linear(feature_size, feature_size)

        self.static = nn.Sequential(
            nn.Linear(feature_size + 1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.BatchNorm1d(16),
        )

        self.dynamic_reg = nn.Linear(10 * 2, feature_size)
        self.dynamic_att = nn.Linear(10 * 2, num_states)

        self.final_fc1 = nn.Linear(10 * 2 + 16, 64)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(64)
        self.final_fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.5)
        # Remove self.softmax as a class attribute

    def forward(
        self,
        x,
        age,
        timesteps=None,
        ignore_static=False,
        return_all=False,
    ):
        x = x.nan_to_num()
        if x.shape[1] < self.num_timesteps:  # x shape is B x T x F
            last_timestep = x[:, -1:, :]  # Get last timestep, keeping dims
            num_repeats = self.num_timesteps - x.shape[1]
            padding = last_timestep.repeat(1, num_repeats, 1)
            x = torch.cat([x, padding], dim=1)

        last_obs = x[:, -1]
        static = torch.cat(
            [age.unsqueeze(-1) if len(age.shape) == 1 else age, last_obs], -1
        )
        static_output = self.static(static)

        # Use F.softmax instead of nn.Softmax
        input_att = F.softmax(self.input_att(x), dim=-1)
        x = input_att * x
        dynamic, _ = self.lstm(x)
        dynamic_att = F.softmax(self.dynamic_att(dynamic).squeeze(), dim=-1)
        dynamic_output = torch.mean(dynamic * dynamic_att.unsqueeze(-1), 1)

        if ignore_static:
            static_output = torch.zeros_like(static_output)
        final_input = torch.cat([static_output, dynamic_output], -1)
        output = self.final_fc1(final_input)
        output = self.relu(output)
        output = self.bn(output)
        output = self.dropout(output)
        output = self.final_fc2(output)
        # return torch.sigmoid(output)
        return output

    def encoding(
        self,
        x,
        age,
        timesteps=None,
        ignore_static=False,
        return_all=False,
    ):
        last_obs = x[:, -1]
        static = torch.cat(
            [age.unsqueeze(-1) if len(age.shape) == 1 else age, last_obs], -1
        )
        static_output = self.static(static)

        # Use F.softmax instead of nn.Softmax
        input_att = F.softmax(self.input_att(x), dim=-1)
        x = input_att * x
        dynamic, _ = self.lstm(x)
        dynamic_att = F.softmax(self.dynamic_att(dynamic).squeeze(), dim=-1)
        dynamic_output = torch.mean(dynamic * dynamic_att.unsqueeze(-1), 1)

        if ignore_static:
            static_output = torch.zeros_like(static_output)
        final_input = torch.cat([static_output, dynamic_output], -1)
        return final_input
