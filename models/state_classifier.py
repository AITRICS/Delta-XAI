import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import TorchModel


class StateClassifier(TorchModel):
    def __init__(
        self,
        feature_size,
        num_states,
        hidden_size,
        device,
        rnn="GRU",
        num_layers=None,
        dropout=0.5,
    ):
        super().__init__(feature_size, num_states, hidden_size, device)
        self.rnn_type = "GRU" if rnn is None else rnn
        self.num_layers = 1 if num_layers is None else num_layers
        self.regres_in_size = self.hidden_size

        if self.rnn_type == "GRU":
            self.rnn = nn.GRU(
                feature_size, self.hidden_size, num_layers=self.num_layers
            ).to(self.device)
        else:
            self.rnn = nn.LSTM(
                feature_size, self.hidden_size, num_layers=self.num_layers
            ).to(self.device)

        self.encoded_hidden_size = self.regres_in_size

        self.regressor = nn.Sequential(
            nn.BatchNorm1d(num_features=self.regres_in_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.regres_in_size, self.num_states),
        )

    def forward(
        self, input, mask=None, timesteps=None, return_all=False, past_state=None
    ):
        _, _, num_times = input.shape
        input = input.permute(1, 0, 2).to(self.device)
        self.rnn.to(self.device)
        self.regressor.to(self.device)
        if past_state is None:
            past_state = torch.zeros(
                [self.num_layers, input.shape[1], self.hidden_size]
            ).to(self.device)
        if self.rnn_type == "GRU":
            all_encodings, encoding = self.rnn(input, past_state)
        else:
            all_encodings, (encoding, cell_state) = self.rnn(
                input, (past_state, past_state)
            )
        if return_all:
            all_encodings = all_encodings.permute(1, 0, 2)
            all_outputs = []
            for t in range(num_times):
                output = self.regressor(all_encodings[:, t, :])
                all_outputs.append(output)
            return torch.stack(all_outputs, dim=2)
        else:
            encoding = encoding[-1]
            output = self.regressor(encoding)
            return output

    def encoding(
        self, input, mask=None, timesteps=None, return_all=False, past_state=None
    ):
        input = input.permute(1, 0, 2).to(self.device)
        self.rnn.to(self.device)
        if past_state is None:
            past_state = torch.zeros(
                [self.num_layers, input.shape[1], self.hidden_size]
            ).to(self.device)
        if self.rnn_type == "GRU":
            all_encodings, encoding = self.rnn(input, past_state)
        else:
            all_encodings, (encoding, cell_state) = self.rnn(
                input, (past_state, past_state)
            )
        if return_all:
            all_encodings = all_encodings.permute(1, 0, 2)
            return all_encodings
        else:
            encoding = encoding[-1]
            return encoding
