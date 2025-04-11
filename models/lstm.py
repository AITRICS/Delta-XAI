import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTM(nn.Module):
    def __init__(self, num_inputs, num_classes):
        super(LSTM, self).__init__()

        self.lstm = nn.LSTM(num_inputs, 10, 1, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(20, 64)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()
        self.num_states = num_classes

    def forward(
        self,
        x,
        mask=None,
        timestep=None,
        static=None,
        timesteps=None,
        ignore_static=False,
        return_all=False,
        predict_mode=False,
    ):
        h, _ = self.lstm(x)
        h = torch.mean(h, 1)
        output = self.fc1(h)
        output = self.relu(output)
        output = self.bn(output)
        output = self.dropout(output)
        output = self.fc2(output)
        if predict_mode:
            output = self.sigmoid(output)
        return output

    def predict(
        self,
        x,
        mask=None,
        static=None,
        timesteps=None,
        ignore_static=False,
        return_all=False,
    ):
        return self.forward(
            x,
            mask,
            static,
            timesteps,
            ignore_static,
            return_all,
            predict_mode=True,
        )
