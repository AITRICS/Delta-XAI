import math
import abc

import pdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchModel(nn.Module, abc.ABC):
    """
    Class extends torch.nn.Module. Mainly for user to specify the forward with a ``return_all``
    option. The model is supposed to accept inputs of shape (num_samples, num_features, num_times).
    If return_all is True, the output should be of shape (num_samples, num_states, num_times).
    Otherwise, the output should be of shape (num_samples, num_states)
    """

    def __init__(self, feature_size, num_states, hidden_size, device):
        """
        Constructor

        Args:
            feature_size:
               The number of features the model is accepting.
            num_states:
               The number of output nodes.
            hidden_size:
               The hidden size of the model
            device:
               The torch device the model is on.
        """
        super().__init__()
        self.feature_size = feature_size
        self.num_states = num_states
        self.hidden_size = hidden_size
        if self.num_states > 1:
            activation = torch.nn.Softmax(dim=1)
        else:
            activation = torch.nn.Sigmoid()
        self.activation = activation
        self.device = device

    @abc.abstractmethod
    def forward(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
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

    @abc.abstractmethod
    def encoding(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
        """
        Only get encoding of time series. (Different for each model without CNN)

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the hidden state of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_times, hidden_size) if return_all is True. Otherwise,
            a tensor of shape (num_samples, hidden_size) is returned.
        """

    def predict(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
        """
        Apply the activation after the forward function.

            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the output of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_states, num_times) if return_all is True. Otherwise,
            a tensor of shape (num_samples, num_states) is returned.
        """
        # import pdb; pdb.set_trace()
        return self.activation(
            self.forward(input, mask, static, delta, timesteps, return_all)
        )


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

        # Input to torch LSTM should be of size (num_times, num_samples, num_features)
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
        """
        Specify the forward function for this torch.nn.Module. The forward function should not
        include the activation function at the end. i.e. the output should be in logit space.

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the output of the model only at the last timestep.
            past_state:
                The past state for the rnn. Shape = (num_layers, num_samples, hidden_size).
                Default to be None which will set this to zero.

        Returns:
            A tensor of shape (num_samples, num_states, num_times) if return_all is True. Otherwise,
            a tensor of shape (num_samples, num_states) is returned.
        """

        num_samples, num_features, num_times = input.shape
        input = input.permute(1, 0, 2).to(self.device)
        # input.shape (num_times, num_samples, num_features)
        self.rnn.to(self.device)
        self.regressor.to(self.device)
        if past_state is None:
            #  Size of hidden states: (num_layers, num_samples, hidden_size)
            past_state = torch.zeros(
                [self.num_layers, input.shape[1], self.hidden_size]
            ).to(self.device)
        if self.rnn_type == "GRU":
            all_encodings, encoding = self.rnn(input, past_state)
            # all_encodings.shape = (num_times, num_samples, num_hidden)
            # encoding.shape = (num_layers, num_samples, num_hidden)
        else:
            all_encodings, (encoding, state) = self.rnn(input, (past_state, past_state))

        if return_all:
            reshaped_encodings = all_encodings.view(
                all_encodings.shape[1] * all_encodings.shape[0], -1
            )
            # shape = (num_times * num_samples, num_hidden)
            return torch.t(
                self.regressor(reshaped_encodings).view(all_encodings.shape[0], -1)
            ).reshape(num_samples, self.num_states, num_times)
            # (num_samples, n_state, num_times)
        else:
            encoding = encoding[-1, :, :]  # encoding.shape (num_samples, num_hidden)
            return self.regressor(encoding)  # (num_samples, num_states)

    def encoding(
        self, input, mask=None, timesteps=None, return_all=True, past_state=None
    ):
        """
        Only get encoding of time series. (Different for each model without CNN)

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the hidden state of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_times, hidden_size) if return_all is True. Otherwise,
            a tensor of shape (num_samples, hidden_size) is returned.
        """
        num_samples, num_features, num_times = input.shape
        input = input.permute(1, 0, 2).to(self.device)
        # input.shape (num_times, num_samples, num_features)
        self.rnn.to(self.device)
        self.regressor.to(self.device)
        if past_state is None:
            #  Size of hidden states: (num_layers, num_samples, hidden_size)
            past_state = torch.zeros(
                [self.num_layers, input.shape[1], self.hidden_size]
            ).to(self.device)
        if self.rnn_type == "GRU":
            all_encodings, encoding = self.rnn(input, past_state)
            # all_encodings.shape = (num_times, num_samples, num_hidden)
            # encoding.shape = (num_layers, num_samples, num_hidden)
        else:
            all_encodings, (encoding, state) = self.rnn(input, (past_state, past_state))

        if return_all:
            encoding = all_encodings.permute(
                1, 0, 2
            )  # (num_samples, num_times, hidden_size)
            return encoding
        else:
            encoding = encoding[-1, :, :]  # encoding.shape (num_samples, num_hidden)
            return encoding


class multiTimeAttention(nn.Module):
    def __init__(self, feature_size, nhidden=16, embed_time=16, num_heads=1):
        super().__init__()

        assert embed_time % num_heads == 0
        self.embed_time = embed_time
        self.embed_time_k = embed_time // num_heads
        self.h = num_heads
        self.dim = feature_size
        self.nhidden = nhidden

        # Query and Key transformations with LayerNorm
        self.linears = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_time, embed_time), nn.LayerNorm(embed_time)
                ),
                nn.Sequential(
                    nn.Linear(embed_time, embed_time), nn.LayerNorm(embed_time)
                ),
                nn.Sequential(
                    nn.Linear(feature_size * num_heads, nhidden), nn.LayerNorm(nhidden)
                ),
            ]
        )

        # Add LayerNorm for attention outputs
        self.attention_norm = nn.LayerNorm(feature_size * num_heads)

    def attention(self, query, key, value, mask=None, dropout=None):
        "Compute 'Scaled Dot Product Attention'"
        dim = value.size(-1)
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        scores = scores.unsqueeze(-1).repeat_interleave(dim, dim=-1)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-3) == 0, -1e9)

        p_attn = F.softmax(scores, dim=-2)
        if dropout is not None:
            p_attn = dropout(p_attn)

        attended_values = torch.sum(p_attn * value.unsqueeze(-3), -2)
        return attended_values, p_attn

    def forward(self, query, key, value, mask=None, dropout=None):
        batch, seq_len, dim = value.size()
        if mask is not None:
            mask = mask.unsqueeze(1)
        value = value.unsqueeze(1)

        # Transform and normalize query and key
        query, key = [
            l(x).view(x.size(0), -1, self.h, self.embed_time_k).transpose(1, 2)
            for l, x in zip(self.linears[:2], (query, key))
        ]

        # Apply attention
        x, _ = self.attention(query, key, value, mask, dropout)

        # Reshape and normalize attention output
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.h * dim)
        x = self.attention_norm(x)

        # Final linear transformation and normalization
        return self.linears[-1](x)


class mTAND(TorchModel):
    def __init__(
        self,
        feature_size,
        num_timesteps,
        num_states,
        device,
        nhidden=128,  # Increased hidden size
        embed_time=128,  # Increased embedding size
        num_heads=1,  # Increased number of heads
        freq=10,
    ):
        super().__init__(feature_size, num_states, nhidden, device)

        self.feature_size = feature_size
        self.num_timesteps = num_timesteps
        self.output_dim = num_states
        self.device = device

        self.freq = freq
        self.embed_time = embed_time
        self.nhidden = nhidden

        self.encoded_hidden_size = nhidden

        # Enhanced attention with layer norm and dropout
        self.att = multiTimeAttention(
            2 * self.feature_size, nhidden, embed_time, num_heads
        )
        self.enc = nn.GRU(nhidden, nhidden)
        self.classifier = nn.Sequential(
            nn.Linear(nhidden, nhidden),
            nn.ReLU(),
            nn.Linear(nhidden, nhidden),
            nn.ReLU(),
            nn.Linear(nhidden, self.output_dim),
        )
        self.periodic = nn.Linear(1, embed_time - 1)
        self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, tt):
        tt = tt.unsqueeze(-1)
        out2 = torch.sin(self.periodic(tt))
        out1 = self.linear(tt)
        return torch.cat([out1, out2], -1)

    def forward(self, input, mask, timesteps=None, return_all=False):
        if timesteps is None:
            timesteps = (
                torch.linspace(0, 1, input.shape[1])
                .unsqueeze(0)
                .repeat(input.size(0), 1)
                .to(input.device)
            )
        timesteps = timesteps.unsqueeze(-1)

        input = input * (mask > 0).float()  # Zeroize masked values

        x = torch.cat((input, mask), 2)
        mask = x[:, :, self.feature_size :]
        mask = torch.cat((mask, mask), 2)

        key = self.learn_time_embedding(timesteps)
        query = self.learn_time_embedding(timesteps)

        out = self.att(query, key, x, mask)
        out = out.permute(1, 0, 2)
        if return_all:
            out, _ = self.enc(out)
            out = out.permute(1, 0, 2)
        else:
            _, out = self.enc(out)
            out = out.squeeze(0)
        out = self.classifier(out)
        return out

    def encoding(
        self, x, mask, age, timesteps=None, ignore_static=False, return_all=True
    ):
        if timesteps is None:
            timesteps = (
                torch.linspace(0, 1, x.shape[1])
                .unsqueeze(0)
                .repeat(x.size(0), 1)
                .to(x.device)
            )
        timesteps = timesteps.unsqueeze(-1)

        input = x * (mask > 0).float()  # Zeroize masked values

        x = torch.cat((input, mask), 2)
        mask = x[:, :, self.feature_size :]
        mask = torch.cat((mask, mask), 2)

        key = self.learn_time_embedding(timesteps)
        query = self.learn_time_embedding(timesteps)

        out = self.att(query, key, x, mask)
        out = out.permute(1, 0, 2)
        if return_all:
            out, _ = self.enc(out)
            return out.permute(1, 0, 2)
        else:
            _, out = self.enc(out)
            out = out.squeeze(0)
            return out


class PositionalEncoding(nn.Module):
    def __init__(self, max_time=20000, n_dim=10):
        super().__init__()
        self.max_time = max_time
        self.n_dim = n_dim
        self._num_timescales = self.n_dim // 2

        # Initialize timescales
        timescales = self.max_time ** torch.linspace(0, 1, self._num_timescales)
        self.register_buffer("timescales", timescales)

    def forward(self, times):
        scaled_time = times / self.timescales[None, None, :]
        signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        return signal


class SetAttentionLayer(nn.Module):
    def __init__(
        self,
        input_dim,
        n_layers=2,
        width=128,
        latent_width=128,
        dot_prod_dim=64,
        n_heads=4,
        attn_dropout=0.3,
    ):
        super().__init__()
        self.width = width
        self.dot_prod_dim = dot_prod_dim
        self.attn_dropout = attn_dropout
        self.n_heads = n_heads

        # Build psi network
        psi_layers = []
        curr_width = input_dim
        for _ in range(n_layers):
            psi_layers.extend(
                [nn.Linear(curr_width, width), nn.ReLU(), nn.LayerNorm(width)]
            )
            curr_width = width
        psi_layers.extend(
            [nn.Linear(width, latent_width), nn.ReLU(), nn.LayerNorm(latent_width)]
        )
        self.psi = nn.Sequential(*psi_layers)

        # rho network
        self.rho = nn.Sequential(
            nn.Linear(latent_width, latent_width), nn.ReLU(), nn.LayerNorm(latent_width)
        )

        # Initialize attention weights
        self.W_k = nn.Parameter(
            torch.empty(latent_width + input_dim, dot_prod_dim * n_heads)
        )
        nn.init.kaiming_uniform_(self.W_k, mode="fan_in", nonlinearity="relu")
        self.W_q = nn.Parameter(torch.zeros(n_heads, dot_prod_dim))

    def forward(self, inputs, mask):
        batch_size, seq_len, _ = inputs.size()

        # Keep original inputs for later
        raw_inputs = inputs

        # Encode inputs through psi network
        encoded = self.psi(inputs)  # [B, T*F, latent_width]

        # Masked mean aggregation (with safe operations)
        mask_f = mask.float().unsqueeze(-1)  # Convert to float for safe multiplication
        masked_encoded = encoded * mask_f
        mask_sum = mask_f.sum(dim=1) + 1e-8  # Add epsilon for numerical stability
        agg = masked_encoded.sum(dim=1) / mask_sum

        # Transform aggregated features
        agg = self.rho(agg)  # [B, latent_width]

        # Expand back to match sequence length
        agg_scattered = agg.unsqueeze(1).expand(-1, seq_len, -1)

        # Combine with raw inputs
        combined = torch.cat([raw_inputs, agg_scattered], dim=-1)

        # Compute keys
        keys = torch.matmul(combined, self.W_k)
        keys = keys.view(batch_size, seq_len, self.n_heads, self.dot_prod_dim)
        keys = keys.permute(0, 2, 1, 3)  # [B, h, T*F, d]

        # Prepare queries
        queries = self.W_q.unsqueeze(0).unsqueeze(-1)  # [1, h, d, 1]

        # Compute attention scores with numerical stability
        scale = math.sqrt(self.dot_prod_dim)
        scores = torch.matmul(keys, queries) / scale  # [B, h, T*F, 1]
        scores = scores.squeeze(-1)  # [B, h, T*F]

        # Apply mask
        mask_bool = mask.bool().unsqueeze(1)
        scores = scores.masked_fill(~mask_bool, -1e9)  # Use finite value instead of inf

        # Apply dropout during training
        if self.training and self.attn_dropout > 0:
            dropout_mask = torch.bernoulli(
                torch.full_like(scores, 1 - self.attn_dropout)
            ).bool()
            scores = scores.masked_fill(~dropout_mask, -1e9)

        # Compute attention weights with safe softmax
        max_scores = torch.max(scores, dim=2, keepdim=True)[0]  # [B, h, 1]
        exp_scores = torch.exp(scores - max_scores)  # [B, h, T*F]
        exp_scores = exp_scores * mask.float().unsqueeze(1)  # [B, h, T*F]
        attn_weights = exp_scores / (
            exp_scores.sum(dim=2, keepdim=True) + 1e-8
        )  # [B, h, T*F]
        # No need to return as list
        return attn_weights, encoded


class SeFT(TorchModel):
    def __init__(self, feature_size, num_timesteps, num_states, device, nhid=128):
        super().__init__(feature_size, num_states, nhid, device)

        self.feature_size = feature_size
        self.num_timesteps = num_timesteps
        self.output_dim = num_states
        self.device = device
        self.nhid = nhid

        # Fixed parameters
        self.pos_dim = 10
        self.num_heads = 4
        self.dot_prod_dim = 64

        self.encoded_hidden_size = nhid * self.num_heads

        # Time encoding
        self.pos_encoder = PositionalEncoding(n_dim=self.pos_dim)

        # Register modality indices buffer
        modality_indices = torch.arange(feature_size)
        self.register_buffer("modality_indices", modality_indices)

        # Calculate input dimension
        self.input_dim = self.pos_dim + 1 + self.feature_size  # time + value + modality

        # Set attention layer
        self.attention = SetAttentionLayer(
            input_dim=self.input_dim,
            n_layers=2,
            width=nhid,
            latent_width=nhid,
            dot_prod_dim=self.dot_prod_dim,
            n_heads=self.num_heads,
        )

        self.output_net = nn.Sequential(
            nn.Linear(nhid * self.num_heads, nhid),
            nn.ReLU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, self.output_dim),
        )

    def forward(self, input, mask, timesteps=None, return_all=False):
        batch_size, seq_len, _ = input.shape
        device = input.device

        # Create time values and reshape input/mask
        values = input  # [B, T, F]
        masks = mask  # [B, T, F]

        if timesteps is None:
            times = torch.linspace(0, 1, seq_len, device=device)  # [T]
            times = times.unsqueeze(0).repeat(batch_size, 1)  # [B, T]
        else:
            times = timesteps

        # Reshape values and masks
        values_reshaped = values.reshape(batch_size, -1)  # [B, T*F]
        masks_reshaped = masks.reshape(batch_size, -1)  # [B, T*F]

        # Now repeat times for each feature
        times_repeated = times.unsqueeze(-1).repeat(
            1, 1, self.feature_size
        )  # [B, T, F]
        times_reshaped = times_repeated.reshape(batch_size, -1)  # [B, T*F]

        # Apply masking
        values_masked = values_reshaped * (masks_reshaped > 0).float()
        times_masked = times_reshaped * (masks_reshaped > 0).float()

        # Get time encoding using masked times
        times_for_encoding = times_masked.reshape(
            batch_size, seq_len, self.feature_size
        )  # [B, T, F]
        transformed_times = self.pos_encoder(
            times_for_encoding.unsqueeze(-1)
        )  # [B, T, F, pos_dim]

        # One-hot encode modalities
        modality_encoding = F.one_hot(
            torch.arange(self.feature_size, device=device),
            num_classes=self.feature_size,
        )  # [F, F]
        modality_encoding = (
            modality_encoding.unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, seq_len, -1, -1)
        )  # [B, T, F, F]

        # Prepare values for concatenation
        values_for_concat = values_masked.reshape(
            batch_size, seq_len, self.feature_size, 1
        )  # [B, T, F, 1]

        # Combine features
        combined_values = torch.cat(
            [
                transformed_times,  # [B, T, F, pos_dim]
                values_for_concat,  # [B, T, F, 1]
                modality_encoding,  # [B, T, F, F]
            ],
            dim=-1,
        )

        # Reshape to set format
        combined_values = combined_values.reshape(
            batch_size, seq_len * self.feature_size, -1
        )

        attention_mask = masks_reshaped > 0

        # Apply attention
        attention_weights, encoded = self.attention(combined_values, attention_mask)
        encoded_expanded = encoded.unsqueeze(1)  # [B, 1, T*F, hidden]

        if return_all:
            # Create time step masks for all steps at once [T, T*F]
            time_masks = torch.zeros(
                seq_len, seq_len * self.feature_size, device=device
            )
            feature_blocks = torch.arange(seq_len, device=device) * self.feature_size
            time_masks.scatter_(
                1,
                feature_blocks.unsqueeze(1).expand(-1, self.feature_size)
                + torch.arange(self.feature_size, device=device),
                1.0,
            )

            # Expand masks for batch and heads
            time_masks = time_masks.unsqueeze(0).unsqueeze(1)  # [1, 1, T, T*F]
            time_masks = time_masks.expand(
                batch_size, self.num_heads, -1, -1
            )  # [B, h, T, T*F]

            # Apply masked attention for all time steps at once
            attention_expanded = attention_weights.unsqueeze(2)  # [B, h, 1, T*F]
            masked_attention = attention_expanded * time_masks  # [B, h, T, T*F]

            # Process all time steps in parallel
            encoded_expanded = encoded.unsqueeze(1).unsqueeze(
                2
            )  # [B, 1, 1, T*F, hidden]
            time_attended = (
                masked_attention.unsqueeze(-1) * encoded_expanded
            )  # [B, h, T, T*F, hidden]
            time_features = time_attended.sum(dim=3)  # [B, h, T, hidden]

            # Prepare features for output network
            time_combined = time_features.permute(0, 2, 1, 3)  # [B, T, h, hidden]
            time_combined = time_combined.reshape(
                batch_size * seq_len, -1
            )  # [B*T, h*hidden]

            # Get predictions for all time steps
            output = self.output_net(time_combined)  # [B*T, output_dim]
            output = output.reshape(batch_size, seq_len, -1)  # [B, T, output_dim]
        else:
            # Single prediction using all time steps
            attended = encoded_expanded * attention_weights.unsqueeze(
                -1
            )  # [B, h, T*F, hidden]
            head_features = attended.sum(dim=2)  # [B, h, hidden]
            combined_features = head_features.reshape(batch_size, -1)  # [B, h*hidden]
            output = self.output_net(combined_features)

        return output

    def encoding(self, input, mask=None, timesteps=None, return_all=True):
        batch_size, seq_len, _ = input.shape
        device = input.device

        # Create time values and reshape input/mask
        values = input  # [B, T, F]
        masks = mask  # [B, T, F]

        if timesteps is None:
            times = torch.linspace(0, 1, seq_len, device=device)  # [T]
            times = times.unsqueeze(0).repeat(batch_size, 1)  # [B, T]
        else:
            times = timesteps

        # Reshape values and masks
        values_reshaped = values.reshape(batch_size, -1)  # [B, T*F]
        masks_reshaped = masks.reshape(batch_size, -1)  # [B, T*F]

        # Now repeat times for each feature
        times_repeated = times.unsqueeze(-1).repeat(
            1, 1, self.feature_size
        )  # [B, T, F]
        times_reshaped = times_repeated.reshape(batch_size, -1)  # [B, T*F]

        # Apply masking
        values_masked = values_reshaped * (masks_reshaped > 0).float()
        times_masked = times_reshaped * (masks_reshaped > 0).float()

        # Get time encoding using masked times
        times_for_encoding = times_masked.reshape(
            batch_size, seq_len, self.feature_size
        )  # [B, T, F]
        transformed_times = self.pos_encoder(
            times_for_encoding.unsqueeze(-1)
        )  # [B, T, F, pos_dim]

        # One-hot encode modalities
        modality_encoding = F.one_hot(
            torch.arange(self.feature_size, device=device),
            num_classes=self.feature_size,
        )  # [F, F]
        modality_encoding = (
            modality_encoding.unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, seq_len, -1, -1)
        )  # [B, T, F, F]

        # Prepare values for concatenation
        values_for_concat = values_masked.reshape(
            batch_size, seq_len, self.feature_size, 1
        )  # [B, T, F, 1]

        # Combine features
        combined_values = torch.cat(
            [
                transformed_times,  # [B, T, F, pos_dim]
                values_for_concat,  # [B, T, F, 1]
                modality_encoding,  # [B, T, F, F]
            ],
            dim=-1,
        )

        # Reshape to set format
        combined_values = combined_values.reshape(
            batch_size, seq_len * self.feature_size, -1
        )

        attention_mask = masks_reshaped > 0

        # Apply attention
        attention_weights, encoded = self.attention(combined_values, attention_mask)
        encoded_expanded = encoded.unsqueeze(1)  # [B, 1, T*F, hidden]

        if return_all:
            # Create time step masks for all steps at once [T, T*F]
            time_masks = torch.zeros(
                seq_len, seq_len * self.feature_size, device=device
            )
            feature_blocks = torch.arange(seq_len, device=device) * self.feature_size
            time_masks.scatter_(
                1,
                feature_blocks.unsqueeze(1).expand(-1, self.feature_size)
                + torch.arange(self.feature_size, device=device),
                1.0,
            )

            # Expand masks for batch and heads
            time_masks = time_masks.unsqueeze(0).unsqueeze(1)  # [1, 1, T, T*F]
            time_masks = time_masks.expand(
                batch_size, self.num_heads, -1, -1
            )  # [B, h, T, T*F]

            # Apply masked attention for all time steps at once
            attention_expanded = attention_weights.unsqueeze(2)  # [B, h, 1, T*F]
            masked_attention = attention_expanded * time_masks  # [B, h, T, T*F]

            # Process all time steps in parallel
            encoded_expanded = encoded.unsqueeze(1).unsqueeze(
                2
            )  # [B, 1, 1, T*F, hidden]
            time_attended = (
                masked_attention.unsqueeze(-1) * encoded_expanded
            )  # [B, h, T, T*F, hidden]
            time_features = time_attended.sum(dim=3)  # [B, h, T, hidden]

            # Prepare features for output network
            time_combined = time_features.permute(0, 2, 1, 3)  # [B, T, h, hidden]

            encoding = time_combined.reshape(batch_size, seq_len, -1)
        else:
            # Single prediction using all time steps
            attended = encoded_expanded * attention_weights.unsqueeze(
                -1
            )  # [B, h, T*F, hidden]
            head_features = attended.sum(dim=2)  # [B, h, hidden]
            combined_features = head_features.reshape(batch_size, -1)  # [B, h*hidden]

            encoding = combined_features

        return encoding


class BottomTransformer(nn.Module):
    def __init__(
        self, d_model, nhead=16, d_feed=2048, in_feature=18, nlayers=3, dropout=0.1
    ):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.in_feature = in_feature

        self.cls_emb = nn.Embedding(1, d_model)

        self.encoder = nn.ModuleList()
        for _ in range(in_feature):
            self.encoder.append(nn.Linear(1, d_model))

        enc_layers = nn.TransformerEncoderLayer(
            d_model, nhead, d_feed, dropout, activation="gelu", batch_first=True
        )

        self.transformer = nn.TransformerEncoder(enc_layers, nlayers)

    def forward(self, x, mask):
        cls = self.cls_emb.weight.repeat(x.size(0), 1)
        emb = [cls]
        for i, enc in enumerate(self.encoder):
            emb.append(enc(x[:, i].unsqueeze(1)))
        emb = torch.stack(emb, dim=1) * math.sqrt(self.d_model)

        mask = mask.repeat_interleave(self.nhead, dim=0)

        output = self.transformer(emb, mask=mask)

        return output[:, 0]


class ReversedPE(nn.Module):
    def __init__(self, d_model, max_len=48):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin((max_len - position - 1) * div_term)
        pe[:, 1::2] = torch.cos((max_len - position - 1) * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return x


class Aggregator(nn.Module):
    def __init__(self, d_model, nhead, pos_enc, max_len=48):
        super().__init__()

        self.pos_enc = pos_enc
        if pos_enc:
            self.positional_encoding = ReversedPE(d_model, max_len)
        self.self_attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)

    def forward(self, x):
        if self.pos_enc:
            x = self.positional_encoding(x)

        aggregated_output, _ = self.self_attention(x, x, x, need_weights=False)
        aggregated_output = aggregated_output.sum(dim=1)

        return aggregated_output


class TransformerGRUD(nn.Module):
    def __init__(
        self, num_classes=1, d_model=128, hidden_size=256, meta=2, in_feature=18
    ):
        super().__init__()

        self.d_model = d_model
        self.in_feature = in_feature
        self.hidden_size = hidden_size

        self.attention_decay = nn.ModuleList()
        for _ in range(in_feature):
            self.attention_decay.append(nn.Linear(1, 1))

        self.bottom_transformer = BottomTransformer(
            d_model=d_model, in_feature=in_feature
        )
        self.aggregator = Aggregator(hidden_size * 2, nhead=2, pos_enc=True)
        self.lstm = nn.LSTM(
            d_model + in_feature, hidden_size, batch_first=True, bidirectional=True
        )

        self.decoder = nn.Linear(hidden_size * 2 + meta, num_classes)

        self.softmax = nn.Softmax(-1)

        self.forward_predictor = nn.Linear(hidden_size, in_feature)
        self.backward_predictor = nn.Linear(hidden_size, in_feature)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, meta, m, delta, masks):
        att_d = []
        for i in range(x.shape[-1]):
            att_d.append(self.attention_decay[i](delta[:, :, i].unsqueeze(-1)))
        att_d = torch.cat(att_d, dim=-1)
        att_d = -self.relu(att_d)
        att_d_list = []
        for i in range(x.size(1)):
            temp_att_d = torch.cat(
                [torch.zeros(x.size(0), 1).cuda(), att_d[:, i]], axis=1
            ).unsqueeze(1)
            temp_att_d = temp_att_d.repeat(1, temp_att_d.size(2), 1)
            att_d_list.append(temp_att_d)
        att_ds = torch.stack(att_d_list, 1)
        cur_mask = masks + att_ds

        x = x.nan_to_num()

        temp_embs = self.bottom_transformer(
            x.reshape(x.size(0) * x.size(1), x.size(-1)),
            cur_mask.reshape(
                cur_mask.size(0) * cur_mask.size(1), -1, cur_mask.size(-1)
            ),
        )
        emb = temp_embs.reshape(x.size(0), -1, temp_embs.size(-1))
        emb = torch.cat((emb, m), 2)

        output, _ = self.lstm(emb)
        forward = output[:, :, : self.hidden_size]
        backward = output[:, :, self.hidden_size :]

        output = torch.cat((forward, backward), 2)
        output = self.aggregator(output)
        output = torch.cat((output, meta), dim=1)
        output = self.decoder(output)

        return output


class EnsembleModel(TorchModel):
    def __init__(self, model_list, feature_size, num_timesteps, num_states, device):
        super().__init__(feature_size, num_states, 64, device)

        self.model_list = model_list

    def forward(
        self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
    ):
        temp_list = []
        for model in self.model_list:
            temp = model(x, mask, delta, age, timesteps, ignore_static, return_all)
            if len(temp.shape) > 1:
                temp = temp.squeeze(1)
            temp_list.append(temp)

        # Apply sigmoid after stacking
        stacked_outputs = torch.sigmoid(torch.stack(temp_list, 1))
        
        # Apply sigmoid after mean
        output = torch.sigmoid(torch.mean(stacked_outputs, 1, keepdim=True))
        return output

    def encoding(
        self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
    ):
        """
        Get encoding from ensemble model by averaging encodings from individual models.

        Args:
            x: Input tensor
            mask: Mask tensor
            delta: Delta tensor
            age: Age tensor
            timesteps: Optional timesteps
            ignore_static: Whether to ignore static features
            return_all: Whether to return all timesteps

        Returns:
            Averaged encoding from all models
        """
        encoding_list = []
        for model in self.model_list:
            encoding = model.encoding(
                x, mask, age, timesteps, ignore_static, return_all
            )
            encoding_list.append(encoding)

        # Average encodings from all models
        output = torch.mean(torch.stack(encoding_list, 1), 1, keepdim=True)
        return output


class LSTM_VC(TorchModel):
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
        # self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
        self, x, age, timesteps=None, ignore_static=False, return_all=False
    ):
        x = x.nan_to_num()
        # import pdb; pdb.set_trace()
        # print(f"{x.shape=}")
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
        # self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
        self, x, age, timesteps=None, ignore_static=False, return_all=False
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


class ScoreDeltaModel(TorchModel):
    def __init__(self, ModelA, ModelB, device):
        super().__init__()
        self.ModelA = ModelA
        self.ModelB = ModelB
        self.median_list = [
            1.0,
            1.0,
            0.008,
            0.035,
            0.04,
            0.3,
            0.52857143,
            0.28,
            0.28,
            0.45,
            0.07,
            0.24,
            0.00166667,
        ]
        self.device = device

    # def forward(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty, age):
    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        # DataA, DataB = self.convert2arr(
        #     data_b, mask_b, data_a, mask_a
        # )
        prev_score, curr_score = self.ModelA(prev_data, age), self.ModelB(curr_data, age)

        return curr_score - prev_score, prev_score, curr_score

    """
    def convert2arr(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty):
        data_a, data_b = [], []
        all_types = np.arange(18)
        for idx, lv in enumerate(last_v):
            lv, lti, lty = last_v[idx], last_ti[idx], last_ty[idx]
            lv, lti, lty = lv[lty!=-1], lti[lty!=-1], lty[lty!=-1]
            rv, rti, rty = rest_v[idx], rest_ti[idx], rest_ty[idx]
            rv, rti, rty = rv[rty!=-1], rti[rty!=-1], rty[rty!=-1]
            pre_df = pd.DataFrame(np.nan, index=np.arange(max(rti)), columns=all_types)
            if len(lti) == 0:
                post_df = pd.DataFrame(np.nan, index=np.arange(max(rti)+1), columns=all_types)
            else:
                post_df = pd.DataFrame(np.nan, index=np.arange(max(lti)), columns=all_types)
            for v, ti, ty in zip(rv, rti, rty):
                v, ti, ty = v.cpu().data.numpy(), ti.cpu().data.numpy(), ty.cpu().data.numpy()
                pre_df.loc[int(ti), int(ty)] = v
                post_df.loc[int(ti), int(ty)] = v
            for v, ti, ty in zip(lv, lti, lty):
                v, ti, ty = v.cpu().data.numpy(), ti.cpu().data.numpy(), ty.cpu().data.numpy()
                post_df.loc[int(ti), int(ty)] = v

            if len(pre_df) < 48:
                pad1 = pd.DataFrame(np.nan, index=np.arange(1), columns=all_types)
                pad2 = pd.DataFrame(np.nan, index=np.arange(48-len(pre_df)), columns=all_types)
                pre_df = pd.concat([pad1, pre_df, pad2], ignore_index=True)
            elif len(pre_df) == 48:
                pad = pd.DataFrame(np.nan, index=np.arange(1), columns=all_types)
                pre_df = pd.concat([pad, pre_df], ignore_index=True)
            if len(post_df) < 49:
                pad = pd.DataFrame(np.nan, index=np.arange(49-len(post_df)), columns=all_types)
                post_df = pd.concat([post_df, pad], ignore_index=True)

            pre_df = pre_df.fillna(method='ffill')
            pre_df = pre_df.fillna(method='bfill')
            post_df = post_df.fillna(method='ffill')
            post_df = post_df.fillna(method='bfill')
            for idx, v in enumerate(self.median_list):
                pre_df[idx+5] = pre_df[idx+5].fillna(value=v)
                post_df[idx+5] = post_df[idx+5].fillna(value=v)
            pre_arr = pre_df.loc[-49:].to_numpy()
            post_arr = post_df.loc[-49:].to_numpy()

            data_a.append(pre_arr)
            data_b.append(post_arr)

        data_a = torch.tensor(data_a).type_as(torch.FloatTensor()).to(self.device)
        data_b = torch.tensor(data_b).type_as(torch.FloatTensor()).to(self.device)

        return data_a, data_b
    """

    # def convert2arr(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty):
    #     batch_size = len(last_v)
    #     data_a = np.zeros((batch_size, 49, 18))
    #     data_b = np.zeros((batch_size, 49, 18))

    #     for idx in range(batch_size):
    #         lv, lti, lty = last_v[idx], last_ti[idx], last_ty[idx]
    #         mask = lty != -1
    #         lv, lti, lty = lv[mask], lti[mask], lty[mask]

    #         rv, rti, rty = rest_v[idx], rest_ti[idx], rest_ty[idx]
    #         mask = rty != -1
    #         rv, rti, rty = rv[mask], rti[mask], rty[mask]

    #         np_arr_frame = np.full((73, 18), np.nan)

    #         rv_np = rv.cpu().numpy()
    #         rti_np = rti.cpu().numpy().astype(int)
    #         rty_np = rty.cpu().numpy().astype(int)

    #         valid_indices = rti_np < 73
    #         np_arr_frame[rti_np[valid_indices], rty_np[valid_indices]] = rv_np[
    #             valid_indices
    #         ]
    #         pre_arr = np_arr_frame[: max(rti_np) + 1]

    #         if len(lti) > 0:
    #             lv_np = lv.cpu().numpy()
    #             lti_np = lti.cpu().numpy().astype(int)
    #             lty_np = lty.cpu().numpy().astype(int)
    #             valid_indices = lti_np < 73
    #             np_arr_frame[lti_np[valid_indices], lty_np[valid_indices]] = lv_np[
    #                 valid_indices
    #             ]
    #         post_arr = np_arr_frame[: max(lti_np) + 1]

    #         if len(pre_arr) < 49:
    #             pre_arr = np.concatenate(
    #                 (pre_arr, np.full((49 - len(pre_arr), 18), np.nan))
    #             )
    #         if len(post_arr) < 49:
    #             post_arr = np.concatenate(
    #                 (post_arr, np.full((49 - len(post_arr), 18), np.nan))
    #             )

    #         pre_arr = (
    #             pd.DataFrame(pre_arr)
    #             .fillna(method="ffill")
    #             .fillna(method="bfill")
    #             .values[-49:]
    #         )
    #         post_arr = (
    #             pd.DataFrame(post_arr)
    #             .fillna(method="ffill")
    #             .fillna(method="bfill")
    #             .values[-49:]
    #         )

    #         for i, v in enumerate(self.median_list):
    #             pre_arr[:, i + 5][np.isnan(pre_arr[:, i + 5])] = v
    #             post_arr[:, i + 5][np.isnan(post_arr[:, i + 5])] = v

    #         data_a[idx] = pre_arr
    #         data_b[idx] = post_arr

    #     data_a = torch.tensor(data_a, dtype=torch.float32).to(self.device)
    #     data_b = torch.tensor(data_b, dtype=torch.float32).to(self.device)

    #     return data_a, data_b


class ScoreDeltaEnsembleModel(TorchModel):
    def __init__(self, feature_size, num_timesteps, num_states, model_list, device):
        super().__init__(feature_size, num_states, 64, device)

        self.model_list = model_list
        self.median_list = [
            1.0,
            1.0,
            0.008,
            0.035,
            0.04,
            0.3,
            0.52857143,
            0.28,
            0.28,
            0.45,
            0.07,
            0.24,
            0.00166667,
        ]
        self.device = device

    def forward(self, curr_data, curr_mask, prev_data, prev_mask, age):
        delta_list = []
        prev_score_list = []
        curr_score_list = []

        for model in self.model_list:
            # delta, prev_score, curr_score = model(curr_data, curr_mask, prev_data, prev_mask, age)
            # delta, prev_score, curr_score = model(curr_data, curr_mask, prev_data, prev_mask, age)
            curr_score = model(curr_data, age)
            prev_score = model(prev_data, age)
            delta = curr_score - prev_score
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)

        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))
        
        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))
        
        return curr_scores

    def predict(
        self, curr_data, curr_mask, prev_data, prev_mask, age
    ):
        return self.activation(
            self.forward(curr_data, curr_mask, prev_data, prev_mask, age)
        )

    # TODO: change this
    def encoding(
        self, curr_data, curr_mask, prev_data, prev_mask, age
    ):
        # DataA, DataB = self.convert2arr(
        #     last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty
        # )
        delta_list = []
        prev_score_list = []
        curr_score_list = []
        for model in self.model_list:
            delta, prev_score, curr_score = model(curr_data, curr_mask, prev_data, prev_mask, age)
            delta_list.append(delta)
            prev_score_list.append(prev_score)
            curr_score_list.append(curr_score)


        # Apply sigmoid after stacking
        stacked_deltas = torch.sigmoid(torch.stack(delta_list, 1))
        stacked_prev_scores = torch.sigmoid(torch.stack(prev_score_list, 1))
        stacked_curr_scores = torch.sigmoid(torch.stack(curr_score_list, 1))
        
        # Apply sigmoid after mean
        deltas = torch.sigmoid(torch.mean(stacked_deltas, 1))
        prev_scores = torch.sigmoid(torch.mean(stacked_prev_scores, 1))
        curr_scores = torch.sigmoid(torch.mean(stacked_curr_scores, 1))
        
        # return deltas, prev_scores, curr_scores
        return curr_scores

    # def convert2arr(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty):
    #     batch_size = len(last_v)
    #     data_a = np.zeros((batch_size, 49, 18))
    #     data_b = np.zeros((batch_size, 49, 18))

    #     for idx in range(batch_size):
    #         lv, lti, lty = last_v[idx], last_ti[idx], last_ty[idx]
    #         mask = lty != -1
    #         lv, lti, lty = lv[mask], lti[mask], lty[mask]

    #         rv, rti, rty = rest_v[idx], rest_ti[idx], rest_ty[idx]
    #         mask = rty != -1
    #         rv, rti, rty = rv[mask], rti[mask], rty[mask]

    #         np_arr_frame = np.full((73, 18), np.nan)

    #         rv_np = rv.cpu().numpy()
    #         rti_np = rti.cpu().numpy().astype(int)
    #         rty_np = rty.cpu().numpy().astype(int)

    #         valid_indices = rti_np < 73
    #         np_arr_frame[rti_np[valid_indices], rty_np[valid_indices]] = rv_np[
    #             valid_indices
    #         ]
    #         pre_arr = np_arr_frame[: max(rti_np) + 1]

    #         if len(lti) > 0:
    #             lv_np = lv.cpu().numpy()
    #             lti_np = lti.cpu().numpy().astype(int)
    #             lty_np = lty.cpu().numpy().astype(int)
    #             valid_indices = lti_np < 73
    #             np_arr_frame[lti_np[valid_indices], lty_np[valid_indices]] = lv_np[
    #                 valid_indices
    #             ]
    #         post_arr = np_arr_frame[: max(lti_np) + 1]

    #         if len(pre_arr) < 49:
    #             pre_arr = np.concatenate(
    #                 (pre_arr, np.full((49 - len(pre_arr), 18), np.nan))
    #             )
    #         if len(post_arr) < 49:
    #             post_arr = np.concatenate(
    #                 (post_arr, np.full((49 - len(post_arr), 18), np.nan))
    #             )

    #         pre_arr = (
    #             pd.DataFrame(pre_arr)
    #             .fillna(method="ffill")
    #             .fillna(method="bfill")
    #             .values[-49:]
    #         )
    #         post_arr = (
    #             pd.DataFrame(post_arr)
    #             .fillna(method="ffill")
    #             .fillna(method="bfill")
    #             .values[-49:]
    #         )

    #         for i, v in enumerate(self.median_list):
    #             pre_arr[:, i + 5][np.isnan(pre_arr[:, i + 5])] = v
    #             post_arr[:, i + 5][np.isnan(post_arr[:, i + 5])] = v

    #         data_a[idx] = pre_arr
    #         data_b[idx] = post_arr

    #     data_a = torch.tensor(data_a, dtype=torch.float32).to(self.device)
    #     data_b = torch.tensor(data_b, dtype=torch.float32).to(self.device)

    #     return data_a, data_b
