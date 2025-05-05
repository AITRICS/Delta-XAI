import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import TorchModel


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
        self.register_buffer('modality_indices', modality_indices)

        # Calculate input dimension
        self.input_dim = self.pos_dim + 1 + self.feature_size # time + value + modality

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
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, input, mask=None, timestep=None, static=None, timesteps=None, ignore_static=False, return_all=False, predict_mode=False,
                return_emb=False):
        batch_size, seq_len, _ = input.shape
        device = input.device

        # Create time values and reshape input/mask
        values = input
        masks = mask

        if timesteps is None:
            times = torch.linspace(0, 1, seq_len, device=device)
            times = times.unsqueeze(0).repeat(batch_size, 1)
        else:
            times = timesteps

        # Reshape values and masks
        values_reshaped = values.reshape(batch_size, -1)
        masks_reshaped = masks.reshape(batch_size, -1)

        # Now repeat times for each feature
        times_repeated = times.unsqueeze(-1).repeat(
            1, 1, self.feature_size)
        times_repeated = times_repeated.reshape(batch_size, -1)

        # Apply masking
        values_masked = values_reshaped * (masks_reshaped > 0).float()
        times_masked = times_repeated * (masks_reshaped > 0).float()

        # Get time encoding using masked times
        times_for_encoding = times_masked.reshape(
            batch_size, seq_len, self.feature_size)
        transformed_times = self.pos_encoder(
            times_for_encoding.unsqueeze(-1))

        # One-hot encode modalities
        modality_encoding = F.one_hot(
            torch.arange(self.feature_size, device=device),
            num_classes=self.feature_size)
        modality_encoding = (
            modality_encoding.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
        )

        # Prepare values for concatenation
        values_for_concat = values_masked.reshape(
            batch_size, seq_len, self.feature_size, 1)

        # Combine features
        combined_values = torch.cat(
            [transformed_times, values_for_concat, modality_encoding], dim=-1)

        # Reshape to set format
        combined_values = combined_values.reshape(
            batch_size, seq_len * self.feature_size, -1)
        attention_mask = masks_reshaped > 0

        # Apply attention
        attention_weights, encoded = self.attention(combined_values, attention_mask)
        encoded_expanded = encoded.unsqueeze(1)

        if return_all:
            time_masks = torch.zeros(
                seq_len, seq_len * self.feature_size, device=device)
            feature_blocks = torch.arange(seq_len, device=device) * self.feature_size
            time_masks.scatter_(
                1,
                feature_blocks.unsqueeze(1).expand(-1, self.feature_size)
                + torch.arange(self.feature_size, device=device),
                1.0,
            )

            time_masks = time_masks.unsqueeze(0).unsqueeze(1)
            time_masks = time_masks.expand(
                batch_size, self.num_heads, -1, -1)

            attention_expanded = attention_weights.unsqueeze(2)
            masked_attention = attention_expanded * time_masks

            encoded_expanded = encoded.unsqueeze(1).unsqueeze(2)
            time_attended = (
                masked_attention.unsqueeze(-1) * encoded_expanded)
            time_features = time_attended.sum(dim=3)

            time_combined = time_features.permute(0, 2, 1, 3)
            time_combined = time_combined.reshape(batch_size * seq_len, -1)

            emb = time_combined.reshape(batch_size, -1).mean(1)
            output = self.output_net(time_combined)
            output = output.reshape(batch_size, seq_len, -1)
        else:
            attended = encoded_expanded * attention_weights.unsqueeze(-1)
            head_features = attended.sum(dim=2)
            combined_features = head_features.reshape(batch_size, -1)
            emb = combined_features.mean(1)
            output = self.output_net(combined_features)

        if predict_mode:
            output = self.sigmoid(output)
        if not return_emb:
            return output
        else:
            return output, emb

    def encoding(self, input, mask=None, timestep=None, static=None, timesteps=None, ignore_static=False, return_all=False):
        batch_size, seq_len, _ = input.shape
        device = input.device

        values = input
        masks = mask

        if timesteps is None:
            times = torch.linspace(0, 1, seq_len, device=device)
            times = times.unsqueeze(0).repeat(batch_size, 1)
        else:
            times = timesteps

        values_reshaped = values.reshape(batch_size, -1)
        masks_reshaped = masks.reshape(batch_size, -1)

        times_repeated = times.unsqueeze(-1).repeat(
            1, 1, self.feature_size)
        times_reshaped = times_repeated.reshape(batch_size, -1)

        values_masked = values_reshaped * (masks_reshaped > 0).float()
        times_masked = times_reshaped * (masks_reshaped > 0).float()

        times_for_encoding = times_masked.reshape(
            batch_size, seq_len, self.feature_size)
        transformed_times = self.pos_encoder(
            times_for_encoding.unsqueeze(-1))

        modality_encoding = F.one_hot(
            torch.arange(self.feature_size, device=device),
            num_classes=self.feature_size,)
        modality_encoding = (
            modality_encoding.unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, seq_len, -1, -1))

        values_for_concat = values_masked.reshape(
            batch_size, seq_len, self.feature_size, 1)

        combined_values = torch.cat(
            [
                transformed_times,
                values_for_concat,
                modality_encoding,
            ],
            dim=-1,
        )

        combined_values = combined_values.reshape(
            batch_size, seq_len * self.feature_size, -1)

        attention_mask = masks_reshaped > 0

        attention_weights, encoded = self.attention(combined_values, attention_mask)
        encoded_expanded = encoded.unsqueeze(1)

        if return_all:
            time_masks = torch.zeros(
                seq_len, seq_len * self.feature_size, device=device
            )
            feature_blocks = torch.arange(seq_len, device=device) * self.feature_size
            time_masks.scatter_(
                1, feature_blocks.unsqueeze(1).expand(-1, self.feature_size)
                + torch.arange(self.feature_size, device=device),
                1.0,)

            time_masks = time_masks.unsqueeze(0).unsqueeze(1)
            time_masks = time_masks.expand(
                batch_size, self.num_heads, -1, -1)

            attention_expanded = attention_weights.unsqueeze(2)
            masked_attention = attention_expanded * time_masks

            encoded_expanded = encoded.unsqueeze(1).unsqueeze(2)
            time_attended = (
                masked_attention.unsqueeze(-1) * encoded_expanded)
            time_features = time_attended.sum(dim=3)

            time_combined = time_features.permute(0, 2, 1, 3)

            encoding = time_combined.reshape(batch_size, seq_len, -1)
        else:
            attended = encoded_expanded * attention_weights.unsqueeze(-1)
            head_features = attended.sum(dim=2)
            combined_features = head_features.reshape(batch_size, -1)

            encoding = combined_features
        return encoding
