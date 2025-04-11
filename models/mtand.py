import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import TorchModel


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
