import math

import numpy as np
import torch
import torch.nn as nn

from models.base import TorchModel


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
