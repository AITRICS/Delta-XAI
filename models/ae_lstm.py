
import torch
import torch.nn as nn

class TimeSeriesAutoencoder(nn.Module):
    """
    LSTM-based autoencoder without input projection: encode raw sequence, compress, and reconstruct.
    """
    def __init__(
        self,
        seq_len: int,
        in_dim: int,
        embed_dim: int,
        encoder_depth: int = 2,
        decoder_depth: int = 2,
        bidirectional: bool = False,
        patch_size: int = 0,
        num_heads: int = 0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.bidirectional = bidirectional

        # encoder: raw features -> hidden states
        self.encoder = nn.LSTM(
            input_size=in_dim,
            hidden_size=embed_dim,
            num_layers=encoder_depth,
            batch_first=True,
            bidirectional=bidirectional
        )
        # if bidirectional, latent to combine both directions
        dir_factor = 2 if bidirectional else 1
        # linear compress and decompress
        self.compress = nn.Linear(embed_dim * dir_factor, embed_dim)
        self.decoder = nn.Linear(embed_dim, seq_len * in_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # x: [B, T, D]
        B, T, D = x.shape
        assert T == self.seq_len and D == self.in_dim, \
            f"Expected input shape [B, {self.seq_len}, {self.in_dim}], got {x.shape}"

        # encode full sequence
        _, (h_n, _) = self.encoder(x)  # h_n: [num_layers*dir, B, embed_dim]
        # take last layer hidden state
        dir_factor = 2 if self.bidirectional else 1
        h_n = h_n.view(self.encoder_depth, dir_factor, B, self.embed_dim)
        h_last = h_n[-1]                  # [dir, B, embed_dim]
        h_last = h_last.transpose(0, 1)   # [B, dir, embed_dim]
        h_flat = h_last.reshape(B, -1)    # [B, embed_dim*dir]

        # compress to bottleneck
        z = self.compress(h_flat)         # [B, embed_dim]

        # direct reconstruction
        rec_flat = self.decoder(z)        # [B, T*D]
        x_rec = rec_flat.view(B, T, D)    # [B, T, D]

        if mask is not None:
            loss = ((x_rec - x) ** 2)[mask == 1].mean()
        else:
            loss = ((x_rec - x) ** 2).mean()
        return loss
