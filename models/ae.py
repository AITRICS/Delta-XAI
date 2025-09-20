import torch
import torch.nn as nn

class TimeSeriesAutoencoder(nn.Module):
    """
    Refactored Transformer-based autoencoder for time-series without a separate patch-embed class.
    """
    def __init__(
        self,
        seq_len: int,
        in_dim: int,
        patch_size: int,
        embed_dim: int,
        encoder_depth: int = 6,
        decoder_depth: int = 4,
        num_heads: int = 8,
    ):
        super().__init__()
        assert seq_len % patch_size == 0, "Sequence length must be divisible by patch size"
        self.seq_len = seq_len
        self.in_dim = in_dim
        self.patch_size = patch_size
        self.num_patches_per_dim = seq_len // patch_size
        self.num_patches = self.num_patches_per_dim * in_dim

        # linear projection for patches (patch_size -> embed_dim)
        self.proj = nn.Linear(patch_size, embed_dim)

        # positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        # encoder: TransformerEncoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_depth)

        # decoder: TransformerDecoder
        self.decoder_embed = nn.Linear(embed_dim, embed_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=embed_dim, nhead=num_heads)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_depth)

        # predictor: maps embed_dim -> patch_size
        self.decoder_pred = nn.Linear(embed_dim, patch_size)

        # initialize positional embeddings
        nn.init.normal_(self.pos_embed, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert input (B, T, D) to raw patches (B, N, patch_size)
        where N = (T//patch_size) * D
        """
        B, T, D = x.shape
        x = x.permute(0, 2, 1)  # [B, D, T]
        patches = x.unfold(2, self.patch_size, self.patch_size)  # [B, D, Np, P]
        B, D, Np, P = patches.shape
        return patches.contiguous().view(B, D * Np, P)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # raw patches for reconstruction loss
        x_raw = self.patchify(x)  # [B, N, P]

        # embed patches
        x_tokens = self.proj(x_raw)  # [B, N, C]

        # add positional embeddings
        x = x_tokens + self.pos_embed  # [B, N, C]

        # encode
        x_enc = self.encoder(x.permute(1, 0, 2))  # [N, B, C]
        x_enc = x_enc.permute(1, 0, 2)  # [B, N, C]

        # prepare decoder input
        x_dec = self.decoder_embed(x_enc) + self.pos_embed  # [B, N, C]

        # decode
        x_dec = self.decoder(
            x_dec.permute(1, 0, 2),
            x_enc.permute(1, 0, 2)
        )
        x_dec = x_dec.permute(1, 0, 2)  # [B, N, C]

        # predict raw patch values
        x_rec = self.decoder_pred(x_dec)  # [B, N, P]

        # compute reconstruction loss
        if mask is not None:
            mask_p = self.patchify(mask)
            loss = ((x_rec - x_raw) ** 2)[mask_p == 1].mean()
        else:
            loss = ((x_rec - x_raw) ** 2).mean()

        return loss