# models/Transformer_base.py
import torch
import torch.nn as nn

class Transformer1D(nn.Module):
    def __init__(self, input_dim, model_dim=64, num_heads=4, num_layers=4,
                 dropout=0.1, max_len=2048, return_features=True, use_scalar_head=False):

        super().__init__()
        self.return_features = return_features
        self.use_scalar_head = use_scalar_head

        self.input_proj = (nn.Identity() if input_dim == model_dim
                           else nn.Linear(input_dim, model_dim))

        self.pos_embed = nn.Parameter(torch.randn(1, max_len, model_dim))  

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=num_heads,
            dim_feedforward=4*model_dim, dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        if self.use_scalar_head:
            self.scalar_head = nn.Linear(model_dim, 1)

    def forward(self, x):
        # x: [B, N, input_dim]
        B, N, _ = x.shape
        h = self.input_proj(x) + self.pos_embed[:, :N, :]   
        h = self.encoder(h)                                  
        if self.return_features and not self.use_scalar_head:
            return h                                         # [B, N, D]

        out = []
        if self.return_features:
            out.append(h)                                    # features
        if self.use_scalar_head:
            out.append(self.scalar_head(h).squeeze(-1))      # scalar [B,N]
        return tuple(out) if len(out) > 1 else out[0]


