import torch
import torch.nn as nn
import math

class Transformer1D(nn.Module):
    def __init__(self, input_dim, model_dim=64, num_heads=4, num_layers=4, dropout=0.1):

        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, model_dim)
        
        # Positional encoding: sinusoidal
        pos_embed = torch.zeros(256, model_dim)  # max 256 grid points
        position = torch.arange(0, 256, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * 
                           (-math.log(10000.0) / model_dim))
        pos_embed[:, 0::2] = torch.sin(position * div_term[:model_dim//2])
        if model_dim % 2 == 1:
            pos_embed[:, 1::2] = torch.cos(position * div_term[:model_dim//2])
        else:
            pos_embed[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))  # [1, 256, model_dim]
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4*model_dim,
            dropout=dropout,
            batch_first=True  # [B, N, D]
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection: project back to 1 value per point
        self.output_proj = nn.Linear(model_dim, 1)

    def forward(self, x):
        """
            x: Tensor of shape [B, N, input_dim]
            out: Tensor of shape [B, N], one output per spatial point
        """
        B, N, _ = x.shape  # x: [B, N, input_dim]

        # Add positional encoding
        x = self.input_proj(x) + self.pos_embed[:, :N, :]  # [B, N, model_dim]

        # Apply transformer
        x = self.encoder(x)  # [B, N, model_dim]

        # Project output to scalar
        out = self.output_proj(x).squeeze(-1)  # [B, N]

        return out
