import torch
import torch.nn as nn

class Transformer1D(nn.Module):
    def __init__(self, input_dim, model_dim=64, num_heads=4, num_layers=4, dropout=0.1):
        """
        A standard Transformer Encoder model for 1D input sequences.

        Args:
            input_dim (int): Number of input features per spatial point (e.g., window_size).
            model_dim (int): Hidden dimension of transformer layers.
            num_heads (int): Number of attention heads.
            num_layers (int): Number of encoder layers.
            dropout (float): Dropout rate.
        """
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, model_dim)
        
        # Positional encoding: learnable
        self.pos_embed = nn.Parameter(torch.randn(1, 1024, model_dim))  # max 1024 grid points
        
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
        Args:
            x: Tensor of shape [B, N, input_dim], where
               B = batch size,
               N = number of spatial points (grid),
               input_dim = window size (temporal context)

        Returns:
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
