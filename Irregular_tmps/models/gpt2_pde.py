# models/gpt2_pde.py

import torch
import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import GPT2Model  # your local copy
from transformers import GPT2Config


class GPT2ForPDE(nn.Module):
    def __init__(self, 
                 input_dim: int = 1024,    # spatial resolution
                 window_size: int = 4,     # number of past steps
                 hidden_dim: int = 512,    # GPT2 hidden size
                 output_dim: int = 1024,   # predict u(t+1) over Nx=1024 grid
                 n_layer: int = 8,
                 n_head: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.window_size = window_size
        self.hidden_dim = hidden_dim

        # Project from raw spatial field to hidden
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Define GPT2 config (self-contained, no from_pretrained)
        config = GPT2Config(
            n_embd=hidden_dim,
            n_layer=n_layer,
            n_head=n_head,
            n_positions=window_size,
            n_ctx=window_size,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
        )

        # Local GPT2 model (uses our config)
        self.transformer = GPT2Model(config)

        # Output projection from hidden to predicted field
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, T, input_dim), e.g., (B, 4, 1024)
               A sequence of spatial states.

        Returns:
            y: Tensor of shape (B, output_dim), e.g., (B, 1024)
        """
        B, T, D = x.shape
        assert T == self.window_size and D == self.input_dim, \
            f"Expected input shape (B, {self.window_size}, {self.input_dim}), got {x.shape}"

        # Project into hidden dimension
        x_embed = self.input_proj(x)  # (B, T, hidden_dim)

        # Attention mask (all valid tokens)
        attn_mask = torch.ones((B, T), dtype=torch.long, device=x.device)

        # Forward through GPT2
        gpt_out = self.transformer(inputs_embeds=x_embed, attention_mask=attn_mask)

        # Use last token's output (causal)
        last_hidden = gpt_out.last_hidden_state  # (B, T, hidden_dim)
        pooled = last_hidden[:, -1, :]           # (B, hidden_dim)

        # Project to predicted field
        out = self.output_proj(pooled)           # (B, output_dim)
        return out
