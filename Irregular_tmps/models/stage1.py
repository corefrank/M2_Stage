import torch
import torch.nn as nn
from neuralop.models import FNO

class FNOStage1(nn.Module):
    """
    Stage-1 model: FNO backbone (outputs spatial latent) + 1×1 conv head.

    Train this end-to-end on (u_t -> u_{t+Δt}). After training, SAVE BOTH:
      - backbone state_dict  -> use as the frozen FNOEncoder in Stage-2
      - head state_dict      -> only for Stage-1 baseline / ablations

    Shapes
    ------
    Input:
        u_t:  [B, C_in, H, W]   (e.g., C_in=3 for [u, X, Y])
    Output (Stage-1 prediction):
        û:   [B, C_out, H, W]  (e.g., C_out=1 for scalar field)

    Internals
    ---------
    latent = backbone(u_t)      # [B, C_latent, H, W]
    û     = head(latent)       # [B, C_out,   H, W]
    """
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 1,
                 latent_channels: int = 64,
                 n_modes: tuple = (16, 16)):
        super().__init__()
        # FNO backbone outputs a spatial latent map (NOT final field)
        self.backbone = FNO(
            n_modes=n_modes,
            hidden_channels=latent_channels,
            in_channels=in_channels,
            out_channels=latent_channels,   # <— latent not final
        )
        # Tiny decoder head for Stage-1 training
        self.head = nn.Conv2d(latent_channels, out_channels, kernel_size=1)

    # ------- Stage-1 forward (train this to minimize MSE to u_{t+Δt}) -------
    def forward(self, u_t: torch.Tensor) -> torch.Tensor:
        """
        u_t: [B, C_in, H, W]  ->  û: [B, C_out, H, W]
        """
        latent = self.backbone(u_t)     # [B, C_latent, H, W]
        u_hat  = self.head(latent)      # [B, C_out,   H, W]
        return u_hat

    # ------- Utilities to cleanly transition to Stage-2 -------
    @torch.no_grad()
    def encode(self, u_t: torch.Tensor) -> torch.Tensor:
        """
        Feature extractor for Stage-2:
        u_t: [B, C_in, H, W] -> latent: [B, C_latent, H, W]
        """
        return self.backbone(u_t)

    def backbone_state_dict(self):
        """Save just the FNO backbone weights for Stage-2."""
        return self.backbone.state_dict()

    def load_backbone_state_dict(self, sd):
        """Restore backbone weights (if you split training files)."""
        self.backbone.load_state_dict(sd)
