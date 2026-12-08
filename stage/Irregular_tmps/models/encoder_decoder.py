import math
import torch
import torch.nn as nn

class FourierFeatures(nn.Module):

    def __init__(self, coord_dim: int, num_frequencies: int = 16, sigma: float = 1.0):
        super().__init__()
        self.coord_dim = coord_dim
        self.num_frequencies = num_frequencies
        Bmat = torch.randn(coord_dim, num_frequencies) * sigma
        self.register_buffer("B", Bmat)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: [B, N, C]
        proj = 2 * math.pi * coords @ self.B    # [B, N, F]
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)  # [B, N, 2F]


class CrossAttentionBlock(nn.Module):
#Q comes from the target domain (latent or query tokens),
   # K,V come from the source domain (input tokens or latent).
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        upd, _ = self.cross(q, kv, kv)    
        y = q_tokens + upd                 
        y = y + self.ffn(y)               
        return y



class PerceiverIOEncoder(nn.Module):
    def __init__(
        self,
        coord_dim_x: int,
        in_channels: int,
        d_model: int = 64,
        num_latents: int = 256,   # M 
        nhead: int = 4,
        num_write_layers: int = 1,
        fourier_x: int = 16,
        use_time_as_coord: bool = False,
        fourier_t: int = 8,
        dropout: float = 0.1,
        context_dim: int = 0,     # e.g., Δt (1) or [Δt, ν] (2)
        use_input_preencoder: bool = True,
    ):
        super().__init__()
        self.ff_x = FourierFeatures(coord_dim_x, num_frequencies=fourier_x, sigma=1.0)
        self.use_time_as_coord = use_time_as_coord
        if use_time_as_coord:
            self.ff_t = FourierFeatures(coord_dim=1, num_frequencies=fourier_t, sigma=1.0)

        token_in_dim = in_channels + 2 * fourier_x
        if use_time_as_coord:
            token_in_dim += 2 * fourier_t

        self.use_input_pre = use_input_preencoder
        if use_input_preencoder:
            self.input_pre = nn.Sequential(
                nn.Linear(token_in_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.input_proj = nn.Linear(token_in_dim, d_model)

      
        self.num_latents = num_latents
        self.d_model = d_model
        self.Z0 = nn.Parameter(torch.randn(1, num_latents, d_model) / math.sqrt(d_model))

        # Optional global FiLM (e.g., Δt)
        self.context_dim = context_dim
        if context_dim > 0:
            self.film = nn.Linear(context_dim, 2 * d_model) 

       
        self.write_layers = nn.ModuleList([
            CrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout)
            for _ in range(num_write_layers)
        ])

    def forward(self, values: torch.Tensor, x: torch.Tensor, t: torch.Tensor = None, context: torch.Tensor = None):

        B, N, _ = values.shape
        fx = self.ff_x(x)                     
        feats = [values, fx]
        if self.use_time_as_coord:
            assert t is not None, "t is required when use_time_as_coord=True"
            ft = self.ff_t(t)                   
            feats.append(ft)
        tokens = torch.cat(feats, dim=-1)        

        if self.use_input_pre:
            X = self.input_pre(tokens)          
        else:
            X = self.input_proj(tokens)          

        Z = self.Z0.expand(B, self.num_latents, self.d_model)
        if self.context_dim > 0:
            assert context is not None, "context is required when context_dim>0"
            gb = self.film(context)              # [B, 2D]
            gamma, beta = torch.chunk(gb, 2, dim=-1)
            Z = (1.0 + torch.tanh(gamma)).unsqueeze(1) * Z + beta.unsqueeze(1)
        for layer in self.write_layers:
            Z = layer(Z, X)                      # [B, M, D]

        return Z


#DECODER

class PerceiverIODecoderST(nn.Module):
  
    def __init__(
        self,
        coord_dim_x: int,
        d_model: int = 64,
        nhead: int = 4,
        fourier_x: int = 16,
        use_time_as_coord: bool = True,
        fourier_t: int = 8,
        dropout: float = 0.1,
        query_mlp_layers: int = 1,
        out_channels: int = 1,
    ):
        super().__init__()
        self.ff_x = FourierFeatures(coord_dim_x, num_frequencies=fourier_x, sigma=1.0)
        self.use_time_as_coord = use_time_as_coord
        if use_time_as_coord:
            self.ff_t = FourierFeatures(coord_dim=1, num_frequencies=fourier_t, sigma=1.0)

        q_in = 2 * fourier_x
        if use_time_as_coord:
            q_in += 2 * fourier_t

        # lift query features to model dim
        mlp = [nn.Linear(q_in, d_model), nn.GELU()]
        for _ in range(query_mlp_layers - 1):
            mlp += [nn.Linear(d_model, d_model), nn.GELU()]
        self.query_lift = nn.Sequential(*mlp)

        self.read_block = CrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout)
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_channels),
        )

    def forward(self, Z: torch.Tensor, x_query: torch.Tensor, t_query: torch.Tensor = None) -> torch.Tensor:

        fx = self.ff_x(x_query)                  
        feats = [fx]
        if self.use_time_as_coord:
            assert t_query is not None, "t_query is required when use_time_as_coord=True"
            ft = self.ff_t(t_query)              
            feats.append(ft)
        q_tokens = torch.cat(feats, dim=-1)       
        q_tokens = self.query_lift(q_tokens)     

        Y = self.read_block(q_tokens, Z)         
        y_hat = self.out_head(Y)              
        return y_hat
