# models/fno_contiformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralop.models import FNO  # pip install neuraloperator / neuralop
# from spiral import ContiFormer   # ← 你可以这样引入你给的 ContiFormer
# 或者在 __init__ 里把一个已经构造好的 contiformer 实例传进来

class SpatialProjector(nn.Module):
    """
    将 FNO latent [B, C, H, W] 投影为一个较小的向量 obs_dim（供 ContiFormer 沿时间维处理），
    同时提供反投影（向量 -> [B, C, H, W]）。
    做法：1x1/3x3卷积降通道 + AvgPool 下采样到 SxS，再 flatten；反向用线性 + 上采样 + 卷积恢复。
    """
    def __init__(self, c_in: int, c_mid: int = 64, c_proj: int = 32, S: int = 8,H: int = 64, W: int = 64):
        #self, c_in: int, c_mid: int = 64, c_proj: int = 32, S: int = 8,H: int = 64, W: int = 64):
                 
        super().__init__()
        self.S, self.H, self.W = S, H, W
        self.enc = nn.Sequential(
            nn.Conv2d(c_in, c_mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c_mid, c_proj, kernel_size=1),
            nn.GELU(),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((S, S))
        self.obs_dim = c_proj * S * S

        self.lin = nn.Linear(self.obs_dim, self.obs_dim)
        self.dec = nn.Sequential(
            nn.Conv2d(c_proj, c_mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c_mid, c_in, kernel_size=1),
        )

    def to_vector(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B,C,H,W] -> [B,obs_dim]
        z = self.enc(z)                      # [B,c_proj,H,W]
        z = self.avgpool(z)                  # [B,c_proj,S,S]
        z = torch.flatten(z, 1)              # [B,obs_dim]
        z = self.lin(z)                      # 稍加非线性
        return z

    def to_map(self, v: torch.Tensor) -> torch.Tensor:
        # v: [B,obs_dim] -> [B,C,H,W]
        B = v.size(0)
        S2 = self.S * self.S
        # 逆 reshape 到 [B,c_proj,S,S]
        z = v.view(B, -1, self.S, self.S)
        # 上采样回 [H,W]
        z = F.interpolate(z, size=(self.H, self.W), mode='bilinear', align_corners=False)
        # 反卷积恢复到 C 通道
        z = self.dec(z)                      # [B,C,H,W]
        return z


class FNOContiFormer(nn.Module):
    """
    A 模式：FNO 编码 → ContiFormer 时间连续注意力 → FNO 解码
    输入：
      - hist_xy: [B, K, 3, H, W]，每帧通道为 [u, X, Y]
      - t_hist:  [B, K]           历史每帧的物理时间（或归一化时间）
      - t_query: [B, 1]           查询时刻（若 None 则由 t_hist[:,-1] + dt 推出）
      - dt:      [B, 1]           预测跨度 Δt（可选；若给出且 t_query=None，用于生成 t_query）
      - T_total: int/float 或 [B,1] 一致的总时长（用于归一化）
      - orig_ts: [L]（可选）ContiFormer 评估的全局时间网格；若 None，默认 linspace(0,1,L=T_total)

    输出：
      - u_pred:  [B, 1, H, W]     在 t_query 处的流场预测
    """
    def __init__(self,
                 H: int = 64, W: int = 64, K: int = 4,
                 n_modes=(16, 16),
                 enc_in_channels: int = 3,    # [u,X,Y]
                 latent_channels: int = 64,   # FNO 编码后的 C_z
                 proj_c_mid: int = 64,
                 proj_c_proj: int = 32,
                 proj_S: int = 8,
                 conti_model: nn.Module = None,    # 传入 ContiFormer 实例，或后续 set_conti()
                 time_norm: str = "auto"           # "auto"|"none"|"custom"
                 ):
        super().__init__()
        self.H, self.W, self.K = H, W, K
        self.latent_channels = latent_channels
        self.time_norm = time_norm

        # --- FNO encoder: [B,3,H,W] -> [B,Cz,H,W]
        self.fno_enc = FNO(
            n_modes=n_modes,
            in_channels=enc_in_channels,
            out_channels=latent_channels,
            hidden_channels=latent_channels,   # 你也可以单独调整
        )

        # --- FNO decoder: [B,Cz,H,W] -> [B,1,H,W]
        self.fno_dec = FNO(
            n_modes=n_modes,
            in_channels=latent_channels,
            out_channels=1,
            hidden_channels=latent_channels,
        )

        # --- 空间投影/反投影： [B,Cz,H,W] <-> [B,obs_dim]
        self.sproj = SpatialProjector(
            c_in=latent_channels, c_mid=proj_c_mid, c_proj=proj_c_proj,
            S=proj_S, H=H, W=W
        )
        self.obs_dim = self.sproj.obs_dim

        # --- ContiFormer 时间模块（外部注入或自建）
        self.conti = conti_model
        # 为了和你的 evaluator 兼容，标明“吃 dt”
        self.accepts_dt = True

    def set_conti(self, conti_model: nn.Module):
        self.conti = conti_model

    @staticmethod
    def _ensure_tensor(x, device, dtype=torch.float32):
        if x is None:
            return None
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=dtype, device=device)
        else:
            x = x.to(device=device, dtype=dtype)
        return x

    def _normalize_time(self, t_hist: torch.Tensor, t_query: torch.Tensor, T_total):
        """
        将时间规范到 [0,1]。Navier-Stokes 常见是索引 0..(T-1) 或 1..T。
        这里统一按 (t - t_min) / (T_total-1) 归一化。
        """
        # T_total 可是标量或 [B,1]；我们转为标量
        if torch.is_tensor(T_total):
            T_total_val = float(T_total.flatten()[0].item())
        else:
            T_total_val = float(T_total)
        denom = max(T_total_val - 1.0, 1e-8)

        # 自动检测最小起点（0 或 1）
        t_min = torch.min(t_hist).item() if self.time_norm == "auto" else 0.0

        t_hist_n = (t_hist - t_min) / denom
        t_query_n = (t_query - t_min) / denom
        return t_hist_n.clamp(0.0, 1.0), t_query_n.clamp(0.0, 1.0)

    def forward(self,
                hist_xy: torch.Tensor,     # [B,K,3,H,W] = [u,X,Y]
                t_hist:  torch.Tensor,     # [B,K]       （物理时刻或索引）
                t_query: torch.Tensor=None,# [B,1]       （若 None 则由 dt 推出）
                dt:      torch.Tensor=None,# [B,1]       （可选）
                T_total=None,              # int/float 或 [B,1]
                orig_ts: torch.Tensor=None # [L]         （可选）
                ) -> torch.Tensor:
        """
        返回在 t_query 的预测 u_pred: [B,1,H,W]
        """
        device = hist_xy.device
        B, K, C, H, W = hist_xy.shape
        assert K == self.K, f"Expect K={self.K}, got {K}"
        assert C >= 1, "hist_xy must contain at least u channel"

        assert self.conti is not None, "请先 set_conti() 或在构造时传入 ContiFormer 实例"

        # ------ 1) 计算 t_query ------
        T_total = self._ensure_tensor(T_total if T_total is not None else (t_hist.max().item()+1), device)
        if (t_query is None) and (dt is not None):
            t_query = t_hist[:, -1:].to(device) + dt.to(device)
        t_query = self._ensure_tensor(t_query, device)  # [B,1]

        # 归一化时间到 [0,1]
        t_hist_n, t_query_n = self._normalize_time(t_hist.to(device), t_query.to(device), T_total)

        # 构造 orig_ts（ContiFormer 全域评估网格）
        if orig_ts is None:
            orig_ts = torch.linspace(0., 1., steps=self.K, device=device)
            #orig_ts = torch.tensor([1.0], device=device)
            #orig_ts = torch.linspace(0., 1., steps=self.K, device=device)
        else:
            orig_ts = orig_ts.to(device)

        # ------ 2) FNO 编码每一帧： [B,3,H,W] -> [B,Cz,H,W] ------
        # 这里我们把 [u,X,Y] 都喂进 encoder（通道=3）
        z_list = []
        for i in range(K):
            z_i = self.fno_enc(hist_xy[:, i, :, :, :])   # [B,Cz,H,W]
            z_list.append(z_i)
        z_seq = torch.stack(z_list, dim=1)               # [B,K,Cz,H,W]

        # ------ 3) 空间投影到向量，拼时间列：samples=[B,K,obs_dim+1] ------
        vec_list = []
        for i in range(K):
            v_i = self.sproj.to_vector(z_seq[:, i])      # [B,obs_dim]
            vec_list.append(v_i)
        vec_seq = torch.stack(vec_list, dim=1)           # [B,K,obs_dim]
        samples = torch.cat([vec_seq, t_hist_n.unsqueeze(-1)], dim=-1)  # [B,K,obs_dim+1]

        # ------ 4) ContiFormer 连续时间注意力：在 orig_ts 上输出序列 ------
        # 期望接口：pred_seq: [B, L, obs_dim]
        pred_seq, _ = self.conti(samples, orig_ts)       # 兼容 spiral.py 的 forward(samples, orig_ts)

        # ------ 5) 取 t_query 对应的时间步（最近邻 index） ------
        # t_query_n ∈ [0,1]，映射到 [0, L-1]
        L = orig_ts.shape[0]
        idx = torch.clamp((t_query_n.flatten() * (L - 1)).round().long(), 0, L - 1)  # [B]
        v_out = pred_seq[torch.arange(B, device=device), idx]  # [B,obs_dim]

        # ------ 6) 反投影成 [B,Cz,H,W] ，经 FNO 解码到物理场 ------
        z_out = self.sproj.to_map(v_out)                 # [B,Cz,H,W]
        u_pred = self.fno_dec(z_out)                     # [B,1,H,W]
        return u_pred
