
from typing import Optional
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint  # keep ODE; install torchdiffeq


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        div_term_single = torch.exp(torch.arange(0, d_model - 1, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term_single)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class PositionEmbedding(nn.Module):
    def __init__(self, emb_type: str, input_size: int, max_len: int = 5000, dropout=0.1):
        super().__init__()
        self.emb_type = emb_type
        if emb_type == "learn":
            self.emb = nn.Embedding(max_len, input_size)
        elif emb_type == "static":
            self.emb = PositionalEncoding(input_size, max_len=max_len, dropout=dropout)
        else:
            raise ValueError(f"Unknown embedding type: {emb_type}")

    def forward(self, x):
        if self.emb_type in ["", "learn"]:
            embedding = self.emb(torch.arange(end=x.size()[1], device=x.device))
            embedding = embedding.repeat([x.size()[0], 1, 1])
            x = x + embedding
        elif self.emb_type == "static":
            x = self.emb(x.transpose(0, 1)).transpose(0, 1)
        return x



class ConcatLinear_v2(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)
        self._hyper_bias.weight.data.fill_(0.0)

    def forward(self, t, x):
        return self._layer(x) + self._hyper_bias(t.view(-1, 1))


class ConcatLinearNorm(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)
        self._hyper_bias.weight.data.fill_(0.0)
        self.norm = nn.LayerNorm(dim_out, eps=1e-6)

    def forward(self, t, x):
        return self.norm(self._layer(x) + self._hyper_bias(t.view(-1, 1)))


class ConcatSquashLinear(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)
        self._hyper_gate = nn.Linear(1, dim_out)

    def forward(self, t, x):
        return self._layer(x) * torch.sigmoid(self._hyper_gate(t.view(-1, 1))) + self._hyper_bias(t.view(-1, 1))


class DiffEqWrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, t, y):
        # 有些层（如 TimeDependentSwish）需要 (t, y)，
        # 有些层（如 nn.Softplus/nn.ReLU）只需要 (y)。
        try:
            return self.module(t, y)   # 先尝试 (t, y)
        except TypeError:
            return self.module(y)      # 如果不行，退回 (y,)

    def __repr__(self):
        return self.module.__repr__()


def diffeq_wrapper(layer):
    return DiffEqWrapper(layer)


class SequentialDiffEq(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.ModuleList([diffeq_wrapper(layer) for layer in layers])

    def forward(self, t, x):
        for layer in self.layers:
            x = layer(t, x)
        return x


class TimeDependentSwish(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.beta = nn.Sequential(
            nn.Linear(1, min(64, dim * 4)),
            nn.Softplus(),
            nn.Linear(min(64, dim * 4), dim),
            nn.Softplus(),
        )

    def forward(self, t, x):
        beta = self.beta(t.reshape(-1, 1))
        return x * torch.sigmoid_(x * beta)


class WrapRegularization(torch.autograd.Function):
    @staticmethod
    def forward(ctx, reg, *x):
        ctx.save_for_backward(reg)
        return x

    @staticmethod
    def backward(ctx, *grad_x):
        reg, = ctx.saved_variables
        return (torch.ones_like(reg), *grad_x)


class TimeVariableODE(nn.Module):
    start_time = -1.0
    end_time = 1.0

    def __init__(self, func, atol=1e-6, rtol=1e-6, method="dopri5", energy_regularization=0.01, regularize=False,
                 ortho=False):
        super().__init__()
        self.func = func
        self.atol = atol
        self.rtol = rtol
        self.method = method
        self.energy_regularization = energy_regularization
        self.regularize = regularize
        self.ortho = ortho
        self.nfe = 0
        self.gauss_legendre = {
            1: torch.tensor([-1, 0, 1]),
            2: torch.tensor([-1, -0.57735, 0.57735, 1]),
            3: torch.tensor([-1, -0.77459, 0, 0.77459, 1]),
            4: torch.tensor([-1, -0.86113, -0.33998, 0.33998, 0.86113, 1]),
            5: torch.tensor([-1, -0.90618, -0.53846, 0, 0.53846, 0.90618, 1])
        }

    def integrate(self, t0, t1, x0, nlinspace=1, method=None, gauss=False, save=None, atol=None):
        if save is not None:
            save_timestamp = save
        elif gauss:
            save_timestamp = self.gauss_legendre[nlinspace].to(t0)
        else:
            save_timestamp = torch.linspace(self.start_time, self.end_time, nlinspace + 1).to(t0)
        method = method or self.method
        atol = atol or self.atol

        solution = odeint(
            self,
            (t0, t1, torch.zeros(1, device=x0.device, dtype=x0.dtype), x0),
            save_timestamp,
            rtol=self.rtol,
            atol=self.atol,
            method=method,
            options={"step_size": atol}
        )
        _, _, energy, xs = solution
        if gauss:
            xs = xs[1: -1, ...]
        if self.regularize:
            reg = energy * self.energy_regularization
            return WrapRegularization.apply(reg, xs)[0]
        return xs

    def forward(self, s, state):
        self.nfe += 1
        t0, t1, _, x = state
        ratio = (t1 - t0) / (self.end_time - self.start_time)
        t = (s - self.start_time) * ratio + t0

        with torch.enable_grad():
            dx = self.func(t, x)
            if self.ortho:
                dx = dx - (dx * x).sum(dim=-1, keepdim=True) / (x * x).sum(dim=-1, keepdim=True) * x
            dx = dx * ratio.reshape(-1, *([1] * (dx.ndim - 1)))
            d_energy = torch.sum(dx * dx) / x.numel()
        if not self.training:
            dx = dx.detach()
        return tuple([torch.zeros_like(t0), torch.zeros_like(t1), d_energy, dx])


ACTFNS = {
    "softplus": (lambda dim: nn.Softplus()),
    "tanh": (lambda dim: nn.Tanh()),
    "swish": TimeDependentSwish,
    "relu": (lambda dim: nn.ReLU()),
    "leakyrelu": (lambda dim: nn.LeakyReLU()),
    "sigmoid": (lambda dim: nn.Sigmoid()),
}

LAYERTYPES = {
    "concatsquash": ConcatSquashLinear,
    "concat": ConcatLinear_v2,
    "concatlinear": ConcatLinear_v2,
    "concatnorm": ConcatLinearNorm,
}


def build_fc_odefunc(dim=2, hidden_dims=[64, 64, 64], out_dim=None, nonzero_dim=None, actfn="softplus",
                     layer_type="concat", zero_init=True, actfirst=False):
    assert layer_type in LAYERTYPES
    layer_fn = LAYERTYPES[layer_type]
    if layer_type == "concatlinear":
        hidden_dims = None

    nonzero_dim = dim if nonzero_dim is None else nonzero_dim
    out_dim = out_dim or (hidden_dims[-1] if hidden_dims else dim)
    if hidden_dims:
        dims = [dim] + list(hidden_dims)
        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(layer_fn(d_in, d_out))
            layers.append(ACTFNS[actfn](d_out))
        layers.append(layer_fn(hidden_dims[-1], out_dim))
        layers.append(ACTFNS[actfn](out_dim))
    else:
        layers = [layer_fn(dim, out_dim), ACTFNS[actfn](out_dim)]

    if actfirst and len(layers) > 1:
        layers = layers[1:]

    if nonzero_dim < dim:
        layers[0]._layer.weight.data[:, nonzero_dim:].fill_(0)

    if zero_init:
        for m in layers[-2].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)
    return SequentialDiffEq(*layers)


# =========================
# Pure PyTorch linear interpolation (no torchcde)
# =========================
class LinearInterpolationSimple:
    """
    coeffs: [B, TT, D] on time grid tt:[TT] (non-decreasing).
    evaluate(query_t:[L]) -> [B, L, D]
    """
    def __init__(self, coeffs: torch.Tensor, t: torch.Tensor):
        assert t.ndim == 1 and coeffs.ndim == 3
        self.coeffs = coeffs
        self.tt = t
        assert torch.all(self.tt[1:] >= self.tt[:-1]), "t must be non-decreasing."

    @torch.no_grad()
    def _searchsorted(self, query_t: torch.Tensor) -> torch.Tensor:
        k = torch.searchsorted(self.tt, query_t, right=True)
        k = torch.clamp(k, 1, self.tt.numel() - 1)
        return k

    def evaluate(self, query_t: torch.Tensor) -> torch.Tensor:
        B, TT, D = self.coeffs.shape
        L = query_t.shape[0]
        k = self._searchsorted(query_t)   # [L]
        k0 = k - 1

        t0 = self.tt[k0]                 # [L]
        t1 = self.tt[k]                  # [L]
        denom = (t1 - t0).clamp_min(1e-12)
        alpha = ((query_t - t0) / denom).view(1, L, 1)

        c0 = self.coeffs[:, k0, :]       # [B, L, D]
        c1 = self.coeffs[:, k,  :]       # [B, L, D]
        return c0 + alpha * (c1 - c0)    # [B, L, D]


# =========================
# InterpLinear & ODELinear
# =========================
PAD = 0

class InterpLinear(nn.Module):
    def __init__(self, d_model, d_out=None, args_interp=None, norm=True):
        super().__init__()
        d_out = d_out or d_model
        if args_interp.linear_type != 'inside':
            self.lin_outside = nn.Linear(d_model, d_out)
            nn.init.xavier_uniform_(self.lin_outside.weight)
        self.norm = norm

        self.gauss_weight = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }
        self.gauss_legendre = {
            1: torch.tensor([0.0]),
            2: torch.tensor([-0.57735, 0.57735]),
            3: torch.tensor([-0.77459, 0.0, 0.77459]),
            4: torch.tensor([-0.86113, -0.33998, 0.33998, 0.86113]),
            5: torch.tensor([-0.90618, -0.53846, 0.0, 0.53846, 0.90618]),
        }

        self.nlinspace = args_interp.nlinspace
        self.approximate_method = args_interp.approximate_method   # 'last' | 'bilinear' | 'gauss'
        self.interpolation = args_interp.interpolate               # 'linear' (this file)
        self.linear_type = args_interp.linear_type                 # 'inside' | 'before' | 'after'
        if self.approximate_method == 'bilinear':
            self.nlinspace = 1
        self.atol = args_interp.itol
        self.d_model = d_model

    def _build_interp_times(self, t0, t1):
        if self.approximate_method == 'bilinear':
            interp_t = torch.cat((t0.unsqueeze(-1), t1.unsqueeze(-1)), dim=-1)  # K=2
        elif self.approximate_method == 'gauss':
            interp_rate = self.gauss_legendre[self.nlinspace].to(t0.device)
            interp_t = t0.unsqueeze(-1) + (t1.unsqueeze(-1) - t0.unsqueeze(-1)) * (interp_rate + 1) / 2
        else:
            interp_t = t1.unsqueeze(-1)  # 'last'
        return interp_t

    def _pre_integrals(self, x, t):
        """
        x: [B, T, D], t: [B, T]
        返回 (coeffs:[B, TT, D], tt:[TT])，将 batch 所有时间并到一个全局网格上，并线性填充缺失。
        """
        B, T, D = x.shape
        # 填充 PAD（若存在）
        pad_num = torch.sum(t[:, 1:] == PAD, dim=-1)
        T_filled = t.clone()
        for i in range(B):
            if pad_num[i] > 0:
                T_filled[i, -pad_num[i]:] = T_filled[i, -pad_num[i]-1]

        tt, inv = torch.unique(T_filled, sorted=True, return_inverse=True)  # tt:[TT], inv:[B*T]
        TT = tt.numel()
        coeffs = torch.full((B, TT, D), float('nan'), dtype=x.dtype, device=x.device)
        inv_bt = inv.view(B, T)

        # 用纯 torch 方式填入已知点，避免 numpy 索引
        for b in range(B):
            coeffs[b].index_copy_(0, inv_bt[b], x[b])  # 在 inv_bt[b] 位置拷贝 x[b] 到 coeffs[b]

            # 首个/末个已知点：用 nonzero 规避 bool argmax cuda
            known_mask = ~torch.isnan(coeffs[b, :, 0])
            known_idx = torch.nonzero(known_mask, as_tuple=False).flatten()
            if known_idx.numel() == 0:
                # 全 NaN，退化为 0
                coeffs[b].fill_(0.)
                continue
            first = int(known_idx[0].item())
            last  = int(known_idx[-1].item())

            if first > 0:
                coeffs[b, :first, :] = coeffs[b, first:first+1, :]
            if last < TT - 1:
                coeffs[b, last+1:, :] = coeffs[b, last:last+1, :]

            # 中间缺失段线性插值
            known_mask = ~torch.isnan(coeffs[b, :, 0])
            known_idx = torch.nonzero(known_mask, as_tuple=False).flatten()
            for i0, i1 in zip(known_idx[:-1], known_idx[1:]):
                i0 = int(i0.item()); i1 = int(i1.item())
                if i1 == i0 + 1:
                    continue
                t0 = tt[i0]
                t1 = tt[i1]
                mids = torch.arange(i0 + 1, i1, device=x.device)
                alpha = ((tt[mids] - t0) / (t1 - t0)).unsqueeze(-1)  # [M,1]
                coeffs[b, mids, :] = coeffs[b, i0, :].unsqueeze(0) + alpha * (coeffs[b, i1, :] - coeffs[b, i0, :]).unsqueeze(0)
        return coeffs, tt

    def forward(self, x, t, approximate_method=None):
        """
        x: [B, T, D], t: [B, T]
        返回: [B, T, T, K, D]（K 取决于 approximate_method）
        """
        B, T, D = x.shape
        Q = T
        if self.linear_type == 'before':
            x = self.lin_outside(x)

        coeffs, intervals = self._pre_integrals(x, t)
        if self.interpolation != 'linear':
            raise ValueError("This single-file implementation supports 'linear' only.")
        X = LinearInterpolationSimple(coeffs, intervals)

        t0 = t.unsqueeze(-2).repeat(1, Q, 1)  # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T)  # [B, T, T]
        approximate_method = approximate_method or self.approximate_method
        interp_t = self._build_interp_times(t0, t1)               # [B, Q, T, K]
        K = interp_t.size(-1)

        # 统一构造查询网格并评估
        max_t = torch.max(interp_t)
        linspace_t = torch.linspace(0, max_t.item(), int(max_t.item() / self.atol) + 2, device=t.device)
        interp_f = X.evaluate(linspace_t)  # [B, L, D]

        discret_t = (interp_t / self.atol).clamp_min(0).long()
        L = linspace_t.numel()
        discret_t = discret_t.clamp_max(L - 1)

        B, L, D = interp_f.shape
        # 安全：确保落在 [0, L-1]
        discret_t = discret_t.clamp_min(0).clamp_max(L - 1)

        # 高级索引：sampled[b,q,t,k,:] = interp_f[b, discret_t[b,q,t,k], :]
        b_idx = torch.arange(B, device=interp_f.device).view(B, 1, 1, 1).expand_as(discret_t)  # [B,Q,T,K]
        sampled = interp_f[b_idx, discret_t, :]  # [B,Q,T,K,D]

        out = sampled
        if self.linear_type == 'after':
            out = self.lin_outside(out)

        if approximate_method == 'bilinear':
            out = out * 0.5
        elif approximate_method == 'gauss':
            w = self.gauss_weight[self.nlinspace].to(out).view(1, 1, 1, K, 1)
            out = out * w * 0.5
        else:
            out = out[..., -1, :]  # [B,Q,T,D]

        if not self.norm:
            out = out * (t1 - t0).unsqueeze(-1).unsqueeze(-1)
        return out

    def interpolate(self, x, t, qt, mask=None, approximate_method=None):
        """
        x:[B,T,D], t:[B,T], qt:[B,Q]  -> [B,Q,T,K(or1),D]
        """
        B, T, D = x.shape
        if self.linear_type == 'before':
            x = self.lin_outside(x)

        coeffs, intervals = self._pre_integrals(x, t)
        if self.interpolation != 'linear':
            raise ValueError("This single-file implementation supports 'linear' only.")
        X = LinearInterpolationSimple(coeffs, intervals)

        t0 = t.unsqueeze(-2).repeat(1, qt.size(1), 1)    # [B,Q,T]
        t1 = qt.unsqueeze(-1).repeat(1, 1, T)            # [B,Q,T]
        approximate_method = approximate_method or self.approximate_method
        interp_t = self._build_interp_times(t0, t1)      # [B,Q,T,K]
        K = interp_t.size(-1)

        max_t = torch.max(interp_t)
        linspace_t = torch.linspace(0, max_t.item(), int(max_t.item() / self.atol) + 2, device=t.device)
        interp_f = X.evaluate(linspace_t)  # [B,L,D]

        discret_t = (interp_t / self.atol).clamp_min(0).long()
        L = linspace_t.numel()
        discret_t = discret_t.clamp_max(L - 1)

        B, L, D = interp_f.shape
        discret_t = discret_t.clamp_min(0).clamp_max(L - 1)
        b_idx = torch.arange(B, device=interp_f.device).view(B, 1, 1, 1).expand_as(discret_t)
        out = interp_f[b_idx, discret_t, :]  # [B,Q,T,K,D]

        if self.linear_type == 'after':
            out = self.lin_outside(out)

        if approximate_method == 'bilinear':
            out = out * 0.5
        elif approximate_method == 'gauss':
            w = self.gauss_weight[self.nlinspace].to(out).view(1, 1, 1, K, 1)
            out = out * w * 0.5
        else:
            out = out[..., -1:, :]  # [B,Q,T,1,D]

        if not self.norm:
            out = out * (t1 - t0).reshape(out.size(0), out.size(1), out.size(2)).unsqueeze(-1).unsqueeze(-1)
        return out


class ODELinear(nn.Module):
    def __init__(self, d_model, d_out=None, args_ode=None, norm=True):
        super().__init__()
        d_out = d_out or d_model
        self.norm = norm
        if args_ode.linear_type == 'inside':
            self.ode_func = build_fc_odefunc(d_model, out_dim=d_model, actfn=args_ode.actfn,
                                             layer_type=args_ode.layer_type, zero_init=args_ode.zero_init,
                                             hidden_dims=[d_model])
        else:
            if args_ode.linear_type == 'before':
                self.ode_func = build_fc_odefunc(d_out, out_dim=d_out, actfn=args_ode.actfn,
                                                 layer_type=args_ode.layer_type, zero_init=args_ode.zero_init,
                                                 hidden_dims=None)
                self.lin_outside = nn.Linear(d_model, d_out)
                nn.init.xavier_uniform_(self.lin_outside.weight)
            else:
                self.ode_func = build_fc_odefunc(d_model, out_dim=d_model, actfn=args_ode.actfn,
                                                 layer_type=args_ode.layer_type, zero_init=args_ode.zero_init,
                                                 hidden_dims=None)
                self.lin_outside = nn.Linear(d_model, d_out)
                nn.init.xavier_uniform_(self.lin_outside.weight)

        self.linear_type = args_ode.linear_type
        self.ode = TimeVariableODE(self.ode_func, atol=args_ode.atol, rtol=args_ode.rtol,
                                   method=args_ode.method, regularize=args_ode.regularize)
        self.approximate_method = args_ode.approximate_method
        self.gauss_weight = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }
        self.d_model = d_model
        self.nlinspace = args_ode.nlinspace
        if self.approximate_method in ['bilinear', 'last']:
            self.nlinspace = 1

    def forward(self, x, t, approximate_method=None):
        """
        x: [B, T, D]; t:[B, T] -> [B, T, T, K(or1), D]
        """
        T = t.shape[1]
        BS = t.shape[0]
        x0 = x.unsqueeze(-3).repeat(1, T, 1, 1)  # [B, Q=T, T, D]
        t0 = t.unsqueeze(-2).repeat(1, T, 1)     # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T)     # [B, Q, T]

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == 'before':
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(t0, t1, x0, nlinspace=self.nlinspace, gauss=self.approximate_method == 'gauss')

        if self.linear_type == 'after':
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), BS, T, T, -1).permute(1, 2, 3, 0, 4)  # [B, Q, T, K, D]

        approximate_method = approximate_method or self.approximate_method
        if approximate_method == 'bilinear':
            y = y * 0.5
        elif approximate_method == 'gauss':
            y = y * self.gauss_weight[self.nlinspace].to(x).reshape(1, 1, 1, -1, 1) * 0.5
        else:
            y = y[..., -1, :]
        if not self.norm:
            y = y * (t1 - t0).reshape(x.size(0), x.size(-2), x.size(-2)).unsqueeze(-1).unsqueeze(-1)
        return y

    def interpolate(self, x, t, qt, approximate_method=None):
        """
        x:[B,T,D], t:[B,T], qt:[B,Q] -> [B,Q,T,K(or1),D]
        """
        Q = qt.shape[1]
        x0 = x.unsqueeze(-3).repeat(1, Q, 1, 1)
        t0 = t.unsqueeze(-2).repeat(1, Q, 1)
        t1 = qt.unsqueeze(-1).repeat(1, 1, t.shape[1])

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == 'before':
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(t0, t1, x0, nlinspace=self.nlinspace, gauss=self.approximate_method == 'gauss')

        if self.linear_type == 'after':
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), -1, Q, t.shape[1], self.d_model).permute(1, 2, 3, 0, 4)

        approximate_method = approximate_method or self.approximate_method
        if approximate_method == 'bilinear':
            y = y * 0.5
        elif approximate_method == 'gauss':
            y = y * self.gauss_weight[self.nlinspace].to(x).reshape(1, 1, 1, -1, 1) * 0.5
        else:
            y = y[..., -1:, :]
        if not self.norm:
            y = y * (t1 - t0).reshape(x.size(0), x.size(-2), x.size(-2)).unsqueeze(-1).unsqueeze(-1)
        return y


# =========================
# Continuous-time Transformer
# =========================
class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs); self.__dict__ = self

class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.2):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        attn = (q / self.temperature * k).sum(dim=-1).sum(dim=-1)
        if mask is not None:
            attn = attn.masked_fill(mask, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = (attn.unsqueeze(-1) * v.sum(dim=-2)).sum(dim=-2)
        return output, attn

    def interpolate(self, q, k, v, mask=None):
        attn = (q / self.temperature * k).sum(dim=-1).sum(dim=-1)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = F.softmax(attn, dim=-1)
        output = (attn.unsqueeze(-1) * v.sum(dim=-2)).sum(dim=-2)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1, normalize_before=True, args_ode=None):
        super().__init__()
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        assert d_model == n_head * d_k == n_head * d_v

        self.w_qs = InterpLinear(d_model, n_head * d_k, args_ode)
        self.w_ks = ODELinear(d_model, n_head * d_k, args_ode)
        self.w_vs = ODELinear(d_model, n_head * d_v, args_ode)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)
        self.attention = ScaledDotProductAttention(temperature=d_k**0.5, attn_dropout=dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, t, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        B, Lq, Lk, Lv = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        q = self.w_qs(q, t).reshape(B, Lq, Lk, -1, n_head, d_k)   # 第二维改 Lk
        k = self.w_ks(k, t).reshape(B, Lk, Lk, -1, n_head, d_k)
        v = self.w_vs(v, t).reshape(B, Lk, Lk, -1, n_head, d_v)   # 最后维改 d_v


        q, k, v = q.permute(0, 4, 1, 2, 3, 5), k.permute(0, 4, 1, 2, 3, 5), v.permute(0, 4, 1, 2, 3, 5)
        if mask is not None:
            mask = mask.unsqueeze(1)

        output, attn = self.attention(q, k, v, mask=mask)
        output = output.transpose(1, 2).contiguous().reshape(B, Lq, -1)
        output = self.dropout(self.fc(output))
        output = output + residual
        if not self.normalize_before:
            output = self.layer_norm(output)
        return output, attn

    def interpolate(self, q, k, v, t, qt, mask=None):
        d_k, d_v, n_head = self.d_k,self.d_v, self.n_head
        B, Lq, Lk, Lv = q.size(0), q.size(1), k.size(1), v.size(1)
        Lqt = qt.size(1)

        q = self.w_qs.interpolate(q, t, qt, mask=mask).reshape(B, Lqt, Lq, -1, n_head, d_k)
        k = self.w_ks.interpolate(k, t, qt).reshape(B, Lqt, Lk, -1, n_head, d_k)
        v = self.w_vs.interpolate(v, t, qt).reshape(B, Lqt, Lv, -1, n_head, d_v)

        q, k, v = q.permute(0, 4, 1, 2, 3, 5), k.permute(0, 4, 1, 2, 3, 5), v.permute(0, 4, 1, 2, 3, 5)
        if mask is not None:
            mask = mask.unsqueeze(1)

        output, _ = self.attention.interpolate(q, k, v, mask=mask)
        output = output.transpose(1, 2).contiguous().reshape(B, Lqt, -1)
        output = self.fc(output)
        return output


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in, d_hid, dropout=0.1, normalize_before=True):
        super().__init__()
        self.normalize_before = normalize_before
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)
        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual
        if not self.normalize_before:
            x = self.layer_norm(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1, normalize_before=True, args=None):
        super().__init__()
        self.slf_attn = MultiHeadAttention(
            n_head, d_model, d_k, d_v, dropout=dropout, normalize_before=normalize_before, args_ode=args
        )
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout, normalize_before=normalize_before)

    def forward(self, x, t, mask=None):
        enc_output, enc_slf_attn = self.slf_attn(x, x, x, t, mask=mask)
        enc_output = self.pos_ffn(enc_output)
        return enc_output, enc_slf_attn


class Encoder(nn.Module):
    def __init__(self, d_model, d_inner, n_layers, n_head, d_k, d_v, dropout, args, add_pe=False, normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.pe = PositionalEncoding(d_model)
        self.add_pe = add_pe
        self.position_vec = torch.tensor([math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)])
        self.layer_stack = nn.ModuleList(
            [EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=normalize_before, args=args)
             for _ in range(n_layers)]
        )

    def temporal_enc(self, time):
        result = time.unsqueeze(-1) / self.position_vec.to(time.device)
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result

    def forward(self, x, t, mask):
        tem = self.temporal_enc(t)
        enc_output = x
        if self.add_pe:
            enc_output = self.pe(enc_output.transpose(0,1)).transpose(0,1)
        for enc_layer in self.layer_stack:
            enc_output += tem
            enc_output, _ = enc_layer(enc_output, t, mask=mask)
        return enc_output


class ContiFormer(nn.Module):
    def __init__(
        self,
        input_size: Optional[int] = None,
        d_model: Optional[int] = 256,
        d_inner: Optional[int] = 1024,
        n_layers: Optional[int] = 4,
        n_head: Optional[int] = 4,
        d_k: Optional[int] = 64,
        d_v: Optional[int] = 64,
        dropout: Optional[float] = 0.1,
        actfn_ode: Optional[str] = "softplus",
        layer_type_ode: Optional[str] = "concat",
        zero_init_ode: Optional[bool] = True,
        atol_ode: Optional[float] = 1e-6,
        rtol_ode: Optional[float] = 1e-6,
        method_ode: Optional[str] = "rk4",
        linear_type_ode: Optional[str] = "inside",
        regularize: Optional[bool] = False,
        approximate_method: Optional[str] = "last",
        nlinspace: Optional[int] = 3,
        interpolate_ode: Optional[str] = "linear",
        itol_ode: Optional[float] = 1e-2,
        add_pe: Optional[bool] = False,
        normalize_before: Optional[bool] = False,
        max_length: int = 100,
    ):
        super().__init__()
        args_ode = AttrDict({
            "actfn": actfn_ode,
            "layer_type": layer_type_ode,
            "zero_init": zero_init_ode,
            "atol": atol_ode,
            "rtol": rtol_ode,
            "method": method_ode,
            "regularize": regularize,
            "approximate_method": approximate_method,
            "nlinspace": nlinspace,
            "linear_type": linear_type_ode,
            "interpolate": interpolate_ode,
            "itol": itol_ode,
        })
        self.encoder = Encoder(
            d_model=d_model, d_inner=d_inner, n_layers=n_layers, n_head=n_head, d_k=d_k, d_v=d_v,
            dropout=dropout, args=args_ode, add_pe=add_pe, normalize_before=normalize_before
        )
        self.d_model = d_model
        self.linear = nn.Linear(input_size, d_model) if input_size is not None else None
        self.max_length = max_length
        self.__output_size = d_model
        self.__hidden_size = d_model

    def forward(self, x, t=None, mask=None):
        if t is None:
            t = torch.linspace(0, 1, x.shape[1], device=x.device).unsqueeze(0).repeat(x.shape[0], 1)
        if self.linear is not None:
            x = self.linear(x)
        enc_output = self.encoder(x, t, mask)
        return enc_output, enc_output[:, -1, :]

    @property
    def output_size(self):
        return self.__output_size

    @property
    def hidden_size(self):
        return self.__hidden_size
