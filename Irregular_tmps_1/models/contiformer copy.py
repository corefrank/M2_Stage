# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import Optional
import math
import torch
from torch import nn
import torch.nn.functional as F

from typing import Optional
from pathlib import Path

import torch
from torch import nn

#from utilsd.config import Registry








import math

from torch import nn
import torch


class PositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/d_model))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        \text{where pos is the word position and i is the embed idx)
    Args:
        d_model: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=5000).
    Examples:
        >>> pos_encoder = PositionalEncoding(d_model)
    """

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
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        Examples:
            >>> output = pos_encoder(x)
        """

        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class PositionEmbedding(nn.Module):
    def __init__(self, emb_type: str, input_size: int, max_len: int = 5000, dropout=0.1):
        """Addictive position embedding on time-series data.

        Args:
            emb_type: The type of embedding.
            Can be learn or static. If learn, the embedding is learned as the model parameter.
            If static, apply the sinusoidal encoding.
            input_size: Dimension of the input.
            max_len: Maximum length of the input.

        Raises:
            ValueError: If emb_type is not learn or static.
        """
        super().__init__()
        self.emb_type = emb_type
        if emb_type == "learn":
            self.emb = nn.Embedding(max_len, input_size)
        elif emb_type == "static":
            self.emb = PositionalEncoding(input_size, max_len=max_len, dropout=dropout)
        else:
            raise ValueError("Unknown embedding type: {}".format(emb_type))

    def forward(self, x):
        if self.emb_type in ["", "learn"]:
            embedding = self.emb(torch.arange(end=x.size()[1], device=x.device))
            embedding = embedding.repeat([x.size()[0], 1, 1])
            x = x + embedding
        elif self.emb_type == "static":
            x = self.emb(x.transpose(0, 1)).transpose(0, 1)

        return x








from inspect import signature
import torch
from torch import nn
from torchdiffeq import odeint_adjoint as odeint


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
        return self._layer(x) * torch.sigmoid(self._hyper_gate(t.view(-1, 1))) \
               + self._hyper_bias(t.view(-1, 1))


class DiffEqWrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, t, y):
        if len(signature(self.module.forward).parameters) == 1:
            return self.module(y)
        if len(signature(self.module.forward).parameters) == 2:
            return self.module(t, y)
        raise ValueError("Differential equation needs to either take (t, y) or (y,) as input.")

    def __repr__(self):
        return self.module.__repr__()


def diffeq_wrapper(layer):
    return DiffEqWrapper(layer)


class SequentialDiffEq(nn.Module):
    """A container for a sequential chain of layers. Supports both regular and diffeq layers.
    """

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
        self.dim = dim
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
        """
        t0: start time of shape [n]
        t1: end time of shape [n]
        x0: initial state of shape [n, d]
        """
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
            (t0, t1, torch.zeros(1).to(x0[0]), x0),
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
        """Solves the same dynamics but uses a dummy variable that always integrates [0, 1]."""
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

    def extra_repr(self):
        return f"method={self.method}, atol={self.atol}, rtol={self.rtol}, energy={self.energy_regularization}"


ACTFNS = {
    "softplus": (lambda dim: nn.Softplus()),
    "tanh": (lambda dim: nn.Tanh()),
    "swish": TimeDependentSwish,
    "relu": (lambda dim: nn.ReLU()),
    'leakyrelu': (lambda dim: nn.LeakyReLU()),
    'sigmoid': (lambda dim: nn.Sigmoid()),
}

LAYERTYPES = {
    "concatsquash": ConcatSquashLinear,
    "concat": ConcatLinear_v2,
    "concatlinear": ConcatLinear_v2,
    "concatnorm": ConcatLinearNorm,
}


def build_fc_odefunc(dim=2, hidden_dims=[64, 64, 64], out_dim=None, nonzero_dim=None, actfn="softplus",
                     layer_type="concat",
                     zero_init=True, actfirst=False):
    assert layer_type in LAYERTYPES, f"layer_type must be one of {LAYERTYPES.keys()} but was given {layer_type}"
    layer_fn = LAYERTYPES[layer_type]
    if layer_type == "concatlinear":
        hidden_dims = None

    nonzero_dim = dim if nonzero_dim is None else nonzero_dim
    out_dim = out_dim or hidden_dims[-1]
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
        # zero out weights for auxiliary inputs.
        layers[0]._layer.weight.data[:, nonzero_dim:].fill_(0)

    if zero_init:
        for m in layers[-2].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)

    return SequentialDiffEq(*layers)








import torch


def _setup_hermite_cubic_coeffs_w_backward_differences(times, coeffs, derivs, device=None):
    """Compute backward hermite from linear coeffs."""
    x_prev = coeffs[..., :-1, :]
    x_next = coeffs[..., 1:, :]
    # Let x_0 - x_{-1} = x_1 - x_0
    derivs_prev = torch.cat((derivs[..., [0], :], derivs[..., :-1, :]), axis=-2)
    derivs_next = derivs
    x_diff = x_next - x_prev
    t_diff = (times[1:] - times[:-1]).unsqueeze(-1)
    # Coeffs
    a = x_prev
    b = derivs_prev
    two_c = 2 * (3 * (x_diff / t_diff - b) - derivs_next + derivs_prev) / t_diff
    three_d = (1 / t_diff ** 2) * (derivs_next - b) - (two_c) / t_diff
    coeffs = torch.cat([a, b, two_c, three_d], dim=-1).to(device)
    return coeffs


def hermite_cubic_coefficients_with_backward_differences(x, t=None):
    """Computes the coefficients for hermite cubic splines with backward differences.

    Arguments:
        As `torchcde.linear_interpolation_coeffs`.

    Returns:
        A tensor, which should in turn be passed to `torchcde.CubicSpline`.
    """
    # Linear coeffs
    coeffs = linear_interpolation_coeffs(x, t=t)

    if t is None:
        t = torch.linspace(0, coeffs.size(-2) - 1, coeffs.size(-2), dtype=coeffs.dtype, device=coeffs.device)

    # Linear derivs
    derivs = (coeffs[..., 1:, :] - coeffs[..., :-1, :]) / (t[1:] - t[:-1]).unsqueeze(-1)

    # Use the above to compute hermite coeffs
    hermite_coeffs = _setup_hermite_cubic_coeffs_w_backward_differences(t, coeffs, derivs, device=coeffs.device)

    return hermite_coeffs


def linear_interpolation_coeffs(x, t):
    coeffs = []
    for i in range(x.size(0)):
        index = torch.where(~torch.isnan(x[i, :, 0]))[0]

        if len(index) == 1:
            coeff = x[i][index[0]].unsqueeze(0)
        elif len(index) == 0:
            coeff = torch.zeros_like(x[i])
        else:
            coeff = x[i].clone()
            if coeff[0].isnan().any():
                coeff[:index[0], :] = x[i][index[0]].unsqueeze(0)
            if coeff[-1].isnan().any():
                coeff[index[-1] + 1:, :] = x[i][index[-1]].unsqueeze(0)
            for (pre, post) in zip(index[:-1], index[1:]):
                rate = []
                for j in range(pre + 1, post):
                    rate.append(((t[j] - t[pre]) / (t[post] - t[pre])))
                rate = torch.tensor(rate).to(coeff)
                coeff[pre + 1: post] = x[i][pre].unsqueeze(0) \
                                       + rate.unsqueeze(-1) * (x[i][post] - x[i][pre]).unsqueeze(0)
        coeffs.append(coeff.unsqueeze(0))
    return torch.cat(coeffs, dim=0)










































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
            1: torch.tensor([2]),
            2: torch.tensor([1, 1]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692])
        }
        self.gauss_legendre = {
            1: torch.tensor([0]),
            2: torch.tensor([-0.57735, 0.57735]),
            3: torch.tensor([-0.77459, 0, 0.77459]),
            4: torch.tensor([-0.86113, -0.33998, 0.33998, 0.86113]),
            5: torch.tensor([-0.90618, -0.53846, 0, 0.53846, 0.90618])
        }

        self.nlinspace = args_interp.nlinspace
        self.approximate_method = args_interp.approximate_method
        self.interpolation = args_interp.interpolate
        self.linear_type = args_interp.linear_type
        if self.approximate_method == 'bilinear':
            self.nlinspace = 1
        self.atol = args_interp.itol
        self.d_model = d_model

    def pre_integrals(self, x, t):
        """
        x: hidden state of shape: [B, T, D]
        t: event time of shape: [B, T]
        """
        # fill PAD in t with the last observed time
        pad_num = torch.sum(t[:, 1:] == PAD, dim=-1)

        T = t.clone()
        for i in range(t.size(0)):
            if pad_num[i] == 0:
                continue
            T[i][-pad_num[i]:] = T[i][-pad_num[i] - 1]

        tt, sort_index = torch.unique(T, sorted=True, return_inverse=True)

        xx = torch.full((x.size(0), len(tt), x.size(-1)), float('nan')).to(x)

        r = torch.arange(x.size(0)).reshape(-1, 1).repeat(1, x.size(1)).reshape(-1)

        # fill in non-nan values
        xx[r.numpy(), sort_index.reshape(-1).cpu().numpy(), :] = x.reshape(x.size(0) * x.size(1), -1)  # [B, TT, D]

        # interpolation
        if self.interpolation == 'linear':
            coeffs = linear_interpolation_coeffs(xx, t=tt)
        elif self.interpolation == 'cubic':
            coeffs = hermite_cubic_coefficients_with_backward_differences(xx, t=tt)
        else:
            raise ValueError("Only 'linear' and 'cubic' interpolation methods are implemented.")
        return coeffs, tt

    def forward(self, x, t, approximate_method=None):
        """
            x: hidden state vector for q or k with shape [B, T, D]
            t: event time with shape [B, T]

            Return: [B, T, T, K, D]
        """
        T, Q = t.shape[1], t.shape[1]

        if self.linear_type == 'before':
            x = self.lin_outside(x)

        coeffs, intervals = self.pre_integrals(x, t)
        if self.interpolation == 'linear':
            X = torchcde.LinearInterpolation(coeffs, t=intervals)
        elif self.interpolation == 'cubic':
            X = torchcde.CubicSpline(coeffs, t=intervals)
        else:
            raise ValueError("Only 'linear' and 'cubic' interpolation methods are implemented.")

        t0 = t.unsqueeze(-2).repeat(1, Q, 1)  # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T)  # [B, Q, T]

        approximate_method = approximate_method or self.approximate_method
        if approximate_method == 'bilinear':
            interp_t = torch.cat((t0.unsqueeze(-1), t1.unsqueeze(-1)), dim=-1)
        elif approximate_method == 'gauss':
            interp_rate = self.gauss_legendre[self.nlinspace].to(t0.device)
            interp_t = t0.unsqueeze(-1) + \
                       (t1.unsqueeze(-1) - t0.unsqueeze(-1)) * (interp_rate + 1) / 2
        else:
            interp_t = t1.unsqueeze(-1)

        discret_t = (interp_t / self.atol).long()  # [B, T, T, K]

        linspace_t = torch.linspace(0, t.max().item() + 5 * self.atol, int(t.max().item() / self.atol + 6))
        interp_f = X.evaluate(linspace_t)   # [B, L, D]

        discret_t = discret_t.reshape(t0.shape[0], -1).detach().cpu()  # [B, T * T * K]
        idx = torch.arange(t0.shape[0]).unsqueeze(-1).repeat(1, discret_t.shape[1])  # [B, T * T * K]

        x = interp_f[idx.reshape(-1), discret_t.reshape(-1), ...]
        x = x.reshape(t0.shape[0], t0.shape[1], t0.shape[2], -1, self.d_model)

        if self.linear_type == 'after':
            x = self.lin_outside(x)

        if self.approximate_method == 'bilinear':
            x = x * 0.5
        else:
            x = x * self.gauss_weight[self.nlinspace].to(x).reshape(1, 1, 1, -1, 1) * 0.5

        if not self.norm:
            x = x * (t1 - t0).unsqueeze(-1).unsqueeze(-1)
        return x

    def interpolate(self, x, t, qt, mask=None, approximate_method=None):
        """
            x: hidden state vector for q or k with shape [B, T, D]
            t: event time with shape [B, T]
            qt: query time with shape [B, Q]
            mask: mask for unknown events [B, Q, T]

            Return: [B, Q, T, K, D]
        """

        T, Q = t.shape[1], qt.shape[1]

        # current_times = torch.ones(t.shape[0], Q).to(t.device) * 100000

        if self.linear_type == 'before':
            x = self.lin_outside(x)

        coeffs, intervals = self.pre_integrals(x, t)
        if self.interpolation == 'linear':
            X = torchcde.LinearInterpolation(coeffs, t=intervals)
        elif self.interpolation == 'cubic':
            X = torchcde.CubicSpline(coeffs, t=intervals)
        else:
            raise ValueError("Only 'linear' and 'cubic' interpolation methods are implemented.")

        t0 = t.unsqueeze(-2).repeat(1, Q, 1)  # [B, Q, T]
        t1 = qt.unsqueeze(-1).repeat(1, 1, T)  # [B, Q, T]

        approximate_method = approximate_method or self.approximate_method
        if approximate_method == 'bilinear':
            interp_t = torch.cat((t0.unsqueeze(-1), t1.unsqueeze(-1)), dim=-1)
        elif approximate_method == 'gauss':
            interp_rate = self.gauss_legendre[self.nlinspace].to(t0.device)
            interp_t = t0.unsqueeze(-1) + \
                       (t1.unsqueeze(-1) - t0.unsqueeze(-1)) * (interp_rate + 1) / 2
        else:
            interp_t = t1.unsqueeze(-1)

        # current_times = current_times.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, interp_t.shape[2], interp_t.shape[3])
        # interp_t = torch.min(interp_t, current_times)

        discret_t = (interp_t / self.atol).long()  # [B, Q, T, K]

        linspace_t = torch.linspace(0, qt.max().item() + 5 * self.atol, int(qt.max().item() / self.atol + 6))
        interp_f = X.evaluate(linspace_t)   # [B, L, D]

        discret_t = discret_t.reshape(t0.shape[0], -1).detach().cpu()  # [B, Q * T * K]
        idx = torch.arange(t0.shape[0]).unsqueeze(-1).repeat(1, discret_t.shape[1])  # [B, Q * T * K]

        x = interp_f[idx.reshape(-1), discret_t.reshape(-1), ...]
        x = x.reshape(t0.shape[0], t0.shape[1], t0.shape[2], -1, self.d_model)

        if self.linear_type == 'after':
            x = self.lin_outside(x)

        if self.approximate_method == 'bilinear':
            x = x * 0.5
        else:
            x = x * self.gauss_weight[self.nlinspace].to(x).reshape(1, 1, 1, -1, 1) * 0.5

        if not self.norm:
            x = x * (t1 - t0).reshape(x.size(0), x.size(-2), x.size(-2)).unsqueeze(-1).unsqueeze(-1)

        return x


class ODELinear(nn.Module):
    def __init__(self, d_model, d_out=None, args_ode=None, norm=True):
        super().__init__()
        d_out = d_out or d_model
        self.norm = norm
        if args_ode.linear_type == 'inside':
            self.ode_func = build_fc_odefunc(d_model, out_dim=d_model, actfn=args_ode.actfn, layer_type=args_ode.layer_type,
                                             zero_init=args_ode.zero_init, hidden_dims=[d_model])
        else:
            if args_ode.linear_type == 'before':
                self.ode_func = build_fc_odefunc(d_out, out_dim=d_out, actfn=args_ode.actfn,
                                                 layer_type=args_ode.layer_type,
                                                 zero_init=args_ode.zero_init, hidden_dims=None)
                self.lin_outside = nn.Linear(d_model, d_out)
                nn.init.xavier_uniform_(self.lin_outside.weight)
            else:
                self.ode_func = build_fc_odefunc(d_model, out_dim=d_model, actfn=args_ode.actfn,
                                                 layer_type=args_ode.layer_type,
                                                 zero_init=args_ode.zero_init, hidden_dims=None)
                self.lin_outside = nn.Linear(d_model, d_out)
                nn.init.xavier_uniform_(self.lin_outside.weight)

        self.linear_type = args_ode.linear_type
        self.ode = TimeVariableODE(self.ode_func, atol=args_ode.atol, rtol=args_ode.rtol,
                                   method=args_ode.method, regularize=args_ode.regularize)
        self.approximate_method = args_ode.approximate_method
        self.gauss_weight = {
            1: torch.tensor([2]),
            2: torch.tensor([1, 1]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692])
        }
        self.d_model = d_model
        self.nlinspace = args_ode.nlinspace
        if self.approximate_method in ['bilinear', 'last']:
            self.nlinspace = 1

    def forward(self, x, t, approximate_method=None):
        """
        x: hidden state vector for q or k with shape [B, T, D]
        t: event time with shape [B, T]

        Return: [B, T, T, K, D]
        """

        T, Q = t.shape[1], t.shape[1]
        BS = t.shape[0]

        x0 = x.unsqueeze(-3).repeat(1, Q, 1, 1)  # [B, Q, T, D]
        t0 = t.unsqueeze(-2).repeat(1, Q, 1)  # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T)  # [B, Q, T]

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == 'before':
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(t0, t1, x0, nlinspace=self.nlinspace, gauss=self.approximate_method == 'gauss')

        if self.linear_type == 'after':
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), BS, Q, T, -1)  # [K, B, Q, T, D]
        y = y.permute(1, 2, 3, 0, 4)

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
            x: hidden state vector for q or k with shape [B, T, D]
            t: event time with shape [B, T]
            qt: query time with shape [B, Q]
            Return: [B, Q, T, K, D]
        """

        T, Q = t.shape[1], qt.shape[1]

        x0 = x.unsqueeze(-3).repeat(1, Q, 1, 1)  # [B, Q, T, D]
        t0 = t.unsqueeze(-2).repeat(1, Q, 1)  # [B, Q, T]
        t1 = qt.unsqueeze(-1).repeat(1, 1, T)  # [B, Q, T]

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == 'before':
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(t0, t1, x0, nlinspace=self.nlinspace, gauss=self.approximate_method == 'gauss')

        if self.linear_type == 'after':
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), -1, Q, T, self.d_model)  # [K, B, Q, T, D]
        y = y.permute(1, 2, 3, 0, 4)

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





def get_cell(cell_type):
    try:
        Cell = getattr(nn, cell_type.upper())
    except Exception:
        raise ValueError(f"Unknown RNN cell type {cell_type}")
    return Cell

#class NETWORKS(metaclass=Registry, name="network"):
#    pass


#@NETWORKS.register_module()
class TSRNN(nn.Module):
    def __init__(
            self,
            cell_type: str,
            emb_dim: int,
            emb_type: str,
            hidden_size: int,
            dropout: float,
            num_layers: int = 1,
            is_bidir: bool = False,
            max_length: Optional[int] = 100,
            input_size: Optional[int] = None,
            weight_file: Optional[Path] = None,
        ):
        """The RNN network for time-series prediction.

        Args:
            cell_type: RNN cell type, e.g. "lstm", "gru", "rnn".
            emb_dim: embedding dimension.
            emb_type: "static" or "learn", static or learnable embedding.
            hidden_size: hidden size of the RNN cell.
            dropout: Dropout rate.
            num_layers: Number of layers of the RNN cell.
            is_bidir: Whether to use bidirectional RNN.
            max_length: Maximum length of the input sequence.
            input_size: Input size of the time-series data.
            weight_file: Path to the pretrained model.

        Raises:
            ValueError: If `cell_type` is not supported.
            ValueError: If `emb_type` is not supported.
        """
        super().__init__()
        Cell = get_cell(cell_type)
        if input_size is not None:
            self.encoder = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU())
        else:
            self.encoder = None

        self.temporal_encoder = Cell(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=is_bidir,
            dropout=dropout,
        )

        if emb_dim != 0:
            self.emb = PositionEmbedding(emb_type, input_size, max_length, dropout=dropout)

        self.emb_dim = emb_dim
        self.__output_size = hidden_size * 2 if is_bidir else hidden_size
        self.__hidden_size = hidden_size

        if weight_file is not None:
            self.load_state_dict(torch.load(weight_file, map_location="cpu"))

    @property
    def output_size(self):
        return self.__output_size

    @property
    def hidden_size(self):
        return self.__hidden_size

    def forward(self, inputs):
        # positional encoding
        if self.emb_dim > 0:
            inputs = self.emb(inputs)

        # non-regressive encoder
        if self.encoder is not None:
            z = self.encoder(inputs)
        else:
            z = inputs

        # regressive encoder
        rnn_outs, _ = self.temporal_encoder(z)

        return rnn_outs, rnn_outs[:, -1, :]















#开始

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module"""

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1, normalize_before=True, args_ode=None):
        super().__init__()

        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        assert d_model == n_head * d_k
        assert d_model == n_head * d_v

        self.w_qs = InterpLinear(d_model, n_head * d_k, args_ode)
        self.w_ks = ODELinear(d_model, n_head * d_k, args_ode)
        self.w_vs = ODELinear(d_model, n_head * d_v, args_ode)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)

        self.attention = ScaledDotProductAttention(temperature=d_k**0.5, attn_dropout=dropout)

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, t, mask=None):
        d_k, n_head = self.d_k, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q, t).view(sz_b, len_q, len_q, -1, n_head, d_k)
        k = self.w_ks(k, t).view(sz_b, len_k, len_k, -1, n_head, d_k)
        v = self.w_vs(v, t).view(sz_b, len_v, len_v, -1, n_head, d_k)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.permute(0, 4, 1, 2, 3, 5), k.permute(0, 4, 1, 2, 3, 5), v.permute(0, 4, 1, 2, 3, 5)

        if mask is not None:
            mask = mask.unsqueeze(1)  # For head axis broadcasting.

        output, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output += residual

        if not self.normalize_before:
            output = self.layer_norm(output)
        return output, attn

    def interpolate(self, q, k, v, t, qt, mask=None):
        d_k, n_head = self.d_k, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        len_qt = qt.size(1)

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs.interpolate(q, t, qt, mask=mask).view(sz_b, len_qt, len_q, -1, n_head, d_k)
        k = self.w_ks.interpolate(k, t, qt).view(sz_b, len_qt, len_k, -1, n_head, d_k)
        v = self.w_vs.interpolate(v, t, qt).view(sz_b, len_qt, len_v, -1, n_head, d_k)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.permute(0, 4, 1, 2, 3, 5), k.permute(0, 4, 1, 2, 3, 5), v.permute(0, 4, 1, 2, 3, 5)

        if mask is not None:
            mask = mask.unsqueeze(1)  # For head axis broadcasting.

        output, _ = self.attention.interpolate(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        output = output.transpose(1, 2).contiguous().view(sz_b, len_qt, -1)
        output = self.fc(output)

        return output


class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward neural network."""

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


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention"""

    def __init__(self, temperature, attn_dropout=0.2):
        super().__init__()

        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        # if q is ODELinear, attn = (q.transpose(2, 3).flip(dims=[-2]) / self.temperature * k).sum(dim=-1).sum(dim=-1)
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


class Encoder(nn.Module):
    """A encoder model with self attention mechanism."""

    def __init__(
            self,
            d_model,
            d_inner,
            n_layers,
            n_head,
            d_k,
            d_v,
            dropout,
            args,
            add_pe=False,
            normalize_before=False,
    ):
        super().__init__()

        self.d_model = d_model
        self.pe = PositionalEncoding(d_model)
        self.add_pe = add_pe

        # position vector, used for temporal encoding
        self.position_vec = torch.tensor([math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)])

        self.layer_stack = nn.ModuleList(
            [
                EncoderLayer(
                    d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=normalize_before, args=args
                )
                for _ in range(n_layers)
            ]
        )

    def temporal_enc(self, time):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec.to(time.device)
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result

    def forward(self, x, t, mask):
        """Encode event sequences via masked self-attention."""

        tem_enc = self.temporal_enc(t)
        enc_output = x
        if self.add_pe:
            enc_output = self.pe(enc_output)

        for enc_layer in self.layer_stack:
            enc_output += tem_enc
            enc_output, _ = enc_layer(enc_output, t, mask=mask)
        return enc_output


class EncoderLayer(nn.Module):
    """Compose with two layers"""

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


#@NETWORKS.register_module("contiformer")
class ContiFormer(nn.Module):
    """A sequence to sequence model with attention mechanism."""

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

        args_ode = {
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
        }
        args_ode = AttrDict(args_ode)

        self.encoder = Encoder(
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            args=args_ode,
            add_pe=add_pe,
            normalize_before=normalize_before,
        )

        self.d_model = d_model

        if input_size is not None:   # None for hidden state inputs
            self.linear = nn.Linear(input_size, d_model)
        else:
            self.linear = None

        self.max_length = max_length
        self.__output_size = d_model
        self.__hidden_size = d_model

    def forward(self, x, t=None, mask=None):
        if t is None:   # default to regular time series
            t = torch.linspace(0, 1, x.shape[1]).to(x.device)
            t = t.unsqueeze(0).repeat(x.shape[0], 1)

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
