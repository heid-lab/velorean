"""E(3)-equivariant PaiNN backbone with periodic edges, in plain PyTorch.

Classical MD is parity symmetric, so there are no cross-product or chirality
terms.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from velorean.models.gotennet.ops import Dense


def scatter_add(src: torch.Tensor, index: torch.Tensor, n_out: int) -> torch.Tensor:
    shape = (n_out,) + src.shape[1:]
    return torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(0, index, src)


class BesselBasis(nn.Module):
    """Radial Bessel basis with a smooth polynomial cutoff envelope."""

    def __init__(self, cutoff: float, n_basis: int = 20, p: int = 5):
        super().__init__()
        self.cutoff, self.p = cutoff, p
        self.register_buffer("freqs", math.pi * torch.arange(1, n_basis + 1))

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        """``dist [E]`` -> ``[E, n_basis]``."""
        x = (dist / self.cutoff).clamp(max=1.0)  # [E]
        basis = torch.sin(self.freqs * x[:, None]) / (dist[:, None] + 1e-8)  # [E, n_basis]
        p = self.p
        # Zero at x = 1.  The message does not vanish: filter_net has a bias
        # (see velorean.models.cutoff).
        env = (
            1
            - (p + 1) * (p + 2) / 2 * x**p
            + p * (p + 2) * x ** (p + 1)
            - p * (p + 1) / 2 * x ** (p + 2)
        )  # [E]
        return basis * env[:, None]  # [E, n_basis]


def mlp(f_in: int, f_hidden: int, f_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(f_in, f_hidden), nn.SiLU(), nn.Linear(f_hidden, f_out))


class Interaction(nn.Module):
    """Message passing: neighbours contribute to scalars and vectors."""

    def __init__(self, n_features: int, n_basis: int):
        super().__init__()
        self.n_features = n_features
        self.filter_net = nn.Linear(n_basis, 3 * n_features)
        self.scalar_net = mlp(n_features, n_features, 3 * n_features)

    def forward(self, s, v, edge_index, edge_dir, radial):
        """``s [M, F]``, ``v [M, F, 3]``, ``radial [E, n_basis]`` -> same shapes."""
        src, dst = edge_index[0], edge_index[1]  # each [E]
        x = self.scalar_net(s)[src] * self.filter_net(radial)  # [E, 3F]
        gate_v, gate_dir, ds = torch.split(x, self.n_features, dim=-1)  # each [E, F]

        # Vectors are only scaled or built from edge_dir: equivariant.
        dv = gate_v[..., None] * v[src] + gate_dir[..., None] * edge_dir[:, None, :]  # [E, F, 3]
        n = s.shape[0]
        return s + scatter_add(ds, dst, n), v + scatter_add(dv, dst, n)  # [M, F], [M, F, 3]


class Update(nn.Module):
    """Node-local mixing of scalar and vector channels."""

    def __init__(self, n_features: int):
        super().__init__()
        self.n_features = n_features
        self.uv = nn.Linear(n_features, 2 * n_features, bias=False)
        self.net = mlp(2 * n_features, n_features, 3 * n_features)

    def forward(self, s, v):
        """``s [M, F]``, ``v [M, F, 3]`` -> same shapes."""
        # Bias-free channel mix into two vector blocks (see EquivariantLinear).
        u, w = torch.split(self.uv(v.transpose(-1, -2)).transpose(-1, -2), self.n_features, dim=1)
        w_norm = torch.linalg.norm(w, dim=-1)  # [M, F] invariant

        a_vv, a_sv, a_ss = torch.split(  # each [M, F]
            self.net(torch.cat([s, w_norm], dim=-1)), self.n_features, dim=-1
        )
        dv = a_vv[..., None] * u  # [M, F, 3] vector scaled by an invariant
        ds = a_ss + a_sv * (u * w).sum(-1)  # [M, F], and the dot product is invariant
        return s + ds, v + dv


class PaiNN(nn.Module):
    """Stack of interaction/update blocks operating on ``(scalars, vectors)``."""

    def __init__(self, n_features: int = 128, n_layers: int = 4, n_basis: int = 20):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.ModuleList([Interaction(n_features, n_basis), Update(n_features)])
            for _ in range(n_layers)
        )

    def forward(self, s, v, edge_index, edge_dir, radial):
        for interaction, update in self.blocks:
            s, v = interaction(s, v, edge_index, edge_dir, radial)
            s, v = update(s, v)
        return s, v


class VectorReadout(nn.Module):
    """Project vector channels down to ``n_out`` gated output vectors."""

    def __init__(self, n_features: int, n_out: int):
        super().__init__()
        self.n_out = n_out
        self.project = nn.Linear(n_features, n_out, bias=False)
        self.gate = mlp(n_features, n_features, n_out)

    def forward(self, s, v):
        """``s [M, F]``, ``v [M, F, 3]`` -> ``[M, n_out, 3]``."""
        vectors = self.project(v.transpose(-1, -2)).transpose(-1, -2)  # [M, n_out, 3]
        return vectors * self.gate(s)[..., None]  # [M, n_out, 3] * [M, n_out, 1]


class GatedEquivariantBlock(nn.Module):
    """Vector norms inform invariant gates, and vector mixing has no bias."""

    def __init__(self, n_in: int, n_hidden: int, n_sout: int, n_vout: int):
        super().__init__()
        self.n_sout, self.n_vout = n_sout, n_vout
        self.mix_vectors = Dense(n_in, 2 * n_vout, bias=False)
        self.scalar_net = nn.Sequential(
            Dense(n_in + n_vout, n_hidden, activation=nn.functional.silu),
            Dense(n_hidden, n_sout + n_vout),
        )

    def forward(self, s_M_F, v_M_3_F):
        norm_v_M_3_V, out_v_M_3_V = self.mix_vectors(v_M_3_F).chunk(2, dim=-1)
        context_M_FV = torch.cat((s_M_F, norm_v_M_3_V.norm(dim=-2)), dim=-1)  # FV = F + V
        s_M_S, gate_M_V = self.scalar_net(context_M_FV).split((self.n_sout, self.n_vout), dim=-1)
        return s_M_S, gate_M_V[:, None, :] * out_v_M_3_V


class RichVectorReadout(nn.Module):
    """Two gated blocks, half-width hidden features, no extra normalization."""

    def __init__(self, n_features: int, n_out: int):
        super().__init__()
        hidden = max(1, n_features // 2)
        self.hidden = GatedEquivariantBlock(n_features, hidden, hidden, hidden)
        self.output = GatedEquivariantBlock(hidden, hidden, 0, n_out)

    def forward(self, s_M_F, v_M_F_3):
        s_M_H, v_M_3_H = self.hidden(s_M_F, v_M_F_3.transpose(-1, -2))
        _, out_M_3_R = self.output(nn.functional.silu(s_M_H), v_M_3_H)
        return out_M_3_R.transpose(-1, -2)  # [M, R, 3]
