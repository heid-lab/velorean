"""Primitive layers for the GotenNet backbone.

Extracted from the reference GotenNet implementation (Aykent & Xia, ICLR 2025)
and trimmed to what ``velorean`` needs.  All layers take a precomputed edge list from :mod:`velorean.pbc`.
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn


def wider_dtype(dtype: torch.dtype) -> torch.dtype:
    """Dtype for a reduction or softmax: fp32 for half types, else unchanged.

    Promotes, never demotes: a blanket ``.float()`` would break float64
    inputs.
    """
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def lmax_tensor_size(lmax: int) -> int:
    """Number of irrep components for degrees ``1..lmax`` (``l=0`` excluded)."""
    return ((lmax + 1) ** 2) - 1


def split_degree(tensor: torch.Tensor, lmax: int, dim: int = -1) -> list[torch.Tensor]:
    """Split an irrep-stacked tensor into one block per degree ``l = 1..lmax``."""
    blocks, start = [], 0
    for l in range(1, lmax + 1):
        width = lmax_tensor_size(l) - lmax_tensor_size(l - 1)
        index = [slice(None)] * tensor.ndim
        index[dim] = slice(start, start + width)
        blocks.append(tensor[tuple(index)])
        start += width
    return blocks


class Dense(nn.Linear):
    """Linear layer with optional normalisation and activation, as in schnetpack."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation=None,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
        norm: str = "",
    ):
        self.weight_init = weight_init
        self.bias_init = bias_init
        super().__init__(in_features, out_features, bias)
        self.activation = activation
        self.norm = nn.LayerNorm(out_features) if norm == "layer" else None

    def reset_parameters(self) -> None:
        self.weight_init(self.weight)
        if self.bias is not None:
            self.bias_init(self.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        y = super().forward(inputs)
        if self.norm is not None:
            y = self.norm(y)
        return self.activation(y) if self.activation else y


class MLP(nn.Module):
    """Stack of :class:`Dense` layers over ``dims``, activation on all but the last."""

    def __init__(
        self,
        dims: list[int],
        bias: bool = True,
        activation=None,
        last_activation=None,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
        norm: str = "",
    ):
        super().__init__()
        make = partial(Dense, bias=bias, weight_init=weight_init, bias_init=bias_init)
        self.dense_layers = nn.ModuleList(
            [make(dims[i], dims[i + 1], activation=activation, norm=norm) for i in range(len(dims) - 2)]
            + [make(dims[-2], dims[-1], activation=last_activation)]
        )
        self.layers = nn.Sequential(*self.dense_layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.dense_layers:
            layer.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CosineCutoff(nn.Module):
    """Smooth ``1 -> 0`` envelope over ``[0, cutoff]``."""

    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = float(cutoff)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        envelope = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        return envelope * (distances < self.cutoff).to(distances.dtype)


class BesselBasis(nn.Module):
    """Zeroth-order Bessel radial basis, ``sin(n*pi*r/r_c) / r``.

    No envelope, unlike :class:`velorean.models.painn.BesselBasis`, since the cutoff is
    applied inside :class:`~velorean.models.gotennet.layers.GATA`.
    """

    def __init__(self, cutoff: float, n_rbf: int):
        super().__init__()
        self.n_rbf = n_rbf
        self.register_buffer("freqs", torch.arange(1, n_rbf + 1) * math.pi / cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        dist = dist[..., None]
        return torch.sin(dist * self.freqs) / dist.clamp(min=1e-8)


class VecLayerNorm(nn.Module):
    """Normalise each irrep block of ``[M, L, F]`` independently, for any ``lmax``."""

    def __init__(self, hidden_channels: int, lmax: int, trainable: bool = False, norm_type: str = "max_min"):
        super().__init__()
        self.lmax = lmax
        self.eps = 1e-12
        weight = torch.ones(hidden_channels)
        if trainable:
            self.weight = nn.Parameter(weight)
        else:
            self.register_buffer("weight", weight)
        self.norm = {"rms": self.rms_norm, "max_min": self.max_min_norm}.get(norm_type, lambda v: v)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.fill_(1.0)

    def rms_norm(self, vec: torch.Tensor) -> torch.Tensor:
        dist = torch.norm(vec, dim=1)
        dist = torch.sqrt(torch.mean(dist.clamp(min=self.eps) ** 2, dim=-1))
        return vec / F.relu(dist)[:, None, None]

    def max_min_norm(self, vec: torch.Tensor) -> torch.Tensor:
        dist = torch.norm(vec, dim=1, keepdim=True)
        direct = vec / dist.clamp(min=self.eps)
        dist = dist.clamp(min=self.eps)
        max_val = dist.max(dim=-1).values
        min_val = dist.min(dim=-1).values
        delta = (max_val - min_val).reshape(-1)
        delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        dist = (dist - min_val.reshape(-1, 1, 1)) / delta.reshape(-1, 1, 1)
        return F.relu(dist) * direct

    def forward(self, vec: torch.Tensor) -> torch.Tensor:
        blocks = [self.norm(block) for block in split_degree(vec, self.lmax, dim=1)]
        return torch.cat(blocks, dim=1) * self.weight[None, None, :]


class TensorInit(nn.Module):
    """Real spherical harmonics of a unit vector, degrees ``1..lmax``.

    Component order follows the reference implementation (e3nn's recursion under
    a fixed axis relabelling).  The leading three columns are the Cartesian
    ``(x, y, z)`` of the ``l=1`` block, which ``velorean`` relies on.  Stops at
    ``lmax=3``.
    """

    def __init__(self, l: int = 2):
        super().__init__()
        if l not in (1, 2, 3):
            raise ValueError(f"lmax must be 1, 2 or 3, got {l}")
        self.l = l

    @property
    def tensor_size(self) -> int:
        return lmax_tensor_size(self.l)

    def forward(self, edge_vec: torch.Tensor) -> torch.Tensor:
        x, y, z = edge_vec[..., 0], edge_vec[..., 1], edge_vec[..., 2]

        sh_1_0, sh_1_1, sh_1_2 = x, y, z
        if self.l == 1:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2], dim=-1)

        y2 = y.pow(2)
        x2z2 = x.pow(2) + z.pow(2)
        sh_2_0 = math.sqrt(3.0) * x * z
        sh_2_1 = math.sqrt(3.0) * x * y
        sh_2_2 = y2 - 0.5 * x2z2
        sh_2_3 = math.sqrt(3.0) * y * z
        sh_2_4 = math.sqrt(3.0) / 2.0 * (z.pow(2) - x.pow(2))
        degree_2 = [sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4]
        if self.l == 2:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2, *degree_2], dim=-1)

        # Coefficients from e3nn's recursion.
        sh_3_0 = math.sqrt(5.0 / 6.0) * (sh_2_0 * z + sh_2_4 * x)
        sh_3_1 = math.sqrt(5.0) * sh_2_0 * y
        sh_3_2 = math.sqrt(3.0 / 8.0) * (4.0 * y2 - x2z2) * x
        sh_3_3 = 0.5 * y * (2.0 * y2 - 3.0 * x2z2)
        sh_3_4 = math.sqrt(3.0 / 8.0) * z * (4.0 * y2 - x2z2)
        sh_3_5 = math.sqrt(5.0) * sh_2_4 * y
        sh_3_6 = math.sqrt(5.0 / 6.0) * (sh_2_4 * z - sh_2_0 * x)
        degree_3 = [sh_3_0, sh_3_1, sh_3_2, sh_3_3, sh_3_4, sh_3_5, sh_3_6]
        return torch.stack([sh_1_0, sh_1_1, sh_1_2, *degree_2, *degree_3], dim=-1)


class EdgeInit(nn.Module):
    """Initial edge features ``t_ij`` from the radial basis and the two endpoints.

    Computes ``(h_i + h_j) * W(rbf)``, with the bond mark added on top by
    :class:`~velorean.models.gotennet.layers.GotenNet`.
    """

    def __init__(
        self,
        n_rbf: int,
        hidden_channels: list[int],
        activation=F.silu,
        proj_ln: str = "",
        last_activation: bool = False,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
    ):
        super().__init__()
        self.edge_up = MLP(
            [n_rbf] + hidden_channels,
            activation=activation,
            norm=proj_ln,
            weight_init=weight_init,
            bias_init=bias_init,
            last_activation=activation if last_activation else None,
        )

    def reset_parameters(self) -> None:
        self.edge_up.reset_parameters()

    def forward(self, edge_index: torch.Tensor, h: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return (h[edge_index[0]] + h[edge_index[1]]) * self.edge_up(edge_attr)


class NodeInit(nn.Module):
    """Fold a cutoff-weighted sum over neighbours into the incoming node scalars.

    Takes the node scalars ``h`` as given.
    """

    def __init__(
        self,
        hidden_channels: list[int],
        n_rbf: int,
        cutoff: float,
        activation=F.silu,
        proj_ln: str = "",
        last_activation: bool = False,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
    ):
        super().__init__()
        last_channel = hidden_channels[-1]
        self.distance_proj = MLP(
            [n_rbf, last_channel], weight_init=weight_init, bias_init=bias_init
        )
        self.combine = MLP(
            [2 * last_channel] + hidden_channels,
            activation=activation,
            norm=proj_ln,
            weight_init=weight_init,
            bias_init=bias_init,
            last_activation=activation if last_activation else None,
        )
        self.cutoff = CosineCutoff(cutoff)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.distance_proj.reset_parameters()
        self.combine.reset_parameters()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.distance_proj(edge_attr) * self.cutoff(edge_weight)[:, None]
        messages = h[edge_index[0]] * weight
        # fp32 accumulation, cast back to h's dtype (see GATA.forward).
        acc = wider_dtype(h.dtype)
        pooled = (
            torch.zeros_like(h, dtype=acc)
            .index_add_(0, edge_index[1], messages.to(acc))
            .to(h.dtype)
        )
        return self.combine(torch.cat([h, pooled], dim=-1))
