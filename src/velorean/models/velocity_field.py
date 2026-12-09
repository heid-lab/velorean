"""Velocity field: environment encoder plus flow network.

Follows TITO's two-component split, adapted to periodic systems:

1. ``encoder`` maps the conditioning configuration ``x(t)`` to per-atom
   invariant scalars and equivariant (L=1) vectors.
2. ``backbone`` (see :mod:`velorean.models.backbones`) is the vector field.  It sees
   the interpolant geometry ``x(t) + sigma_x * y_s``, the flow time ``s``, the
   encoder features, and as vector inputs the previous displacement
   ``x(t) - x(t - tau)`` and the encoder's L=1 features.  These channels carry
   data, so equivariance is exact.

All inputs are functions of minimum-image displacements: the output is invariant
under translations and lattice shifts of any atom, and equivariant under
rotating positions and cell together.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from velorean import pbc
from velorean.models.backbones import Backbone
from velorean.models.cutoff import stretch_h_pairs
from velorean.models.encoders import rms_normalize
from velorean.models.painn import RichVectorReadout, VectorReadout, mlp


class FourierTime(nn.Module):
    """Sinusoidal embedding of the flow time ``s`` in ``[0, 1]``."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.register_buffer("freqs", 2 ** torch.arange(dim // 2) * math.pi)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = s[:, None] * self.freqs  # [B, 1] * [dim//2] -> [B, dim//2]
        return torch.cat([x.sin(), x.cos()], dim=-1)  # [B, dim]


#: Step lengths the "ps" lag embedding spans, in ps (Config.time_units).
TAU_RANGE_PS = (0.005, 5.0)


class LogTimeRBF(nn.Module):
    """Gaussian bumps on log(tau), tau in ps, evenly spaced over ``TAU_RANGE_PS``.

    Smooth in tau, unlike :class:`FourierTime`: one bump spans 25% in tau, so
    nearby lags get similar codes.
    """

    def __init__(self, dim: int, tau_min: float, tau_max: float):
        super().__init__()
        log_lo, log_hi = math.log(tau_min), math.log(tau_max)
        self.register_buffer("log_centers", torch.linspace(log_lo, log_hi, dim))
        self.width = (log_hi - log_lo) / (dim - 1)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        d = (tau.log()[:, None] - self.log_centers) / self.width  # [M, dim]
        return torch.exp(-0.5 * d * d)


class EquivariantLinear(nn.Module):
    """Mixes vector channels: ``[M, in, 3] -> [M, out, 3]``"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out, bias=False)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # [M, in, 3] -> [M, 3, in] -> Linear over the channel axis -> [M, out, 3]
        return self.linear(v.transpose(-1, -2)).transpose(-1, -2)


class VeloField(nn.Module):
    def __init__(
        self,
        encoder,
        backbone: Backbone,
        n_channels: int = 1,
        n_features: int | None = None,
        cutoff: float = 6.0,
        cutoff_h: float = 0.0,
        use_history_cond: bool = False,
        max_z: int = 64,  # keep in step with Config.max_z: it sets tensor shapes
        min_lag: int = 1,
        max_lag: int = 1,
        split_denoising: bool = False,
        rich_readout: bool = False,
        dynamic_graph: bool = False,
        temperature_cond: bool = False,
        cond_level_input: bool = False,
        time_units: str = "frames",
    ):
        """
        Args:
            backbone: see :func:`velorean.models.backbones.build_backbone`.
            n_features: width of the backbone inputs, by default the backbone's
                width.
            split_denoising: append one positional correction output to the C
                propagation channels, while the backbone and its inputs stay shared.
            rich_readout: use two gated equivariant blocks instead of one projection.
            dynamic_graph: select neighbors from the current interpolant, not x(t).
            cutoff_h: shorter cutoff for pairs that include a hydrogen, 0 = off.
            temperature_cond: read the thermostat target T(t) and its change over
                the step, for a quench.
            cond_level_input: read ``batch["cond_level"]`` (see
                :attr:`Config.cond_noise_min`).
            time_units: "frames" embeds the lag's place in [min_lag, max_lag],
                "ps" embeds ``batch["tau_ps"]`` (:class:`LogTimeRBF`).
        """
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        n_features = self.backbone.out_dim if n_features is None else n_features
        self.n_channels = n_channels
        self.split_denoising = split_denoising
        self.cutoff = cutoff
        # Stretched H pairs are only removed by gotennet's cutoff correction.
        if cutoff_h and not (cutoff_h < cutoff and getattr(backbone, "cutoff_correction", False)):
            raise ValueError("--cutoff-h must be below --cutoff and needs gotennet with --cutoff-correction")
        self.cutoff_h = cutoff_h
        self.dynamic_graph = dynamic_graph
        self.use_history_cond = use_history_cond
        self.temperature_cond = temperature_cond
        self.cond_level_input = cond_level_input
        # With two channels v(t+tau) is a target, so v(t) is an input.
        self.velocity_cond = n_channels == 2

        self.time_embed = FourierTime(32)
        # In frames the lag is rescaled to [0, 1] before embedding, like s.
        self.min_lag, self.lag_span = min_lag, max(max_lag - min_lag, 1)
        if time_units not in ("frames", "ps"):
            raise ValueError(f"time_units must be 'frames' or 'ps', got {time_units!r}")
        self.time_units = time_units
        self.lag_embed = FourierTime(32) if time_units == "frames" else LogTimeRBF(32, *TAU_RANGE_PS)
        self.species_embed = nn.Embedding(max_z, 32)
        # MACE scalars have std ~0.02, so they are normalised to match the O(1) embeddings.
        self.cond_project = nn.Sequential(
            nn.LayerNorm(encoder.out_dim), nn.Linear(encoder.out_dim, n_features)
        )

        # scalar inputs: projected environment, species, time, lag,
        #                |dx(t-tau)|, |v(t)|, |y_s| per channel, T(t) and its change, noise level
        #               n_features  +  32  +  32  +  32  +      1       +    1     +  C  +  2  +  1
        n_scalar_in = (n_features + 32 + 32 + 32 + int(use_history_cond)
                       + int(self.velocity_cond) + n_channels + 2 * int(temperature_cond)
                       + int(cond_level_input))
        self.scalar_in = mlp(n_scalar_in, n_features, n_features)

        # vector inputs: interpolant channels, the previous displacement, the
        # conditioning velocity, and the encoder's own L=1 features
        #                    C     +       1        +      1      +  encoder.out_vec_dim
        n_vector_in = (n_channels + int(use_history_cond) + int(self.velocity_cond)
                       + encoder.out_vec_dim)
        self.vector_in = EquivariantLinear(n_vector_in, n_features)

        self.readout = (RichVectorReadout if rich_readout else VectorReadout)(
            n_features, n_channels + int(split_denoising)
        )

    def cond_graph(self, batch: dict):
        """Message-passing pairs: the neighbourhood of ``x(t)``.

        Built from ``x(t)`` so :meth:`FlowMatching.prepare` can compute it once
        outside the ODE loop.
        """
        if "cond_graph" in batch:
            return batch["cond_graph"]
        return pbc.neighbor_list(batch["x0"], batch["cell"], self.cutoff, batch["batch"])

    def bond_mask(self, batch: dict, edge_index: torch.Tensor) -> torch.Tensor:
        """``[E]`` bool: whether each edge is a covalent bond.

        Topology, not geometry: labels come from
        :attr:`velorean.data.trajectory.Trajectory.bond_partners` (frame 0), so a
        stretched bond keeps its label.  Compares atom ids, not node ids.  Edges
        never cross systems, so this cannot alias.

        Always computed for the given ``edge_index``, and only :meth:`cond_bonds`
        reads the cache.
        """
        if "bond_partner" not in batch:
            raise RuntimeError(
                "the backbone was built with bond_embedding but the batch carries "
                "no topology, which velorean.train.to_device attaches as bond_partner."
            )
        atom_M = batch["atom"]  # [M] atom id within its own system
        partner_E_K = batch["bond_partner"][edge_index[1]]  # [E, K], -1 padded
        return (partner_E_K == atom_M[edge_index[0]][:, None]).any(dim=-1)  # [E]

    def cond_bonds(self, batch: dict, edge_index: torch.Tensor) -> torch.Tensor:
        """Bond mask for the edges of :meth:`cond_graph`, cached by ``prepare`` if it ran."""
        if "cond_bond" in batch:
            assert edge_index is batch["cond_graph"][0], "cached bond mask belongs to a different graph"
            return batch["cond_bond"]
        return self.bond_mask(batch, edge_index)

    def encode(self, batch: dict):
        """Environment descriptors for the conditioning configuration."""
        return self.encoder(batch["z"], batch["x0"], batch["cell"], batch["batch"])

    def lag_code(self, batch: dict) -> torch.Tensor:
        """``[M]`` input of :attr:`lag_embed`: the lag's place in [min_lag, max_lag], or tau in ps."""
        if self.time_units == "frames":
            return (batch["lag"] - self.min_lag) / self.lag_span
        if "tau_ps" not in batch:
            raise KeyError("time_units 'ps' reads batch['tau_ps'], which velorean.train.to_device sets")
        return batch["tau_ps"]

    def forward(self, s: torch.Tensor, y: torch.Tensor, batch: dict) -> torch.Tensor:
        """Predict the flow field ``u_hat`` at flow time ``s`` and state ``y``.

        Args:
            s: ``[B]`` flow time per system.
            y: ``[M, C, 3]`` normalised interpolant state.
            batch: node tensors ``z, x0, v0, cell, batch, sigma`` (+ ``frame``,
                ``temperature``).

        Returns:
            ``[M, R, 3]``, with R = C + 1 for split denoising, otherwise R = C.
        """
        z, x0, node_batch = batch["z"], batch["x0"], batch["batch"]  # [M], [M, 3], [M]
        sigma = batch["sigma"]  # [M, C]

        # Only channel 0 (the displacement) moves atoms, since channel 1 is a velocity.
        x_interp_M_3 = x0 + sigma[:, 0, None] * y[:, 0]
        edge_index, shift = (pbc.neighbor_list(x_interp_M_3, batch["cell"], self.cutoff, node_batch)
                             if self.dynamic_graph else self.cond_graph(batch))  # [2, E], [E, 3]
        # Current geometry in both modes, but only the fixed mode reuses image shifts.
        vec, dist = pbc.edge_vectors(x_interp_M_3, edge_index, shift)  # [E, 3], [E]
        edge_dir = vec / dist.clamp(min=1e-6)[:, None]  # [E, 3] unit
        dist = stretch_h_pairs(dist, z, edge_index, self.cutoff, self.cutoff_h)  # [E], after edge_dir

        # [M, encoder.out_dim], [M, out_vec_dim, 3] | None, set by FlowMatching.prepare.
        cond_scalars, cond_vectors = batch["cond_features"]
        scalars = [
            self.cond_project(cond_scalars),  # [M, n_features]
            self.species_embed(z),  # [M, 32]
            self.time_embed(s)[node_batch],  # [B, 32] -> [M, 32]
            self.lag_embed(self.lag_code(batch)),  # [M] -> [M, 32]
            torch.linalg.norm(y, dim=-1),  # [M, C]
        ]
        vectors = [y]  # [M, C, 3]
        if cond_vectors is not None and self.encoder.out_vec_dim > 0:
            vectors.append(rms_normalize(cond_vectors))  # [M, out_vec_dim, 3]
        if self.use_history_cond:
            # Whitened by the target's displacement scale, so O(1) per species.
            h_hat = batch["dx_prev"] / sigma[:, 0, None]  # [M, 3]
            scalars.append(torch.linalg.norm(h_hat, dim=-1, keepdim=True))  # [M, 1]
            vectors.append(h_hat[:, None, :])  # [M, 1, 3]
        if self.velocity_cond:
            # dx_prev/tau is an interval average, v0 the endpoint velocity.
            # sigma_v (channel 1) is the lag-independent Maxwell-Boltzmann scale.
            v_hat_M_3 = batch["v0"] / sigma[:, 1, None]
            scalars.append(torch.linalg.norm(v_hat_M_3, dim=-1, keepdim=True))  # [M, 1]
            vectors.append(v_hat_M_3[:, None, :])  # [M, 1, 3]
        if self.temperature_cond:
            # log T(t), O(1) over 300-4000 K, and 10 log T(t + tau) / T(t).
            t0_M_1, t1_M_1 = batch["temperature"][:, :1], batch["temperature"][:, 1:]
            scalars += [torch.log(t0_M_1 / 1000.0), 10.0 * torch.log(t1_M_1 / t0_M_1)]  # [M, 1] each
        if self.cond_level_input:
            # Drawn per system in training, chosen at inference (FlowMatching.cond_level).
            scalars.append(batch["cond_level"][:, None])  # [M, 1]

        s_feat = self.scalar_in(torch.cat(scalars, dim=-1))  # [M, n_scalar_in] -> [M, n_features]
        v_feat = self.vector_in(torch.cat(vectors, dim=1))  # along the channel axis of [M, C, 3]

        # Only backbones with `uses_bonds` get the mask.
        bond_mask = self.bond_mask if self.dynamic_graph else self.cond_bonds
        bond_arg = (bond_mask(batch, edge_index),) if self.backbone.uses_bonds else ()
        s_feat, v_feat = self.backbone(s_feat, v_feat, edge_index, edge_dir, dist, *bond_arg)  # [M,F], [M,F,3]
        return self.readout(s_feat, v_feat)  # [M, R, 3]
