"""Encoders for the conditioning atomic environment.

* :class:`FrozenMACEEncoder`: a pretrained MACE model as a frozen descriptor.
* :class:`ScratchEncoder`: a small equivariant network from the field's backbone
  family, trained from scratch together with the field.

Both return ``(scalars, vectors)`` separately, so the L=1 irreps never enter a
scalar MLP.
"""

from __future__ import annotations

import dataclasses
import os

import torch
from torch import nn

from velorean import pbc
from velorean.models.cutoff import stretch_h_pairs


def rms_normalize(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale a ``[M, C, 3]`` block to unit RMS length.

    One scalar divisor, so equivariance is preserved.  MACE features have std ~0.02.
    """
    return v / (v.pow(2).sum(-1).mean().sqrt() + eps)


class Encoder(nn.Module):
    """``(z, pos, cell, batch) -> (scalars [M, D], vectors [M, V, 3] | None)``."""

    out_dim: int
    out_vec_dim: int = 0
    cutoff: float

    def forward(self, z, pos, cell, batch):  # pragma: no cover - interface
        raise NotImplementedError


class FrozenMACEEncoder(Encoder):
    """Per-atom descriptors from a pretrained MACE model.

    Args:
        model_path: a ``.model`` file, e.g. ``~/.cache/mace/MACE-OFF23_medium.model``.
        use_vectors: also expose the L=1 irreps as equivariant vector features.
        dtype: MACE-OFF ships float64, but float32 suffices for a descriptor.

    Receptive field ``num_interactions * r_max`` (10 A for medium MACE-OFF).
    Irreps with ``l >= 2`` are dropped.
    """

    def __init__(self, model_path: str, use_vectors: bool = True, dtype=torch.float32):
        super().__init__()
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        self.mace = model.to(dtype).eval().requires_grad_(False)
        self.dtype = dtype
        self.use_vectors = use_vectors
        self.cutoff = float(model.r_max)
        self.register_buffer("z_table", model.atomic_numbers.clone().long())

        scalar_idx, vector_idx = self._irreps_layout(model)
        self.register_buffer("scalar_idx", scalar_idx)
        self.register_buffer("vector_idx", vector_idx)
        self.out_dim = len(scalar_idx)
        self.out_vec_dim = (len(vector_idx) // 3) if use_vectors else 0

    @staticmethod
    def _irreps_layout(model):
        """Column indices of the L=0 and L=1 blocks inside ``node_feats``."""
        scalars, vectors, offset = [], [], 0
        for product in model.products:
            irreps = product.linear.irreps_out
            for mul_ir, block in zip(irreps, irreps.slices()):
                columns = torch.arange(offset + block.start, offset + block.stop)
                if mul_ir.ir.l == 0:
                    scalars.append(columns)
                elif mul_ir.ir.l == 1:
                    vectors.append(columns)
            offset += irreps.dim
        cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, dtype=torch.long)  # noqa: E731
        return cat(scalars), cat(vectors)

    def _one_hot(self, z: torch.Tensor) -> torch.Tensor:
        hot = (z[:, None] == self.z_table[None, :]).to(self.dtype)
        if not torch.all(hot.sum(-1) == 1):
            missing = sorted({int(a) for a in z[hot.sum(-1) == 0]})
            raise ValueError(f"atomic numbers {missing} are outside this MACE model's elements")
        return hot

    def _mace_input(self, z, pos, cell, batch) -> dict:
        """MACE's input dict."""
        n_systems = int(batch.max()) + 1
        edge_index, shift = pbc.neighbor_list(pos, cell, self.cutoff, batch)
        cell_b = cell[None].expand(n_systems, 3, 3) if cell.dim() == 2 else cell
        # Per-edge, since under NPT each system in the batch has its own box.
        unit_shifts = pbc.to_fractional(shift, cell_b, batch[edge_index[0]])
        return {
            "positions": pos,
            "node_attrs": self._one_hot(z),
            # MACE forms vectors as pos[receiver] - pos[sender] + shifts,
            # while ours point centre -> neighbour, hence the sign flip.
            "edge_index": edge_index,
            "shifts": -shift,
            "unit_shifts": -unit_shifts,
            "cell": cell_b.reshape(-1, 3),
            "batch": batch,
            "ptr": torch.cat(
                [
                    torch.zeros(1, dtype=torch.long, device=pos.device),
                    torch.bincount(batch, minlength=n_systems).cumsum(0),
                ]
            ),
            "head": torch.zeros(n_systems, dtype=torch.long, device=pos.device),
        }

    @torch.no_grad()
    def forward(self, z, pos, cell, batch):
        pos, cell = pos.to(self.dtype), cell.to(self.dtype)
        node_feats = self.mace(
            self._mace_input(z, pos, cell, batch), training=False, compute_force=False
        )["node_feats"].float()

        scalars = node_feats[:, self.scalar_idx]
        if not self.use_vectors:
            return scalars, None
        return scalars, node_feats[:, self.vector_idx].reshape(len(z), -1, 3)

    @torch.inference_mode()
    def energy(self, z, pos, cell, batch=None) -> torch.Tensor:
        """Potential energy of a configuration, in the MACE model's units."""
        if batch is None:
            batch = torch.zeros(len(z), dtype=torch.long, device=pos.device)
        pos, cell = pos.to(self.dtype), cell.to(self.dtype)
        return self.mace(
            self._mace_input(z, pos, cell, batch), training=False, compute_force=False
        )["energy"].float()


def mace_energy_fn(model_path: str, device: str = "cpu"):
    """An ``(pos, z, cell) -> energy`` critic backed by a pretrained MACE model.

    Plugs into :func:`velorean.evaluate.run` as ``energy_fn``.
    """
    encoder = FrozenMACEEncoder(resolve_mace_path(model_path), use_vectors=False).to(device)

    def energy(pos, z, cell):
        return encoder.energy(z.to(device), pos.to(device), cell.to(device))

    return energy


class ScratchEncoder(Encoder):
    """Randomly initialised equivariant encoder, trained jointly with the flow.

    Depth is ``cfg.encoder_layers``, and only the backbone family is shared with the field.
    """

    def __init__(self, backbone, n_features=128, cutoff=6.0, n_vectors=16, max_z=64, cutoff_h=0.0):
        super().__init__()
        self.cutoff, self.cutoff_h, self.out_dim, self.out_vec_dim = cutoff, cutoff_h, n_features, n_vectors
        self.embed = nn.Embedding(max_z, n_features)
        self.backbone = backbone
        self.to_vectors = nn.Linear(n_features, n_vectors, bias=False)

    def forward(self, z, pos, cell, batch):
        edge_index, shift = pbc.neighbor_list(pos, cell, self.cutoff, batch)
        vec, dist = pbc.edge_vectors(pos, edge_index, shift)
        edge_dir = vec / dist.clamp(min=1e-6)[:, None]
        dist = stretch_h_pairs(dist, z, edge_index, self.cutoff, self.cutoff_h)  # after edge_dir
        s = self.embed(z)
        v = torch.zeros(len(z), s.shape[-1], 3, device=pos.device, dtype=pos.dtype)
        s, v = self.backbone(s, v, edge_index, edge_dir, dist)
        return s, self.to_vectors(v.transpose(-1, -2)).transpose(-1, -2)


def resolve_mace_path(path: str) -> str:
    """Locate the MACE checkpoint, falling back to ``DEFAULT_MACE`` for a path from another machine."""
    from velorean.config import DEFAULT_MACE

    if os.path.exists(path):
        return path
    if os.path.exists(DEFAULT_MACE):
        print(f"[velorean] {path} not found, falling back to {DEFAULT_MACE}")
        return DEFAULT_MACE
    raise FileNotFoundError(
        f"no MACE checkpoint at {path} nor at {DEFAULT_MACE}. Pass "
        " --mace-model-path or download the model to the default path"
    )


def build_encoder(cfg, device="cpu") -> Encoder:
    """Construct the encoder named in ``cfg.encoder``."""
    if cfg.encoder == "scratch":
        from velorean.models.backbones import build_backbone

        # No bond_embedding: the encoder gets raw tensors, so no topology.
        # --encoder-cutoff widens only this graph, and n_basis scales to keep its radial spacing.
        cutoff = cfg.encoder_cutoff or cfg.cutoff
        if cutoff < cfg.cutoff:
            raise ValueError("--encoder-cutoff must not be below --cutoff")
        backbone = build_backbone(dataclasses.replace(
            cfg, n_layers=cfg.encoder_layers, bond_embedding=False,
            cutoff=cutoff, n_basis=round(cfg.n_basis * cutoff / cfg.cutoff),
        ))
        return ScratchEncoder(backbone, cfg.n_features, cutoff, max_z=cfg.max_z, cutoff_h=cfg.cutoff_h)
    if cfg.encoder != "mace":
        raise ValueError(f"unknown encoder: {cfg.encoder}")
    return FrozenMACEEncoder(
        resolve_mace_path(cfg.mace_model_path), use_vectors=cfg.use_mace_vectors
    ).to(device)
