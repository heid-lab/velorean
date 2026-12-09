"""Interchangeable equivariant backbones for the velocity field.

A backbone refines per-atom scalars and vectors on a graph prebuilt by
:mod:`velorean.pbc`, so it does not depend on the cell.  The contract is

    ``(s [M, F], v [M, F, 3], edge_index [2, E], edge_dir [E, 3], dist [E])
        -> (s [M, F], v [M, F, 3])``

with ``edge_dir`` a unit vector pointing centre -> neighbour.  Distances are
unexpanded because each backbone owns its radial basis.

A backbone that sets ``uses_bonds`` also takes ``is_bond_E`` ``[E]`` (see
:meth:`velorean.models.velocity_field.VeloField.bond_mask`).

To add a backbone, register a loader in :data:`BACKBONES`.  Loaders are lazy
because ``velorean.models.mace_backbone`` imports this module and needs optional
dependencies.
"""

from __future__ import annotations

import inspect

from torch import nn

from velorean.models.cutoff import DEFAULT_WIDTH
from velorean.models.gotennet import GotenNet
from velorean.models.painn import BesselBasis, PaiNN


class Backbone(nn.Module):
    """Interface for the trainable core.  ``out_dim`` is the feature width."""

    out_dim: int
    #: Whether this backbone takes the ``[E]`` covalent-bond mask.
    uses_bonds: bool = False

    def forward(self, s, v, edge_index, edge_dir, dist):  # pragma: no cover - interface
        raise NotImplementedError


class PaiNNBackbone(Backbone):
    """PaiNN.  Cheap, parity-symmetric, no dependencies beyond torch."""

    def __init__(self, n_features: int = 128, n_layers: int = 4, cutoff: float = 6.0, n_basis: int = 20):
        super().__init__()
        self.out_dim = n_features
        self.basis = BesselBasis(cutoff, n_basis)
        self.painn = PaiNN(n_features, n_layers, n_basis)

    def forward(self, s, v, edge_index, edge_dir, dist):
        return self.painn(s, v, edge_index, edge_dir, self.basis(dist))


class GotenNetBackbone(Backbone):
    """GotenNet: tensor attention with degrees up to ``lmax``.

    More expressive than PaiNN (per-layer edge updates, ``l >= 2`` channels) at
    a higher time per step.
    """

    def __init__(
        self,
        n_features: int = 128,
        n_layers: int = 4,
        cutoff: float = 6.0,
        n_basis: int = 20,
        lmax: int = 2,
        num_heads: int = 8,
        attn_dropout: float = 0.0,
        edge_updates: bool = True,
        layer_norm: str = "layer",
        vector_norm: str = "max_min",
        cutoff_correction: bool = True,
        cutoff_width: float = DEFAULT_WIDTH,
        bond_embedding: bool = False,
    ):
        super().__init__()
        self.out_dim = n_features
        self.cutoff = cutoff
        self.cutoff_correction = cutoff_correction
        self.uses_bonds = bond_embedding
        self.gotennet = GotenNet(
            n_features=n_features,
            n_layers=n_layers,
            cutoff=cutoff,
            n_basis=n_basis,
            lmax=lmax,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            edge_updates=edge_updates,
            layer_norm=layer_norm,
            vector_norm=vector_norm,
            cutoff_correction=cutoff_correction,
            cutoff_width=cutoff_width,
            bond_embedding=bond_embedding,
        )

    def forward(self, s, v, edge_index, edge_dir, dist, is_bond_E=None):
        if self.cutoff_correction:
            # Edges past the cutoff are gated to zero inside, so dropping them
            # changes nothing and saves their cost.  One nonzero, then integer
            # indexing: each boolean-mask index is a host sync and a graph break.
            live = (dist < self.cutoff).nonzero().squeeze(1)  # [E_live] edge ids
            edge_index, edge_dir, dist = edge_index[:, live], edge_dir[live], dist[live]
            if is_bond_E is not None:
                # Bonds stretched past the cutoff are gated to zero either way.
                is_bond_E = is_bond_E[live]
        return self.gotennet(s, v, edge_index, edge_dir, dist, is_bond_E)


def _load_mace_backbone():
    try:
        from velorean.models.mace_backbone import MACEBackbone
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the 'mace' backbone needs mace-torch and e3nn: pip install 'velorean[mace]'"
        ) from exc
    return MACEBackbone


#: Backbone name -> zero-argument loader returning the class.
BACKBONES = {
    "painn": lambda: PaiNNBackbone,
    "gotennet": lambda: GotenNetBackbone,
    "mace": _load_mace_backbone,
}


def get_backbone_cls(name: str) -> type[Backbone]:
    """Resolve a registered backbone name to its class."""
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone: {name} (have {sorted(BACKBONES)})")
    return BACKBONES[name]()


def build_backbone(cfg) -> Backbone:
    """Construct the backbone named in ``cfg.backbone``.

    Config fields are matched to constructor parameters by name, and fields a class
    does not accept are dropped.
    """
    cls = get_backbone_cls(cfg.backbone)
    accepted = set(inspect.signature(cls).parameters)
    kwargs = {
        name: getattr(cfg, name)
        for name in accepted
        if hasattr(cfg, name)
    }
    return cls(**kwargs)


def count_parameters(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


__all__ = [
    "BACKBONES",
    "Backbone",
    "GotenNetBackbone",
    "PaiNNBackbone",
    "build_backbone",
    "count_parameters",
    "get_backbone_cls",
]
