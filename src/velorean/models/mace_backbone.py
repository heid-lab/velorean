"""MACE as a trainable, randomly initialised backbone.

Batatia et al., *MACE: Higher Order Equivariant Message Passing Neural
Networks*, NeurIPS 2022, assembled from ``mace.modules.blocks`` (unlike the
pretrained :class:`velorean.models.encoders.FrozenMACEEncoder`).

``mace-torch``'s ``MACE`` class is not used because it is an energy model
(forces ``-grad E`` would make the field conservative) and its only node input
is a species one-hot.  Here the ``l=1`` block is read out, and element indexing
is disabled (``num_elements=1``): species enters through the scalars.
"""

from __future__ import annotations

import os

# e3nn 0.4 calls ``torch.load`` without ``weights_only``, which torch >= 2.6
# refuses.  Set here so it does not depend on importing mace before e3nn.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch  # noqa: E402
from e3nn import o3  # noqa: E402
from mace.modules.blocks import (  # noqa: E402
    EquivariantProductBasisBlock,
    RadialEmbeddingBlock,
    RealAgnosticResidualInteractionBlock,
)

from velorean.models.backbones import Backbone  # noqa: E402


class MACEBackbone(Backbone):
    """ACE-style many-body message passing over a precomputed periodic graph.

    Node features carry ``F x 0e + F x 1o`` throughout, so the ``l=1`` block is
    the ``[M, F, 3]`` vector block of the backbone contract.  The last layer is
    not truncated to scalars.

    Args:
        max_ell: degree of the edge spherical harmonics.
        correlation: body order of the symmetric contraction minus one, the
            dominant cost.
        avg_num_neighbors: message divisor, set per system to the mean degree
            at ``cutoff`` (:func:`estimate_avg_num_neighbors`).
    """

    def __init__(
        self,
        n_features: int = 128,
        n_layers: int = 2,
        cutoff: float = 6.0,
        n_basis: int = 8,
        max_ell: int = 3,
        correlation: int = 3,
        avg_num_neighbors: float = 20.0,
        num_polynomial_cutoff: int = 5,
        radial_mlp: tuple[int, ...] = (64, 64, 64),
    ):
        super().__init__()
        self.out_dim = n_features
        self.n_features = n_features

        hidden_irreps = o3.Irreps(f"{n_features}x0e + {n_features}x1o")
        node_attr_irreps = o3.Irreps("1x0e")  # single pseudo-element, see module docstring
        sh_irreps = o3.Irreps.spherical_harmonics(max_ell)
        interaction_irreps = (sh_irreps * n_features).sort()[0].simplify()

        self.spherical_harmonics = o3.SphericalHarmonics(
            sh_irreps, normalize=True, normalization="component"
        )
        self.radial_embedding = RadialEmbeddingBlock(
            r_max=cutoff, num_bessel=n_basis, num_polynomial_cutoff=num_polynomial_cutoff
        )
        edge_feats_irreps = o3.Irreps(f"{self.radial_embedding.out_dim}x0e")

        self.interactions = torch.nn.ModuleList()
        self.products = torch.nn.ModuleList()
        for _ in range(n_layers):
            self.interactions.append(
                RealAgnosticResidualInteractionBlock(
                    node_attrs_irreps=node_attr_irreps,
                    node_feats_irreps=hidden_irreps,
                    edge_attrs_irreps=sh_irreps,
                    edge_feats_irreps=edge_feats_irreps,
                    target_irreps=interaction_irreps,
                    hidden_irreps=hidden_irreps,
                    avg_num_neighbors=avg_num_neighbors,
                    radial_MLP=list(radial_mlp),
                )
            )
            self.products.append(
                EquivariantProductBasisBlock(
                    node_feats_irreps=interaction_irreps,
                    target_irreps=hidden_irreps,
                    correlation=correlation,
                    num_elements=1,
                    use_sc=True,
                )
            )

    def forward(self, s, v, edge_index, edge_dir, dist):
        n_nodes = s.shape[0]
        node_attrs = torch.ones(n_nodes, 1, dtype=s.dtype, device=s.device)

        # MACE's edge vectors point neighbour -> centre, opposite to velorean's.
        edge_attrs = self.spherical_harmonics(-edge_dir)
        edge_feats = self.radial_embedding(dist[:, None], node_attrs, edge_index, None)

        # e3nn 0.4's 1o basis is Cartesian (x, y, z), so packing is a reshape.
        node_feats = torch.cat([s, v.reshape(n_nodes, -1)], dim=-1)

        for interaction, product in zip(self.interactions, self.products):
            node_feats, sc = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)

        scalars = node_feats[:, : self.n_features]
        vectors = node_feats[:, self.n_features :].reshape(n_nodes, self.n_features, 3)
        return scalars, vectors


def estimate_avg_num_neighbors(pos, cell, cutoff: float, batch=None) -> float:
    """Mean neighbour count, for setting ``avg_num_neighbors``, where a rough estimate suffices."""
    from velorean import pbc

    edge_index, _ = pbc.neighbor_list(pos, cell, cutoff, batch)
    return float(edge_index.shape[1]) / float(pos.shape[0])
