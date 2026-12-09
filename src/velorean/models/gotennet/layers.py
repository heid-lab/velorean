"""GotenNet: geometry-aware tensor attention on a periodic graph.

Aykent & Xia, *GotenNet: Rethinking Efficient 3D Equivariant Graph Neural
Networks*, ICLR 2025.  :class:`GATA` (edge attention) alternates with
:class:`EQFF` (node-local equivariant feed-forward).

Differences from the reference implementation:

* ``MessagePassing`` is inlined as gathers plus ``index_add_`` (no
  ``torch_geometric`` / ``torch_scatter``).  ``_i`` is ``edge_index[1]`` (the
  aggregating centre), ``_j`` is ``edge_index[0]`` (the neighbour).
* Periodic edges from :func:`velorean.pbc.neighbor_list`, since upstream's
  ``radius_graph`` ignores periodic images.
* Cartesian in and out, ``v`` of shape ``[M, F, 3]``, a drop-in for
  :class:`velorean.models.painn.PaiNN`.  The ``l=1`` block of the tensor features
  is that Cartesian vector (see :class:`~velorean.models.gotennet.ops.TensorInit`),
  so conversion is a transpose and a slice.  Degrees ``l >= 2`` are internal.
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from velorean.models.cutoff import DEFAULT_WIDTH, edge_gate
from velorean.models.gotennet.ops import (
    BesselBasis,
    CosineCutoff,
    Dense,
    EdgeInit,
    MLP,
    NodeInit,
    TensorInit,
    VecLayerNorm,
    lmax_tensor_size,
    split_degree,
    wider_dtype,
)


class _Functional(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def segment_softmax(src: torch.Tensor, index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Softmax over the edges sharing a destination node.  Matches PyG's ``softmax``."""
    # Widened for half types: a bf16 exp() loses mantissa the normalisation
    # cannot recover.  No-op at fp32 and above.
    out_dtype = src.dtype
    src = src.to(wider_dtype(out_dtype))
    shape = (n_nodes,) + src.shape[1:]
    peak = torch.full(shape, float("-inf"), dtype=src.dtype, device=src.device)
    peak = peak.scatter_reduce(0, index_expand(index, src), src, reduce="amax", include_self=True)
    out = (src - peak[index]).exp()
    denom = torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(0, index, out)
    return (out / denom[index].clamp(min=1e-16)).to(out_dtype)


def index_expand(index: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a ``[E]`` node index to the trailing shape of ``like``."""
    return index.reshape((-1,) + (1,) * (like.dim() - 1)).expand_as(like)


def gated_segment_softmax(src, gate: torch.Tensor, index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """:func:`segment_softmax` weighted by a ``[E]`` gate, so a closed edge gets 0.

    Computes ``gate * exp(z) / sum(gate * exp(z))`` shifted by the maximum of
    ``z + log(gate)``, so the denominator is at least 1.  Shifting by the
    raw-logit maximum lets a high-logit edge with a vanishing gate push the
    denominator under the ``1e-16`` floor.

    A node whose incoming edges are all closed gets all-zero attention, not NaN.
    """
    # Widened as in :func:`segment_softmax`, which also matches dtypes under
    # autocast (`src` bf16, `gate` fp32).
    out_dtype = src.dtype
    work = wider_dtype(out_dtype)
    src, gate = src.to(work), gate.to(work)
    shape = (n_nodes,) + src.shape[1:]
    logits = src + gate.reshape((-1,) + (1,) * (src.dim() - 1)).log()  # -inf where closed
    peak = torch.full(shape, float("-inf"), dtype=src.dtype, device=src.device)
    peak = peak.scatter_reduce(0, index_expand(index, logits), logits, reduce="amax", include_self=True)
    # No finite maximum: all edges closed, so any finite shift works.
    peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
    out = (logits - peak[index]).exp()  # -inf - finite = -inf, and exp(-inf) = 0
    denom = torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(0, index, out)
    return (out / denom[index].clamp(min=1e-16)).to(out_dtype)


class GATA(nn.Module):
    """Geometry-aware tensor attention.

    Scalars ``h`` are ``[M, 1, F]`` and tensor features ``mu`` are ``[M, L, F]``
    with ``L = (lmax+1)^2 - 1``.  Degrees never mix, so the ``l=1`` slot can be
    used directly as an output vector.
    """

    def __init__(
        self,
        n_atom_basis: int,
        activation,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
        epsilon: float = 1e-7,
        layer_norm: str = "",
        vector_norm: str = "",
        cutoff: float = 5.0,
        num_heads: int = 8,
        dropout: float = 0.0,
        edge_updates: bool = True,
        last_layer: bool = False,
        scale_edge: bool = True,
        edge_ln: str = "",
        evec_dim: int | None = None,
        sep_vecj: bool = True,
        lmax: int = 1,
        cutoff_correction: bool = True,
        cutoff_width: float = DEFAULT_WIDTH,
    ):
        super().__init__()
        if n_atom_basis % num_heads:
            raise ValueError(f"n_features={n_atom_basis} must be divisible by num_heads={num_heads}")

        self.cutoff_correction = cutoff_correction
        self.cutoff_width = cutoff_width
        self.lmax = lmax
        self.sep_vecj = sep_vecj
        self.epsilon = epsilon
        self.last_layer = last_layer
        self.edge_updates = edge_updates
        self.scale_edge = scale_edge
        self.activation = activation
        self.dropout = dropout
        self.n_atom_basis = n_atom_basis
        self.num_heads = num_heads

        InitDense = partial(Dense, weight_init=weight_init, bias_init=bias_init)
        InitMLP = partial(MLP, weight_init=weight_init, bias_init=bias_init)

        self.gamma_s = nn.Sequential(
            InitDense(n_atom_basis, n_atom_basis, activation=activation),
            InitDense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )
        self.gamma_v = nn.Sequential(
            InitDense(n_atom_basis, n_atom_basis, activation=activation),
            InitDense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )
        self.q_w = InitDense(n_atom_basis, n_atom_basis, activation=None)
        self.k_w = InitDense(n_atom_basis, n_atom_basis, activation=None)
        self.phik_w_ra = InitDense(n_atom_basis, n_atom_basis, activation=activation)
        self.w_re = InitDense(n_atom_basis, 3 * n_atom_basis, activation=None)

        self.edge_vec_dim = n_atom_basis if evec_dim is None else evec_dim
        if not last_layer and edge_updates:
            self.edge_attr_up = InitMLP(
                [n_atom_basis, n_atom_basis],
                activation=activation,
                last_activation=activation,
                norm=edge_ln,
            )
            self.vecq_w = InitDense(n_atom_basis, self.edge_vec_dim, activation=None, bias=False)
            if sep_vecj:
                self.veck_w = nn.ModuleList(
                    InitDense(n_atom_basis, self.edge_vec_dim, activation=None, bias=False)
                    for _ in range(lmax)
                )
            else:
                self.veck_w = InitDense(n_atom_basis, self.edge_vec_dim, activation=None, bias=False)

        self.cutoff = CosineCutoff(cutoff)
        self.layernorm_, self.vector_norm_ = layer_norm, vector_norm
        self.layernorm = nn.LayerNorm(n_atom_basis) if layer_norm else nn.Identity()
        self.tln = (
            VecLayerNorm(n_atom_basis, lmax, trainable=False, norm_type=vector_norm)
            if vector_norm
            else nn.Identity()
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.layernorm_:
            self.layernorm.reset_parameters()
        if self.vector_norm_:
            self.tln.reset_parameters()
        for layer in (*self.gamma_s, *self.gamma_v, self.q_w, self.k_w, self.w_re, self.phik_w_ra):
            layer.reset_parameters()
        if not self.last_layer and self.edge_updates:
            self.edge_attr_up.reset_parameters()
            self.vecq_w.reset_parameters()
            for w in self.veck_w if self.sep_vecj else [self.veck_w]:
                w.reset_parameters()

    @staticmethod
    def rej(vec: torch.Tensor, d_ij: torch.Tensor) -> torch.Tensor:
        """Component of ``vec`` orthogonal to the edge direction ``d_ij``."""
        d = d_ij[..., None]  # [E, l_block, 1]
        return vec - (vec * d).sum(dim=1, keepdim=True) * d

    def forward(self, edge_index, h, mu, edge_vec, edge_emb, edge_weight, degree, gate=None):
        """One attention layer.  Returns ``(h, mu, edge_features)``.

        ``gate`` is the ``[E]`` cutoff gate, shared by all layers.  ``None``
        disables the correction and reproduces the plain GotenNet exactly.
        """
        n_nodes, heads = h.shape[0], self.num_heads
        head_dim = self.n_atom_basis // heads
        src, dst = edge_index[0], edge_index[1]

        h = self.layernorm(h)
        mu = self.tln(mu)

        q = self.q_w(h).reshape(-1, heads, head_dim)
        k = self.k_w(h).reshape(-1, heads, head_dim)
        x_split = self.gamma_s(h)
        val = self.gamma_v(h)

        f_ij = edge_emb
        r_ij_attn = self.phik_w_ra(edge_emb).reshape(-1, heads, head_dim)
        r_ij = self.w_re(edge_emb)

        attn = (q[dst] * k[src] * r_ij_attn).sum(dim=-1, keepdim=True)
        # The graph is cached, so without the gate a stale edge takes softmax
        # mass at any distance.
        attn = (
            segment_softmax(attn, dst, n_nodes)
            if gate is None
            else gated_segment_softmax(attn, gate, dst, n_nodes)
        )
        norm = (
            torch.sqrt(degree.reshape(-1, 1, 1)) / math.sqrt(self.n_atom_basis)
            if self.scale_edge
            else 1.0 / math.sqrt(self.n_atom_basis)
        )
        attn = F.dropout(attn * norm, p=self.dropout, training=self.training)

        sea = (attn * val[src].reshape(-1, heads, 3 * head_dim)).reshape(-1, 1, 3 * self.n_atom_basis)
        x = sea + r_ij[:, None, :] * x_split[src] * self.cutoff(edge_weight)[:, None, None]

        o_s, o_d, o_t = torch.split(x, self.n_atom_basis, dim=-1)
        dmu = o_d * edge_vec[..., None] + o_t * mu[src]

        # fp32 accumulation, cast back, a no-op without autocast.  Under autocast
        # messages are fp32 and `h`/`mu` bf16, and index_add_ needs one dtype.
        acc = wider_dtype(h.dtype)
        h = h + torch.zeros_like(h, dtype=acc).index_add_(0, dst, o_s.to(acc)).to(h.dtype)
        mu = mu + torch.zeros_like(mu, dtype=acc).index_add_(0, dst, dmu.to(acc)).to(mu.dtype)

        if self.last_layer or not self.edge_updates:
            return h, mu, f_ij
        delta = self._edge_update(edge_index, mu, edge_vec, f_ij)
        # Not needed for correctness, but keeps closed edges' features bounded
        # across layers.
        if gate is not None:
            delta = delta * gate[:, None]
        return h, mu, f_ij + delta

    def _edge_update(self, edge_index, mu, edge_vec, f_ij) -> torch.Tensor:
        """Refine edge features from the endpoints' tensor features."""
        w1 = self.vecq_w(mu)
        if self.sep_vecj:
            blocks = split_degree(mu, self.lmax, dim=1)
            w2 = torch.cat([w(blocks[i]) for i, w in enumerate(self.veck_w)], dim=1)
        else:
            w2 = self.veck_w(mu)

        src, dst = edge_index[0], edge_index[1]
        if self.sep_vecj:
            pairs = list(
                zip(
                    split_degree(w1[dst], self.lmax, dim=1),
                    split_degree(w2[src], self.lmax, dim=1),
                    split_degree(edge_vec, self.lmax, dim=1),
                )
            )
        else:
            pairs = [(w1[dst], w2[src], edge_vec)]

        w_dot = None
        for a, b, direction in pairs:
            a, b = self.rej(a, direction), self.rej(b, -direction)
            term = (a * b).sum(dim=1)
            w_dot = term if w_dot is None else w_dot + term

        return self.edge_attr_up(f_ij) * w_dot


class EQFF(nn.Module):
    """Equivariant feed-forward: node-local mixing of scalars and tensor features."""

    def __init__(
        self,
        n_atom_basis: int,
        activation,
        epsilon: float = 1e-8,
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
        vec_dim: int | None = None,
        layer_norm: str = "",
        vector_norm: str = "",
        lmax: int = 1,
    ):
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.epsilon = epsilon

        InitDense = partial(Dense, weight_init=weight_init, bias_init=bias_init)
        self.gamma_m = nn.Sequential(
            InitDense(2 * n_atom_basis, n_atom_basis, activation=activation),
            InitDense(n_atom_basis, 2 * n_atom_basis, activation=None),
        )
        self.w_vu = InitDense(
            n_atom_basis, n_atom_basis if vec_dim is None else vec_dim, activation=None, bias=False
        )

        self.layernorm_, self.vector_norm_ = layer_norm, vector_norm
        self.layernorm = nn.LayerNorm(n_atom_basis) if layer_norm else nn.Identity()
        self.tln = (
            VecLayerNorm(n_atom_basis, lmax, trainable=False, norm_type=vector_norm)
            if vector_norm
            else nn.Identity()
        )

    def reset_parameters(self) -> None:
        self.w_vu.reset_parameters()
        for layer in self.gamma_m:
            layer.reset_parameters()
        if self.layernorm_:
            self.layernorm.reset_parameters()
        if self.vector_norm_:
            self.tln.reset_parameters()

    def forward(self, s, v):
        s = self.layernorm(s)
        v = self.tln(v)

        t_prime = self.w_vu(v)
        # Norm over the irrep axis, so the gate is invariant.
        t_prime_mag = torch.sqrt(torch.sum(t_prime**2, dim=-2, keepdim=True) + self.epsilon)
        m_1, m_2 = torch.split(
            self.gamma_m(torch.cat([s, t_prime_mag], dim=-1)), self.n_atom_basis, dim=-1
        )
        return s + m_1, v + m_2 * t_prime


class GotenNet(nn.Module):
    """Stack of :class:`GATA` / :class:`EQFF` blocks over ``(scalars, vectors)``.

    Signature-compatible with :class:`velorean.models.painn.PaiNN` except that it
    takes raw distances and owns its radial basis.
    """

    def __init__(
        self,
        n_features: int = 128,
        n_layers: int = 8,
        cutoff: float = 6.0,
        n_basis: int = 20,
        lmax: int = 2,
        num_heads: int = 8,
        attn_dropout: float = 0.0,
        edge_updates: bool = True,
        scale_edge: bool = True,
        node_init: bool = True,
        layer_norm: str = "",
        vector_norm: str = "",
        edge_ln: str = "",
        evec_dim: int | None = None,
        sep_int_vec: bool = True,
        cutoff_correction: bool = True,
        cutoff_width: float = DEFAULT_WIDTH,
        bond_embedding: bool = False,
        activation=F.silu,
        epsilon: float = 1e-8,
    ):
        """
        Args:
            cutoff_correction: make an edge stretched past ``cutoff`` contribute
                zero (see :mod:`velorean.models.cutoff`).  ``False`` reproduces the plain
                GotenNet exactly.
            cutoff_width: width of the gate's transition band, in angstroms.
            node_init: fold a cutoff-weighted neighbour sum into the incoming
                scalars before the first block.
            bond_embedding: add a learned vector to the initial features of every
                covalently bonded edge.  Topology, so it survives the noisy
                interpolant, ``cond_noise`` and rollout drift.
        """
        super().__init__()
        self.n_features = n_features
        self.cutoff = cutoff
        self.lmax = lmax
        self.cutoff_correction = cutoff_correction
        self.cutoff_width = cutoff_width
        self.tensor_size = lmax_tensor_size(lmax)

        self.radial_basis = BesselBasis(cutoff=cutoff, n_rbf=n_basis)
        self.tensor_init = TensorInit(l=lmax)
        self.neighbor_embedding = (
            NodeInit([n_features // 2, n_features], n_basis, cutoff, activation=activation, proj_ln="layer")
            if node_init
            else None
        )
        self.edge_embedding = EdgeInit(n_basis, [n_features // 2, n_features])
        # Bonded edges only: a constant on all edges is absorbed by existing
        # biases.  Zero-initialised, so the untrained model is unchanged.
        self.bond_embedding_Z = nn.Parameter(torch.zeros(n_features)) if bond_embedding else None

        self.gata = nn.ModuleList(
            GATA(
                n_atom_basis=n_features,
                activation=activation,
                layer_norm=layer_norm,
                vector_norm=vector_norm,
                cutoff=cutoff,
                epsilon=epsilon,
                num_heads=num_heads,
                dropout=attn_dropout,
                edge_updates=edge_updates,
                last_layer=(i == n_layers - 1),
                scale_edge=scale_edge,
                edge_ln=edge_ln,
                evec_dim=evec_dim,
                sep_vecj=sep_int_vec,
                lmax=lmax,
                cutoff_correction=cutoff_correction,
                cutoff_width=cutoff_width,
            )
            for i in range(n_layers)
        )
        self.eqff = nn.ModuleList(
            EQFF(
                n_atom_basis=n_features,
                activation=activation,
                epsilon=epsilon,
                layer_norm=layer_norm,
                vector_norm=vector_norm,
                lmax=lmax,
            )
            for _ in range(n_layers)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.edge_embedding.reset_parameters()
        if self.neighbor_embedding is not None:
            self.neighbor_embedding.reset_parameters()
        if self.bond_embedding_Z is not None:
            nn.init.zeros_(self.bond_embedding_Z)
        for block in (*self.gata, *self.eqff):
            block.reset_parameters()

    def forward(self, s, v, edge_index, edge_dir, dist_E, is_bond_E=None):
        """
        Args:
            s: ``[M, F]`` node scalars.
            v: ``[M, F, 3]`` node vectors, Cartesian.
            edge_index: ``[2, E]`` ``(src, dst)``, where ``dst`` aggregates.
            edge_dir: ``[E, 3]`` unit vectors pointing centre -> neighbour.
            dist_E: ``[E]`` edge lengths.
            is_bond_E: ``[E]`` bool, true on covalently bonded pairs.  Required
                with ``bond_embedding``.

        Returns:
            ``(s, v)`` with the same shapes as the inputs.
        """
        n_nodes = s.shape[0]
        edge_attr_E_Rbf = self.radial_basis(dist_E)

        if self.neighbor_embedding is not None:
            s = self.neighbor_embedding(s, edge_index, dist_E, edge_attr_E_Rbf)
        edge_emb_E_Z = self.edge_embedding(edge_index, s, edge_attr_E_Rbf)
        if self.bond_embedding_Z is not None:
            if is_bond_E is None:
                raise ValueError(
                    "this GotenNet was built with bond_embedding=True but got no "
                    "`is_bond_E` mask, which VeloField.bond_mask supplies"
                )
            edge_emb_E_Z = edge_emb_E_Z + is_bond_E[:, None] * self.bond_embedding_Z

        edge_vec = self.tensor_init(edge_dir)  # [E, L]

        # Degree of the aggregating node, for the attention scale.  Under the
        # correction it is the sum of the gates, so a stale edge does not
        # inflate sqrt(degree).
        gate = edge_gate(dist_E, self.cutoff, self.cutoff_width) if self.cutoff_correction else None
        weight_E = torch.ones(edge_index.shape[1], dtype=s.dtype, device=s.device) if gate is None else gate
        # Accumulated in the gate's dtype (fp32 under autocast), then cast.
        degree = (
            torch.zeros(n_nodes, dtype=weight_E.dtype, device=s.device)
            .index_add_(0, edge_index[1], weight_E)[edge_index[1]]
            .to(s.dtype)
        )

        h = s[:, None, :]  # [M, 1, F]
        # The l=1 slot is the Cartesian input, l >= 2 start at zero.
        higher = torch.zeros(
            n_nodes, self.tensor_size - 3, self.n_features, dtype=s.dtype, device=s.device
        )
        mu = torch.cat([v.transpose(-1, -2), higher], dim=1)

        for attention, mixing in zip(self.gata, self.eqff):
            h, mu, edge_emb_E_Z = attention(edge_index, h, mu, edge_vec, edge_emb_E_Z, dist_E, degree, gate)
            h, mu = mixing(h, mu)

        return h.squeeze(1), mu[:, :3, :].transpose(-1, -2)
