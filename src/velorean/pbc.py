"""Periodic-boundary utilities: minimum image, wrapping and neighbour lists.

Conventions used in ``velorean``
--------------------------------
* ``cell`` is ``[3, 3]`` with lattice vectors as rows and must be diagonal (an
  axis-aligned box, see :func:`is_diagonal`).
  :class:`velorean.data.trajectory.Trajectory` enforces this on construction.  All
  cell algebra is therefore elementwise on the edge lengths ``L = diag(cell)``:
  ``frac = pos / L`` and ``pos = frac * L``.
* An edge is a pair ``(src, dst)`` plus a Cartesian ``shift``.  ``dst`` is the
  centre that receives the message, ``src`` is the neighbour, and

      ``edge_vec = pos[src] + shift - pos[dst]``

  points from the centre to the neighbour image.

Shape notation used in comments across ``velorean``
---------------------------------------------------
``N`` atoms in one system, ``M`` nodes in a batch (systems concatenated along
the node axis), ``B`` systems, ``E`` edges, ``S`` periodic images, ``T`` stored
frames, ``C`` flow channels (1, or 2 with ``predict_velocity``), ``D`` feature
width.
"""

from __future__ import annotations

import itertools

import torch


def lengths(cell: torch.Tensor) -> torch.Tensor:
    """Box edge lengths, ``[3, 3] -> [3]`` or ``[..., 3, 3] -> [..., 3]``."""
    return torch.diagonal(cell, dim1=-2, dim2=-1)


def volume(cell: torch.Tensor) -> torch.Tensor:
    """Cell volume, ``[3, 3]`` or batched ``[..., 3, 3]``."""
    return lengths(cell).prod(-1).abs()


def is_diagonal(cell: torch.Tensor, tolerance: float = 1e-6) -> torch.Tensor:
    """Whether the cell is diagonal (an axis-aligned box).

    Per-coordinate imaging needs axis-aligned lattice vectors, not just
    orthogonal ones.  Returns a scalar bool tensor for ``[3, 3]``, one per cell
    for ``[..., 3, 3]``.
    """
    diagonal = lengths(cell)                                # [..., 3]
    off_diagonal = cell - torch.diag_embed(diagonal)        # [..., 3, 3]
    return off_diagonal.abs().amax(-1).amax(-1) <= tolerance * diagonal.abs().amax(-1)  # [...]


def _lengths_for(cell: torch.Tensor, batch=None) -> torch.Tensor:
    """Edge lengths shaped to broadcast against positions, in any of three layouts.

    * Shared cell ``[3, 3]``: ``[3]``, broadcasts against ``[..., 3]``.
    * Per-system cell ``[B, 3, 3]`` with flat nodes ``[M, 3]`` and a ``batch``
      index: ``[M, 3]``, each node paired with its system's box.
    * Per-frame cell ``[F, 3, 3]`` with stacked frames ``[F, N, 3]``: ``[F, 1, 3]``.
    """
    box = lengths(cell)  # [3] or [..., 3]
    if box.dim() == 1:
        return box
    if batch is not None:
        return box[batch]  # [M, 3]
    return box.unsqueeze(-2)  # [F, 1, 3], broadcast over the atom axis


def to_fractional(pos: torch.Tensor, cell: torch.Tensor, batch=None) -> torch.Tensor:
    """Cartesian -> fractional coordinates."""
    return pos / _lengths_for(cell, batch)


def to_cartesian(frac: torch.Tensor, cell: torch.Tensor, batch=None) -> torch.Tensor:
    """Fractional -> Cartesian coordinates."""
    return frac * _lengths_for(cell, batch)


def wrap(pos: torch.Tensor, cell: torch.Tensor, batch=None) -> torch.Tensor:
    """Fold positions back into the primary cell."""
    box = _lengths_for(cell, batch)
    return pos - box * torch.floor(pos / box)


def min_image(disp: torch.Tensor, cell: torch.Tensor, batch=None) -> torch.Tensor:
    """Shortest periodic representative of a displacement."""
    box = _lengths_for(cell, batch)
    return disp - box * torch.round(disp / box)


def displacement(x_next, x_cur, cell_next, cell_cur=None) -> torch.Tensor:
    """Minimum-image displacement ``x_next - x_cur`` across a possibly changed cell.

    Under NPT each frame is imaged in fractional coordinates of its own cell,
    so an affine box change cancels, and the result is in ``cell_cur``.
    """
    cell_cur = cell_next if cell_cur is None else cell_cur
    delta = to_fractional(x_next, cell_next) - to_fractional(x_cur, cell_cur)  # [..., 3] fractional
    return to_cartesian(delta - torch.round(delta), cell_cur)  # [..., 3] shortest image, cartesian


def molecule_com(pos_N_3, cell, idx_G_A, mass_A) -> torch.Tensor:
    """Mass centre of each molecule in ``idx_G_A`` -> ``[..., G, 3]``.

    G ... molecules, A ... atoms per molecule.  Each molecule is unwrapped
    against its first atom.  ``pos_N_3`` may be ``[N, 3]`` or ``[S, N, 3]``,
    with ``cell`` ``[3, 3]`` or ``[S, 3, 3]``.  The centre is not wrapped.
    """
    g_G_A_3 = pos_N_3[..., idx_G_A.to(pos_N_3.device), :]  # [..., G, A, 3]
    anchor_G_1_3 = g_G_A_3[..., :1, :]
    # Imaged as [..., G * A, 3], the layout a per-frame cell broadcasts against.
    d_GA_3 = min_image((g_G_A_3 - anchor_G_1_3).flatten(-3, -2), cell)
    d_G_A_3 = d_GA_3.unflatten(-2, g_G_A_3.shape[-3:-1])
    w_A_1 = (mass_A / mass_A.sum())[:, None].to(g_G_A_3)
    return (anchor_G_1_3 + (d_G_A_3 * w_A_1).sum(-2, keepdim=True)).squeeze(-2)


#: Pair-images (N^2 x periodic images) above which :func:`_brute_force` raises,
#: ~9 GiB at ~19 bytes per pair-image in float32.
MAX_BRUTE_FORCE_PAIRS = 500_000_000


def _image_offsets(cell: torch.Tensor, cutoff: float) -> torch.Tensor:
    """All lattice translations that can bring an in-cell atom within ``cutoff``."""
    # |n| <= cutoff/L + 1: two in-cell atoms can be up to a full width L apart,
    # so ceil(cutoff/L) alone would miss face-straddling pairs.
    reach = torch.ceil(cutoff / lengths(cell)).long() + 1  # [3]
    ranges = [range(-int(r), int(r) + 1) for r in reach]
    # [S, 3] integer lattice translations, S = prod(2*reach + 1)
    return torch.tensor(list(itertools.product(*ranges)), dtype=torch.long, device=cell.device)


def _brute_force(pos: torch.Tensor, cell: torch.Tensor, cutoff: float):
    """O(N^2 * n_images) reference implementation. ``pos`` must be wrapped."""
    n = pos.shape[0]
    offsets = _image_offsets(cell, cutoff)  # [S, 3] integer
    pairs = n * n * len(offsets)
    if pairs > MAX_BRUTE_FORCE_PAIRS:
        shortest = float(lengths(cell).min())
        raise ValueError(
            f"cutoff {cutoff} A exceeds a third of the shortest box edge ({shortest:.2f} A), "
            f"so the neighbour search falls back to the O(N^2) reference: {n} atoms x "
            f"{len(offsets)} images would allocate ~{pairs * (4 * pos.element_size() + 3) / 2**30:.0f} GiB. "
            f"Use a cutoff below {shortest / 3:.2f} A, or give _cell_list a path for fewer than 3 bins."
        )
    shifts = offsets.to(pos.dtype) * lengths(cell)  # [S, 3] cartesian

    # vec[d, s, r] = pos[s] + shift[r] - pos[d]        [N_dst, N_src, S, 3]
    vec = pos[None, :, None, :] + shifts[None, None, :, :] - pos[:, None, None, :]
    dist = vec.norm(dim=-1)  # [N, N, S]

    # An atom may neighbour its own image, so only the zero shift is excluded.
    self_pair = torch.eye(n, dtype=torch.bool, device=pos.device)[:, :, None]  # [N, N, 1]
    zero_shift = (offsets == 0).all(dim=-1)[None, None, :]  # [1, 1, S]
    keep = (dist < cutoff) & ~(self_pair & zero_shift)  # [N, N, S]

    dst, src, img = torch.nonzero(keep, as_tuple=True)  # each [E]
    return torch.stack([src, dst]), shifts[img]  # [2, E], [E, 3]


def _cell_list(pos: torch.Tensor, cell: torch.Tensor, cutoff: float):
    """Linked-cell neighbour search. ``pos`` must lie inside the primary cell."""
    box_3 = lengths(cell)  # [3]
    # Bins are at least `cutoff` wide, so every neighbour within cutoff lies in
    # an adjacent bin and a 3x3x3 stencil suffices.
    n_bins_3 = torch.clamp((box_3 / cutoff).floor().long(), min=1)  # [3]
    if int(n_bins_3.min()) < 3:
        # Below 3 bins per axis the 27-bin stencil misses or double counts images.
        return _brute_force(pos, cell, cutoff)

    device, n = pos.device, pos.shape[0]
    frac_N_3 = pos / box_3  # [N, 3], in [0, 1)

    # .long() truncates toward zero, so a small negative from float error maps
    # to bin 0 (floor() would give -1).  The minimum handles frac == 1.0.
    bin_ijk_N_3 = torch.minimum((frac_N_3 * n_bins_3).long(), n_bins_3 - 1)  # [N, 3]
    # [3] row-major strides for flattening a 3D bin index
    strides_3 = torch.tensor([int(n_bins_3[1] * n_bins_3[2]), int(n_bins_3[2]), 1], device=device)
    bin_id_N = (bin_ijk_N_3 * strides_3).sum(-1)  # [N] row-major flat bin index
    n_total = int(n_bins_3.prod())

    # Dense [n_total, max_occupancy] table of atom indices, -1 padded, built by
    # sort-then-scatter: `order` groups atoms by bin into contiguous runs, and
    # (position - run start) is the slot within the bin.
    order_N = torch.argsort(bin_id_N)  # [N] atom indices, grouped by bin
    counts_Bi = torch.bincount(bin_id_N, minlength=n_total)  # [n_total]
    max_occ = int(counts_Bi.max())
    # [n_total] exclusive prefix sum: start of bin b's run in `order_N`.
    starts_Bi = torch.cumsum(counts_Bi, 0) - counts_Bi
    bin_id_sorted_N = bin_id_N[order_N]  # [N] bin of each entry of `order`
    within_N = torch.arange(n, device=device) - starts_Bi[bin_id_sorted_N]  # [N] slot within the bin
    table = torch.full((n_total, max_occ), -1, dtype=torch.long, device=device)
    # table[bin, slot] = original atom index
    table[bin_id_sorted_N, within_N] = order_N  # [n_total, max_occ]

    stencil_27_3 = torch.tensor(
        list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.long, device=device
    )  # [27, 3]
    # An out-of-range probe index encodes the periodic image (-1 is one box over
    # in -x), and floor division extracts that integer.
    probe_N_27_3 = bin_ijk_N_3[:, None, :] + stencil_27_3[None]  # [N, 27, 3], may be -1 or n_bins
    image_N_27_3 = torch.div(probe_N_27_3, n_bins_3, rounding_mode="floor")  # [N, 27, 3] which image
    probe_N_27_3 = probe_N_27_3 - image_N_27_3 * n_bins_3  # [N, 27, 3] folded back into range
    probe_id_N_27 = (probe_N_27_3 * strides_3).sum(-1)  # [N, 27]

    cand = table[probe_id_N_27]  # [N, 27, max_occ] candidate atom indices, -1 padded
    valid = cand >= 0  # [N, 27, max_occ]

    dst = torch.arange(n, device=device)[:, None, None].expand_as(cand)  # [N, 27, max_occ]
    # Every atom in a probed bin shares that bin's image, hence the broadcast.
    shift = (image_N_27_3.to(pos.dtype) * box_3)[:, :, None, :].expand(-1, -1, max_occ, -1)  # [N,27,occ,3]

    # Boolean masking flattens to [P], P = number of non-padding candidates.
    dst, src, shift, valid = dst[valid], cand[valid], shift[valid], valid[valid]
    vec = pos[src] + shift - pos[dst]  # [P, 3]
    # `src != dst` also drops self-images, unlike _brute_force, which is safe because
    # n_bins >= 3 puts the nearest self-image beyond 3 * cutoff.
    keep = (vec.norm(dim=-1) < cutoff) & (src != dst)  # [P]
    return torch.stack([src[keep], dst[keep]]), shift[keep]  # [2, E], [E, 3]


# Kept out of torch.compile: its data-dependent shapes cause many graph breaks.
@torch.compiler.disable
def neighbor_list(
    pos_M_3: torch.Tensor,
    cell: torch.Tensor,
    cutoff: float,
    batch_M: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Periodic neighbour list for a (possibly batched) set of configurations.

    ``pos_M_3`` may be unwrapped: the search runs on wrapped coordinates and the
    returned shifts are corrected so that ``pos[src] + shift - pos[dst]`` is the
    edge vector for the positions passed in.

    Args:
        pos_M_3: ``[M, 3]`` positions, systems concatenated along the node axis.
        cell: ``[3, 3]`` shared cell or ``[B, 3, 3]`` per-system cells.
        batch_M: ``[M]`` system index per node. ``None`` means a single system.

    Returns:
        ``edge_index`` ``[2, E]`` (src, dst) with node indices into ``pos_M_3``, and
        ``shift`` ``[E, 3]`` Cartesian shifts.
    """
    if batch_M is None:
        batch_M = torch.zeros(pos_M_3.shape[0], dtype=torch.long, device=pos_M_3.device)

    if cell.dim() == 2:
        batch_size = int(batch_M.max()) + 1
        cell = cell[None].expand(batch_size, 3, 3)

    box_B_3 = lengths(cell)
    batch_box_M_3 = box_B_3[batch_M]
    lattice_offset_M_3 = torch.floor(pos_M_3 / batch_box_M_3) * batch_box_M_3
    wrapped_M_3 = pos_M_3 - lattice_offset_M_3

    edges, shifts = [], []
    for b in range(cell.shape[0]):
        node_idx = torch.where(batch_M == b)[0]  # [n_b] global node ids

        e_2_E, s_E_3 = _cell_list(wrapped_M_3[node_idx], cell[b], cutoff)  # [2, E_b], [E_b, 3]

        global_e = node_idx[e_2_E]  # [2, E_b] local -> global mapping
        edges.append(global_e)

        # Add the wrap offsets back so shifts apply to the input positions.
        shifts.append(s_E_3 + lattice_offset_M_3[global_e[1]] - lattice_offset_M_3[global_e[0]])

    return torch.cat(edges, dim=1), torch.cat(shifts, dim=0) # [2, E], [E, 3]


def edge_vectors(pos: torch.Tensor, edge_index: torch.Tensor, shift: torch.Tensor):
    """``(vec, dist)`` for edges, with ``vec`` pointing centre -> neighbour."""
    vec = pos[edge_index[0]] + shift - pos[edge_index[1]]  # [E, 3]
    return vec, vec.norm(dim=-1)  # [E, 3], [E]


