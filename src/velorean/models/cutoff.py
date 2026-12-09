"""Smooth edge gate that makes a stale neighbour list safe.

The graph is built from ``x(t)`` and evaluated at the interpolant
``x(t) + sigma_x y``, so cached edges can lie past the cutoff.

A vanishing radial basis does not zero such an edge: every backbone has a
biased layer on the message path, and GotenNet's attention never sees the
radial cutoff.  The gate multiplies every edge-dependent term, so an edge at or
beyond the cutoff contributes zero.  It is narrow so edges well inside the
radius are untouched, unlike the cosine envelope.
"""

from __future__ import annotations

import torch

#: Width of the transition band, in angstroms.  See :func:`edge_gate`.
DEFAULT_WIDTH = 0.2


def edge_gate(dist: torch.Tensor, cutoff: float, width: float = DEFAULT_WIDTH) -> torch.Tensor:
    """``[E] -> [E]`` in ``[0, 1]``: 1 below ``cutoff - width``, 0 at ``cutoff``.

    Quartic (squared smoothstep) because GotenNet scales messages by
    ``sqrt(sum_e gate_e)``, and ``sqrt`` of a cubic gate is not C1 at the cutoff.

    Wider ``width`` alters more in-range edges, while narrower makes the ODE stiffer.
    """
    if width <= 0:
        raise ValueError(f"gate width must be positive, got {width}")
    x = ((cutoff - dist) / width).clamp(0.0, 1.0)  # [E] 1 well inside, 0 at the cutoff
    smoothstep = x * x * (3.0 - 2.0 * x)  # [E] cubic, C1 at both ends
    return smoothstep * smoothstep  # [E] quartic, so sqrt() is still C1


def stretch_h_pairs(dist_E: torch.Tensor, z_M: torch.Tensor, edge_index: torch.Tensor,
                    cutoff: float, cutoff_h: float) -> torch.Tensor:
    """``[E]`` lengths with pairs that include a hydrogen scaled by ``cutoff / cutoff_h``,
    so those pairs end at ``cutoff_h``."""
    if not cutoff_h:
        return dist_E
    has_h_E = (z_M[edge_index] == 1).any(dim=0)  # [E] either end is a hydrogen
    return torch.where(has_h_E, dist_E * (cutoff / cutoff_h), dist_E)  # [E]


__all__ = ["DEFAULT_WIDTH", "edge_gate", "stretch_h_pairs"]
