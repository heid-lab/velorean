"""A tiny periodic Lennard-Jones "solvated" system.

A PBC trajectory with velocities, generated in seconds, for running and testing
the pipeline without real MD.  A few large "solute" particles in a bath of
small "solvent" particles.

Units: Angstrom, picosecond, amu (see :mod:`velorean.data.trajectory`).
"""

from __future__ import annotations

import numpy as np
import torch

from velorean import pbc
from velorean.data.trajectory import KB, Trajectory

# Argon-like solvent and a heavier, larger solute.  The atomic numbers let a
# MACE-OFF encoder run on this system.
SOLVENT = dict(z=8, mass=16.0, sigma=3.1, eps=64.0)  # eps in amu A^2/ps^2
SOLUTE = dict(z=6, mass=48.0, sigma=4.2, eps=160.0)


def _lj_forces(pos, cell, sigma, eps, cutoff):
    """Shifted-force-free LJ with a hard cutoff.  Returns (energy, forces)."""
    edge, shift = pbc.neighbor_list(pos, cell, cutoff)
    vec, dist = pbc.edge_vectors(pos, edge, shift)

    sig = 0.5 * (sigma[edge[0]] + sigma[edge[1]])
    e0 = torch.sqrt(eps[edge[0]] * eps[edge[1]])

    inv6 = (sig / dist) ** 6
    energy = 0.5 * (4 * e0 * (inv6**2 - inv6)).sum()
    # dU/dr = 24 eps (sig/r)^6 (1 - 2 (sig/r)^6) / r, force on dst along -vec
    dudr = 24 * e0 * inv6 * (1 - 2 * inv6) / dist
    f_edge = (dudr / dist)[:, None] * vec  # force on `dst` from `src`
    forces = torch.zeros_like(pos).index_add_(0, edge[1], f_edge)
    return energy, forces


def lj_energy(pos, z, cell, cutoff=8.0):
    """Potential energy of a configuration, for use as an evaluation critic."""
    sigma, eps, _ = _species_arrays(z)
    energy, _ = _lj_forces(pos, cell, sigma, eps, cutoff)
    return energy


def _species_arrays(z: torch.Tensor):
    is_solute = z == SOLUTE["z"]
    pick = lambda key: torch.where(  # noqa: E731
        is_solute,
        torch.full_like(z, 0, dtype=torch.float32) + SOLUTE[key],
        torch.full_like(z, 0, dtype=torch.float32) + SOLVENT[key],
    )
    return pick("sigma"), pick("eps"), pick("mass")


def simulate(
    n_solvent: int = 120,
    n_solute: int = 8,
    density: float = 0.020,  # particles / A^3
    temperature: float = 150.0,
    dt: float = 0.004,  # ps
    n_steps: int = 60_000,
    save_every: int = 5,
    equilibrate: int = 5_000,
    friction: float = 2.0,  # 1/ps
    cutoff: float = 8.0,
    seed: int = 0,
) -> Trajectory:
    """Langevin MD of a two-component LJ fluid in a cubic periodic box."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n = n_solvent + n_solute
    length = (n / density) ** (1 / 3)
    cell = torch.eye(3) * length

    z = torch.cat(
        [torch.full((n_solute,), SOLUTE["z"]), torch.full((n_solvent,), SOLVENT["z"])]
    ).long()
    sigma, eps, mass = _species_arrays(z)
    solute_mask = z == SOLUTE["z"]

    # Start from a jittered lattice so nothing overlaps.
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = torch.tensor(grid[:n] * (length / side), dtype=torch.float32)
    pos += torch.tensor(rng.normal(0, 0.05, pos.shape), dtype=torch.float32)

    vel = torch.tensor(rng.normal(0, 1, pos.shape), dtype=torch.float32)
    vel *= torch.sqrt(KB * temperature / mass)[:, None]
    vel -= (mass[:, None] * vel).sum(0) / mass.sum()  # zero total momentum

    _, forces = _lj_forces(pos, cell, sigma, eps, cutoff)
    inv_mass = (1.0 / mass)[:, None]
    noise_scale = np.sqrt(2 * friction * KB * temperature * dt)

    frames_pos, frames_vel = [], []
    for step in range(equilibrate + n_steps):
        # BAOAB-style Langevin: half kick, drift, friction+noise, drift, half kick
        vel = vel + 0.5 * dt * forces * inv_mass
        pos = pos + 0.5 * dt * vel
        vel = (
            np.exp(-friction * dt) * vel
            + np.sqrt(1 - np.exp(-2 * friction * dt))
            * torch.randn_like(vel)
            * torch.sqrt(KB * temperature / mass)[:, None]
        )
        pos = pos + 0.5 * dt * vel
        pos = pbc.wrap(pos, cell)
        _, forces = _lj_forces(pos, cell, sigma, eps, cutoff)
        vel = vel + 0.5 * dt * forces * inv_mass

        if step >= equilibrate and (step - equilibrate) % save_every == 0:
            frames_pos.append(pos.clone())
            frames_vel.append(vel.clone())

    del noise_scale
    return Trajectory(
        pos=torch.stack(frames_pos),
        vel=torch.stack(frames_vel),
        z=z,
        mass=mass,
        cell=cell,
        dt=dt * save_every,
        temperature=temperature,
        solute=solute_mask,
    )
