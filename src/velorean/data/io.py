"""Readers for the supported trajectory formats, and solute detection.

Two formats share the ``.h5`` suffix:

* **TorchSim HDF5**: ``data/{positions,cell,atomic_numbers,masses,pbc}`` plus a
  ``steps`` group with the MD step index of each stored frame, and
  ``data/velocities`` if the run saved them (A/ps, or ASE's unit when
  ``metadata/units`` says so).
* **ASE ULM trajectory** (``- of Ulm`` magic): also carries momenta, forces,
  energy and stress.

:func:`load_trajectory` detects the format from the magic bytes, not the suffix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from velorean import pbc
from velorean.data.trajectory import Trajectory
from ase.io.trajectory import Trajectory as ASETrajectory

ASE_MAGIC = b"- of Ulm"
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"

# ASE velocity unit -> A/ps.  ASE times are in sqrt(u / eV) * A.
ASE_VELOCITY_TO_A_PER_PS = 1000 * 0.09822694788464063  # 1000 * units.fs


def sniff_format(path) -> str:
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head == HDF5_MAGIC:
        return "torchsim_h5"
    if head == ASE_MAGIC:
        return "ase_traj"
    raise ValueError(f"{path}: unrecognised format (magic {head!r})")


def _cell_as_row_vectors(cell: np.ndarray) -> np.ndarray:
    """Check that the cell is an axis-aligned box and return it unchanged.

    TorchSim writes lattice vectors as columns and ASE as rows, but for a diagonal
    cell the two coincide, and ``velorean.pbc`` is exact only for one.
    """
    off_diagonal = np.abs(cell - np.stack([np.diag(np.diag(c)) for c in cell])).max()
    scale = np.abs(cell).max()
    if off_diagonal > 1e-6 * max(scale, 1.0):
        raise NotImplementedError(
            "non-diagonal cell found, but velorean assumes an axis-aligned box (see "
            "velorean.pbc.is_diagonal), and the row/column convention of the source "
            "file would also have to be established before this could be read"
        )
    return cell


def velocity_scale(h) -> float:
    """A/ps per stored velocity unit of an open TorchSim file.

    TorchSim writes A/ps.  A LAMMPS dump converted to this layout may keep
    ASE's unit, A per 10.18 fs, and then says so in ``metadata/units``.
    """
    units = h["metadata"].attrs.get("units", "") if "metadata" in h else ""
    return ASE_VELOCITY_TO_A_PER_PS if "TorchSim time unit" in str(units) else 1.0  # str() also reads bytes


def load_torchsim_h5(path, temperature: float, dt: float, max_frames=None, stride=1,
                     temperature_end: float = 0.0, temperature_from_file: bool = False):
    """Args:
        temperature_end: nonzero for a quench, whose thermostat target ramps
            linearly from ``temperature`` at the file's first stored MD step to
            this at its last, whichever frames are loaded.
        temperature_from_file: take each frame's thermostat target from
            ``data/target_temperature`` instead.
    """
    import h5py

    with h5py.File(path, "r") as h:
        data = h["data"]
        stop = None if max_frames is None else max_frames * stride
        pos = np.asarray(data["positions"][:stop:stride])
        # A/ps, absent unless the run saved them.
        vel = (np.asarray(data["velocities"][:stop:stride])
               if "velocities" in data else None)
        if vel is not None:
            vel *= velocity_scale(h)  # in place: the array can take gigabytes
        cell = _cell_as_row_vectors(np.asarray(data["cell"][:stop:stride]))
        z = np.asarray(data["atomic_numbers"][0])
        mass = np.asarray(data["masses"][0])
        md_steps = np.asarray(h["steps/positions"][:stop:stride])
        first, last = int(h["steps/positions"][0]), int(h["steps/positions"][-1])
        if temperature_from_file:
            temperature = np.asarray(data["target_temperature"][:stop:stride], dtype=float)
        # Optional, written by files whose MD step differs between systems.
        interval = h["metadata"].attrs.get("frame_interval_ps") if "metadata" in h else None

    if temperature_end and not temperature_from_file:
        temperature = temperature + (temperature_end - temperature) * (md_steps - first) / (last - first)
    traj = Trajectory(
        pos=pos, vel=vel, z=z, mass=mass, cell=cell,
        dt=dt * stride, temperature=temperature,
    )
    # `md_steps` is already subsampled, so its spacing is the retained one.
    traj.md_steps_per_frame = int(np.diff(md_steps).min()) if len(md_steps) > 1 else None
    # In ps between retained frames, like `md_steps_per_frame`, or None if the file does not say.
    traj.frame_interval_ps = None if interval is None else float(interval) * stride
    return traj


def load_ase_traj(path, temperature: float, dt: float, max_frames=None, stride=1,
                  temperature_end: float = 0.0, temperature_from_file: bool = False):
    if temperature_end or temperature_from_file:
        raise NotImplementedError("per-frame temperatures are read from a TorchSim HDF5 file")
    source = ASETrajectory(str(path))
    n = len(source) if max_frames is None else min(len(source), max_frames * stride)
    frames = range(0, n, stride)

    first = source[0]
    z = first.get_atomic_numbers()
    mass = first.get_masses()

    pos = np.empty((len(frames), len(z), 3), dtype=np.float32)
    cell = np.empty((len(frames), 3, 3), dtype=np.float32)
    vel = np.empty_like(pos) if first.has("momenta") else None

    for slot, i in enumerate(frames):
        atoms = source[i]
        pos[slot] = atoms.get_positions()
        cell[slot] = np.array(atoms.cell)
        if vel is not None:
            vel[slot] = atoms.get_velocities() * ASE_VELOCITY_TO_A_PER_PS

    return Trajectory(
        pos=pos, vel=vel, z=z, mass=mass, cell=_cell_as_row_vectors(cell),
        dt=dt * stride, temperature=temperature,
    )


def load_trajectory(path, temperature: float = 300.0, dt: float = 1.0, **kwargs) -> Trajectory:
    """Load a trajectory of either supported format.

    Args:
        dt: picoseconds between stored frames.
            :func:`velorean.train.load_trajectory_for` replaces it with the
            file's ``frame_interval_ps``, or its MD steps per frame times
            ``md_timestep_fs``.
    """
    path = Path(path)
    reader = {"torchsim_h5": load_torchsim_h5, "ase_traj": load_ase_traj}[sniff_format(path)]
    traj = reader(path, temperature=temperature, dt=dt, **kwargs)
    traj.solute = identify_solute(traj.z, traj.pos[0], traj.cell_at(0))
    return traj


# Solute / solvent separation

COVALENT_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02}


def covalent_bonds(z, pos, cell, tolerance: float = 1.3) -> np.ndarray:
    """``[2, E]`` covalent bonds of one configuration, each pair listed once.

    Separate from :func:`molecule_labels` so a rollout can be checked for changed
    bonds, not only connectivity (an H hopping within one molecule).
    """
    z, pos, cell = torch.as_tensor(z), torch.as_tensor(pos), torch.as_tensor(cell)
    radii_N = torch.tensor([COVALENT_RADII.get(int(a), 0.8) for a in z], dtype=pos.dtype, device=pos.device)

    edge, shift = pbc.neighbor_list(pos, cell.to(pos.device), cutoff=2.2)
    _, dist = pbc.edge_vectors(pos, edge, shift)
    bonded = dist < tolerance * (radii_N[edge[0]] + radii_N[edge[1]])
    edge = edge[:, bonded]
    # Keep one direction, and call `.cpu()` because generated configurations arrive on the model's device.
    return edge[:, edge[0] < edge[1]].cpu().numpy()


def molecule_labels(z, pos, cell, tolerance: float = 1.3) -> np.ndarray:
    """Molecule id per atom: connected components of the covalent bond graph."""
    edge = covalent_bonds(z, pos, cell, tolerance)
    graph = coo_matrix((np.ones(edge.shape[1]), (edge[0], edge[1])), shape=(len(z), len(z)))
    _, labels_N = connected_components(graph, directed=False)  # undirected: one direction is enough
    return labels_N  # len(z)


def identify_solute(z, pos, cell) -> torch.Tensor:
    """Mark every atom that is not part of a water molecule.

    Water is recognised by composition (one O, two H).
    """
    z = np.asarray(torch.as_tensor(z))
    labels = molecule_labels(z, pos, cell)

    solute = np.ones(len(z), dtype=bool)
    for label in np.unique(labels):
        members = labels == label
        elements = sorted(z[members].tolist())
        if elements == [1, 1, 8]:
            solute[members] = False
    return torch.from_numpy(solute)
