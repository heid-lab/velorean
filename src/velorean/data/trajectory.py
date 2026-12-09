"""MD trajectories of one periodic system, and PBC-safe lagged pairs.

Units throughout ``velorean``: Angstrom, picosecond, atomic mass unit.  Energies are
``amu * A^2 / ps^2`` and ``kB = 0.831446 amu A^2 ps^-2 K^-1``.

Shape notation, extending the glossary in :mod:`velorean.pbc`: ``R`` runs of the
same system loaded together.  ``I`` dataset items, one per usable start frame,
so ``I = sum over runs of len(starts_R[r])``.  See :class:`LaggedPairs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from velorean import pbc

KB = 0.831446  # amu * A^2 / (ps^2 * K)

_ORDER_CHUNK = 512  # frames per pass in Trajectory.solvent_order, to bound peak memory

@dataclass
class Trajectory:
    """Positions (and optionally velocities) of one system over time.

    Attributes:
        pos: ``[T, N, 3]`` positions in Angstrom.  May be wrapped or unwrapped,
            since all displacements are taken with the minimum image convention.
        vel: ``[T, N, 3]`` velocities in A/ps, or ``None``.
        z: ``[N]`` atomic numbers.
        mass: ``[N]`` masses in amu.
        cell: ``[3, 3]`` for a fixed box (NVE/NVT) or ``[T, 3, 3]`` for a
            fluctuating one (NPT).  Lattice vectors are rows.
        dt: time between stored frames, in ps.
        temperature: thermostat target in K, or ``[T]`` per frame for a quench
            (see :meth:`temperature_at`).
        solute: ``[N]`` bool mask, ``True`` for the species of interest.
    """

    pos: torch.Tensor
    z: torch.Tensor
    mass: torch.Tensor
    cell: torch.Tensor
    dt: float
    vel: torch.Tensor | None = None
    temperature: float | torch.Tensor = 300.0
    solute: torch.Tensor | None = None

    def __post_init__(self):
        dtype = torch.get_default_dtype()
        if not isinstance(self.temperature, (int, float)):
            temperature = torch.as_tensor(self.temperature).to(dtype)
            self.temperature = float(temperature) if temperature.dim() == 0 else temperature
        self.pos = torch.as_tensor(self.pos).to(dtype)
        self.z = torch.as_tensor(self.z).long()
        self.mass = torch.as_tensor(self.mass).to(dtype)
        self.cell = torch.as_tensor(self.cell).to(dtype)
        # `[1, 3, 3]` is a constant box, which `cell_at` would index past after frame 0.
        if self.cell.dim() == 3 and self.cell.shape[0] == 1:
            self.cell = self.cell[0]

        if not bool(pbc.is_diagonal(self.cell).all()):
            raise NotImplementedError(
                "non-diagonal cell: velorean assumes an axis-aligned box, because "
                "its minimum-image convention rounds each cartesian component "
                "independently. Supporting a rotated or skewed cell needs "
                "full fractional-coordinate algebra in velorean.pbc."
            )
        if self.vel is not None:
            self.vel = torch.as_tensor(self.vel).to(dtype)
        if self.solute is None:
            self.solute = torch.zeros(self.n_atoms, dtype=torch.bool)
        else:
            self.solute = torch.as_tensor(self.solute, dtype=torch.bool)

    @property
    def n_frames(self) -> int:
        return self.pos.shape[0]

    @property
    def n_atoms(self) -> int:
        return self.pos.shape[1]

    @property
    def has_velocities(self) -> bool:
        return self.vel is not None

    @property
    def variable_cell(self) -> bool:
        """True for NPT trajectories, where the box breathes frame to frame."""
        return self.cell.dim() == 3

    def cell_at(self, frames) -> torch.Tensor:
        """Cell(s) for the given frame index or index tensor."""
        if not self.variable_cell:
            return self.cell
        return self.cell[frames]

    @property
    def variable_temperature(self) -> bool:
        """True for a quench, where the thermostat target changes frame to frame."""
        return torch.is_tensor(self.temperature)

    def temperature_at(self, frames) -> torch.Tensor:
        """Thermostat target at the given frame index or index tensor, shaped like it."""
        frames = torch.as_tensor(frames)
        if not self.variable_temperature:
            return torch.full(frames.shape, float(self.temperature))
        return self.temperature[frames]

    def mean_temperature(self, frames) -> float:
        """Mean thermostat target over the given frames, exact for a fixed thermostat."""
        return float(self.temperature_at(frames).mean()) if self.variable_temperature else self.temperature

    @property
    def volume_fluctuation(self) -> float:
        """Relative RMS volume fluctuation, 0 for a fixed cell."""
        if not self.variable_cell:
            return 0.0
        volumes = pbc.volume(self.cell)
        return float(volumes.std() / volumes.mean())

    @property
    def thermal_velocity(self) -> torch.Tensor:
        """Per-atom Maxwell-Boltzmann velocity scale ``sqrt(kB T / m)``."""
        return torch.sqrt(KB * self.temperature / self.mass)

    @property
    def max_reliable_displacement(self) -> float:
        """Half the smallest box edge: beyond this, lags are not invertible."""
        return float(pbc.lengths(self.cell).min()) / 2

    @cached_property
    def molecules(self) -> torch.Tensor:
        """``[N]`` molecule id per atom, from the covalent bond graph of frame 0.

        Assumes bonds do not break, except in a :attr:`covalent_network`.
        Cached, so ``--burn-in`` (:func:`velorean.train.load_trajectory_for`) must
        reshape ``pos`` before first access.
        """
        from velorean.data.io import molecule_labels  # local: io imports Trajectory

        return torch.as_tensor(molecule_labels(self.z.numpy(), self.pos[0], self.cell_at(0)))

    @cached_property
    def covalent_network(self) -> bool:
        """True when one bonded component holds most atoms, as in silica, whose bonds switch."""
        return int(torch.bincount(self.molecules).max()) > self.n_atoms // 2

    @cached_property
    def bond_partners(self) -> torch.Tensor:
        """``[N, K]`` covalently bonded partners of each atom, ``-1`` padded.

        The frame-0 topology of :attr:`molecules`, so a distorted bond keeps its
        label.  ``K`` is the largest bond count, so a bond test is an ``[E, K]``
        comparison.  Rows are atom ids, so the table survives a shell cut.
        """
        from velorean.data.io import covalent_bonds  # local: io imports Trajectory

        bond_2_P = torch.as_tensor(covalent_bonds(self.z.numpy(), self.pos[0], self.cell_at(0)))
        # Both directions, so either endpoint can look the other up.
        i_2P = torch.cat([bond_2_P[0], bond_2_P[1]])
        j_2P = torch.cat([bond_2_P[1], bond_2_P[0]])

        # Sort-then-scatter, as in `pbc._cell_list`: column = position - run start.
        order_2P = torch.argsort(i_2P, stable=True)
        i_2P, j_2P = i_2P[order_2P], j_2P[order_2P]
        count_N = torch.bincount(i_2P, minlength=self.n_atoms)  # [N] bonds per atom
        start_N = torch.cumsum(count_N, 0) - count_N  # [N] where each atom's run begins
        slot_2P = torch.arange(len(i_2P)) - start_N[i_2P]  # [2P] column within the row

        # max(_, 1) keeps the table indexable when nothing is bonded.
        table_N_K = torch.full((self.n_atoms, max(int(count_N.max()), 1)), -1, dtype=torch.long)
        table_N_K[i_2P, slot_2P] = j_2P
        return table_N_K

    @cached_property
    def solute_atoms(self) -> torch.Tensor:
        """``[Nl]`` atom ids of the solute.  Nl ... solute atoms."""
        if self.solute is None:
            raise ValueError("this trajectory carries no solute mask")
        return self.solute.nonzero().squeeze(-1)

    @cached_property
    def solvent_groups(self) -> torch.Tensor:
        """``[G, A]`` atom ids of each solvent molecule.

        G ... solvent molecules, A ... atoms per solvent molecule.  Rectangular,
        so K molecules are always ``K * A`` atoms.  A mixed solvent raises.
        """
        mol_Nv = self.molecules[~self.solute]  # Nv ... solvent atoms
        solvent_Nv = (~self.solute).nonzero().squeeze(-1)
        id_G = torch.unique(mol_Nv)
        size_G = torch.bincount(mol_Nv, minlength=int(id_G.max()) + 1)[id_G]
        if not bool((size_G == size_G[0]).all()):
            raise ValueError(
                f"solvent molecules hold {sorted(set(size_G.tolist()))} atoms, but "
                "a solvation shell of a fixed atom count needs one solvent species"
            )
        # Sorting by molecule id puts each molecule's atoms in a contiguous run.
        return solvent_Nv[torch.argsort(mol_Nv, stable=True)].reshape(len(id_G), -1)

    @cached_property
    def solvent_order(self) -> torch.Tensor:
        """``[T, G]`` rows of :attr:`solvent_groups`, nearest solute first.

        T ... frames, G ... solvent molecules.  Ranked by minimum-image distance
        between mass centres, each frame in its own cell.  ``int16``, so picking
        an item's K nearest molecules is a slice.
        """
        idx_G_A = self.solvent_groups
        if len(idx_G_A) > torch.iinfo(torch.int16).max:
            raise ValueError(f"{len(idx_G_A)} solvent molecules exceeds the int16 index")
        mass_A = self.mass[idx_G_A[0]]
        solute_1_Nl, mass_Nl = self.solute_atoms[None], self.mass[self.solute_atoms]

        out_T_G = torch.empty(self.n_frames, len(idx_G_A), dtype=torch.int16)
        for a in range(0, self.n_frames, _ORDER_CHUNK):  # S ... frames in the chunk
            frames = slice(a, a + _ORDER_CHUNK)
            pos_S_N_3, cell = self.pos[frames], self.cell_at(frames)
            com_S_G_3 = pbc.molecule_com(pos_S_N_3, cell, idx_G_A, mass_A)
            com_S_1_3 = pbc.molecule_com(pos_S_N_3, cell, solute_1_Nl, mass_Nl)
            d_S_G = pbc.min_image(com_S_G_3 - com_S_1_3, cell).norm(dim=-1)
            out_T_G[a:a + _ORDER_CHUNK] = torch.argsort(d_S_G, dim=-1).to(torch.int16)
        return out_T_G

    def displacement(self, i, j) -> torch.Tensor:
        """Minimum-image displacement from frame ``i`` to frame ``j``.

        Imaged in fractional coordinates and returned in the cell of frame
        ``i``, so an NPT box change between the frames is handled.
        """
        return pbc.displacement(self.pos[j], self.pos[i], self.cell_at(j), self.cell_at(i))

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            pos=self.pos.numpy(),
            vel=None if self.vel is None else self.vel.numpy(),
            z=self.z.numpy(),
            mass=self.mass.numpy(),
            cell=self.cell.numpy(),
            dt=np.float64(self.dt),
            temperature=np.asarray(self.temperature, dtype=np.float64),  # [] or [T]
            solute=self.solute.numpy(),
        )

    @classmethod
    def load(cls, path, **kwargs) -> "Trajectory":
        """Load from velorean's own ``.npz`` or from a raw MD trajectory.

        Other files go to :mod:`velorean.data.io`, which tells TorchSim HDF5 from
        ASE ULM by magic bytes, since both use ``.h5``.
        """
        if str(path).endswith(".npz"):
            return cls._load_npz(path)
        from velorean.data.io import load_trajectory

        return load_trajectory(path, **kwargs)

    @classmethod
    def _load_npz(cls, path) -> "Trajectory":
        d = np.load(path, allow_pickle=True)
        vel = d["vel"]
        return cls(
            pos=d["pos"],
            vel=None if vel.ndim == 0 else vel,
            z=d["z"],
            mass=d["mass"],
            cell=d["cell"],
            dt=float(d["dt"]),
            temperature=d["temperature"],  # __post_init__ keeps a scalar a float
            solute=d["solute"],
        )


def contiguous_split(n_frames: int, lag: int, val_fraction: float = 0.2, gap: int | None = None,
                     min_start: int = 0):
    """Split frame indices into train/val blocks separated by a gap.

    A random split leaks, since consecutive frames are near-duplicates.  The gap
    is at least ``lag`` so no training pair reaches the validation block.

    Args:
        min_start: earliest usable start frame.  History conditioning reads
            ``t - lag``, so the train block cannot begin at 0.

    Returns:
        ``(train_starts, val_starts)`` arrays of usable start frame indices.
    """
    gap = lag if gap is None else max(gap, lag)
    n_val = int(round(val_fraction * n_frames))
    val_start = n_frames - n_val

    train = np.arange(min_start, max(min_start, val_start - gap - lag))
    val = np.arange(val_start, max(val_start, n_frames - lag))
    if len(train) == 0 or len(val) == 0:
        raise ValueError(
            f"Trajectory of {n_frames} frames is too short for lag={lag} "
            f"with val_fraction={val_fraction}."
        )
    return train, val


class LaggedPairs(torch.utils.data.Dataset):
    """Pairs ``(frame t, frame t + lag)`` drawn from one or more trajectories.

    Yields the conditioning state ``(x0, v0)`` and the minimum-image
    displacement to the future frame, unnormalised.
    :class:`velorean.flow.interpolant.ChannelScaler` normalises them with statistics
    from the training block only.
    """

    def __init__(self, trajs, min_lag: int, max_lag: int, starts, history: bool = False,
                 n_solvent_mols: int | None = None):
        """
        ``R`` and ``I`` as in the module docstring.  An item is named by the
        pair ``(starts_I[i], traj_of_I[i])``, two length-``I`` arrays.

        Args:
            trajs: ``R`` runs, one :class:`Trajectory` or several of the same
                system, kept separate so both ends of a pair come from one run.
            starts: ``starts_R``, one array of usable start frames per run, or a
                bare array when ``R = 1``.  Indexed within its own run.
            n_solvent_mols: keep only the solute plus its ``K`` nearest solvent
                molecules, ``K * A + Nl`` atoms per item.  ``None`` keeps the box.
        """
        self.trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
        starts_R = list(starts) if isinstance(starts, (list, tuple)) else [starts]
        if len(starts_R) != len(self.trajs):
            raise ValueError(
                f"{len(self.trajs)} trajectories but {len(starts_R)} start arrays"
            )
        self.min_lag = int(min_lag)
        self.max_lag = int(max_lag)
        starts_R = [np.asarray(s, dtype=np.int64).reshape(-1) for s in starts_R]
        # Flattened to length I.
        self.starts_I = np.concatenate(starts_R) if starts_R else np.zeros(0, np.int64)
        self.traj_of_I = np.repeat(np.arange(len(starts_R)), [len(s) for s in starts_R])
        self.history = bool(history)
        if self.history and len(self.starts_I) and self.starts_I.min() < self.max_lag:
            raise ValueError(
                f"history conditioning reads x(t - lag) for lag up to {self.max_lag}, "
                f"but the earliest start is {int(self.starts_I.min())}. Pass "
                "contiguous_split(..., min_start=max_lag)."
            )

        self.n_solvent_mols = None if n_solvent_mols is None else int(n_solvent_mols)
        if self.n_solvent_mols is not None:
            for traj in self.trajs:
                if not 0 <= self.n_solvent_mols <= len(traj.solvent_groups):
                    raise ValueError(
                        f"n_solvent_mols={self.n_solvent_mols} outside "
                        f"[0, {len(traj.solvent_groups)}]"
                    )

    def shell_subset(self, item: dict, traj: Trajectory, t: int) -> dict:
        """Cut ``item`` down to the solute and its nearest solvent molecules.

        N ... atoms in the box, Nk ... atoms kept, A ... atoms per solvent
        molecule, G ... solvent molecules.

        Molecules are ranked by :attr:`Trajectory.solvent_order` at frame ``t``
        and the same set is kept at ``t + lag``, so each target is the full-box
        displacement.  Every kept atom is scored.
        """
        keep_G = traj.solvent_order[t, :self.n_solvent_mols].long()  # nearest first
        keep_Nk = torch.cat([traj.solute_atoms, traj.solvent_groups[keep_G].reshape(-1)])
        out = {k: (v[keep_Nk] if k != "cell" and v.dim() == 2 else v) for k, v in item.items()}
        out["atom"] = keep_Nk  # [Nk] which atom of the box each node is
        return out

    def __len__(self) -> int:
        return len(self.starts_I)

    def __getitem__(self, i: int) -> dict:
        # `i` is the dataset position (0 .. len-1, from the sampler), and `t` is the
        # frame index within its run.
        t = int(self.starts_I[i])
        traj = self.trajs[int(self.traj_of_I[i])]

        lag = int(torch.randint(self.min_lag, self.max_lag + 1, size=()))

        item = {
            "x0": traj.pos[t],                          # [N,3]
            "dx": traj.displacement(t, t + lag),        # [N,3]
            "lag": torch.tensor(lag),   # scalar
            "cell": traj.cell_at(t),    # [3,3]
            "frame": torch.tensor(t),   # scalar
            "temperature": traj.temperature_at([t, t + lag]),  # [2] thermostat target at t, t + lag
        }
        if self.history:
            item["dx_prev"] = traj.displacement(t - lag, t)  # [N,3]
        if traj.has_velocities:
            item["v0"] = traj.vel[t]  # [N,3] conditioning velocity
            item["v1"] = traj.vel[t + lag]  # [N,3] target velocity

        if self.n_solvent_mols is not None:
            item = self.shell_subset(item, traj, t)
        return item


def collate(items: list[dict]) -> dict:
    """Flatten a list of per-system dicts into concatenated node tensors.

    Per-atom tensors ``[N, 3]`` are concatenated to ``[M, 3]`` with ``M = B * N``,
    and ``batch`` maps each node to its system and hence its cell.

    The atom count must match across the batch.  Items cut by
    :meth:`LaggedPairs.shell_subset` carry their own ``atom`` key.
    """
    n = items[0]["x0"].shape[0]  # atoms per system
    # The schema comes from item 0, so a mismatch would silently drop keys.
    if any(it.keys() != items[0].keys() for it in items[1:]):
        raise ValueError(f"batch mixes item schemas: {sorted(set().union(*(it.keys() for it in items)))}")
    if any(it["x0"].shape[0] != items[0]["x0"].shape[0] for it in items[1:]):
        raise ValueError(f"batch mixes atom counts: {sorted({it['x0'].shape[0] for it in items})}")
    node_keys = [k for k, v in items[0].items() if k != "cell" and v.dim() == 2]
    out = {k: torch.cat([it[k] for it in items], dim=0) for k in node_keys}  # each [M, 3]
    out["cell"] = torch.stack([it["cell"] for it in items])  # [B, 3, 3]
    out["frame"] = torch.stack([it["frame"] for it in items])  # [B]
    out["batch"] = torch.arange(len(items)).repeat_interleave(n)  # [M] -> system id
    # [M] -> atom id within its system, taken from the items if they were cut.
    out["atom"] = (torch.cat([it["atom"] for it in items]) if "atom" in items[0]
                   else torch.arange(n).repeat(len(items)))
    out["n_systems"] = len(items)  # B
    lag_B = torch.stack([it["lag"] for it in items])  # [B]
    out["lag"] = lag_B.repeat_interleave(n).float()  # [M], float because sigma() takes a power of it
    temperature_B_2 = torch.stack([it["temperature"] for it in items])  # [B, 2]
    out["temperature"] = temperature_B_2.repeat_interleave(n, dim=0)  # [M, 2]: T(t), T(t + lag)
    return out


def frame_loader(traj, min_lag: int, max_lag: int, starts, n_frames: int | None = None,
                 history: bool = False):
    """One-system-per-batch loader over conditioning frames.

    Args:
        starts: usable start-frame indices, e.g. a block from
            :func:`contiguous_split`.
        n_frames: keep this many, spread evenly over ``starts`` (fewer if the
            block is shorter).  ``None`` keeps every start.
        history: emit ``dx_prev``, which a ``use_history_cond`` field requires.

    ``batch_size=1``, so per-atom trajectory quantities index the batch directly.
    """
    starts = np.asarray(starts)
    if n_frames is not None:
        picks = np.linspace(0, len(starts) - 1, min(n_frames, len(starts))).astype(int)
        starts = starts[np.unique(picks)]
    return torch.utils.data.DataLoader(
        LaggedPairs(traj, min_lag, max_lag, starts, history), batch_size=1, collate_fn=collate
    )
