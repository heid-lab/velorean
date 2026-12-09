"""Utilities for analysis of trajectories"""

import argparse
import json
import logging
import pathlib

import numpy as np
import numpy.typing as npt


def load_rollout(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a velorean rollout as unwrapped positions and the unit cell

    Accepts a velorean rollout_*.npz file or an HDF5 trajectory in the MD layout
    (`data/positions`, `data/cell`), as written by scripts/generate_quench.py.
    In the npz format, schema 1 stores float32 displacements `cum` and schema 2
    stores `dpos`, integer steps of 1e-3 Ang (velorean.rollout_store.Q_POS)
    summing to `cum`. Wrapped HDF5 positions are unwrapped frame to frame with
    the minimum image convention, so molecules stay whole as in the npz format.

    Args:
        path: velorean rollout_*.npz file or HDF5 trajectory

    Returns:
        Positions x0 + cum, shape [n_frames, n_atoms, 3], and the unit cell, shape [3, 3]
    """
    if pathlib.Path(path).suffix in (".h5", ".hdf5"):
        return _load_h5_unwrapped(path)
    data = np.load(path)
    if "dpos" in data:
        schema = json.loads(str(data["meta"]))["schema"]
        if schema != 2:
            raise ValueError(f"Unknown velorean rollout schema {schema} in '{path}'")
        cum = (np.cumsum(data["dpos"], axis=0, dtype=np.int64) * 1e-3).astype(np.float32)
    else:
        cum = data["cum"]
    return data["x0"] + cum, data["cell"]


def _load_h5_unwrapped(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions of an HDF5 trajectory unwrapped from its first frame, and its cell"""
    import h5py

    with h5py.File(path, "r") as f:
        positions = np.asarray(f["data/positions"][:], dtype=np.float32)
        cell = np.asarray(f["data/cell"][0], dtype=np.float64)  # fixed cell (NVT)
    inverse = np.linalg.inv(cell).astype(np.float32)
    steps = np.diff(positions, axis=0) @ inverse  # fractional
    steps -= np.round(steps)
    steps = steps @ cell.astype(np.float32)
    positions[1:] = positions[0] + np.cumsum(steps, axis=0)
    return positions, cell


def get_default_parser() -> argparse.ArgumentParser:
    """Build a default parser shared by analysis scripts"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n",
        "--n_jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs for joblib backend",
    )
    parser.add_argument(
        "-t",
        "--traj_path",
        type=str,
        required=True,
        help="Path to the rollout: velorean rollout_*.npz or HDF5 trajectory",
    )
    parser.add_argument(
        "-m",
        "--metadata_path",
        type=str,
        required=True,
        help="Path to serialization of metadata in npz format",
    )
    parser.add_argument(
        "-o",
        "--out_path",
        type=str,
        required=True,
        help="Path to file to write the outputs to",
    )
    parser.add_argument(
        "-pbar",
        "--progress_bar",
        action="store_true",
        default=False,
        help="Whether to display a progress bar",
    )
    parser.add_argument(
        "--mkdir_out_parents",
        action="store_true",
        default=False,
        help="Whether to create parent directories for outputs",
    )
    parser.add_argument(
        "-par",
        "--parallel",
        action="store_true",
        default=False,
        help="Whether to run supported calculations in parallel",
    )
    parser.add_argument(
        "-par_b",
        "--parallel_backend",
        type=str,
        choices=["loky", "threading", "multiprocessing"],
        default=None,
        help="joblib parallelization backend",
    )
    return parser


def get_default_logger(
    name: str | None = None,
    fmt: str = "[%(asctime)s %(levelname)s %(filename)s:%(lineno)s] %(message)s",
    datefmt: str = "%Y-%m-%d %H:%M:%S",
) -> logging.Logger:
    """Build a logger with only a stream handler with defined format attached

    Args:
        name: Name of the logger
        fmt: Log format string
        datefmt: Date format string
    """
    log_formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    handler = logging.StreamHandler()
    handler.setFormatter(log_formatter)
    logger = logging.getLogger(name)
    logger.handlers = []
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def wrap_naive(
    positions: npt.ArrayLike,
    cell: npt.ArrayLike,
    center: npt.ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Map positions to their respective positions inside a given unit cell.
    Assumes periodic boundary conditions in every direction.
    In essence a simplified version of ase.geometry.wrap_positions

    Args:
        positions: Array of positions, shape=(n_atoms, 3)
        cell: Array specifying unit cell in full format (square matrix), shape=(3, 3)
        center: Center of the cell in fractional coordinates, shape=(3,).
            Positions will be mapped such that they are as near as possible to center
        eps: Tolerance for prevention of mapping slightly negative coordinates

    Returns:
        Positions mapped to unit cell, shape=(n_atoms, 3)
    """
    positions = np.asarray(positions)
    cell = np.asarray(cell)
    if center is None:
        center = 0.5 * np.ones(cell.shape[0], dtype=float)
    center = np.asarray(center)

    shift = center - 0.5 - eps
    fractional = positions @ np.linalg.pinv(cell) - shift
    fractional %= 1.0
    fractional += shift
    return fractional @ cell


def calculate_z_heights(
    positions: npt.ArrayLike, z_height: float | npt.ArrayLike, unit_cell: npt.ArrayLike
) -> np.ndarray:
    """Calculate positive height differences to a given reference height
    Requires the crystallographic c vector lie in z direction and
    to be orthogonal to the a and b axes to give correct results

    Args:
        positions: Array of positions to calculate the distances for
        z_height: Height in z direction of the xy reference plane
        unit_cell: Crystallographic unit cell in matrix form

    Returns:
        z distances of the given positions to the xy reference plane
    """
    positions = np.asarray(positions)
    unit_cell = np.asarray(unit_cell)
    z_height = np.asarray(z_height)
    if not np.allclose(
        unit_cell[2] / np.linalg.norm(unit_cell[2]), np.array([0.0, 0.0, 1.0])
    ):
        raise ValueError(
            f"Crystallographic c axis has to lie in z direction "
            f"(got '{unit_cell[2].tolist()}')"
        )
    if not np.allclose(np.dot(unit_cell[0], unit_cell[2]), 0.0) and not np.allclose(
        np.dot(unit_cell[1], unit_cell[2]), 0.0
    ):
        raise ValueError(
            "Crystallographic c axis has to be orthogonal to the a and b axes."
        )

    positions = wrap_naive(positions, unit_cell)
    diff = positions[..., 2] - z_height[..., np.newaxis]
    # Negative distances: Shift up one cell
    diff += unit_cell[2, 2] * (diff < 0.0)
    return np.squeeze(diff)
