"""Analysis of water densities"""

import pathlib

import ase.data
import ase.units
import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from utils import (  # pyrefly: ignore [missing-import]
    calculate_z_heights,
    get_default_logger,
    get_default_parser,
    load_rollout,
)
from vesin import NeighborList


def calculate_centers_of_mass(
    positions: npt.ArrayLike, masses: npt.ArrayLike
) -> np.ndarray:
    """Calculate the center of mass of each molecule. Positions are assumed to
    contain the atomic positions of all atoms in all molecules, grouped by the
    molecule (broadcast to [n_molecules, n_atoms_in_molecule, 3] in intermediate
    calculations)

    Args:
        positions: Atomic positions, shape [n_atoms, 3]
        masses: Atomic masses of a single molecule, shape [n_atoms_in_molecule,]

    Returns:
        Centers of mass, shape [n_molecules, 3]
    """
    masses = np.atleast_1d(masses)
    positions = np.asarray(positions).reshape(-1, len(masses), 3)
    positions_weighted = positions * masses[None, :, None]
    return positions_weighted.sum(axis=1) / masses.sum()


def calculate_water_bisectors(
    oxygen_idx: np.ndarray,
    hydrogen_idx: np.ndarray,
    atomic_positions: np.ndarray,
    unit_cell: npt.ArrayLike,
    pbc: bool | list[bool] | np.ndarray = True,
    oh_dist_cutoff: float = 1.2,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the bisectors of water molecules

    Args:
        oxygen_idx: Indices of the oxygen atoms in atomic_positions,
            shape [n_oxygen,]
        hydrogen_idx: Indices of the hydrogen atoms in atomic_positions,
            shape [n_hydrogen,]
        atomic_positions: Atomic positions, shape [n_atoms, 3]
        unit_cell: Unit cell, shape [3, 3]
        pbc: Periodic boundary conditions, either a bool specifying all directions
            or of shape [3,]
        oh_dist_cutoff: Maximum cutoff specifying distance between oxygen and hydrogen
            for them to be considered bonded
        normalize: Normalize the bisector vectors

    Returns:
        Bisector vectors, shape [n_valid_h2o, 3] and indices of the oxygen atoms
        (in the array of only the oxygen positions) belonging to 'intact' water
        molecules, shape [n_valid_h2o,]
    """
    num_oxygen = len(oxygen_idx)
    oh_idx = np.union1d(oxygen_idx, hydrogen_idx)
    global_to_oh_idx = np.full(len(atomic_positions), -1, dtype=int)
    global_to_oh_idx[oh_idx] = np.arange(len(oh_idx))
    oxygen_idx_in_oh = global_to_oh_idx[oxygen_idx]
    hydrogen_idx_in_oh = global_to_oh_idx[hydrogen_idx]

    atomic_positions_oh = atomic_positions[oh_idx]
    neighbor_list = NeighborList(cutoff=oh_dist_cutoff, full_list=True)
    idx_i, idx_j, dists = neighbor_list.compute(
        points=atomic_positions_oh,
        box=unit_cell,
        periodic=pbc,
        quantities="ijD",
    )

    # Keep only pairs going from an oxygen to a hydrogen
    keep_idx = np.isin(idx_i, oxygen_idx_in_oh) & np.isin(idx_j, hydrogen_idx_in_oh)
    keep_idx_i, keep_dists = idx_i[keep_idx], dists[keep_idx]

    # Map global indices to oxygen indices
    row_of = np.full(len(atomic_positions_oh), -1, dtype=int)
    row_of[oxygen_idx_in_oh] = np.arange(num_oxygen)
    keep_rows = row_of[keep_idx_i]

    oxygen_num_neighbors = np.bincount(keep_rows, minlength=num_oxygen)
    valid_h2o = oxygen_num_neighbors == 2  # [n_valid_h2o,]
    bisectors = np.zeros((num_oxygen, 3))
    np.add.at(bisectors, keep_rows, keep_dists)
    bisectors = bisectors[valid_h2o]
    if normalize:
        bisectors /= np.linalg.norm(bisectors, axis=1, keepdims=True)
    return bisectors, valid_h2o


def calculate_water_bisectors_parallel_wrapper(
    oxygen_idx: np.ndarray,
    hydrogen_idx: np.ndarray,
    trajectory_positions: np.ndarray,
    unit_cell: npt.ArrayLike,
    pbc: bool | list[bool] | np.ndarray = True,
    oh_dist_cutoff: float = 1.2,
    normalize: bool = True,
    progress_bar: bool = False,
    n_jobs: int = -1,
    backend: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel wrapper for calculate_water_bisectors, parallelizes over the
    first axis of trajectory_positions

    Args:
        oxygen_idx: Indices of the oxygen atoms in atomic_positions,
            shape [n_oxygen,]
        hydrogen_idx: Indices of the hydrogen atoms in atomic_positions,
            shape [n_hydrogen,]
        trajectory_positions: Atomic positions for each frame,
            shape [n_frames, n_atoms, 3]
        unit_cell: Unit cell, shape [3, 3]
        pbc: Periodic boundary conditions, either a bool specifying all directions
            or of shape [3,]
        oh_dist_cutoff: Maximum cutoff specifying distance between oxygen and hydrogen
            for them to be considered bonded
        normalize: Normalize the bisector vectors
        progress_bar: Display a progress bar
        n_jobs: joblib n_jobs
        backend: joblib backend

    Returns:
        List of bisector calculation results for all frames in trajectory_positions
    """
    results = Parallel(n_jobs=n_jobs, backend=backend)(
        delayed(calculate_water_bisectors)(
            oxygen_idx,
            hydrogen_idx,
            frame_positions,
            unit_cell,
            pbc,
            oh_dist_cutoff,
            normalize,
        )
        for frame_positions in tqdm(
            trajectory_positions,
            desc=f"Calculating water bisectors (n_jobs={n_jobs})",
            total=trajectory_positions.shape[0],
            disable=not progress_bar,
        )
    )
    return results


def main():
    parser = get_default_parser()
    parser.add_argument(
        "-nbins",
        "--num_bins",
        type=int,
        default=100,
        help="Number of bins used for density histograms",
    )
    parser.add_argument(
        "-oh_dist",
        "--oh_distance_cutoff",
        type=float,
        default=1.2,
        help="Cutoff for O-H distance used to determine bonded pairs",
    )
    args = parser.parse_args()

    logger = get_default_logger(__name__)

    if args.parallel and args.parallel_backend is not None:
        logger.info(f"Using parallel backend '{args.parallel_backend}'")

    traj_path = pathlib.Path(args.traj_path)
    meta_path = pathlib.Path(args.metadata_path)
    if not traj_path.is_file():
        raise FileNotFoundError(
            f"Trajectory file '{traj_path.resolve()}' does not exist"
        )
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file '{meta_path.resolve()}' does not exist")
    logger.info(f"Reading inputs from file '{traj_path.resolve()}'")
    logger.info(f"Reading metadata from file '{meta_path.resolve()}'")
    out_path = pathlib.Path(args.out_path)
    if args.mkdir_out_parents:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.parent.is_dir():
        raise NotADirectoryError(
            f"Parent directory of output file '{out_path.resolve()}' does not exist"
        )
    logger.info(f"Writing outputs to file '{out_path.resolve()}'")
    if out_path.exists():
        logger.warning(
            f"Output file '{out_path.resolve()}' already exists, will be overwritten"
        )

    positions, cell = load_rollout(traj_path)  # [n_frames, n_atoms, 3], [3, 3]
    metadata = np.load(meta_path)
    surface_normal = np.cross(*cell[:-1])
    surface_area = np.linalg.norm(surface_normal)
    surface_normal_unit = surface_normal / surface_area
    if not np.allclose(surface_normal_unit, [0.0, 0.0, 1.0]):
        logger.warning("Surface normal unit vector not equal (0.0, 0.0, 1.0)")
    logger.info(f"Surface area: {float(surface_area):.3f} Ang^2")

    atomic_numbers = metadata["atomic_numbers"]  # [n_atoms,]
    o_idx = np.nonzero(atomic_numbers == 8)[0]
    h_idx = np.nonzero(atomic_numbers == 1)[0]
    h2o_idx = np.nonzero(np.logical_or(atomic_numbers == 8, atomic_numbers == 1))[0]
    mass_o = ase.data.atomic_masses[8] / ase.units.kg * 1e3
    mass_h = ase.data.atomic_masses[1] / ase.units.kg * 1e3
    mass_h2o = mass_o + 2 * mass_h
    masses_h2o_amu = np.array(
        [ase.data.atomic_masses[8]] + 2 * [ase.data.atomic_masses[1]]
    )

    top_idx = metadata["top_layer_indices"]  # [n_top_layer,]
    positions_top_layer_z = positions[:, top_idx, 2].mean(axis=1)
    o_z_heights = calculate_z_heights(positions[:, o_idx], positions_top_layer_z, cell)
    h_z_heights = calculate_z_heights(positions[:, h_idx], positions_top_layer_z, cell)
    com_h2o = calculate_centers_of_mass(
        positions[:, h2o_idx, :], masses_h2o_amu
    ).reshape(len(positions), -1, 3)
    com_z_heights = calculate_z_heights(com_h2o, positions_top_layer_z, cell)

    n_bins = args.num_bins
    o_z_density_histogram = np.histogram(o_z_heights, bins=n_bins)
    z_bin_volumes = surface_area * np.diff(o_z_density_histogram[1])
    h_z_density_histogram = np.histogram(h_z_heights, bins=o_z_density_histogram[1])
    com_z_density_histogram = np.histogram(com_z_heights, bins=o_z_density_histogram[1])
    o_z_densities = (
        o_z_density_histogram[0] / positions.shape[0] / z_bin_volumes * 1e24 * mass_o
    )
    h_z_densities = (
        h_z_density_histogram[0] / positions.shape[0] / z_bin_volumes * 1e24 * mass_h
    )
    h2o_z_densities = o_z_densities + h_z_densities
    com_z_densities = (
        com_z_density_histogram[0]
        / positions.shape[0]
        / z_bin_volumes
        * 1e24
        * mass_h2o
    )

    if args.parallel:
        bisector_results = calculate_water_bisectors_parallel_wrapper(
            oxygen_idx=o_idx,
            hydrogen_idx=h_idx,
            trajectory_positions=positions,
            unit_cell=cell,
            pbc=True,
            oh_dist_cutoff=args.oh_distance_cutoff,
            progress_bar=args.progress_bar,
            n_jobs=args.n_jobs,
            backend=args.parallel_backend,
        )
    else:
        bisector_results = [
            calculate_water_bisectors(
                oxygen_idx=o_idx,
                hydrogen_idx=h_idx,
                atomic_positions=frame_positions,
                unit_cell=cell,
                pbc=True,
                oh_dist_cutoff=args.oh_distance_cutoff,
            )
            for frame_positions in tqdm(
                positions,
                desc="Calculating water bisectors",
                total=len(positions),
                disable=not args.progress_bar,
            )
        ]
    water_bisectors, valid_oxygen_mask = (
        list(bisector_result) for bisector_result in zip(*bisector_results, strict=True)
    )
    valid_oxygen_mask = np.array(valid_oxygen_mask)

    angles_bisector_surface_normal_concat = np.einsum(
        "ij, j -> i", np.concatenate(water_bisectors, axis=0), surface_normal_unit
    )
    angle_valid_o_z_heights = calculate_z_heights(
        positions[:, o_idx], positions_top_layer_z, cell
    ).ravel()[valid_oxygen_mask.ravel()]
    angle_valid_h_z_heights = calculate_z_heights(
        positions[:, h_idx], positions_top_layer_z, cell
    ).ravel()[np.repeat(valid_oxygen_mask.ravel(), 2).ravel()]
    angle_valid_com_z_heights = calculate_z_heights(
        com_h2o, positions_top_layer_z, cell
    ).ravel()[valid_oxygen_mask.ravel()]
    angle_weighted_o_z_density_histogram = np.histogram(
        angle_valid_o_z_heights,
        bins=o_z_density_histogram[1],
        weights=angles_bisector_surface_normal_concat,
    )
    angle_weighted_h_z_density_histogram = np.histogram(
        angle_valid_h_z_heights,
        bins=o_z_density_histogram[1],
        weights=np.repeat(angles_bisector_surface_normal_concat, 2),
    )
    angle_weighted_com_z_density_histogram = np.histogram(
        angle_valid_com_z_heights,
        bins=o_z_density_histogram[1],
        weights=angles_bisector_surface_normal_concat,
    )
    angle_weighted_o_z_densities = (
        angle_weighted_o_z_density_histogram[0]
        / positions.shape[0]
        / z_bin_volumes
        * 1e24
        * mass_o
    )
    angle_weighted_h_z_densities = (
        angle_weighted_h_z_density_histogram[0]
        / positions.shape[0]
        / z_bin_volumes
        * 1e24
        * mass_h
    )
    angle_weighted_h2o_z_densities = (
        angle_weighted_o_z_densities + angle_weighted_h_z_densities
    )
    angle_weighted_com_z_densities = (
        angle_weighted_com_z_density_histogram[0]
        / positions.shape[0]
        / z_bin_volumes
        * 1e24
        * mass_h2o
    )

    np.savez(
        out_path,
        bins=o_z_density_histogram[1],
        o_densities=o_z_densities,
        h_densities=h_z_densities,
        h2o_densities=h2o_z_densities,
        com_densities=com_z_densities,
        ang_o_densities=angle_weighted_o_z_densities,
        ang_h_densities=angle_weighted_h_z_densities,
        ang_h2o_densities=angle_weighted_h2o_z_densities,
        ang_com_densities=angle_weighted_com_z_densities,
    )


if __name__ == "__main__":
    main()
