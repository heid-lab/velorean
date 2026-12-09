"""2D oxygen-oxygen pair correlation functions in the contact layer as
described in Gäding J. et al., The role of the water contact layer on hydration
and transport at solid/liquid interfaces, PNAS, 121, e2407877121, 2024."""

import pathlib

import ase.geometry
import numpy as np
import numpy.typing as npt
import scipy as sp
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from utils import (  # pyrefly: ignore [missing-import]
    calculate_z_heights,
    get_default_logger,
    get_default_parser,
    load_rollout,
)


def calculate_xy_distances(pos: np.ndarray, unit_cell: np.ndarray) -> np.ndarray:
    """Calculate distances between atoms only considering the xy-plane

    Args:
        pos: Atomic positions, shape [n_atoms, 3]
        unit_cell: Unit cell, shape [3, 3]

    Returns:
        xy distances between all unique pairs
    """
    triu_idx_i, triu_idx_j = np.triu_indices(len(pos), k=1)
    xy_dists = ase.geometry.get_distances(
        pos, pos, cell=unit_cell, pbc=[True, True, False]
    )[0][triu_idx_i, triu_idx_j, :2]
    return xy_dists


def calculate_goo_xy_single_step(
    x_dists: np.ndarray,
    y_dists: np.ndarray,
    bins: npt.ArrayLike,
    hist_ranges: np.ndarray,
    n_particles: int,
    surf_area: float,
    bin_areas: np.ndarray,
    exclude_self: bool = True,
) -> np.ndarray:
    """Calculate the contribution of a single frame to the 2D PCF

    Args:
        x_dists: x component of distance vector
        y_dists: y component of distance vector
        bins: Histogram bins
        hist_ranges: Histogram range(s)
        n_particles: Number of particles considered in the frame
        surf_area: Surface area
        bin_areas: Areas spanned by the bins of the histogram
        exclude_self: Exclude self-correlation
    """
    bins = np.asarray(bins)
    cnt = np.histogram2d(x_dists, y_dists, bins=bins, range=hist_ranges)[0]
    return (
        cnt * 2.0 / bin_areas / (n_particles - exclude_self) / n_particles * surf_area
    )


def main():
    parser = get_default_parser()
    parser.add_argument(
        "-d",
        "--densities_path",
        type=str,
        required=True,
        help="Path to file containing densities",
    )
    parser.add_argument(
        "-eo",
        "--extrema_order",
        type=int,
        default=5,
        help="Order used in scipy.signal.argrelextrema",
    )
    parser.add_argument(
        "-vi",
        "--valley_index",
        type=int,
        default=0,
        help="Index of valley in found relative extrema",
    )
    parser.add_argument(
        "-pi",
        "--peak_index",
        type=int,
        default=0,
        help="Index of peak in found relative extrema",
    )
    parser.add_argument(
        "-nbins",
        "--num_bins",
        type=int,
        default=100,
        help="Number of bins used for histograms",
    )
    args = parser.parse_args()

    logger = get_default_logger(__name__)

    if args.parallel and args.parallel_backend is not None:
        logger.info(f"Using parallel backend '{args.parallel_backend}'")

    traj_path = pathlib.Path(args.traj_path)
    meta_path = pathlib.Path(args.metadata_path)
    densities_path = pathlib.Path(args.densities_path)
    if not traj_path.is_file():
        raise FileNotFoundError(
            f"Trajectory file '{traj_path.resolve()}' does not exist"
        )
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file '{meta_path.resolve()}' does not exist")
    if not densities_path.is_file():
        raise FileNotFoundError(f"Densities file '{densities_path}' does not exist")
    logger.info(f"Reading inputs from file '{traj_path.resolve()}'")
    logger.info(f"Reading metadata from file '{meta_path.resolve()}'")
    logger.info(f"Reading densities from file '{densities_path.resolve()}'")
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
    densities = np.load(densities_path)

    atomic_numbers = metadata["atomic_numbers"]  # [n_atoms,]
    surface_normal = np.cross(*cell[:-1])
    surface_area = np.linalg.norm(surface_normal)
    surface_normal_unit = surface_normal / surface_area
    if not np.allclose(surface_normal_unit, [0.0, 0.0, 1.0]):
        logger.warning("Surface normal unit vector not equal (0.0, 0.0, 1.0)")
    logger.info(f"Surface area: {float(surface_area):.3f} Ang^2")

    logger.info(f"Determining local extrema using order {args.extrema_order}")
    logger.info(f"Selected local minimum index: {args.valley_index}")
    logger.info(f"Selected local maximum index: {args.peak_index}")
    density_minima_idx = sp.signal.argrelextrema(
        data=densities["o_densities"],
        comparator=np.less,
        order=args.extrema_order,
    )[0]
    density_maxima_idx = sp.signal.argrelextrema(
        data=densities["o_densities"],
        comparator=np.greater,
        order=args.extrema_order,
    )[0]
    density_valley_idx = density_minima_idx[args.valley_index]
    density_peak_idx = density_maxima_idx[args.peak_index]
    logger.info(
        f"Minimum at {float(densities['bins'][1:][density_valley_idx]):.3f} Ang"
    )
    logger.info(f"Maximum at {float(densities['bins'][1:][density_peak_idx]):.3f} Ang")

    top_idx = metadata["top_layer_indices"]  # [n_top_layer,]
    positions_top_layer_z = positions[:, top_idx, 2].mean(axis=-1)
    o_idx = np.nonzero(atomic_numbers == 8)[0]
    o_z_heights = calculate_z_heights(positions[:, o_idx], positions_top_layer_z, cell)
    contact_layer_mask_o = o_z_heights <= densities["bins"][1 + density_valley_idx]

    contact_layer_xy_dists_iterator = tqdm(
        zip(
            ((positions[:, o_idx, :] @ np.linalg.inv(cell)) * np.array([1.0, 1.0, 0.0]))
            @ cell,
            contact_layer_mask_o,
            strict=True,
        ),
        total=len(positions),
        disable=not args.progress_bar,
    )
    if args.parallel:
        contact_layer_xy_dists_iterator.set_description(
            f"Calculate pairwise xy distances (n_jobs={args.n_jobs})"
        )
        contact_layer_xy_dists = Parallel(
            n_jobs=args.n_jobs, backend=args.parallel_backend
        )(
            delayed(calculate_xy_distances)(p[m], cell)
            for p, m in contact_layer_xy_dists_iterator
        )
    else:
        contact_layer_xy_dists_iterator.set_description(
            "Calculate pairwise xy distances"
        )
        contact_layer_xy_dists = [
            calculate_xy_distances(pos=p[m], unit_cell=cell)
            for p, m in contact_layer_xy_dists_iterator
        ]

    goo2d_ranges = np.repeat(np.linalg.norm(cell, axis=1)[:-1] / 2.0, 2).reshape(
        2, 2
    ) * np.array([-1.0, 1.0])
    logger.info(f"gOO 2D ranges: {np.round(goo2d_ranges, 2).tolist()}")
    num_bins = args.num_bins
    logger.info(f"Number of bins: {num_bins}")
    goo2d_t, goo2d_x_edges, goo2d_y_edges = np.histogram2d(
        x=[np.inf], y=[np.inf], bins=num_bins, range=goo2d_ranges
    )
    goo2d_t = np.asarray(goo2d_t) * 0.0
    goo2d_bin_volumes = np.outer(np.diff(goo2d_x_edges), np.diff(goo2d_y_edges))
    for xy_dists, mask in tqdm(
        zip(contact_layer_xy_dists, contact_layer_mask_o, strict=True),
        total=contact_layer_mask_o.shape[0],
        desc="Calculate g_OO 2D",
        disable=not args.progress_bar,
    ):
        goo2d_t += calculate_goo_xy_single_step(
            xy_dists[:, 0],
            xy_dists[:, 1],
            (goo2d_x_edges, goo2d_y_edges),
            goo2d_ranges,
            int(np.count_nonzero(mask)),
            surface_area,
            goo2d_bin_volumes,
        )
    goo2d_t /= len(positions)

    np.savez(
        out_path,
        goo2d=goo2d_t.T,
        x_edges=goo2d_x_edges,
        y_edges=goo2d_y_edges,
    )


if __name__ == "__main__":
    main()
