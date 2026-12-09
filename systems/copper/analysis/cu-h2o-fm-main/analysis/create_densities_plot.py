"""Plot interfacial density profiles against a reference trajectory"""

import argparse
import pathlib

import ase.data
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from utils import get_default_logger  # noqa: E402  # pyrefly: ignore [missing-import]

REFERENCE_SUFFIXES = ("com_dens_hist", "atomic_dens_hist", "ang_dens_hist")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        "--densities_path",
        type=str,
        required=True,
        help="Path to densities npz written by densities.py",
    )
    parser.add_argument(
        "-r",
        "--reference_stem",
        type=str,
        required=True,
        help="Path stem of the reference histograms, without _*_dens_hist.npz suffix",
    )
    parser.add_argument(
        "-o",
        "--out_path",
        type=str,
        required=True,
        help="Path to write the figure to",
    )
    parser.add_argument(
        "-z",
        "--z_max",
        type=float,
        default=12.0,
        help="Upper limit of the plotted height range",
    )
    parser.add_argument(
        "--metal_number",
        type=int,
        default=29,
        help="Atomic number of the metal, used for the covalent radius marker",
    )
    args = parser.parse_args()

    logger = get_default_logger(__name__)

    densities_path = pathlib.Path(args.densities_path)
    reference_stem = pathlib.Path(args.reference_stem)
    reference_paths = {
        suffix: reference_stem.with_name(f"{reference_stem.name}_{suffix}.npz")
        for suffix in REFERENCE_SUFFIXES
    }
    for path in [densities_path, *reference_paths.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"File '{path.resolve()}' does not exist")
    logger.info(f"Reading densities from file '{densities_path.resolve()}'")
    logger.info(f"Reading reference from stem '{reference_stem.resolve()}'")

    out_path = pathlib.Path(args.out_path)
    if not out_path.parent.is_dir():
        raise NotADirectoryError(
            f"Parent directory of output file '{out_path.resolve()}' does not exist"
        )

    densities = np.load(densities_path)
    reference_com = np.load(reference_paths["com_dens_hist"])
    reference_atomic = np.load(reference_paths["atomic_dens_hist"])
    reference_angular = np.load(reference_paths["ang_dens_hist"])

    bins = densities["bins"][1:]
    covalent_radius = ase.data.covalent_radii[args.metal_number]
    z_lim = (0.0, args.z_max)

    plt.rcParams["font.size"] = 14  # matplotlib's default is 10
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)

    ax_com = axes[0]
    ax_com.axvline(covalent_radius, ls="-.", lw=1.0, c="darkgoldenrod")
    ax_com.plot(bins, densities["com_densities"], c="tab:blue", label="Model")
    ax_com.plot(
        reference_com["h"][1:], reference_com["rho"], ls="--", c="k", label="Reference"
    )
    ax_com.set_xlim(z_lim)
    ax_com.set_xlabel(r"$z$ / $\mathrm{\AA}$")
    ax_com.set_ylabel(r"$\rho$ / $\mathrm{g \, cm^{-3}}$")
    ax_com.set_title("Water centre-of-mass density")
    ax_com.legend(loc="upper right")

    ax_atomic = axes[1]
    ax_atomic.axvline(covalent_radius, ls="-.", lw=1.0, c="darkgoldenrod")
    ax_atomic.plot(
        bins,
        densities["o_densities"] / densities["o_densities"].max(),
        c="tab:blue",
        label="O model",
    )
    ax_atomic.plot(
        bins,
        densities["h_densities"] / densities["h_densities"].max(),
        c="tab:orange",
        label="H model",
    )
    ax_atomic.plot(
        reference_atomic["h_o"][1:],
        reference_atomic["rho_o"] / reference_atomic["rho_o"].max(),
        c="tab:blue",
        ls="--",
        label="O reference",
    )
    ax_atomic.plot(
        reference_atomic["h_h"][1:],
        reference_atomic["rho_h"] / reference_atomic["rho_h"].max(),
        c="tab:orange",
        ls="--",
        label="H reference",
    )
    ax_atomic.set_xlim(z_lim)
    ax_atomic.set_xlabel(r"$z$ / $\mathrm{\AA}$")
    ax_atomic.set_ylabel(r"$\rho \rho_{\mathrm{max}}^{-1}$")
    ax_atomic.set_title("Atomic densities")
    ax_atomic.legend(loc="upper right")

    ax_angular = axes[2]
    ax_angular.axvline(covalent_radius, ls="-.", lw=1.0, c="darkgoldenrod")
    ax_angular.axhline(0.0, lw=0.8, c="grey")
    ax_angular.plot(bins, densities["ang_com_densities"], c="tab:blue", label="Model")
    ax_angular.plot(
        reference_angular["h"][1:],
        reference_angular["rho"],
        ls="--",
        c="k",
        label="Reference",
    )
    ax_angular.set_xlim(z_lim)
    ax_angular.set_xlabel(r"$z$ / $\mathrm{\AA}$")
    ax_angular.set_ylabel(r"$\rho\,\cos\phi$ / $\mathrm{g \, cm^{-3}}$")
    ax_angular.set_title("Orientation-weighted density")
    ax_angular.legend(loc="upper right")

    for path in (out_path, out_path.with_suffix(".pdf")):  # the requested file and a PDF beside it
        fig.savefig(path, dpi=300, bbox_inches="tight")
        logger.info(f"Wrote figure to file '{path.resolve()}'")


if __name__ == "__main__":
    main()
