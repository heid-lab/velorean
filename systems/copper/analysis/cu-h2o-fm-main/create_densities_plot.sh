#!/usr/bin/env bash
# Cu/water interfacial density profiles: model rollout vs MD reference.
#
#   create_densities_plot.sh ROLLOUT FACET
#
# ROLLOUT is a velorean rollout_*.npz file or an HDF5 trajectory from
# scripts/generate_quench.py (e.g. runs/copper/model/rollouts/cu322_20000steps.h5),
# and FACET (111, 211, 322 or 433) selects the metadata and the MD reference under
# data/copper.  Writes densities_cu<FACET>_<name>.{npz,png,pdf} to
# interface_analysis/ beside ROLLOUT.
set -euo pipefail

USAGE="usage: create_densities_plot.sh ROLLOUT FACET"
ROLLOUT="${1:?$USAGE}"
SURFACE="${2:?$USAGE}"
case "$ROLLOUT" in /*) ;; *) ROLLOUT="$PWD/$ROLLOUT" ;; esac
cd "$(dirname "$0")"
REPO="$(cd ../../../.. && pwd)"   # systems/copper/analysis/cu-h2o-fm-main -> repo root

# Each reference stem includes its own sampling stride, so stems are listed
# explicitly rather than built from a pattern.
case "$SURFACE" in
    111) REF_STEM=i10_cu111_s12121 ;;
    211) REF_STEM=i10_cu211_s1241 ;;
    322) REF_STEM=i10_cu322_s1231 ;;
    433) REF_STEM=i10_cu433_s1221 ;;
    *) echo "Error: unknown surface '$SURFACE' (expected 111, 211, 322 or 433)" >&2; exit 1 ;;
esac

NAME="$(basename "${ROLLOUT%.*}")"
METADATA="$REPO/data/copper/metadata/cu${SURFACE}_metadata.npz"
REFERENCE="$REPO/data/copper/reference/${REF_STEM}"
OUTDIR="$(dirname "$ROLLOUT")/interface_analysis"
DENSITIES="$OUTDIR/densities_cu${SURFACE}_${NAME}.npz"
PLOT="$OUTDIR/densities_cu${SURFACE}_${NAME}.png"

[ -f "$ROLLOUT" ] || { echo "Error: no rollout at $ROLLOUT" >&2; exit 1; }
[ -f "$METADATA" ] || { echo "Error: no metadata at $METADATA" >&2; exit 1; }
ls "${REFERENCE}"_*.npz >/dev/null 2>&1 \
    || { echo "Error: no reference files at ${REFERENCE}_*.npz" >&2; exit 1; }

echo "[dens] Cu($SURFACE)  $ROLLOUT  ->  $PLOT"

# Reference histograms use 0.029 Ang bins; match them so peak heights are comparable.
NBINS=1500

mkdir -p "$OUTDIR"

uv run python analysis/densities.py \
    -t "$ROLLOUT" \
    -m "$METADATA" \
    -o "$DENSITIES" \
    -nbins "$NBINS" \
    --parallel \
    --progress_bar

uv run python analysis/create_densities_plot.py \
    -d "$DENSITIES" \
    -r "$REFERENCE" \
    -o "$PLOT"
