#!/bin/bash
# Run the paper's 60 ns quench (4000 -> 300 K) with one of the two silica models.
#
#   bash systems/silica/quench.sh 0.2ps
#   bash systems/silica/quench.sh 1ps
#
# Starts from the 4000 K melt at the beginning of data/silica/traj_6000.h5 and writes a frame every
# 8 ps to runs/silica/<model>/quench_60ns.h5 in the MD file's layout.  The conditioning-noise level
# follows the target temperature: the first value at 3900 K and above, the second at 3400 K and
# below, linear in between.  An interrupted run continues when the same command is repeated.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL=${1:?usage: quench.sh 0.2ps|1ps}
DATA_DIR=${DATA_DIR:-data/silica}
RUN=runs/silica/$MODEL

case "$MODEL" in
    0.2ps) STEP=(--step-ps 0.2 --cond-level 3400:0.1,3900:0.3 --ode-steps 15) ;;
    1ps)   STEP=(--step-ps 1 --cond-level 3400:0.7,3900:0.8 --ode-steps 25 --tf32) ;;
    *) echo "Error: model must be 0.2ps or 1ps" >&2; exit 1 ;;
esac

${PYTHON:-python} scripts/generate_quench.py "$RUN" --checkpoint last.pt --traj "$DATA_DIR/traj_6000.h5" \
    "${STEP[@]}" --quench-ps 60000 --every-ps 8 --seed 4200 --out "$RUN/quench_60ns.h5"
