#!/bin/bash
# Generate the paper's 20,000-step (1.5 ns) trajectories at 75 fs on one Cu-H2O interface.
#
#   bash systems/copper/rollout.sh 111      # also 211, 322, 433
#
# Each chain starts at the first held-out frame (the start of the last 20%) of the facet's MD
# trajectory.  Cu(111) and Cu(211) are the training facets, while Cu(322) and Cu(433) are unseen.
# Uses Heun with 25 steps from best.pt and keeps the centre of mass fixed.  Writes
# runs/copper/model/rollouts/cu<facet>_20000steps.h5 in the MD file's layout.  An interrupted run
# continues when the same command is repeated.
set -euo pipefail
cd "$(dirname "$0")/../.."

FACET=${1:?usage: rollout.sh 111|211|322|433}
DATA_DIR=${DATA_DIR:-data/copper}
RUN=${RUN:-runs/copper/model}
STEPS=20000

case "$FACET" in
    111|211) START=44266 ;;
    322)     START=37866 ;;
    433)     START=41066 ;;
    *) echo "Error: facet must be 111, 211, 322 or 433" >&2; exit 1 ;;
esac

mkdir -p "$RUN/rollouts"
${PYTHON:-python} scripts/generate_quench.py "$RUN" --checkpoint best.pt \
    --traj "$DATA_DIR/nvt_${FACET}_s6.h5" --start-frame "$START" \
    --step-ps 0.075 --quench-ps "$(awk "BEGIN { printf \"%.3f\", $STEPS * 0.075 }")" --every-ps 0.075 \
    --ode-steps 25 --seed 4100 --out "$RUN/rollouts/cu${FACET}_${STEPS}steps.h5"
