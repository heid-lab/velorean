#!/bin/bash
# Train one methanol-water model of the paper.
#
#   bash systems/methanol/train.sh nocurr 2     # no curriculum, seed 2
#   bash systems/methanol/train.sh curr 2       # solvation-shell curriculum, seed 2
#
# The paper uses seeds 2, 3 and 4 for each arm.  Expects data/methanol/{train,val}.h5 from
# prepare_data.py (override with DATA_DIR) and writes runs/methanol/<arm>_seed<seed>.
# Trains on one GPU for 320,000 optimizer steps.
set -euo pipefail
cd "$(dirname "$0")/../.."

ARM=${1:?usage: train.sh nocurr|curr SEED}
SEED=${2:?usage: train.sh nocurr|curr SEED}
DATA_DIR=${DATA_DIR:-data/methanol}

case "$ARM" in
    nocurr) BATCH=(--batch-size 1 --grad-accum 2) ;;
    # K:B@frac stages: the K water molecules nearest the methanol, batch size B, from fraction frac
    # of the steps on.  The last stage is the full box.
    curr)   BATCH=(--curriculum 32:48@0,64:17@0.2,128:9@0.4,256:4@0.6,443:2@0.8
                   --batch-size 2 --max-eval-batches 16) ;;
    *) echo "Error: ARM must be nocurr or curr" >&2; exit 1 ;;
esac

${PYTHON:-python} scripts/train_single.py \
    --traj-path "$DATA_DIR/train.h5" --val-traj-path "$DATA_DIR/val.h5" \
    --max-lag 8 --eval-lag 4 \
    --encoder scratch --encoder-layers 2 \
    --backbone gotennet --n-features 264 --cutoff 6.0 \
    --dynamic-graph --cutoff-correction --rich-readout --attn-dropout 0.1 --bond-embedding \
    --use-history-cond --cond-noise 0.45 --split-denoising --split-flow-loss \
    --compile-field --tf32 \
    "${BATCH[@]}" --lr 6e-4 --steps 320000 --warmup 1000 --eval-every 2000 \
    --seed "$SEED" --out-dir "runs/methanol/${ARM}_seed${SEED}"
