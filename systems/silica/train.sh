#!/bin/bash
# Train one of the two silica melt-quench models of the paper.
#
#   bash systems/silica/train.sh 0.2ps      # trained on 0.1-1 ps steps, used at 0.2 ps
#   bash systems/silica/train.sh 1ps        # trained on 1-10 ps steps, used at 1 ps
#
# Expects data/silica/traj_<quench time in ps>.h5 (override with DATA_DIR): 4000 -> 300 K quenches
# saved every 100 fs.  The 100, 500, 800, 1000, 2000 and 4000 ps quenches are training data, the
# 200 ps quench is validation.  Writes runs/silica/<model>.  Trains on one GPU for 150,000 optimizer steps.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL=${1:?usage: train.sh 0.2ps|1ps}
DATA_DIR=${DATA_DIR:-data/silica}

case "$MODEL" in
    0.2ps) LAGS=(--min-lag 1 --max-lag 10 --eval-lag 8) ;;
    1ps)   LAGS=(--min-lag 10 --max-lag 100 --eval-lag 40) ;;
    *) echo "Error: model must be 0.2ps or 1ps" >&2; exit 1 ;;
esac

TRAIN=""
for q in 100 500 800 1000 2000 4000; do TRAIN+="${TRAIN:+,}$DATA_DIR/traj_$q.h5"; done

${PYTHON:-python} scripts/train_single.py \
    --traj-path "$TRAIN" --val-traj-path "$DATA_DIR/traj_200.h5" --run-weighting weighted \
    "${LAGS[@]}" --temperature 4000 --temperature-end 300 \
    --encoder scratch --encoder-layers 2 --encoder-cutoff 6.0 \
    --backbone gotennet --n-features 224 --cutoff 4.5 --n-basis 22 \
    --dynamic-graph --cutoff-correction --rich-readout --attn-dropout 0.1 \
    --predict-velocity --cond-velocity-scale 0.25 --use-history-cond \
    --cond-noise 0.8 --cond-noise-min 0.1 --split-denoising --split-flow-loss \
    --compile-field --tf32 \
    --batch-size 1 --lr 6e-4 --steps 150000 --warmup 1200 --eval-every 2000 \
    --seed 2 --out-dir "runs/silica/$MODEL"
