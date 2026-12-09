#!/bin/bash
# Train the Cu-H2O interface model of the paper on the Cu(111) and Cu(211) trajectories.
#
#   bash systems/copper/train.sh
#
# Expects data/copper/nvt_{111,211}_s6.h5 (override with DATA_DIR): frames 75 fs apart, made with
# scripts/subsample_h5.py --stride 6 from MD saved every 12.5 fs.  The last 20% of each trajectory is
# held out.  Writes runs/copper/model.  Trains on one GPU for 150,000 optimizer steps.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR=${DATA_DIR:-data/copper}

${PYTHON:-python} scripts/train_single.py \
    --traj-path "$DATA_DIR/nvt_111_s6.h5,$DATA_DIR/nvt_211_s6.h5" \
    --max-lag 6 --eval-lag 1 --md-timestep-fs 12.5 \
    --encoder scratch --encoder-layers 2 --encoder-cutoff 7.4 \
    --backbone gotennet --n-features 224 --cutoff 4.5 --cutoff-h 4.0 \
    --dynamic-graph --cutoff-correction --rich-readout --attn-dropout 0.1 --bond-embedding \
    --predict-velocity --cond-velocity-scale 0.25 --use-history-cond --cond-noise 0.15 \
    --split-denoising --split-flow-loss \
    --compile-field --tf32 \
    --batch-size 1 --lr 6e-4 --steps 150000 --warmup 1200 --eval-every 2000 \
    --seed 4 --out-dir runs/copper/model
