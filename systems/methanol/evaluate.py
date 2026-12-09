"""Evaluate a methanol-water model on the held-out final nanosecond, as in the paper.

    python systems/methanol/evaluate.py runs/methanol/curr_seed2

One-step statistics on 32 test frames (16 samples each) and eight 400-step
rollouts at 0.5 ps (200 ps each), Heun with 50 steps, from ``last.pt``.
Writes ``eval_paper.json`` and ``rollout_paper.npz`` into the run directory, and
systems/methanol/paper_tables.py turns the six runs into the paper's tables.
"""

import argparse

import torch

from velorean import evaluate

PROTOCOL = dict(checkpoint="last.pt", eval_lag=2, seed=4000, n_frames=32, n_samples=16,
                rollout_steps=400, rollout_chains=8, ode_steps=50, method="heun",
                compile_field=True, enforce_com=False, tf32=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--test", default="data/methanol/test.h5", help="held-out test block from prepare_data.py")
    p.add_argument("--tag", default="paper", help="writes eval_<tag>.json")
    args = p.parse_args()

    torch.set_float32_matmul_precision("highest")
    evaluate.run(args.run_dir, traj_path=args.test, tag=args.tag, **PROTOCOL)


if __name__ == "__main__":
    main()
