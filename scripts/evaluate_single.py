"""Score a trained run on the held-out time block against the baselines."""

import argparse
import json

from velorean.evaluate import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--traj-path", default=None,
                   help="override the trajectory path stored in the run config")
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--n-frames", type=int, default=32)
    p.add_argument("--ode-steps", type=int, default=50)
    p.add_argument("--cond-level", type=float, default=None,
                   help="conditioning-noise level the field is told, for a model trained with "
                        "--cond-noise-min (default: that minimum)")
    p.add_argument("--repair-level", type=float, default=None,
                   help="tell the split-denoising channel this level instead of --cond-level, "
                        "decoupling repair from the propagation's damping (two field calls per ODE step)")
    p.add_argument("--tf32", action="store_true",
                   help="TF32 matmuls at inference, as in training")
    p.add_argument("--enforce-com", action="store_true",
                   help="hold net momentum and centre-of-mass translation at zero every "
                        "rollout step, as the reference does")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed all stochastic evaluation draws. Use the same value across "
             "models for common-random-number comparisons",
    )
    p.add_argument(
        "--method",
        choices=("heun", "euler", "dpm2m"),
        default="heun",
        help="ODE integrator. heun costs 2 field evaluations per step, euler and "
             "dpm2m 1, so dpm2m at 2N steps and heun at N steps cost the same",
    )
    p.add_argument(
        "--tag",
        default="",
        help="suffix the outputs as eval_<tag>.json / rollout_<tag>.npz, so "
             "several solver settings can score the same run side by side",
    )
    p.add_argument(
        "--eval-lag",
        type=int,
        default=None,
        help="score at this lag instead of the one in the run config. A model "
             "trained on a lag range can be read out at any lag inside it, while "
             "outside it the scaler extrapolates and a warning is printed",
    )
    p.add_argument(
        "--rollout-steps",
        type=int,
        default=0,
        help="also chain the model this many tau-steps (needs --predict-velocity)",
    )
    p.add_argument(
        "--rollout-chains",
        type=int,
        default=1,
        help="repeat the rollout from this many start frames. Every failure "
             "mode here is a rare event that one chain samples only once, and "
             "report['rollout']['chains'] summarises them",
    )
    p.add_argument(
        "--lj-energy",
        action="store_true",
        help="use the toy Lennard-Jones potential as the energy critic",
    )
    p.add_argument(
        "--mace-energy",
        action="store_true",
        help="score generated configurations with MACE -- the potential that "
             "produced the training data",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="run the velocity field through torch.compile: roughly 3-5x faster "
             "rollouts on recent GPUs. The one-off 25-60 s compile pays off only for a "
             "rollout, and the flag is ignored with a notice on devices inductor cannot target",
    )
    p.add_argument(
        "--wandb",
        action="store_true",
        help="push the report to Weights & Biases, resuming the training run "
             "if run_dir/wandb_run_id.txt exists",
    )
    args = p.parse_args()

    energy_fn = None
    if args.lj_energy:
        from velorean.data.toy import lj_energy

        energy_fn = lambda pos, z, cell: lj_energy(pos, z, cell)
    elif args.mace_energy:
        from velorean.config import Config, DEFAULT_MACE
        from velorean.models.encoders import mace_energy_fn

        cfg = Config.load(f"{args.run_dir}/config.json")
        energy_fn = mace_energy_fn(DEFAULT_MACE, cfg.resolved_device())

    report = run(
        args.run_dir,
        checkpoint=args.checkpoint,
        traj_path=args.traj_path,
        energy_fn=energy_fn,
        rollout_steps=args.rollout_steps,
        rollout_chains=args.rollout_chains,
        n_samples=args.n_samples,
        n_frames=args.n_frames,
        ode_steps=args.ode_steps,
        cond_level=args.cond_level,
        repair_level=args.repair_level,
        tf32=args.tf32,
        enforce_com=args.enforce_com,
        seed=args.seed,
        method=args.method,
        tag=args.tag,
        eval_lag=args.eval_lag,
        compile_field=args.compile,
        log_wandb=args.wandb,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
