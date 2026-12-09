"""Generate a quench of any length with a trained velorean model, as a TorchSim-layout HDF5 file.

The chain starts from MD frame ``--start-frame`` of ``--traj``.  By default that is one model step
into the file, the first frame with a previous step for the history input.  Its thermostat target
falls linearly from the model's ``temperature`` to its ``temperature_end`` over ``--quench-ps``, or
stays constant for a model trained at one temperature.  ``--hold-temperature`` holds it at a given value
instead, for runs at one temperature.  The output takes ``--traj``'s layout, as
scripts/export_rollout.py does:
- Frame 0 is the MD frame, and frame i the state ``i * --every-ps`` later.
- Positions are wrapped, velocities are in the file's unit, and there are no forces.
- ``steps/`` counts MD steps from the start.
- ``metadata/velo_settings`` records the run.

The chain advances one output interval at a time.  After each, the file gets the new frame and the
chain's state (group ``velo_state``), so rerunning the same command continues an interrupted file.
Interval i's noise is seeded with ``--seed`` + 1,000,000 i, so the continued chain is the one an
uninterrupted run gives, bit for bit on the CPU.  On a GPU, summation order varies from run to run
anyway.  ``--max-hours`` stops cleanly ahead of a job's time limit.

``--cond-level`` can follow the target temperature, e.g. ``3400:0.1,3900:0.3``: 0.3 at 3900 K and above,
0.1 at 3400 K and below, linear in between.  ``--element-level 14=0.6`` tells the atoms of one element
(here Si) a level of their own, in the same syntax.

    python scripts/generate_quench.py runs/silica/0.2ps --checkpoint last.pt \\
        --traj data/silica/traj_6000.h5 --step-ps 0.2 --quench-ps 60000 \\
        --every-ps 8 --cond-level 3400:0.1,3900:0.3 --ode-steps 15 --seed 4200 --out quench_60ns.h5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for scripts.export_rollout
from scripts.export_rollout import layout_like  # noqa: E402  (also puts src/ on the path)
from velorean import pbc, rollout_store  # noqa: E402
from velorean.config import Config  # noqa: E402
from velorean.data.io import velocity_scale  # noqa: E402
from velorean.data.trajectory import KB, frame_loader  # noqa: E402
from velorean.train import load, load_trajectory_for, to_device  # noqa: E402

STATE = ("x0", "v0", "dx_prev")  # what the next step conditions on


def level_at(spec):
    """Noise level at target temperature T: one number, or "T:level,T:level" interpolated linearly in T."""
    pts = sorted(tuple(map(float, p.split(":"))) if ":" in p else (0.0, float(p)) for p in str(spec).split(","))
    return lambda T: float(np.interp(T, [t for t, _ in pts], [level for _, level in pts]))


def write(f, i, state, scale):
    """Frame ``i`` into the open output ``f``, then the state that continues from it."""
    f["data/positions"][i] = pbc.wrap(state["x0"], state["cell"], state["batch"]).cpu().numpy()
    f["data/velocities"][i] = (state["v0"] / scale).cpu().numpy()  # A/ps -> the MD file's unit
    for k in (k for k in STATE if k in state):
        a = state[k].cpu().numpy()
        f.require_dataset(f"velo_state/{k}", a.shape, a.dtype)[...] = a
    f["velo_state"].attrs["frames"] = i + 1


def generate(run_dir, traj_path, out, step_ps, quench_ps, every_ps, ode_steps, checkpoint="last.pt",
             cond_level=None, seed=0, start=None, max_hours=None, tf32=False, method="heun", hold=None,
             element_level=()):
    run_dir, out, began = Path(run_dir), Path(out), time.time()
    if tf32:
        torch.set_float32_matmul_precision("high")
    cfg = Config.load(run_dir / "config.json")
    cfg.max_frames = cfg.burn_in + (start or cfg.max_lag) + cfg.max_lag + 1  # read only up to one step past the start
    traj = load_trajectory_for(cfg, traj_path)
    lag, every, n_out = round(step_ps / traj.dt), round(every_ps / step_ps), round(quench_ps / every_ps)
    if not (cfg.min_lag <= lag <= cfg.max_lag and np.isclose(lag * traj.dt, step_ps)
            and np.isclose(every * step_ps, every_ps) and np.isclose(n_out * every_ps, quench_ps)):
        raise SystemExit(f"--step-ps must be {cfg.min_lag}-{cfg.max_lag} frames of {traj.dt:g} ps, --every-ps a "
                         "multiple of it and --quench-ps a multiple of --every-ps")
    device = cfg.resolved_device()
    model, cfg = load(run_dir / checkpoint, traj, device)
    if model.field.cond_level_input != (cond_level is not None) or not model.scaler.predicts_velocity:
        raise SystemExit("needs a model that predicts velocities, and --cond-level exactly when it reads a noise level")
    model.enforce_com = True  # the centre of mass stays put
    level = None if cond_level is None else level_at(cond_level)
    by_z = {int(z): level_at(spec) for z, spec in (e.split("=", 1) for e in element_level)}
    if by_z and level is None:
        raise SystemExit("--element-level needs --cond-level")
    if device == "cuda":  # as in velorean.evaluate.run
        model.field.encoder = torch.compile(model.field.encoder, dynamic=True)
        model.field = torch.compile(model.field, dynamic=True)

    start = lag if start is None else start
    loader = frame_loader(traj, lag, lag, [start], history=model.field.use_history_cond)
    batch = to_device(next(iter(loader)), traj, device)
    t0, t1 = (hold, hold) if hold is not None else (cfg.temperature, cfg.temperature_end or cfg.temperature)
    settings = json.dumps({
        "run": "/".join(run_dir.resolve().parts[-2:]), "checkpoint": rollout_store.fingerprint(run_dir / checkpoint),
        "traj": Path(traj_path).name, "start_frame": start, "step_ps": step_ps, "quench_ps": quench_ps,
        "every_ps": every_ps, "temperature_K": [t0, t1], "cond_level": cond_level, "ode_steps": ode_steps, "seed": seed,
        **({"tf32": True} if tf32 else {}), **({"method": method} if method != "heun" else {}),
        **({"element_level": list(element_level)} if element_level else {})})
    with h5py.File(traj_path, "r") as src:
        scale = velocity_scale(src)  # A/ps per stored unit
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(out, "w") as dst:
                note = (f"velorean quench from MD frame {start} of {Path(traj_path).name}, {t0:g} -> {t1:g} K over "
                        f"{quench_ps:g} ps. Frame 0 is that MD frame, the others are model states {every_ps:g} ps apart")
                layout_like(src, dst, np.arange(n_out + 1) * every * lag * traj.md_steps_per_frame,
                            batch["cell"][0].cpu().numpy(), {"note": note, "settings": settings})
                write(dst, 0, batch, scale)
    with h5py.File(out, "r") as f:
        if f["metadata"].attrs["velo_settings"] != settings.encode():
            raise SystemExit(f"{out} holds another run: {f['metadata'].attrs['velo_settings'].decode()}")
        done = int(f["velo_state"].attrs["frames"]) - 1  # intervals already generated
        state = {**batch, **{k: torch.as_tensor(f[f"velo_state/{k}"][()], device=device) for k in f["velo_state"]}}

    for i in range(done, n_out):
        torch.manual_seed(seed + 1_000_000 * i)  # interval i's noise depends on (seed, i) alone
        k = torch.arange(i * every, (i + 1) * every + 1, device=device, dtype=state["x0"].dtype)
        target = t0 + (t1 - t0) * k / (n_out * every)  # [every + 1] thermostat target at each step's ends
        if level:
            model.cond_level = level(float(target[0]))
            model.cond_level_by_z = {z: f(float(target[0])) for z, f in by_z.items()}
        chain = model.rollout(state, every, ode_steps, method=method,
                              temperature_S_2=torch.stack([target[:-1], target[1:]], -1))
        if len(chain) < every:
            raise SystemExit(f"the chain diverged in interval {i + 1}, and {out} keeps the frames before it")
        x, v = chain[-1]
        if "dx_prev" in state:  # the step just taken, as rollout keeps it
            prev = chain[-2][0] if every > 1 else state["x0"]
            state["dx_prev"] = pbc.min_image(x - prev, state["cell"], state["batch"])
        state.update(x0=x, v0=v)
        with h5py.File(out, "r+") as f:
            write(f, i + 1, state, scale)

        hours = (time.time() - began) / 3600
        if (i + 1) % 100 == 0 or i + 1 == n_out:
            kinetic = float((state["mass"][:, None] * v**2).sum() / (3 * len(v) * KB))
            print(f"[generate] {(i + 1) * every_ps:g} of {quench_ps:g} ps: target {float(target[-1]):.0f} K, kinetic "
                  f"{kinetic:.0f} K, {hours:.2f} h, ~{hours / (i + 1 - done) * (n_out - i - 1):.1f} h to go", flush=True)
        if max_hours is not None and hours > max_hours and i + 1 < n_out:
            print(f"[generate] stopping after {hours:.2f} h, rerun the command to continue", flush=True)
            return
    print(f"[generate] {out}: all {n_out + 1} frames", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--checkpoint", default="last.pt")
    p.add_argument("--traj", required=True, help="MD file with the start frame, whose layout the output copies")
    p.add_argument("--start-frame", type=int, default=None, help="default: one model step into --traj")
    p.add_argument("--step-ps", type=float, required=True, help="model step, a multiple of --traj's frame spacing")
    p.add_argument("--quench-ps", type=float, required=True, help="length of the ramp")
    p.add_argument("--every-ps", type=float, required=True, help="output interval, a multiple of --step-ps")
    p.add_argument("--ode-steps", type=int, required=True, help="ODE steps per model step")
    p.add_argument("--method", choices=("heun", "dpm2m"), default="heun",
                   help="ODE integrator: heun costs 2 field calls per step, dpm2m 1")
    p.add_argument("--cond-level", default=None,
                   help="conditioning-noise level, for a model trained with --cond-noise-min: one number, or "
                        "T:level pairs interpolated linearly in the target temperature (e.g. 3400:0.1,3900:0.3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=None, help="stop after this long and rerun to continue")
    p.add_argument("--tf32", action="store_true", help="TF32 matmuls, faster on recent GPUs")
    p.add_argument("--element-level", action="append", default=[], metavar="Z=SPEC",
                   help="a level of their own for the atoms of element Z, in --cond-level's syntax (repeatable)")
    p.add_argument("--hold-temperature", type=float, default=None,
                   help="hold the thermostat target at this value (K) for the whole run instead of the ramp")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    generate(a.run_dir, a.traj, a.out, a.step_ps, a.quench_ps, a.every_ps, a.ode_steps, a.checkpoint,
             a.cond_level, a.seed, a.start_frame, a.max_hours, a.tf32, a.method, a.hold_temperature,
             tuple(a.element_level))


if __name__ == "__main__":
    main()
