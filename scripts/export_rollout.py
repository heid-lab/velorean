"""Write a stored rollout as a TorchSim-layout HDF5 trajectory, one file per chain.

The output mirrors the MD file the rollout was scored on (``--traj``): its
groups, attributes, dtypes, compression and velocity unit, so whatever reads
the MD reads the rollout too.  Frame 0 is the MD start frame, and later frames are
the model's states, one model step (``lag`` MD frames) apart unless
``--every-ps`` thins them, and ``steps/`` counts in the MD's own step numbers.
Positions are wrapped into the box.  Per-frame MD arrays the model does not
predict (forces) are left out.  ``metadata`` gains ``velo_*`` attributes that
record the rollout.

    python scripts/export_rollout.py runs/silica/0.2ps q6000 \\
        --traj data/silica/traj_6000.h5 --every-ps 10

Memory stays near the stored chain's size (int16 steps): positions are rebuilt
and written ``BLOCK`` steps at a time.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from velorean.data.io import velocity_scale  # noqa: E402
from velorean.rollout_store import Q_POS, Q_VEL  # noqa: E402

BLOCK = 500  # model steps per write


def chain_paths(run_dir, tag) -> dict:
    """``{chain: path}`` as evaluate.py stores them: chain 0 in the run, the others in chains/."""
    run = Path(run_dir)
    paths = {int(p.stem.rsplit("chain", 1)[1]): p for p in (run / "chains").glob(f"rollout_{tag}_chain[0-9]*.npz")}
    if (run / f"rollout_{tag}.npz").exists():
        paths[0] = run / f"rollout_{tag}.npz"
    return dict(sorted(paths.items()))


def copy_attrs(src, dst):
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def dataset_like(src_ds, group, name, n_frames):
    """An empty ``n_frames``-long dataset with ``src_ds``'s dtype, chunks, filters and attributes."""
    shape = (n_frames,) + src_ds.shape[1:]
    chunks = None if src_ds.chunks is None else (min(src_ds.chunks[0], n_frames),) + src_ds.chunks[1:]
    ds = group.create_dataset(name, shape=shape, dtype=src_ds.dtype, chunks=chunks,
                              maxshape=(None,) + shape[1:] if src_ds.maxshape[0] is None else None,
                              compression=src_ds.compression, compression_opts=src_ds.compression_opts,
                              shuffle=src_ds.shuffle)
    copy_attrs(src_ds, ds)
    return ds


def layout_like(src, dst, frame_steps, box, notes, velocities=True):
    """Give the new file ``dst`` the layout of the MD file ``src`` -> its empty per-frame datasets.

    Copies the groups, attributes and per-run arrays (atomic numbers, masses, pbc), writes
    ``frame_steps`` to ``steps/`` and the fixed ``box`` to a per-frame cell, and records ``notes`` as
    ``metadata/velo_*`` attributes.  Returns ``{"positions": ..., "velocities": ...}``, one entry per
    frame step.  Per-frame arrays the model does not predict (forces) are left out.
    """
    data, steps = src["data"], src["steps"]
    copy_attrs(src, dst)
    for name in src:
        if name not in ("data", "steps"):
            src.copy(src[name], dst, name=name)
    for key, value in notes.items():
        dst.require_group("metadata").attrs[f"velo_{key}"] = np.bytes_(
            value if isinstance(value, str) else json.dumps(value))

    out_data, out_steps = dst.create_group("data"), dst.create_group("steps")
    copy_attrs(data, out_data)
    copy_attrs(steps, out_steps)
    out = {}
    for name in data:
        if data[name].shape[0] != len(data["positions"]):  # written once: atomic numbers, masses, pbc, a fixed cell
            src.copy(data[name], out_data, name=name)
            if name in steps:
                src.copy(steps[name], out_steps, name=name)
        elif name in ("positions", "cell") or (velocities and name == "velocities"):
            out[name] = dataset_like(data[name], out_data, name, len(frame_steps))
            if name in steps:
                dataset_like(steps[name], out_steps, name, len(frame_steps))[:] = frame_steps
        else:
            print(f"[export] leaving out data/{name}: the model does not predict it", flush=True)
    if "cell" in out:  # the box the model ran in
        cell = out.pop("cell")
        cell[:] = np.broadcast_to(box, cell.shape)
    return out


def export_chain(npz_path, traj_path, out_path, every_ps=None, provenance=None):
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        x0, box = f["x0"].astype(np.float64), np.diag(f["cell"]).astype(np.float64)  # velorean boxes are diagonal
        vel = f["vel"] if "vel" in f.files else None
        dpos = f["dpos"]  # integer steps of Q_POS, velocities in units of Q_VEL
    start, lag, tau_ps, n_steps = int(meta["start_frame"]), int(meta["lag"]), float(meta["tau_ps"]), len(dpos)
    every_ps = tau_ps if every_ps is None else every_ps
    every = round(every_ps / tau_ps)
    if every < 1 or abs(every * tau_ps - every_ps) > 1e-6:
        raise SystemExit(f"--every-ps {every_ps} is not a multiple of this rollout's {tau_ps} ps step")
    keep = np.arange(0, n_steps + 1, every)  # output frame i = state after keep[i] model steps

    with h5py.File(traj_path, "r") as src, h5py.File(out_path, "w") as dst:
        data, md_steps = src["data"], src["steps/positions"]
        periodic = np.asarray(data["pbc"][()], dtype=bool).reshape(-1, 3)[0] if "pbc" in data else np.ones(3, bool)

        def wrap(x):  # [..., 3] into [0, L) along the periodic axes
            x[..., periodic] -= np.floor(x[..., periodic] / box[periodic]) * box[periodic]
            return x

        notes = {"note": f"velorean rollout from MD frame {start} of {Path(traj_path).name}. Frame 0 is that MD "
                         f"frame, the others are model states {every * tau_ps:g} ps apart, without forces",
                 **meta, **(provenance or {}), "every_ps": every * tau_ps}
        frame_steps = int(md_steps[start]) + keep * lag * int(md_steps[1] - md_steps[0])
        out = layout_like(src, dst, frame_steps, np.diag(box), notes, velocities=vel is not None)

        out["positions"][0] = wrap(x0.copy())
        if "velocities" in out:
            out["velocities"][0] = data["velocities"][start]  # the MD frame, in the file's own unit
        to_file_unit = Q_VEL / velocity_scale(src)  # stored integers -> A/ps -> the file's unit
        carry, row = np.zeros_like(x0), 1
        for a in range(0, n_steps, BLOCK):
            cum = carry + np.cumsum(dpos[a:a + BLOCK], axis=0, dtype=np.float64)  # [B, N, 3], whole numbers
            carry = cum[-1]
            sel = np.flatnonzero((a + 1 + np.arange(len(cum))) % every == 0)  # model step a + 1 + s
            if len(sel):
                out["positions"][row:row + len(sel)] = wrap(x0 + Q_POS * cum[sel])
                if "velocities" in out:
                    out["velocities"][row:row + len(sel)] = vel[a + sel] * to_file_unit
                row += len(sel)
    return out_path


def export(run_dir, tag, traj, out_dir=None, every_ps=None):
    out_dir = Path(out_dir or Path(run_dir) / "export")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = chain_paths(run_dir, tag)
    if not paths:
        raise SystemExit(f"no rollout_{tag}.npz in {run_dir}")
    written = []
    for c, path in paths.items():
        out = out_dir / f"{tag}_chain{c}.h5"
        export_chain(path, traj, out, every_ps=every_ps, provenance={"run": Path(run_dir).name, "tag": tag, "chain": c})
        print(f"[export] {path} -> {out}", flush=True)
        written.append(out)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("tag", help="reads rollout_<tag>.npz and chains/rollout_<tag>_chain*.npz")
    p.add_argument("--traj", required=True, help="the MD file the rollout was scored on")
    p.add_argument("--out", default=None, help="output folder (default <run_dir>/export)")
    p.add_argument("--every-ps", type=float, default=None,
                   help="write a frame every this many ps, a multiple of the model step (default: every step)")
    args = p.parse_args(argv)
    export(args.run_dir, args.tag, args.traj, args.out, args.every_ps)


if __name__ == "__main__":
    main()
