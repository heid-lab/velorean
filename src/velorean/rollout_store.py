"""Model rollouts stored next to the run.

Written once by :func:`velorean.evaluate.rollout_report`, so a stored chain is
the one ``eval.json`` scores.  :func:`read` checks it against the run and
trajectory before returning it.

Storage format:

* Cumulative minimum-image displacement from the start frame, so there are no
  lattice jumps.  Positions are ``x0 + cum[s]``.
* The reference chain is not stored but recomputed from the trajectory.
* Fixed point: ``cum`` in integer units of ``Q_POS``, ``vel`` in units of
  ``Q_VEL``, error at most half a unit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SCHEMA = 2
FILENAME = "rollout.npz"
Q_POS, Q_VEL = 1e-3, 1e-2  # A and A/ps per stored integer unit


def fingerprint(path) -> str:
    """Content hash of a checkpoint, or ``""`` if it does not exist.

    Not the filename: ``best.pt`` is overwritten whenever the run improves.
    """
    path = Path(path)
    if not path.exists():
        return ""
    return hashlib.blake2b(path.read_bytes(), digest_size=16).hexdigest()


def describe(cfg, traj, *, start, ode_steps, n_steps, survived, checkpoint) -> dict:
    """Provenance metadata stored with a chain."""
    return {
        "start_frame": int(start),
        "lag": cfg.eval_lag,
        "tau_ps": cfg.eval_lag * traj.dt,
        "ode_steps": ode_steps,
        "steps_requested": n_steps,
        "steps_survived": survived,
        "diverged": survived < n_steps,
        "n_atoms": traj.n_atoms,
        # No trajectory path: the checkpoint config holds the training
        # machine's path.  `read` matches the trajectory by x0 instead.
        "checkpoint": checkpoint,
    }


def frames_needed(path, lag: int) -> int | None:
    """Number of leading frames needed to reach the end of the stored chain.

    The chain usually starts past a ``--max-frames`` limit.  None if there is
    no chain at this lag.
    """
    stored = load(path, arrays=False) if path is not None else None
    if stored is None or stored["meta"].get("lag") != lag:
        return None
    meta = stored["meta"]
    return int(meta["start_frame"]) + (int(meta["steps_survived"]) + 1) * lag + 1


def start_frame(path) -> int | None:
    """Start frame of the stored chain at any lag, or None if there is none."""
    stored = load(path, arrays=False) if path is not None else None
    return None if stored is None else int(stored["meta"]["start_frame"])


def save(path, *, x0, cum, cell, vel=None, meta: dict) -> Path:
    """Write a chain to ``path``.

    Args:
        x0: ``[N, 3]`` conditioning positions the chain starts from.
        cum: ``[S, N, 3]`` cumulative displacement after each tau-step.
        cell: ``[3, 3]`` the box the rollout ran in.
        vel: ``[S, N, 3]`` predicted velocities, when the model produces them.
        meta: provenance the reader checks before trusting the arrays.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "x0": _f32(x0),
        # round before differencing so the reconstructed cum stays within Q_POS / 2
        "dpos": _int(np.diff(np.round(_f32(cum).astype(np.float64) / Q_POS), axis=0, prepend=0)),
        "cell": _f32(cell),
        "meta": np.array(json.dumps({"schema": SCHEMA, **meta})),
    }
    if vel is not None:
        arrays["vel"] = _int(np.round(_f32(vel).astype(np.float64) / Q_VEL))
    np.savez_compressed(path, **arrays)
    return path


def load(path, arrays: bool = True) -> dict | None:
    """Stored arrays plus ``meta``, or None if missing or unreadable.

    ``arrays=False`` reads only ``meta`` and skips decompressing the chain.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            out = {k: f[k] for k in f.files if k != "meta"} if arrays else {}
            out["meta"] = json.loads(str(f["meta"]))
    except Exception as exc:  # truncated or foreign npz
        print(f"[velorean] ignoring {path}: {exc}", flush=True)
        return None
    if out["meta"].get("schema") != SCHEMA:
        return None
    if "dpos" in out:  # dequantize to float32 cum [S, N, 3] and vel
        out["cum"] = (np.cumsum(out.pop("dpos"), axis=0, dtype=np.int64) * Q_POS).astype(np.float32)
        if "vel" in out:
            out["vel"] = (out["vel"] * Q_VEL).astype(np.float32)
    return out


def read(path, *, x0, lag, checkpoint) -> tuple[dict | None, str]:
    """Load the stored chain if it matches this run and trajectory.

    Args:
        x0: positions at the chain's start frame, from the current
            trajectory.
        checkpoint: :func:`fingerprint` of the loaded weights.

    Returns:
        ``(chain, message)``.  ``chain`` is None on a mismatch and ``message``
        names the failed check.  On a match, ``chain`` holds ``cum``
        ``[S, N, 3]``, ``vel`` (or None) on ``x0``'s dtype and device, and ``meta``.
    """
    stored = load(path)
    if stored is None:
        return None, f"no chain stored in {path}"
    meta = stored["meta"]

    if meta.get("lag") != lag:
        return None, f"stored at lag {meta.get('lag')}, this run has lag {lag}"
    if checkpoint and meta.get("checkpoint") != checkpoint:
        return None, "stored from different weights than the loaded checkpoint"

    cum = torch.as_tensor(stored["cum"], dtype=x0.dtype, device=x0.device)
    if cum.shape[1:] != x0.shape:
        return None, (f"stored for {tuple(cum.shape[1:])} coordinates, "
                      f"this system has {tuple(x0.shape)}")
    # Catches a changed --traj-path.
    if not torch.allclose(
        torch.as_tensor(stored["x0"], dtype=x0.dtype, device=x0.device), x0,
        atol=1e-4, rtol=0,
    ):
        return None, f"stored chain does not start from frame {meta.get('start_frame')} of this trajectory"

    vel = stored.get("vel")
    return {
        "cum": cum,
        "vel": None if vel is None else torch.as_tensor(vel, dtype=x0.dtype, device=x0.device),
        "meta": meta,
    }, f"{len(cum)} steps from {path}"


def _f32(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


def _int(n) -> np.ndarray:
    """Whole-numbered floats as int16, or int32 when any would overflow int16."""
    return n.astype(np.int16 if np.abs(n).max(initial=0) <= np.iinfo(np.int16).max else np.int32)
