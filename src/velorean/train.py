"""Training loop, data loaders and checkpoint I/O."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from velorean.config import Config
from velorean.data.trajectory import (
    LaggedPairs, Trajectory, collate, contiguous_split,
)
from velorean.flow.interpolant import ChannelScaler
from velorean.flow.matching import FlowMatching
from velorean.models.backbones import build_backbone, count_parameters
from velorean.models.encoders import build_encoder
from velorean.models.velocity_field import TAU_RANGE_PS, VeloField

ENCODER_PREFIX = "field.encoder."

#: Columns of ``log.csv``, fixed so an empty log still has the header.
LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "seconds", "skipped"]

#: Scored atoms per system beyond which more atoms add no independent gradient
#: signal.  `loaders` uses it to reject a curriculum stage too noisy for a
#: learning rate tuned on the full box.
SCORE_SATURATION = 96


def encoder_is_frozen(model: FlowMatching) -> bool:
    """True when the encoder contributes no trainable parameters."""
    return not any(p.requires_grad for p in model.field.encoder.parameters())


def checkpoint_state(model: FlowMatching) -> dict:
    """State dict to save.  A frozen encoder is omitted and rebuilt from its own file on load."""
    state = model.state_dict()
    # Strip torch.compile's ``_orig_mod`` key segment so a --compile-field
    # checkpoint matches an eager one and the ENCODER_PREFIX filter still applies.
    state = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
             for k, v in state.items()}
    if not encoder_is_frozen(model):
        return state
    return {k: v for k, v in state.items() if not k.startswith(ENCODER_PREFIX)}


class EMA:
    """Exponential moving average over trainable parameters only.

    Holds tensors, not names, so torch.compile's ``_orig_mod`` renaming does not affect it.
    """
    def __init__(self, model: torch.nn.Module, decay: float):
        self.model, self.decay, self.steps = model, decay, 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone() for p in self.params]

    def current_decay(self) -> float:
        """Decay ramped up with the step count, capped at ``decay``.

        A cold EMA at 0.999 still holds 61% of the initialisation after 500 steps.
        """
        return min(self.decay, (1 + self.steps) / (10 + self.steps))

    @torch.no_grad()
    def update(self) -> None:
        decay = self.current_decay()
        self.steps += 1
        # One batched update over all tensors.
        torch._foreach_mul_(self.shadow, decay)
        torch._foreach_add_(self.shadow, self.params, alpha=1 - decay)

    @contextmanager
    def averaged(self):
        with torch.no_grad():
            backup = [p.detach().clone() for p in self.params]
            for p, s in zip(self.params, self.shadow):
                p.copy_(s)
        try:
            yield self.model
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup):
                    p.copy_(b)


#: Settings a resumed run may change: where things are, not what is trained.
RESUME_FREE = ("out_dir", "mace_model_path", "wandb", "wandb_run_name", "device")


def save_resume(path: Path, step: int, trainable: list, ema: EMA, opt, counters: dict, cfg: Config) -> None:
    """Write what training needs to continue after ``step`` (Config.resume_every).

    Parameters are stored in EMA order, so the file fits compiled and eager
    models.  Written to a temporary file and renamed, so a killed job keeps the
    previous checkpoint.
    """
    state = {"step": step, "params": [p.detach().cpu() for p in trainable],
             "ema": [s.cpu() for s in ema.shadow], "ema_steps": ema.steps,
             "opt": opt.state_dict(), "config": dict(cfg.__dict__), **counters}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_resume(path: Path, trainable: list, ema: EMA, opt, cfg: Config) -> dict:
    """Restore a ``save_resume`` file into the weights, EMA and optimiser -> the file's contents."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    # Fields this Config does not know are ignored, as in Config.from_dict.
    changed = sorted(k for k, v in state["config"].items()
                     if k in cfg.__dict__ and k not in RESUME_FREE and cfg.__dict__[k] != v)
    if changed:
        raise SystemExit(f"{path} was written under other settings ({', '.join(changed)}). "
                         "Move it away to train afresh")
    with torch.no_grad():
        for p, v in zip(trainable, state["params"]):
            p.copy_(v)
        for s, v in zip(ema.shadow, state["ema"]):
            s.copy_(v)
    ema.steps = state["ema_steps"]
    opt.load_state_dict(state["opt"])  # moves the moments to the parameters' device
    return state


def build(cfg: Config, trajs, train_starts, device: str):
    """Assemble scaler, encoder, velocity field and flow-matching module.

    ``trajs`` is one trajectory or several, with one ``train_starts`` array per
    run. Only the scaler reads them.
    """
    temperature_cond = bool(cfg.temperature_end) or cfg.temperature_from_file
    if cfg.time_units == "ps":
        # Runs may be saved at different intervals: the field and the scaler both read tau.
        intervals = [float(t.dt) for t in ([trajs] if isinstance(trajs, Trajectory) else trajs)]
        lo, hi = cfg.min_lag * min(intervals), cfg.max_lag * max(intervals)
        if lo < TAU_RANGE_PS[0] or hi > TAU_RANGE_PS[1]:
            print(f"[velorean] WARNING: steps of {lo:g}-{hi:g} ps reach outside the lag embedding's "
                  f"{TAU_RANGE_PS[0]:g}-{TAU_RANGE_PS[1]:g} ps", flush=True)
    scaler = ChannelScaler.fit(trajs, cfg.min_lag, train_starts, cfg.predict_velocity,
                               max_lag=cfg.max_lag, temperature_cond=temperature_cond,
                               time_units=cfg.time_units)
    field = VeloField(
        encoder=build_encoder(cfg, device=device),
        backbone=build_backbone(cfg),
        max_z=cfg.max_z,
        n_channels=scaler.n_channels,
        cutoff=cfg.cutoff,
        cutoff_h=cfg.cutoff_h,
        use_history_cond=cfg.use_history_cond,
        dynamic_graph=cfg.dynamic_graph,
        min_lag=cfg.min_lag,
        max_lag=cfg.max_lag,
        split_denoising=cfg.split_denoising,
        rich_readout=cfg.rich_readout,
        temperature_cond=temperature_cond,
        cond_level_input=bool(cfg.cond_noise_min),
        time_units=cfg.time_units,
    )

    print(
        f"[velorean] backbone={cfg.backbone} "
        f"({count_parameters(field.backbone) / 1e6:.2f}M params, "
        f"{count_parameters(field) / 1e6:.2f}M trainable in the field)"
    )

    return FlowMatching(
        field, scaler, cfg.sigma_min, cfg.cond_noise,
        cfg.min_lag, cfg.max_lag, cfg.eval_lag,
        cond_velocity_scale=cfg.cond_velocity_scale,
        split_flow_loss=cfg.split_flow_loss,
        cond_noise_history=cfg.cond_noise_history,
        cond_noise_min=cfg.cond_noise_min,
        move_weight_power=cfg.move_weight_power,
    ).to(device)


def to_device(batch: dict, traj: Trajectory, device: str) -> dict:
    """Move a collated batch to ``device`` and attach the per-system constants."""
    out = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    n = batch["n_systems"]
    # Indexed by `atom`, not repeated: a batch may hold a subset of the system
    # (`LaggedPairs.shell_subset`).
    atom_M = out["atom"]
    out["z"] = traj.z.to(device)[atom_M]
    out["mass"] = traj.mass.to(device)[atom_M]
    # [M, K] bonded partners in atom ids, so masking needs no remapping.
    out["bond_partner"] = traj.bond_partners.to(device)[atom_M]
    # Step length in ps for time_units "ps", set only here because a rollout copies the batch forward.
    if "lag" in out:
        out["tau_ps"] = out["lag"] * traj.dt  # [M]
    return out


def _paths(spec: str) -> list[str]:
    """Comma-separated paths, or ``@file`` naming a file with one path per line."""
    text = Path(spec[1:]).read_text() if spec.startswith("@") else spec.replace(",", "\n")
    return [p.strip() for p in text.splitlines() if p.strip()]


def traj_paths(cfg: Config) -> list[str]:
    """Every training trajectory the config names. The first is the validation
    run unless ``val_traj_path`` holds runs out."""
    return _paths(str(cfg.traj_path))


def val_traj_paths(cfg: Config) -> list[str]:
    """The runs held out whole for validation, ``[]`` if every run is split."""
    return _paths(str(cfg.val_traj_path))


def load_trajectory_for(cfg: Config, path: str | None = None) -> Trajectory:
    """Load one trajectory named in the config, applying burn-in and dt.

    Defaults to the validation run: the first held-out path, else the first path.
    """
    path = (val_traj_paths(cfg) or traj_paths(cfg))[0] if path is None else path
    traj = Trajectory.load(
        path, temperature=cfg.temperature, dt=1.0,
        max_frames=cfg.max_frames, stride=cfg.stride, temperature_end=cfg.temperature_end,
        temperature_from_file=cfg.temperature_from_file,
    ) if not str(path).endswith(".npz") else Trajectory.load(path)

    steps = getattr(traj, "md_steps_per_frame", None)
    if getattr(traj, "frame_interval_ps", None):
        # A file that states its frame interval is not converted with
        # --md-timestep-fs: its MD step may differ between systems.
        traj.dt = traj.frame_interval_ps
    elif cfg.md_timestep_fs and steps:
        # `steps` already counts MD steps between retained frames (see io.py).
        traj.dt = steps * cfg.md_timestep_fs / 1000.0
    elif cfg.time_units == "ps" and not str(path).endswith(".npz"):
        # dt is still the placeholder 1.0, which would read as 1 ps frames.
        raise ValueError(f"--time-units ps needs the frame interval, but {path} states none and "
                         "stores no MD steps per frame (or --md-timestep-fs is 0)")

    if cfg.burn_in:
        traj.pos = traj.pos[cfg.burn_in:]
        traj.cell = traj.cell[cfg.burn_in:] if traj.variable_cell else traj.cell
        if traj.vel is not None:
            traj.vel = traj.vel[cfg.burn_in:]
        if traj.variable_temperature:
            traj.temperature = traj.temperature[cfg.burn_in:]
    return traj


def load_trajectories_for(cfg: Config) -> list[Trajectory]:
    """Every trajectory the config names.

    Runs may be different systems. Each gets its own loader, and the scaler
    pools over runs keyed by element.
    """
    return [load_trajectory_for(cfg, p) for p in traj_paths(cfg)]


def _spread(starts, n: int) -> np.ndarray:
    """At most ``n`` of ``starts``, evenly strided over them."""
    if len(starts) <= n:
        return starts
    return starts[np.unique(np.linspace(0, len(starts) - 1, n).round().astype(int))]


def held_out_starts(cfg: Config, traj: Trajectory) -> np.ndarray:
    """Every start frame of a run held out whole (``val_traj_path``) at ``eval_lag``."""
    # History conditioning reads x(t - lag), so the first start is one lag in.
    return np.arange(cfg.eval_lag if cfg.use_history_cond else 0, traj.n_frames - cfg.eval_lag)


def blocks(cfg: Config, trajs, val_trajs=()):
    """``(starts_R, val_starts_R)``, with the train cap applied.

    R ... runs.  Start frames are indexed within their run.  Every run is split
    the same way, so a joint model is validated on every system it trains on.

    With ``val_trajs`` (``val_traj_path``) nothing is split: training runs keep
    every frame and ``val_starts_R`` holds one array per held-out run, spread
    over one validation pass so a quench is scored at every temperature.

    The single definition of the training frames, shared by the loaders and the
    scaler in :func:`build`, so the ``max_train_pairs`` cap applies to both.
    """
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    # History conditioning reads x(t - lag), so a train block cannot start at 0.
    min_start = cfg.max_lag if cfg.use_history_cond else 0
    if val_trajs:
        starts_R = [np.arange(min_start, t.n_frames - cfg.max_lag) for t in trajs]
        val_starts_R = [_spread(held_out_starts(cfg, t), cfg.max_eval_batches * cfg.batch_size)
                        for t in val_trajs]
    else:
        split_R = [
            contiguous_split(t.n_frames, cfg.max_lag, cfg.val_fraction, min_start=min_start)
            for t in trajs
        ]
        starts_R = [train_starts for train_starts, _ in split_R]
        val_starts_R = [val_starts for _, val_starts in split_R]
    if cfg.max_train_pairs is not None:
        # Evenly strided, so a smaller budget keeps the time coverage, and split evenly over runs.
        budget = max(1, cfg.max_train_pairs // len(starts_R))
        starts_R = [_spread(s, budget) for s in starts_R]
    return starts_R, val_starts_R


def curriculum_stages(cfg: Config) -> list[tuple[int, int, int]]:
    """``[(first_step, n_solvent_mols, batch_size)]``, or ``[]``.

    Each ``"K:B@frac"`` stage starts at step ``round(frac * steps)``.  Stages are sorted, so
    the active stage is the last one started.  Every molecule a stage carries is
    scored.
    """
    if not cfg.curriculum.strip():
        return []
    stages = []
    for spec in cfg.curriculum.split(","):
        try:
            shell, frac = spec.split("@")
            mols, batch = (int(p) for p in shell.split(":"))
            stages.append((int(round(float(frac) * cfg.steps)), mols, batch))
        except ValueError:
            raise ValueError(f"curriculum stage {spec!r} is not 'K:B@frac'") from None
    stages.sort()
    if stages[0][0] > 1:
        raise ValueError(
            f"curriculum's first stage starts at step {stages[0][0]}, but one must start at @0"
        )
    return stages


def train_loader_for(cfg: Config, trajs, starts, n_mols=None, batch_size=None):
    """One training loader per run -> ``R`` loaders.

    R ... runs.  Separate loaders keep each batch to one run, so runs can differ
    in atom count.
    """
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    starts_R = list(starts) if isinstance(starts, (list, tuple)) else [starts]
    return [  # R loaders
        torch.utils.data.DataLoader(
            LaggedPairs(traj, cfg.min_lag, cfg.max_lag, starts_I, cfg.use_history_cond,
                        n_solvent_mols=n_mols),
            batch_size=batch_size or cfg.batch_size,
            shuffle=True,
            collate_fn=collate,
            drop_last=True,
        )
        for traj, starts_I in zip(trajs, starts_R)
    ]


def loaders(cfg: Config, trajs, val_trajs=()):
    """``(train_starts_R, val_starts_R, train_loaders_R, val_loaders_R)``.

    R ... runs, in the order of ``trajs``.  The validation lists follow
    ``val_trajs`` when runs are held out.  The train loaders are for the first
    curriculum stage, and :func:`train` rebuilds them for later stages.
    """
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    train_starts_R, val_starts_R = blocks(cfg, trajs, val_trajs)
    stages = curriculum_stages(cfg)
    if stages:
        n_box, per_mol = len(trajs[0].solvent_groups), trajs[0].solvent_groups.shape[1]
        n_solute = len(trajs[0].solute_atoms)

        # Each stage needs at least the signal of `batch_size` on the full box
        # (see SCORE_SATURATION and Config.curriculum_lr_scale).
        def signal_of(mols):
            return min(n_solute + per_mol * mols, SCORE_SATURATION)

        floor = cfg.batch_size * signal_of(n_box)
        for _, mols, batch in stages:
            signal = signal_of(mols)
            if batch * signal < floor:
                raise ValueError(
                    f"curriculum stage K={mols} B={batch} scores "
                    f"{n_solute + per_mol * mols} atoms per system, which is less "
                    f"independent signal than batch {cfg.batch_size} on the full box. "
                    f"Raise its B to {-(-floor // signal)}, or carry more molecules"
                )

        # The model is deployed on the full box, so the last stage must train on it.
        if stages[-1][1] != n_box:
            raise ValueError(
                f"the curriculum's last stage carries {stages[-1][1]} of {n_box} "
                f"solvent molecules, but it has to end on '{n_box}:B@frac'"
            )
    _, n_mols, batch = stages[0] if stages else (0, None, None)

    train_loaders_R = train_loader_for(cfg, trajs, train_starts_R, n_mols, batch)

    # Validation uses eval_lag and the full box: random lags would add noise
    # well above the run-to-run spread to the loss best.pt is selected on.
    val_loaders_R = [
        torch.utils.data.DataLoader(
            LaggedPairs(traj, cfg.eval_lag, cfg.eval_lag, starts_I, cfg.use_history_cond),
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate,
            drop_last=False,
        )
        for traj, starts_I in zip(val_trajs or trajs, val_starts_R)
    ]
    return train_starts_R, val_starts_R, train_loaders_R, val_loaders_R


def lr_at(cfg: Config, step: int) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def _stage_lr_scale(cfg: Config, batch_size: int) -> float:
    """Learning-rate multiplier for a curriculum stage's batch size."""
    return math.sqrt(batch_size / cfg.batch_size) if cfg.curriculum_lr_scale else 1.0


def _announce_stage(step: int, index: int, n_mols: int, batch: int, lr_scale: float) -> None:
    print(f"[velorean] step {step}: curriculum stage {index} -- {n_mols} solvent "
          f"molecules, batch {batch}, lr x {lr_scale:.3f}")


@torch.no_grad()
def evaluate_loss(
    model: FlowMatching, loader, traj: Trajectory, device: str,
    repeats: int = 4, max_batches: int | None = None,
):
    """Flow-matching loss on held-out frames, averaged over several time draws."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = to_device(batch, traj, device)
        for _ in range(repeats):  # the loss is stochastic in s and y0
            total += float(model.loss(batch))
            n += 1
    model.train(was_training)
    return total / max(n, 1)


def save(path, model: FlowMatching, cfg: Config) -> None:
    torch.save({"state_dict": checkpoint_state(model), "config": cfg.__dict__}, path)


def load(path, traj: Trajectory, device: str = "cpu"):
    """Rebuild a model from a checkpoint.  A frozen encoder is re-instantiated.

    Keys are used as written, so another module layout fails the assertions below.
    ``traj`` only shapes the scaler, so a checkpoint can be scored on another
    system, but the checkpoint's element table must cover every element of
    ``traj``: a missing one would silently get the first species' scales.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    model = build(cfg, traj, np.arange(1), device)

    state = ckpt["state_dict"]
    table_Z = state["scaler.z_table_Z"].to(device)
    if not torch.equal(table_Z, model.scaler.z_table_Z):
        unseen = sorted(set(traj.z.tolist()) - set(table_Z.tolist()))
        if unseen:
            raise ValueError(f"{path} has no scales for elements {unseen} of this trajectory")
        # Per-species buffers sized for the checkpoint's table, which load_state_dict fills.
        model.scaler.z_table_Z = table_Z.clone()
        for name in ("sigma_x", "sigma_v", "lag_alpha"):
            stored = state[f"scaler.{name}"]
            size = len(table_Z) if stored.numel() else 0  # sigma_v is empty without a velocity channel
            setattr(model.scaler, name, torch.zeros(size, dtype=stored.dtype, device=device))

    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected keys in checkpoint: {unexpected}"
    stray = [k for k in missing if not k.startswith(ENCODER_PREFIX)]
    assert not stray, f"checkpoint is missing trainable weights: {stray}"
    return model.eval(), cfg


def init_from(model: FlowMatching, path, keep_scaler: bool = False) -> None:
    """Copy a checkpoint's weights into ``model``, all but its scaler (``--init-checkpoint``).

    The scaler stays fitted on this run's species, but with ``keep_scaler`` the
    species both cover take the checkpoint's scales (:func:`keep_pretrained_scales`).
    """
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    own = {f"scaler.{k}": v for k, v in model.scaler.state_dict().items()}
    if keep_scaler:
        own = keep_pretrained_scales(own, state)
    # This run's scaler state replaces the checkpoint's in full, so no scaler
    # buffer the checkpoint lacks falls back to its default.
    state = {k: v for k, v in state.items() if not k.startswith("scaler.")} | own
    missing, unexpected = model.load_state_dict(state, strict=False)
    stray = [k for k in missing if not k.startswith(ENCODER_PREFIX)]
    assert not unexpected and not stray, f"checkpoint does not fit the model: {unexpected or stray}"
    print(f"[velorean] initialised from {path}, scaler {'kept' if keep_scaler else 'fitted on this run'}",
          flush=True)


def keep_pretrained_scales(own: dict, pre: dict) -> dict:
    """This run's scaler state ``own`` with the pre-trained one's scales for the species both
    tables hold, at the pre-trained reference temperature. Species only this run has keep
    their fit, converted to that temperature (sigma ~ sqrt(T / fit_temperature))."""
    z_own, z_pre = own["scaler.z_table_Z"].tolist(), pre["scaler.z_table_Z"].tolist()
    t_own, t_pre = float(own["scaler.fit_temperature"]), float(pre["scaler.fit_temperature"])
    if (t_own > 0) != (t_pre > 0) or float(own["scaler.fit_lag"]) != float(pre["scaler.fit_lag"]):
        raise ValueError("--init-keep-scaler needs the same fit lag and temperature conditioning")
    out = dict(own, **{"scaler.fit_temperature": pre["scaler.fit_temperature"].clone()})
    for key in ("scaler.sigma_x", "scaler.sigma_v", "scaler.lag_alpha"):
        if not own[key].numel():  # no velocity channel
            continue
        values = own[key].clone()
        if key != "scaler.lag_alpha" and t_own > 0:
            values = values * (t_pre / t_own) ** 0.5
        for i, z in enumerate(z_own):
            if z in z_pre:
                values[i] = pre[key][z_pre.index(z)]
        out[key] = values
    return out


def _endless(loader):
    """Cycle a finite loader forever, so the training loop counts steps not epochs."""
    while True:
        yield from loader


def draw_run(cfg: Config, frames_R: torch.Tensor) -> int:
    """The run the next micro-batch comes from, given ``[R]`` training frames per run.

    ``run_weighting`` "uniform" balances runs, "weighted" draws in proportion to
    frames.  A single run draws no random number, so it leaves the RNG stream untouched.
    """
    if len(frames_R) == 1:
        return 0
    if cfg.run_weighting == "uniform":
        return int(torch.randint(len(frames_R), ()))
    if cfg.run_weighting == "weighted":
        return int(torch.multinomial(frames_R, 1))
    raise ValueError(f"run_weighting must be 'uniform' or 'weighted', got {cfg.run_weighting!r}")


def _setup_record(cfg: Config, trajs, model: FlowMatching, trainable,
                 train_starts_R, val_starts_R) -> dict:
    """Run description as scalars, written beside the weights and sent to wandb.

    R ... runs.  Per-run quantities are listed beside totals, so several runs
    are not mistaken for one longer run.
    """
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    traj = trajs[0]
    return {
        "tau_ps": cfg.eval_lag * traj.dt,
        "train_lag_range": [cfg.min_lag, cfg.max_lag],
        "eval_lag": cfg.eval_lag,
        # One exponent per species, in z_table_Z order.
        "lag_alpha": model.scaler.lag_alpha.tolist(),
        "lag_alpha_species": model.scaler.z_table_Z.tolist(),
        # Optimiser steps are not comparable across grad_accum, micro-batches are.
        "n_micro_batches": cfg.steps * cfg.grad_accum,
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "n_train_pairs": sum(len(s) for s in train_starts_R),
        "n_train_pairs_per_run": [len(s) for s in train_starts_R],
        "n_runs": len(train_starts_R),
        "n_val_pairs": sum(len(s) for s in val_starts_R),
        "n_val_pairs_per_run": [len(s) for s in val_starts_R],
        "n_atoms": traj.n_atoms,
        "n_atoms_per_run": [t.n_atoms for t in trajs],
        # [(first_step, n_solvent_mols, batch_size)], where empty means the full box throughout.
        "curriculum_stages": curriculum_stages(cfg),
        "n_trainable_params": sum(p.numel() for p in trainable),
        "sigma_x": model.scaler.sigma_x.tolist(),
        "rms_displacement": float(model.scaler.sigma_x.mean()),
        "max_reliable_displacement": traj.max_reliable_displacement,
    }


def _announce(cfg: Config, traj: Trajectory, setup: dict, device: str) -> None:
    """Print a one-line run summary and a minimum-image ambiguity warning."""
    tau_label = (
        f"tau = {setup['tau_ps']:.4f} ps" if cfg.md_timestep_fs
        else f"eval_lag = {cfg.eval_lag} frames (tau unknown, pass --md-timestep-fs for physical units)"
    )
    print(
        f"[velorean] {tau_label} | {setup['n_train_pairs']} train pairs | "
        f"{setup['n_trainable_params'] / 1e6:.2f}M trainable params | device {device}"
    )
    if setup["rms_displacement"] > 0.3 * traj.max_reliable_displacement:
        print(
            "[velorean] WARNING: typical displacement is a large fraction of the box, so "
            "minimum-image targets are becoming ambiguous at this lag."
        )


@contextmanager
def _wandb_run(cfg: Config, setup: dict, out_dir: Path):
    """Wandb run under ``--wandb``, else ``None``, finished even when training raises."""
    if not cfg.wandb:
        yield None
        return

    import wandb

    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity or None,
        name=cfg.wandb_run_name or out_dir.name,
        group="/".join(out_dir.parts[-3:-1]),  # runs/<system>/<sweep>/<run> -> "<system>/<sweep>"
        config={**dataclasses.asdict(cfg), **setup},
    )
    # evaluate.py resumes this run by id, so its report sits next to the loss curves.
    (out_dir / "wandb_run_id.txt").write_text(run.id)
    try:
        yield run
    finally:
        run.finish()


def train(cfg: Config) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.resolved_device()

    # Process-global (see Config.tf32), with no effect off cuda.
    if cfg.tf32:
        torch.set_float32_matmul_precision("high")
        print("[velorean] matmul precision 'high' (TF32), which speeds up training mainly "
              "with --compile-field", flush=True)

    trajs = load_trajectories_for(cfg)
    val_trajs = [load_trajectory_for(cfg, p) for p in val_traj_paths(cfg)]  # [] unless runs are held out
    traj = trajs[0]  # run 0, the one the announce line describes
    train_starts_R, val_starts_R, train_loaders_R, val_loaders_R = loaders(cfg, trajs, val_trajs)

    # One scaler pools every run's train block, keyed by element.
    model = build(cfg, trajs, train_starts_R, device)
    if cfg.init_checkpoint:
        init_from(model, cfg.init_checkpoint, keep_scaler=cfg.init_keep_scaler)
    if cfg.compile_field:
        # `dynamic=True` because --dynamic-graph changes E every call.  CUDA
        # only: inductor's CPU backward asserts on index_add, and it has no MPS
        # backend.
        if device == "cuda":
            # Encoder first: assigning to a wrapped field would register it on
            # the wrapper.  Compiled separately because `prepare` calls
            # `field.encode`, bypassing field.forward.
            model.field.encoder = torch.compile(model.field.encoder, dynamic=True)
            model.field = torch.compile(model.field, dynamic=True)
            print("[velorean] compiled the velocity field (dynamic=True). The first "
                  "optimiser step carries the compile, typically 50-95 s", flush=True)
        else:
            cfg.compile_field = False
            print(f"[velorean] --compile-field ignored on device '{device}': training "
                  "compiles on cuda only. Training eager.", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(model, cfg.ema_decay)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    setup = _setup_record(cfg, trajs, model, trainable, train_starts_R, val_starts_R)
    (out_dir / "setup.json").write_text(json.dumps(setup, indent=2))
    _announce(cfg, traj, setup, device)

    log_path = out_dir / "log.csv"
    resume_path = out_dir / "resume.pt"
    start, counters = 0, {"best": float("inf"), "skipped": 0, "log": [], "seconds": 0.0}
    if resume_path.exists():
        state = load_resume(resume_path, trainable, ema, opt, cfg)
        start, counters = state["step"], {k: state[k] for k in counters}
        # A fresh data order: replaying the first draws would show them twice.
        torch.manual_seed(cfg.seed + start)
        np.random.seed(cfg.seed + start)
        print(f"[velorean] resuming {out_dir} after step {start} of {cfg.steps}", flush=True)
    # Written up front so a run stopped before its first validation leaves a valid file.
    pd.DataFrame(counters["log"], columns=LOG_COLUMNS).to_csv(log_path, index=False)

    with _wandb_run(cfg, setup, out_dir) as wandb_run:
        best, log, running = counters["best"], counters["log"], []
        skipped = counters["skipped"]  # optimiser steps discarded for a non-finite gradient
        started = time.time() - counters["seconds"]
        next_resume = (start // cfg.resume_every + 1) * cfg.resume_every if cfg.resume_every else None

        # `step` counts optimiser steps, 1..cfg.steps, while lr_at takes steps already
        # taken (`step - 1` for this one).  Each step draws cfg.grad_accum micro-batches.
        micro_batches_R = [_endless(loader) for loader in train_loaders_R]
        frames_R = torch.tensor([float(len(s)) for s in train_starts_R])  # [R] training frames
        stages = curriculum_stages(cfg)
        # `loaders` already built the first stage.
        stage = 0 if stages else None
        lr_scale = 1.0
        if stages:
            _, n_mols, batch = stages[0]
            lr_scale = _stage_lr_scale(cfg, batch)
            _announce_stage(1, 0, n_mols, batch, lr_scale)

        for step in range(start + 1, cfg.steps + 1):
            at = max((k for k, s in enumerate(stages) if s[0] <= step), default=None)
            if at != stage:
                # Shell size and batch size are fixed per loader.
                stage, (_, n_mols, batch) = at, stages[at]
                micro_batches_R = [_endless(loader) for loader in
                                   train_loader_for(cfg, trajs, train_starts_R, n_mols, batch)]
                lr_scale = _stage_lr_scale(cfg, batch)
                _announce_stage(step, at, n_mols, batch, lr_scale)
            for group in opt.param_groups:
                group["lr"] = lr_at(cfg, step - 1) * lr_scale

            # Divided by grad_accum so grad_clip and the logged loss keep their grad_accum=1 scale.
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(cfg.grad_accum):
                r = draw_run(cfg, frames_R)
                micro_batch = to_device(next(micro_batches_R[r]), trajs[r], device)
                loss = model.loss(micro_batch) / cfg.grad_accum
                loss.backward()
                total += float(loss)
            # A non-finite gradient survives clipping, and one opt.step() would
            # write it into Adam's moments for good (see Config.vector_norm).
            norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            if torch.isfinite(norm):
                opt.step()
                ema.update()
                running.append(total)
            else:
                skipped += 1

            if step % cfg.eval_every and step != cfg.steps:
                continue
            with ema.averaged() as avg:  # validate and checkpoint the EMA weights
                row = {
                    "step": step,
                    "train_loss": sum(running) / len(running) if running else float("nan"),
                    # Mean over runs, so runs of different length weigh equally.
                    "val_loss": float(np.mean([
                        evaluate_loss(avg, loader, t, device, max_batches=cfg.max_eval_batches)
                        for loader, t in zip(val_loaders_R, val_trajs or trajs)
                    ])),
                    "lr": lr_at(cfg, step) * lr_scale,
                    "seconds": round(time.time() - started, 1),
                    "skipped": skipped,
                }
                log.append(row)
                # Rewritten in full, not appended, so a stopped run leaves no half-row.
                pd.DataFrame(log, columns=LOG_COLUMNS).to_csv(log_path, index=False)
                print(f"[velorean] {row}")
                if wandb_run is not None:
                    wandb_run.log(row, step=step)
                running = []
                if row["val_loss"] < best:
                    best = row["val_loss"]
                    save(out_dir / "best.pt", avg, cfg)
            if next_resume and step >= next_resume and step != cfg.steps:  # outside `averaged`: the raw weights
                save_resume(resume_path, step, trainable, ema, opt,
                            {"best": best, "skipped": skipped, "log": log, "seconds": time.time() - started}, cfg)
                next_resume = (step // cfg.resume_every + 1) * cfg.resume_every

        with ema.averaged() as avg:
            save(out_dir / "last.pt", avg, cfg)
        resume_path.unlink(missing_ok=True)
    return out_dir
