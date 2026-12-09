"""Experiment configuration."""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MACE = str(Path.home() / ".cache/mace/MACE-OFF23_medium.model")


@dataclass
class Config:
    # ---- data -------------------------------------------------------------
    traj_path: str = "data/toy.npz"
    """One trajectory, or several of the same system separated by commas, or
    ``@file`` naming a text file with one path per line.

    Extra runs are training data only.  The first path is the validation run,
    split as with one run.  No lagged pair spans two runs.  Evaluation loads
    only the first path, or the first of ``val_traj_path``."""

    val_traj_path: str = ""
    """Runs held out whole for validation, comma separated or ``@file``.  The training runs
    then keep all their frames.  When empty, each run is split by ``val_fraction``
    instead.  A quench needs this, since splitting holds out each run's cold end."""

    run_weighting: str = "uniform"
    """How each micro-batch's run is drawn.  "uniform": every run equally
    likely however long (e.g. one run per surface).  "weighted": in
    proportion to its training frames, so every frame is equally likely
    (e.g. one system at several cooling rates, with runs of different length)."""

    min_lag: int = 1
    max_lag: int = 10
    """Training draws a lag uniformly in [min_lag, max_lag], in saved frames.
    ChannelScaler's power law removes the lag-dependent width, and the lag
    embedding sees the rest.  Equal values give fixed-lag training."""

    eval_lag: int = 10
    """Lag of every evaluation path, with tau_ps = eval_lag * traj.dt."""
    val_fraction: float = 0.2
    burn_in: int = 0
    """Frames to discard as equilibration before any split."""
    temperature: float = 300.0
    temperature_end: float = 0.0
    """Thermostat target at each run's last frame, 0 = constant ``temperature``.
    Set, the target ramps linearly over every run from ``temperature`` (a quench)
    and the field reads T(t) and its change over the step, with ChannelScaler's
    sigma scaled by sqrt(T)."""
    temperature_from_file: bool = False
    """Read each frame's thermostat target from the file's ``data/target_temperature``
    instead of ``temperature``/``temperature_end``, and condition the field on it
    as for a quench.  For corpora whose runs differ in temperature."""
    md_timestep_fs: float = 1
    """MD integration timestep.  With the stored steps per frame it converts lags
    to tau.  Ignored for a file that states ``frame_interval_ps``.
    Training uses tau only with ``time_units`` "ps"."""
    time_units: str = "frames"
    """How the field and the scaler see the step length.  "frames": the lag's
    place in [min_lag, max_lag].  "ps": log(tau) over 5 fs - 5 ps, tau = lag x
    the run's frame interval, so a step means the same on every dataset and runs
    saved at different intervals train or fine-tune together.  Needs each run's
    frame interval: stated in the file, or ``md_timestep_fs`` and stored MD
    steps per frame."""
    max_frames: int | None = None
    stride: int = 1
    max_train_pairs: int | None = None
    """Subsample the training block to this many pairs, e.g. so runs at
    different lags see equal data."""

    curriculum: str = ""
    """Solvation-shell curriculum: ``"K:B@frac"`` stages, comma separated.

    ``K`` solvent molecules nearest the solute, batch size ``B``, starting at
    fraction ``frac`` of ``steps``.  Empty means the full box throughout, at
    ``batch_size``.  ``"96:8@0,192:4@0.35,443:2@0.7"`` starts at 294 atoms per
    system and ends at all 1335.

    The last stage must carry every solvent molecule (checked by
    :func:`velorean.train.loaders`).  Every molecule a stage carries is scored.
    Validation uses the full box at every stage.  The solute's share of the loss
    is ``Nl / (Nl + K * A)``.

    :func:`velorean.train.loaders` rejects a stage that averages over less signal
    than ``batch_size`` on the full box: ``B >= ceil(batch_size * 96 /
    min(Nl + A*K, 96))``, i.e. B=2 for 30 molecules or more.  See
    :data:`velorean.train.SCORE_SATURATION`.

    See :meth:`velorean.data.trajectory.LaggedPairs.shell_subset`."""

    curriculum_lr_scale: bool = False
    """Scale lr by ``sqrt(B_stage / batch_size)`` at each stage boundary.

    Off by default because ``sqrt(B)`` assumes B counts independent samples, but the
    loss is a mean over scored atoms, so the rule can raise lr where the
    gradient is noisier."""

    # ---- model ------------------------------------------------------------
    encoder: str = "mace"  # "mace" | "scratch"
    mace_model_path: str = DEFAULT_MACE
    use_mace_vectors: bool = True
    """Feed MACE's L=1 irreps to the field as equivariant vector inputs."""
    encoder_layers: int = 3  # scratch encoder only
    encoder_cutoff: float = 0.0
    """Cutoff of the scratch encoder's graph, 0 = --cutoff, never below it, and n_basis
    scales with it.  The encoder runs once per rollout step, the field once per ODE call."""
    backbone: str = "painn"  # "painn" | "gotennet" | "mace"
    """Trainable message-passing core.  See velorean.models.backbones: fields below
    are matched to the backbone's constructor by name and ignored if it does not
    accept them, so a sweep can vary --backbone alone."""
    n_features: int = 128
    n_layers: int = 4
    cutoff: float = 6.0
    cutoff_h: float = 0.0
    """Shorter cutoff for every pair that includes a hydrogen, 0 = off.  Heavy-atom
    pairs keep --cutoff.  Needs gotennet with --cutoff-correction, whose H-pair gate
    band shrinks to cutoff_width * cutoff_h / cutoff.  See stretch_h_pairs."""
    dynamic_graph: bool = False
    """Rebuild the flow graph at the current interpolant on every field call.
    Conditioning features remain cached."""
    n_basis: int = 20
    max_z: int = 64
    """Size of the species embedding table.  It changes tensor shapes, so a
    checkpoint trained at one value cannot be rebuilt at another."""

    rich_readout: bool = False
    """Two gated equivariant output blocks with n_features // 2 hidden channels,
    SiLU activation and no extra vector normalization. Works with any backbone."""

    # ---- gotennet backbone ------------------------------------------------
    lmax: int = 2
    """Highest irrep degree carried on nodes.  1 makes it PaiNN-like, 2 is the
    published setting, and 3 is supported but slow."""
    num_heads: int = 8
    """Attention heads.  Must divide n_features."""
    attn_dropout: float = 0.0
    edge_updates: bool = True
    """Refine edge features layer to layer rather than reusing the initial ones."""
    layer_norm: str = "layer"  # "" | "layer"
    vector_norm: str = "max_min"  # "" | "rms" | "max_min"
    """Normalisation inside the gotennet backbone.

    An unknown norm type is the identity, so "" leaves the backbone
    unnormalised.  The equivariant stack then amplifies multiplicatively and
    training can diverge at initialisation.  `vector_norm` prevents this,
    `layer_norm` alone does not.
    """

    bond_embedding: bool = False
    """Mark covalently bonded edges with a learned vector (gotennet only).

    The label is fixed frame-0 topology, so it survives the distortions
    (interpolant noise, cond_noise, rollout drift) that make bond lengths
    unreliable."""

    cutoff_correction: bool = True
    """Make an edge stretched past --cutoff contribute zero.

    The graph is built from x(t) but evaluated at the interpolant, so some
    cached edges exceed the cutoff.  Without the gate, gotennet's attention still
    sends them full messages.  Ignored by the painn and mace backbones."""

    cutoff_width: float = 0.2
    """Width in angstroms of the correction's transition band.  Wider alters more
    in-range edges, while narrower steepens the gate as 1/width and
    makes the ODE stiffer."""

    # ---- mace backbone (trained from scratch, not the frozen encoder) ------
    max_ell: int = 3
    """Degree of the edge spherical harmonics in the MACE backbone."""
    correlation: int = 3
    """Body order minus one of MACE's symmetric contraction.  The ACE part, and
    the dominant cost.  2 is much cheaper and still many-body."""
    avg_num_neighbors: float = 20.0
    """MACE divides messages by this.  It should be near the mean degree of the
    neighbour list at --cutoff, which for a solvated box is far above the
    default.  Measure it with mace_backbone.estimate_avg_num_neighbors."""
    predict_velocity: bool = False
    """Also generate v(t+tau), and condition on v(t)."""

    cond_velocity_scale: float = 0.0
    """Half-width of a uniform multiplicative jitter on v(t) during training.

    alpha ~ U[1-s, 1+s] per species per system, since rollout velocities run
    cold while training sees exact ones.  Must stay below 1.  Needs
    predict_velocity."""


    use_history_cond: bool = False
    """Condition on the previous displacement x(t) - x(t-tau).

    Without it each rollout step draws an independent increment and loses MD's
    backtracking, the negative correlation between consecutive steps.  Evaluate
    with the rollout correlation factor, not val_loss: the previous displacement
    explains only a few percent of the next one."""

    # ---- flow -------------------------------------------------------------
    sigma_min: float = 0.0
    cond_noise: float = 0.0
    """Noise added to the conditioning configuration during training, in units
    of sigma_x, to counter the exposure bias that makes rollouts diverge."""

    cond_noise_min: float = 0.0
    """Above 0, each system draws its level from U[cond_noise_min, cond_noise]
    and the field reads the level as an input.  One checkpoint then covers the
    range and evaluation chooses the level (``--cond-level``).  Validation uses
    cond_noise_min.  Useful levels grow with the step length.  0 keeps one
    fixed level."""

    split_denoising: bool = False
    """Supervise propagation and positional denoising as separate equivariant
    outputs of one shared field.  Needs conditioning noise."""

    split_flow_loss: bool = False
    """Also train the combined output against the flow target.

    Requires :attr:`split_denoising`, whose loss constrains the two outputs but
    not their sum, which sampling uses.  Triples the weight on the position
    channel."""


    cond_noise_history: str = "independent"
    """Error the perturbation implies at the previous endpoint of dx_prev.

    Read only with use_history_cond.  cond_noise shifts x(t) by eps.  The
    settings differ in the assumed correlation rho_e between consecutive
    rollout errors:

      current      dx_prev += eps           rho_e = 0.5, previous endpoint exact
      independent  dx_prev += eps - eps'    rho_e = 0,   both endpoints in error

    The two perform alike.  Leaving dx_prev unperturbed passes validation but
    fails in rollout."""

    move_weight_power: float = 0.0
    """Weight each atom's training loss by |dx_prev / sigma_x|**p, mean 1 per system.

    Needs use_history_cond.  The weight reads dx_prev as the field does, so it
    depends on the input only: the optimum is unchanged, and capacity moves
    toward atoms that just moved, where a bond switch completes or is undone.
    0 weighs every atom equally, and validation never weighs."""


    # ---- execution --------------------------------------------------------
    compile_field: bool = False
    """Run the velocity field through ``torch.compile``, for training (evaluation has `--compile`).

    Roughly 2x faster training steps on recent GPUs, with less memory, but compiling
    costs about a minute per process.  Skipped with
    a notice on a device inductor cannot target."""

    tf32: bool = False
    """Let cuda matmuls use TF32 (``set_float32_matmul_precision("high")``).

    Faster on recent GPUs, mainly with --compile-field, and fine for training
    and rollouts alike.  Process-global."""

    # ---- optimisation -----------------------------------------------------
    batch_size: int = 8
    grad_accum: int = 1
    """Micro-batches accumulated into one optimiser step.

    The effective batch is batch_size * grad_accum, at constant memory.  `steps`
    counts optimiser steps, while `setup.json` records n_micro_batches, the number to
    compare runs on."""

    init_checkpoint: str = ""
    """Fine-tuning: start from this checkpoint's weights instead of a random
    initialisation.  The scaler is still fitted on this run's data, since its
    per-species tables follow the species it was fitted on.  The architecture
    flags must match the checkpoint's, or loading fails."""

    init_keep_scaler: bool = False
    """With --init-checkpoint: keep the checkpoint's scales (sigma_x, sigma_v, lag
    exponent, reference temperature) for the species both cover, so the pre-trained
    field keeps the normalisation it learned under, while species new to this run keep
    their own fit.  Under time_units "frames" the scaler counts lags in frames, so
    the checkpoint's data must share this run's frame interval.  Under "ps" both
    scalers are fitted in tau."""

    lr: float = 3e-4
    weight_decay: float = 0.0
    steps: int = 20_000
    warmup: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    eval_every: int = 500
    max_eval_batches: int = 32
    """Cap on held-out batches per validation pass.  The block is usually
    thousands of near-identical frames, and a few dozen resolve the loss."""
    resume_every: int = 10_000
    """Write ``out_dir/resume.pt`` (weights, EMA, optimiser, step, log) at the
    first validation after every this many steps.  Training on an out_dir that
    holds one continues from it on the same lr schedule (data order reseeded),
    and finishing deletes it.  Pairs with ``#SBATCH --requeue``.  0 disables."""
    seed: int = 0
    device: str = "auto"


    # ---- output -----------------------------------------------------------
    out_dir: str = "runs/dev"
    tag: str = ""

    # ---- logging ------------------------------------------------------------
    wandb: bool = False
    """Also log metrics to Weights & Biases (``--wandb``), off by default.  Requires `velorean[wandb]`."""
    wandb_project: str = "velorean"
    wandb_entity: str = ""
    """Empty uses the wandb-configured default entity."""
    wandb_run_name: str = ""
    """Empty falls back to out_dir's basename."""

    def resolved_device(self) -> str:
        import torch

        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        """Build a config from a stored dict, dropping unknown keys with a note."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            print(f"[velorean] ignoring unknown config fields: {', '.join(unknown)}")
        return cls(**{k: v for k, v in values.items() if k in known})

    @classmethod
    def load(cls, path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        for f in dataclasses.fields(cls):
            name = "--" + f.name.replace("_", "-")
            if f.type == "bool":
                parser.add_argument(name, dest=f.name, action="store_true", default=None)
                parser.add_argument(
                    "--no-" + f.name.replace("_", "-"), dest=f.name, action="store_false"
                )
            else:
                kind = {"int": int, "float": float, "str": str}.get(
                    f.type.replace(" | None", ""), str
                )
                parser.add_argument(name, dest=f.name, type=kind, default=None)
        return parser

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Config":
        known = {f.name for f in dataclasses.fields(cls)}
        overrides = {k: v for k, v in vars(args).items() if k in known and v is not None}
        return cls(**overrides)
