"""Held-out evaluation of p(x(t+tau) | x(t), v(t)).

Shape names follow the rest of ``velorean``: ``N`` atoms per system, ``B`` systems
per batch, ``M = B * N`` concatenated nodes (see
:func:`velorean.data.trajectory.collate`), ``K`` ensemble members, ``S`` rollout
steps.  Every loader here uses ``batch_size=1``, so ``B = 1`` and ``M = N``,
which lets a per-atom trajectory mask index a per-node tensor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from velorean import eval_summary, metrics, pbc, rollout_store
from velorean.config import Config
from velorean.data.trajectory import Trajectory, contiguous_split, frame_loader
from velorean.train import held_out_starts, load, load_trajectory_for, to_device
from velorean.flow.matching import FlowMatching


def _pool(values: list[torch.Tensor]) -> torch.Tensor:
    """Flatten a per-frame list of any shape into one 1-D sample -> ``[sum(numel)]``."""
    return torch.cat([v.flatten() for v in values])


def solute_solvent_masks(traj: Trajectory, device) -> dict:
    """Solute and solvent masks for per-atom means -> ``{label: [N] bool}``.

    N ... atoms in the box.  A box-wide mean hides a small solute.  An empty
    side is left out: silica is all solute.
    """
    solute_N = traj.solute.to(device).bool()
    return {label: mask_N for label, mask_N in (("solute", solute_N), ("solvent", ~solute_N))
            if mask_N.any()}


def contact_groups(traj: Trajectory, device) -> torch.Tensor:
    """``[N]`` group ids for the clash check, which skips pairs within a group.

    Molecules, or one group per atom in a :attr:`Trajectory.covalent_network`,
    whose one molecule would hide every contact.
    """
    return (torch.arange(traj.n_atoms) if traj.covalent_network else traj.molecules).to(device)


def _per_step_displacement(pos_S_N_3, cell_3_3) -> torch.Tensor:
    """Minimum-imaged displacement between consecutive frames -> ``[S - 1, N, 3]``.

    S ... frames, N ... atoms.  Positions are wrapped into the box, so a raw
    coordinate difference across a box face reads as a box length.
    """
    return pbc.min_image(pos_S_N_3[1:] - pos_S_N_3[:-1], cell_3_3)


def _reference_window(start: int, n_steps: int, eval_lag: int, n_frames: int) -> slice | None:
    """A complete reference future, including the conditioning frame."""
    if start + eval_lag * n_steps >= n_frames:
        return None
    return slice(start, start + eval_lag * (n_steps + 1), eval_lag)


def _rollout_starts(val_starts, n_steps, eval_lag, n_frames, n_chains):
    """Spread starts over the eligible validation block, never beyond its end."""
    starts_C = np.asarray(val_starts)
    starts_C = starts_C[starts_C + n_steps * eval_lag < n_frames]
    if n_chains < 1 or len(starts_C) < n_chains:
        raise ValueError(f"need {n_chains} complete reference futures, but only {len(starts_C)} starts are available")
    return starts_C[np.linspace(0, len(starts_C) - 1, n_chains).astype(int)]


def _mean_over_chains(curves_C_S: list[list[float]]) -> list[float]:
    """Average per-chain curves step by step -> ``[max S]``.

    C ... chains, S ... steps.  Each step averages only the chains that reached it.
    """
    padded_C_S = np.full((len(curves_C_S), max(len(c) for c in curves_C_S)), np.nan)
    for i, curve_S in enumerate(curves_C_S):
        padded_C_S[i, :len(curve_S)] = curve_S
    return np.nanmean(padded_C_S, axis=0).tolist()


def _displacement_over_chains(pos_C_S_N_3, cell_3_3, sigma_N, subsets, step_ps, mass_N=None) -> dict:
    """Chain-averaged MSD and step size per atom subset -> ``{label: {name: [S - 1]}}``.

    C ... chains, S ... frames per chain, frame 0 the origin, N ... atoms.
    MSD is in A^2 and step dispersion in units of the data's step, so 1.0 is correct.

    ``diffusion_per_chain`` and ``correlation_factor_per_chain`` are per chain,
    to keep the spread.  Diffusion is fitted up to ``n_steps_all``, the length
    every chain reached.
    """
    steps_C_S_N_3 = [_per_step_displacement(pos_S_N_3, cell_3_3) for pos_S_N_3 in pos_C_S_N_3]
    drift_C_S_3 = []
    if mass_N is not None:
        corrected = [metrics.remove_com(steps_S_N_3, mass_N) for steps_S_N_3 in steps_C_S_N_3]
        steps_C_S_N_3 = [steps_S_N_3 for steps_S_N_3, _ in corrected]
        drift_C_S_3 = [com_S_3.cumsum(0).tolist() for _, com_S_3 in corrected]
    per_chain = [{label: steps_S_N_3[:, mask_N] for label, mask_N in subsets.items()}
                 for steps_S_N_3 in steps_C_S_N_3]
    end = min(len(p_S_N_3) for p_S_N_3 in pos_C_S_N_3) - 1
    out = {
        label: {
            "msd": _mean_over_chains([metrics.msd(c[label]).tolist() for c in per_chain]),
            "step_dispersion": _mean_over_chains(
                [metrics.step_dispersion(c[label], sigma_N[subsets[label]]).tolist()
                 for c in per_chain]
            ),
            "diffusion_per_chain": [
                eval_summary.diffusion(metrics.msd(c[label]).tolist()[:end], step_ps)
                for c in per_chain
            ],
            "correlation_factor_per_chain": [
                metrics.correlation_factor(c[label]) for c in per_chain
            ],
        }
        for label in subsets
    }
    out["n_steps_all"] = end
    if mass_N is not None:
        out["com_displacement_per_chain"] = drift_C_S_3
    return out


def _velocity_over_chains(vel_C_S_N_3, pos_C_S_N_3, cell_3_3, sigma_N_C, mass_N, subsets,
                          max_lag=25) -> dict:
    """Velocity memory per atom subset -> ``{label: {name: ...}}``.

    C ... chains, S ... frames per chain, N ... atoms.  Both tracks start at
    the conditioning frame, so velocity ``s`` precedes displacement ``s``.
    Centre-of-mass momentum is removed first (the reference has none), and each
    channel is divided by its per-species scale so fast H does not dominate O.
    """
    steps_C_S_N_3 = [metrics.remove_com(_per_step_displacement(pos_S_N_3, cell_3_3), mass_N)[0]
                     for pos_S_N_3 in pos_C_S_N_3]
    momentum_C = [metrics.remove_com(v_S_N_3, mass_N) for v_S_N_3 in vel_C_S_N_3]
    vel_C_S_N_3 = [v_S_N_3 for v_S_N_3, _ in momentum_C]
    # Mass-weighted mean velocity in A/ps before removal, zero in the reference.
    out = {"com_velocity_per_chain": [float(com_S_3.norm(dim=-1).mean())
                                      for _, com_S_3 in momentum_C]}
    for label, mask_N in subsets.items():
        sigma_Nk_C = sigma_N_C[mask_N]  # [Nk, C]
        v_C_S_Nk_3 = [v_S_N_3[:, mask_N] / sigma_Nk_C[None, :, 1, None] for v_S_N_3 in vel_C_S_N_3]
        out[label] = {
            "vacf": _mean_over_chains(
                [metrics.velocity_autocorrelation(v_S_Nk_3, max_lag) for v_S_Nk_3 in v_C_S_Nk_3]
            ),
            "step_correlation_per_chain": [
                metrics.velocity_step_correlation(
                    v_S_Nk_3[:-1], s_S_N_3[:, mask_N] / sigma_Nk_C[None, :, 0, None])
                for v_S_Nk_3, s_S_N_3 in zip(v_C_S_Nk_3, steps_C_S_N_3)
            ],
        }
    return out


@torch.inference_mode()
def evaluate(
    model: FlowMatching,
    cfg: Config,
    traj: Trajectory,
    val_starts,
    n_samples: int = 16,
    n_frames: int = 32,
    ode_steps: int = 50,
    method: str = "heun",
) -> dict:
    """Score the model and the reference baselines on held-out frames.

    Potential energy is left to the rollout, whose first-step
    ``rollout.energy_drift_sigma_at1`` carries the same information.

    Args:
        n_samples: ensemble size per conditioning frame.
        n_frames: held-out conditioning frames to score.
    """
    device = next(model.parameters()).device
    tau_ps = cfg.eval_lag * traj.dt
    all_N = torch.ones(traj.n_atoms, dtype=torch.bool, device=device)  # every species

    loader = frame_loader(traj, cfg.eval_lag, cfg.eval_lag, val_starts, n_frames,
                          history=model.field.use_history_cond)

    scores: dict[str, list] = {}       # metric name -> one float per frame
    pooled_model, pooled_truth = [], []  # per frame: [K, M] and [M] norms
    calib = []                         # per frame: dict of scalars
    rdf_model, rdf_reference = [], []  # per frame: [n_bins] each

    for batch in loader:
        batch = to_device(batch, traj, device)
        truth_M_3 = batch["dx"]  # [M, 3] displacement over the lag, in Angstrom

        # Wrapped positions at t + tau, converted to displacements below.
        x_next_K_M_3, _ = model.sample(  # [K, M, 3]
            batch, n_steps=ode_steps, n_samples=n_samples, method=method)
        cell_B_3_3, node_batch_M = batch["cell"], batch["batch"]  # [B, 3, 3], [M]
        samples_K_M_3 = torch.stack(
            [pbc.min_image(x_M_3 - batch["x0"], cell_B_3_3, node_batch_M) for x_M_3 in x_next_K_M_3]  # each [M, 3]
        )  # [K, M, 3]

        predictions = {"model": samples_K_M_3}  # name -> [K, M, 3]
        sigma_x_M = model.scaler.sigma(batch["z"], model.step_length(batch), batch["temperature"])[:, 0]
        predictions.update(metrics.baseline_predictions(batch, sigma_x_M, tau_ps, n_samples))

        for name, pred in predictions.items():
            es = metrics.energy_score(pred, truth_M_3)   # [K, M, 3] x [M, 3] -> [M]
            scores.setdefault(f"energy_score/{name}", []).append(float(es.mean()))

        calib.append(metrics.calibration(samples_K_M_3, truth_M_3))
        pooled_model.append(samples_K_M_3.norm(dim=-1))  # [K, M] displacement magnitudes
        pooled_truth.append(truth_M_3.norm(dim=-1))    # [M]

        # g(r) of sample 0 against the frame it predicts.
        frame = int(batch["frame"][0]) + cfg.eval_lag  # scalar trajectory frame index
        rdf_model.append(metrics.rdf(x_next_K_M_3[0], cell_B_3_3[0], all_N, all_N)[1])
        rdf_reference.append(metrics.rdf(
            traj.pos[frame].to(device), traj.cell_at(frame).to(device), all_N, all_N)[1])

    out ={k: float(np.mean(v)) for k, v in scores.items()}
    out["calibration_z_std"] = float(np.mean(calib))
    out["w1_displacement_norm"] = metrics.wasserstein1(_pool(pooled_model), _pool(pooled_truth))
    out["tau_ps"] = tau_ps
    out["n_samples"] = n_samples
    out["n_frames"] = len(calib)
    # g(r) is averaged over frames before differencing, so single-frame noise cancels.
    out["rdf_l1"] = float(
        (torch.stack(rdf_model).mean(0) - torch.stack(rdf_reference).mean(0)).abs().mean())
    return out


#: Rollout steps excluded from the steady-state step size: step 1 conditions on
#: an MD frame, step 2 is a transition, and from step 3 the value is flat.
TRANSIENT_STEPS = 2


def _step_dispersion_summary(per_chain: list[list[float]]) -> dict:
    """Steady-state step size across chains. ``sem`` is over chain means, since steps within a chain are autocorrelated."""
    steady = [float(np.mean(p[TRANSIENT_STEPS:])) for p in per_chain if len(p) > TRANSIENT_STEPS + 2]
    if not steady:
        return {"steady": float("nan"), "sem": float("nan"), "n": 0}
    n = len(steady)
    return {
        "steady": float(np.mean(steady)),
        "sem": float(np.std(steady, ddof=1) / n**0.5) if n > 1 else float("nan"),
        "n": n,
        "per_chain": steady,
    }


def _chain_statistics(model, cfg, traj, val_starts, n_steps, ode_steps, n_chains,
                      method: str = "heun"):
    """Roll out from ``n_chains`` start frames -> per-chain rare-event stats.

    Step dispersion, internal-coordinate temperatures and closest approach are
    noisy in one chain, so they are estimated over several.

    Energy metrics need a MACE call per frame and stay on chain 0.  Each chain
    is returned with its start batch, and `rollout_report` scores chain 0 and
    stores all of them.
    """
    device = next(model.parameters()).device
    starts = np.asarray(val_starts)
    selected_C = _rollout_starts(starts, n_steps, cfg.eval_lag, traj.n_frames, n_chains)
    groups = contact_groups(traj, device)  # [N]
    lag_N = torch.full((traj.n_atoms,), float(cfg.eval_lag), device=device)  # [N]
    step_N = model.step_length({"lag": lag_N, "tau_ps": lag_N * traj.dt})  # [N] as the scaler counts it
    # Chain 0's first-step scale.  A quench's changes along the ramp, but model
    # and reference share it.
    first = int(selected_C[0])
    temperature_N_2 = traj.temperature_at([first, first + cfg.eval_lag]).to(device).expand(traj.n_atoms, 2)
    sigma_N_C = model.scaler.sigma(traj.z.to(device), step_N, temperature_N_2)  # [N, C]
    sigma_N = sigma_N_C[:, 0]  # [N] position channel
    cell_3_3 = traj.cell_at(int(selected_C[0])).to(device)

    out: dict[str, list] = {k: [] for k in (
        "start_frame", "steps_survived", "min_pair_distance", "collision_events",
        "correction",
    )}
    dispersion: list[list[float]] = []
    closest: list[float] = []  # every chain's per-step minimum, pooled for a quantile
    geometry_C_S_M_3: list[torch.Tensor] = []  # ragged: a diverged chain is shorter
    geometry_start_C: list[int] = []  # start frame of each chain that produced geometry
    # Only with predict_velocity, prefixed by v(t) to line up with the positions.
    velocity_C_S_M_3: list[torch.Tensor] = []
    drawn_C = []  # (batch, chain) per start, returned for `rollout_report` to store
    for start in selected_C:
        loader = frame_loader(traj, cfg.eval_lag, cfg.eval_lag, np.array([start]),
                              history=model.field.use_history_cond)
        batch = to_device(next(iter(loader)), traj, device)
        # Per-step correction record. The saved velocities are post-correction,
        # so under enforce_com their momentum is zero.
        correction_S: list[dict] = []
        # The MD's thermostat targets, so a quench chain cools with its reference.
        target_S1 = traj.temperature_at(int(start) + cfg.eval_lag * np.arange(n_steps + 1)).to(device)
        chain = model.rollout(batch, n_steps_out=n_steps, n_ode_steps=ode_steps,
                              method=method, record=correction_S,
                              temperature_S_2=torch.stack([target_S1[:-1], target_S1[1:]], -1))
        out["correction"].append(correction_S)
        drawn_C.append((batch, chain))
        out["start_frame"].append(int(batch["frame"][0]))
        out["steps_survived"].append(len(chain))
        if not chain:  # diverged before producing anything, so nothing else is defined
            out["min_pair_distance"].append(-1)
            dispersion.append([])
            continue
        pos_S_M_3 = torch.stack([x for x, _ in chain])  # [S, M, 3]
        geometry_C_S_M_3.append(pos_S_M_3)
        geometry_start_C.append(int(batch["frame"][0]))
        if chain[0][1] is not None:
            velocity_C_S_M_3.append(
                torch.stack([batch["v0"], *(v for _, v in chain)]))  # [S + 1, M, 3]
        # Per-step displacement from x0, so the first step out of an MD frame
        # is included (see TRANSIENT_STEPS).
        previous, steps, mpd_S = batch["x0"], [], []
        for step, (x_M_3, _) in enumerate(chain, 1):
            minimum, events = metrics.contact_events(x_M_3, previous, cell_3_3, groups)
            mpd_S.append(minimum)
            out["collision_events"].extend(
                dict(event, start_frame=int(start), step=step,
                     outside_conditioning_cutoff=event["previous_distance_A"] >= cfg.cutoff)
                for event in events)
            steps.append(pbc.min_image(x_M_3 - previous, batch["cell"], batch["batch"]))
            previous = x_M_3
        out["min_pair_distance"].append(min(mpd_S))
        closest.extend(mpd_S)
        dispersion.append(metrics.step_dispersion(torch.stack(steps), sigma_N).tolist())

    # Reads the frame-0 bond topology, which a network whose bonds switch does
    # not keep.
    if geometry_C_S_M_3 and not traj.covalent_network:
        want = 2 * sum(len(g) for g in geometry_C_S_M_3)
        frame_R = starts[np.linspace(0, len(starts) - 1, min(want, len(starts))).astype(int)]
        out["internal"] = metrics.internal_coordinate_report(
            torch.cat(geometry_C_S_M_3), traj.pos[frame_R].to(device),
            traj.z, cell_3_3, solute_N=traj.solute, temperature=traj.mean_temperature(frame_R),
        )

    if geometry_C_S_M_3:
        subsets =solute_solvent_masks(traj, device)
        windows_C = [
            w for s in geometry_start_C
            if (w := _reference_window(s, n_steps, cfg.eval_lag, traj.n_frames)) is not None
        ]
        reference_C_S_N_3 = [traj.pos[w].to(device) for w in windows_C]
        model_C_S_N_3 = [torch.cat((traj.pos[s:s + 1].to(device), pos_S_N_3))
                         for s, pos_S_N_3 in zip(geometry_start_C, geometry_C_S_M_3)]
        mass_N = traj.mass.to(device)
        for key, masses_N in (("displacement", None), ("displacement_com_removed", mass_N)):
            out[key] = {"n_chains": len(model_C_S_N_3), "n_windows": len(reference_C_S_N_3),
                        "step_ps": traj.dt * cfg.eval_lag}
            for side, pos_C_S_N_3 in (("model", model_C_S_N_3), ("reference", reference_C_S_N_3)):
                if pos_C_S_N_3:
                    out[key][side] = _displacement_over_chains(
                        pos_C_S_N_3, cell_3_3, sigma_N, subsets, traj.dt * cfg.eval_lag, masses_N)
        # Removes the solute's own translation, not the box's: a slab may recoil
        # against the water.
        solute_N = subsets["solute"]
        if solute_N.any():
            out["solute_vibration_rms_A"] = {
                side: [metrics.vibration_rms(pos_S_N_3[:, solute_N], cell_3_3, mass_N[solute_N])
                       for pos_S_N_3 in pos_C_S_N_3]
                for side, pos_C_S_N_3 in (("model", model_C_S_N_3), ("reference", reference_C_S_N_3))}
        # Velocity memory, which a correct Maxwell-Boltzmann histogram does not show.
        if velocity_C_S_M_3:
            out["velocity"] = {"model": _velocity_over_chains(
                velocity_C_S_M_3, model_C_S_N_3, cell_3_3, sigma_N_C, mass_N, subsets)}
            # Per species: the overall value hides the spread.
            out["kinetic_temperature_per_species"] = {
                side: [metrics.kinetic_temperature_per_species(v_S_N_3, mass_N, traj.z.to(device))
                       for v_S_N_3 in tracks]
                for side, tracks in (("model", velocity_C_S_M_3),
                                     ("reference", [traj.vel[w].to(device) for w in windows_C]
                                      if windows_C and traj.has_velocities else []))}
            if windows_C and traj.has_velocities:
                out["velocity"]["reference"] = _velocity_over_chains(
                    [traj.vel[w].to(device) for w in windows_C],
                    reference_C_S_N_3, cell_3_3, sigma_N_C, mass_N, subsets)
        if reference_C_S_N_3:
            reference_mpd = [metrics.min_pair_distance(pos_N_3, cell_3_3, groups=groups)
                             for pos_S_N_3 in reference_C_S_N_3 for pos_N_3 in pos_S_N_3[1:]]
            out["min_pair_distance_reference_window"] = min(reference_mpd)
            out["min_pair_distance_reference_q05"] = float(np.percentile(reference_mpd, 5))

    out["step_dispersion"] = dispersion
    out["step_dispersion_summary"] = _step_dispersion_summary(dispersion)
    out["n_chains"] = len(selected_C)
    # A minimum over all chains and steps is an extreme statistic, so prefer q05
    out["min_pair_distance_worst"] = min(out["min_pair_distance"])
    out["min_pair_distance_q05"] = float(np.percentile(closest, 5)) if closest else float("nan")
    out["collision_frame_count"] = len({(event["start_frame"], event["step"]) for event in out["collision_events"]})
    out["collision_pair_count"] = len(out["collision_events"])
    return out, drawn_C


def _steps(batch, chain_S_2_M_3) -> torch.Tensor:
    """``[S, M, 3]`` minimum-image displacement of every chain step, the first from ``x0``."""
    previous, raw = batch["x0"], []  # [M, 3], and raw becomes S x [M, 3]
    for x, _ in chain_S_2_M_3:
        raw.append(pbc.min_image(x - previous, batch["cell"], batch["batch"]))  # [M, 3]
        previous = x
    return torch.stack(raw)


def rollout_report(model: FlowMatching, cfg, traj, val_starts, n_steps=10, ode_steps=25,
                   energy_fn=None, n_reference: int = 8, n_chains: int = 1,
                   save_to=None, checkpoint: str = "", method: str = "heun",
                   all_chain_energies: bool = False) -> dict:
    """Roll out the model and score failures that develop over many steps.

    The main metric is ``energy_drift_sigma``: the generated potential energy's
    deviation from the reference, in reference thermal sigmas.  Divergence is
    recorded in ``steps_survived``, not raised.

    Args:
        n_chains: start frames to roll out from (:func:`_chain_statistics`).
            Everything outside ``chains`` describes chain 0.
        save_to: path for chain 0's geometry, while chain c > 0 goes to
            ``chains/<name>_chain<c>.npz`` beside it (:mod:`velorean.rollout_store`).
        checkpoint: :func:`velorean.rollout_store.fingerprint` of the weights,
            stored with the chain.
        all_chain_energies: also score every chain before coordinate quantization.
            Requires energy_fn.  Chain 0 reuses its already computed energies.
    """
    if all_chain_energies and energy_fn is None:
        raise ValueError("all_chain_energies requires an energy critic")
    device = next(model.parameters()).device
    first_start_C = _rollout_starts(val_starts, n_steps, cfg.eval_lag, traj.n_frames, n_chains)[:1]
    loader = frame_loader(traj, cfg.eval_lag, cfg.eval_lag, first_start_C,
                          history=model.field.use_history_cond)
    batch = to_device(next(iter(loader)), traj, device)
    cell, mass = batch["cell"], traj.mass.to(device)  # [B, 3, 3] with B = 1, [N]
    start = int(batch["frame"][0])
    report = {"steps_requested": n_steps}

    # Every per-step series below describes chain 0.
    # rollout_S_2_M_3: S <= n_steps entries of (x [M, 3], v [M, 3] | None),
    # with S < n_steps when chain 0 diverged.
    report["chains"], drawn_C = _chain_statistics(
        model, cfg, traj, val_starts, n_steps, ode_steps, n_chains, method=method,
    )
    rollout_S_2_M_3 = drawn_C[0][1]
    report["steps_survived"] = len(rollout_S_2_M_3)
    if not rollout_S_2_M_3:
        return report

    steps_S_M_3 = _steps(batch, rollout_S_2_M_3)  # [S, M, 3]

    # As many reference lags as the rollout produced
    frames_Ss = start + torch.arange(0, len(rollout_S_2_M_3) + 1) * cfg.eval_lag  # [S + 1] frame indices
    frames_Ss = frames_Ss[frames_Ss < traj.n_frames]  # [<= S + 1]

    # [len(frames) - 1, N, 3], one per-step displacement per lag
    reference = traj.displacement(frames_Ss[:-1], frames_Ss[1:]).to(device)

    # [S, M, 3] -> [S]. The reference is one shorter if the trajectory runs out.
    report["msd_model"] = metrics.msd(steps_S_M_3).tolist()
    report["msd_reference"] = metrics.msd(reference).tolist()

    # Per subset: step size alone cannot tell a vibrating solute from a drifting one.
    def cf(d, subset):
        return float(np.mean(d[subset]["correlation_factor_per_chain"])) if d else float("nan")

    displacement = report["chains"]["displacement"]
    for subset in solute_solvent_masks(traj, device):
        suffix = "" if subset == "solvent" else f"_{subset}"
        report[f"correlation_factor{suffix}"] = cf(displacement["model"], subset)
        report[f"correlation_factor{suffix}_reference"] = cf(displacement.get("reference"), subset)

    groups = contact_groups(traj, device)  # [N], as in _chain_statistics
    report["min_pair_distance_reference"] = metrics.min_pair_distance(  # scalar
        batch["x0"], cell[0], groups=groups
    )
    # Same pooled statistic over every selected reference window, not chain 0 alone.
    for key in ("min_pair_distance_reference_window", "min_pair_distance_reference_q05"):
        report[key] = report["chains"][key]
    if rollout_S_2_M_3[0][1] is not None:
        # S floats, from v [M, 3] against mass [N].
        report["kinetic_temperature"] = [metrics.kinetic_temperature(v, mass) for _, v in rollout_S_2_M_3]
        # Thermostat target at each generated velocity, which follows a quench's ramp.
        frames_S = start + cfg.eval_lag * np.arange(1, len(rollout_S_2_M_3) + 1)
        report["reference_temperature"] = traj.mean_temperature(frames_S)
        if traj.variable_temperature:
            report["target_temperature"] = traj.temperature_at(frames_S).tolist()

    if energy_fn is not None:
        report = potential_energy_metrics(
            report, energy_fn, cfg, traj, start, rollout_S_2_M_3, frames_Ss[1:], n_steps, n_reference, cell, device
        )
        if all_chain_energies:
            report["potential_energy_chains"] = chain_potential_energies(
                energy_fn, traj.z, drawn_C, report["potential_energy"])

    if save_to is not None:
        # Chain 0 at save_to, the others in chains/ beside it.
        save_to = Path(save_to)
        for c, (batch_c, chain_c) in enumerate(drawn_C):
            if not chain_c:  # diverged before its first step
                continue
            path = rollout_store.save(
                save_to if c == 0 else save_to.parent / "chains" / f"{save_to.stem}_chain{c}{save_to.suffix}",
                x0=batch_c["x0"],  # [M, 3]
                cum=torch.cumsum(_steps(batch_c, chain_c), dim=0),  # [S, M, 3]
                cell=batch_c["cell"][0],  # [3, 3]
                # [S, M, 3] or None
                vel=torch.stack([v for _, v in chain_c]) if chain_c[0][1] is not None else None,
                meta=rollout_store.describe(
                    cfg, traj, start=int(batch_c["frame"][0]), ode_steps=ode_steps, n_steps=n_steps,
                    survived=len(chain_c), checkpoint=checkpoint,
                ) | {"split_denoising": model.field.split_denoising,
                     "cond_level": model.cond_level if model.field.cond_level_input else None,
                     # Otherwise only the filename identifies the correction.
                     "enforce_com": model.enforce_com},
            )
            print(f"[velorean] stored rollout chain {c} in {path}", flush=True)

    return report


def chain_potential_energies(energy_fn, z, drawn_C, first_energies):
    """All generated states, without rounding the coordinates for rollout storage."""
    return [
        {"chain": c, "start_frame": int(batch["frame"][0]),
         "energy_eV": list(first_energies) if c == 0 else [
             float(energy_fn(x, z, batch["cell"][0])) for x, _ in chain]}
        for c, (batch, chain) in enumerate(drawn_C)
    ]


def potential_energy_metrics(report, energy_fn, cfg, traj: Trajectory, start, rollout_S_2_M_3, frames_Ss, n_steps, n_reference, cell, device):
    # [n_reference] reference frames over the rollout's time window.
    ref_frames = np.linspace(start, min(start + n_steps * cfg.eval_lag, traj.n_frames - 1), n_reference).astype(int)
    report.update(metrics.energy_drift(
        energy_fn, [x for x, _ in rollout_S_2_M_3], cell[0], traj, ref_frames, device
    ))

    # `frames_Ss` stops at the trajectory's end. The model series is truncated
    # to match, so its drifted tail is not compared with a shorter reference.
    model_pos_S_N_3 = torch.stack([x for x, _ in rollout_S_2_M_3])[:len(frames_Ss)]  # [S, M, 3]
    report["energy_distribution_frames"] = len(frames_Ss)
    if len(frames_Ss) < len(rollout_S_2_M_3):
        print(
            f"[velorean] only {len(frames_Ss)} of {len(rollout_S_2_M_3)} rollout steps have a "
            f"reference frame, since the trajectory ends {traj.n_frames - 1} frames in. Scoring the "
            f"energy distribution on those. Longest rollout this split supports: "
            f"{(traj.n_frames - 1 - start) // cfg.eval_lag} steps.",
            flush=True,
        )
    report["energy_distribution"] = metrics.energy_distribution_divergence(
        energy_fn, model_pos_S_N_3, frames_Ss, cell[0], traj, device
    )

    # Scalars to sort sweeps on, instead of the S-long series.
    drift = report["energy_drift_sigma"]  # S floats
    for at in (1, 20, 50, 100, 200, 300):
        if len(drift) >= at:
            report[f"energy_drift_sigma_at{at}"] = drift[at - 1]

    return report


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        else:
            out[key] = v
    return out


def log_to_wandb(report: dict, cfg: Config, run_dir: Path, tag: str = "") -> None:
    """Push a scored report to wandb, resuming the training run if one exists.

    Scalars go to the run summary, series to :func:`velorean.eval_summary.wandb_charts`.
    ``tag`` namespaces the charts so several eval lags coexist.
    """
    import wandb

    run_id_file = run_dir / "wandb_run_id.txt"
    kwargs = {"project": cfg.wandb_project, "entity": cfg.wandb_entity or None}
    if run_id_file.exists():
        kwargs.update(id=run_id_file.read_text().strip(), resume="allow")
    else:
        kwargs.update(name=cfg.wandb_run_name or run_dir.name)
    wandb_run = wandb.init(**kwargs)
    scalars = _flatten(report)
    wandb_run.summary.update({f"eval_{tag}/{key}": value for key, value in scalars.items()} if tag else scalars)
    charts = eval_summary.wandb_charts(report, prefix=f"eval_{tag}" if tag else "eval")
    if charts:
        wandb_run.log(charts)
    wandb_run.finish()


def run(run_dir: str, checkpoint: str = "best.pt", energy_fn=None, rollout_steps: int = 0,
        ode_steps: int = 50, rollout_chains: int = 1, traj_path: str | None = None,
        log_wandb: bool = False, method: str = "heun", tag: str = "",
        eval_lag: int | None = None, seed: int = 0,
        cond_level: float | None = None, enforce_com: bool = False,
        compile_field: bool = False, repair_level: float | None = None, tf32: bool = False,
        all_chain_energies: bool = False, **kwargs):
    """Score a finished run.

    Args:
        traj_path: override for the config's trajectory (an absolute path on
            the training machine).
        ode_steps: ODE steps for both the single-step evaluation and the rollout.
        rollout_chains: independent chains for the rare-event statistics,
            typically 8.
        all_chain_energies: record potential energies for all rollout chains at
            their generated coordinates, before rollout-storage quantization.
        method: ODE integrator, "heun" (2 field evaluations per step), "euler"
            or "dpm2m" (1, see ``FlowMatching._dpm2m``).
        cond_level: conditioning-noise level the field is told, for a model
            trained with ``cond_noise_min``. None keeps cond_noise_min.
        repair_level: level told to the split-denoising channel instead of
            ``cond_level`` (see ``FlowMatching.combined_velocity``), which doubles the
            field calls.
        tf32: let cuda matmuls use TF32, as training does (``Config.tf32``).
        tag: output filename suffix (``eval_<tag>.json``, ``rollout_<tag>.npz``).
            An empty tag writes ``eval.json`` / ``rollout.npz``.
        seed: seed for the evaluation draws, set after loading so fields of
            different widths share sampling noise.
        log_wandb: also push the report to wandb, which requires `velorean[wandb]`.
        compile_field: run the velocity field through ``torch.compile``.  It is not a
            ``Config`` field, so no checkpoint records it.
    """
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.json")
    if traj_path is not None:
        cfg.traj_path = traj_path
    if eval_lag is not None:
        cfg.eval_lag = eval_lag
    traj = load_trajectory_for(cfg, traj_path)
    # val_starts: [n_val] usable start-frame indices in the held-out block, or
    # anywhere in a run the model held out whole.
    val_starts = (held_out_starts(cfg, traj) if cfg.val_traj_path
                  else contiguous_split(traj.n_frames, cfg.eval_lag, cfg.val_fraction)[1])
    if rollout_steps:
        _rollout_starts(val_starts, rollout_steps, cfg.eval_lag, traj.n_frames, rollout_chains)

    model, cfg = load(run_dir / checkpoint, traj, cfg.resolved_device())
    if eval_lag is not None:
        cfg.eval_lag = eval_lag  # `load` restores the training config, so re-apply
        if not cfg.min_lag <= eval_lag <= cfg.max_lag:
            print(f"[velorean] eval_lag {eval_lag} is outside the trained range "
                  f"[{cfg.min_lag}, {cfg.max_lag}]: the scaler extrapolates its power "
                  f"law and the lag embedding is out of distribution.", flush=True)
    if cond_level is not None:
        if not model.field.cond_level_input:
            raise ValueError("--cond-level needs a model trained with --cond-noise-min")
        model.cond_level = cond_level
    model.enforce_com = enforce_com
    if repair_level is not None:
        if not (model.field.split_denoising and model.field.cond_level_input):
            raise ValueError("--repair-level needs split denoising and a model trained with --cond-noise-min")
        model.repair_level = repair_level
    if tf32:
        torch.set_float32_matmul_precision("high")
    if compile_field:
        # Several times faster rollouts on recent GPUs.  `dynamic=True` because
        # --dynamic-graph changes E every call.  Off by default: the 25-60 s
        # compile only pays off in a rollout.  Skipped on MPS, which inductor
        # lacks.  CPU works because no backward runs here.
        device_type = next(model.parameters()).device.type
        if device_type in ("cuda", "cpu"):
            # Encoder first, while `field` is not yet wrapped (see velorean.train).
            model.field.encoder = torch.compile(model.field.encoder, dynamic=True)
            model.field = torch.compile(model.field, dynamic=True)
            print("[velorean] compiled the velocity field (dynamic=True). The first "
                  "ODE step carries the compile, typically 25-60 s", flush=True)
        else:
            compile_field = False
            print(f"[velorean] --compile ignored on device '{device_type}': inductor "
                  "supports cuda and cpu only here. Running eager, with unchanged results.",
                  flush=True)
    # Seeds the CPU and CUDA generators, and NumPy for future evaluation-side sampling.
    torch.manual_seed(seed)
    np.random.seed(seed)
    suffix = f"_{tag}" if tag else ""
    report = evaluate(model, cfg, traj, val_starts, ode_steps=ode_steps,
                      method=method, **kwargs)
    # The solver is recorded nowhere else.
    report["ode_steps"] = ode_steps
    report["ode_method"] = method
    report["split_denoising"] = model.field.split_denoising
    report["dynamic_graph"] = model.field.dynamic_graph
    report["cutoff_correction"] = cfg.cutoff_correction
    report["cond_level"] = model.cond_level if model.field.cond_level_input else None
    report["repair_level"] = repair_level
    report["tf32"] = tf32
    report["enforce_com"] = model.enforce_com
    report["compiled_field"] = compile_field
    report["eval_seed"] = seed
    report["all_chain_energies"] = all_chain_energies
    report["eval_lag"] = cfg.eval_lag
    report["train_lag_range"] = [cfg.min_lag, cfg.max_lag]
    # Thermostat temperature, the reference for every t_eff.  For a quench it
    # is the mean target over the scored block.
    report["reference_temperature"] = traj.mean_temperature(val_starts)
    if rollout_steps:
        # One-step ensemble size must not change the rollout's sampling noise.
        report["rollout_seed"] = seed + 1
        torch.manual_seed(seed + 1)
        np.random.seed(seed + 1)
        report["rollout"] = rollout_report(
            model, cfg, traj, val_starts, n_steps=rollout_steps,
            ode_steps=ode_steps, energy_fn=energy_fn, n_chains=rollout_chains,
            method=method,
            save_to=run_dir / (Path(rollout_store.FILENAME).stem + suffix
                               + Path(rollout_store.FILENAME).suffix),
            checkpoint=rollout_store.fingerprint(run_dir / checkpoint),
            all_chain_energies=all_chain_energies,
        )
    # Summary numbers for comparing runs.
    report["summary"] = eval_summary.summary(report)
    (run_dir / f"eval{suffix}.json").write_text(json.dumps(report, indent=2))
    if log_wandb:
        log_to_wandb(report, cfg, run_dir, tag=tag)
    return report
