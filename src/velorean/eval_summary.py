"""Reduce an evaluation report to the numbers that rank a run, and chart them.

Keeps the internal-coordinate temperature error, step size and diffusion,
each split into solute and solvent.  Works on an existing report, without
geometry.

Rows of ``internal`` are labelled like ``"C-O (solute)"``, and the group is read
from the suffix.
"""

from __future__ import annotations

import numpy as np

#: Rollout steps left out of the steady-state step size, as :data:`velorean.evaluate.TRANSIENT_STEPS`.
TRANSIENT_STEPS = 2

GROUPS = ("solute", "solvent")


def _group_of(label: str) -> str:
    """Group of a row label -> ``"solute"`` or ``"solvent"``."""
    return "solute" if "(solute)" in label else "solvent"


def temperature_rows(internal: dict, reference_k: float = 300.0) -> list[dict]:
    """One row per internal coordinate -> its temperature and the gap to the reference.

    ``t_eff`` is an equipartition temperature from the coordinate's spread,
    normalised by the reference's, so the reference sits at the thermostat
    temperature.  ``w1_ratio`` also sees a shifted mean, which ``t_eff`` misses.
    A ratio near 1 is indistinguishable at this sample size.  ``deviation_reference`` is
    the reference against itself, the noise level for ``deviation``.
    """
    rows = []
    for label, row in sorted(internal.items(), key=lambda kv: (_group_of(kv[0]), kv[0])):
        group = _group_of(label)
        floor = row.get("w1_floor") or float("nan")
        rows.append({
            "coordinate": label,
            "group": group,
            "t_eff": row["t_eff"],
            "deviation": row["t_eff"] - reference_k,
            # NaN when the report lacks it, since 0 would claim zero reference deviation.
            "deviation_reference": abs(row["t_eff_reference"] - reference_k)
            if "t_eff_reference" in row else float("nan"),
            "iqr_model": row.get("iqr_model", float("nan")),
            "iqr_reference": row.get("iqr_reference", float("nan")),
            "w1_ratio": row["w1"] / floor,
        })
    return rows


def temperature_summary(internal: dict, reference_k: float = 300.0) -> dict:
    """Mean temperature error of each group -> ``{"solute_mae": K, ...}``.

    ``mae`` of ``|t_eff - reference|`` is the ranking number, since the signed
    ``bias`` can hide opposite errors (one coordinate cold, another hot).  Each
    coordinate type weighs equally, not each bond instance.
    """
    rows = temperature_rows(internal, reference_k)
    out = {}
    for group in GROUPS:
        in_group = [r for r in rows if r["group"] == group]
        if not in_group:
            continue
        deviations = [r["deviation"] for r in in_group]
        out[f"{group}_mae"] = float(np.mean(np.abs(deviations)))
        out[f"{group}_bias"] = float(np.mean(deviations))
        out[f"{group}_worst"] = float(max(deviations, key=abs))
        # Same average with both samples from the reference: the `mae` a
        # perfect model would show at this sample size.
        out[f"{group}_mae_reference"] = float(
            np.mean([r["deviation_reference"] for r in in_group]))
        out[f"{group}_n_coordinates"] = len(deviations)
    return out


def diffusion(msd_S: list[float], step_ps: float, fraction: float = 0.5) -> float:
    """Self-diffusion coefficient from the late part of an MSD curve, in A^2/ps.

    S ... rollout steps.  Fits ``msd = 6 D t + c`` over the last ``fraction`` of
    the curve, keeping the crossover from the conditioning frame out of the rate.
    """
    msd_S = np.asarray(msd_S, dtype=float)
    if len(msd_S) < 4:
        return float("nan")
    t_S = np.arange(1, len(msd_S) + 1) * step_ps
    keep = slice(int(len(msd_S) * (1.0 - fraction)), None)
    return float(np.polyfit(t_S[keep], msd_S[keep], 1)[0] / 6.0)


def displacement_summary(displacement: dict, transient: int = TRANSIENT_STEPS) -> dict:
    """Step size and diffusion per group, model against reference -> flat dict.

    Absolutes and model/reference ratios.  Step size is in units of the data's
    step (1.0 is correct), cut at ``n_steps_all`` so a diverged chain dropping
    out does not shift it.  Diffusion is in A^2/ps, with its sd over chains.
    """
    out = {}
    for side in ("model", "reference"):
        side_curves = displacement.get(side)
        if not side_curves:
            continue
        end = side_curves.get("n_steps_all")
        for group in GROUPS:
            curves = side_curves.get(group)
            if curves is None:
                continue
            series = curves["step_dispersion"][:end]
            if not series:  # a chain that diverged after one frame has no steps
                continue
            # A curve shorter than the transient is averaged in full.
            out[f"{group}_step_dispersion_{side}"] = float(np.mean(series[transient:] or series))
            per_chain = curves["diffusion_per_chain"]
            out[f"{group}_diffusion_{side}"] = float(np.mean(per_chain))
            out[f"{group}_diffusion_{side}_sd"] = (
                float(np.std(per_chain, ddof=1)) if len(per_chain) > 1 else float("nan"))
    for group in GROUPS:
        for name in ("step_dispersion", "diffusion"):
            model, reference = out.get(f"{group}_{name}_model"), out.get(f"{group}_{name}_reference")
            if model is not None and reference:
                out[f"{group}_{name}_ratio"] = model / reference
    return out


def kinetic_temperature_summary(temperature_S: list, reference_k) -> dict:
    """Rollout temperature and its drift -> flat dict.

    Chain 0 only, when the model generates velocities.  ``drift`` is the
    second-half minus first-half mean.  ``reference_k`` is one target or, for a
    quench, one per step, whose own drift is subtracted.
    """
    t_S = np.asarray(temperature_S, dtype=float)
    half = len(t_S) // 2
    drift = t_S[half:].mean() - t_S[:half].mean()
    if np.ndim(reference_k):  # a quench: less the ramp's own
        drift -= np.mean(reference_k[half:]) - np.mean(reference_k[:half])
    return {"mean": float(t_S.mean()), "reference": float(np.mean(reference_k)),
            "drift": float(drift)}


def velocity_summary(velocity: dict) -> dict:
    """Velocity memory per group, model against reference -> flat dict.

    ``vacf1`` is the one-step velocity autocorrelation, which is signed and
    species-dependent, so it is reported as a difference, not a ratio.
    """
    out = {}
    for side in ("model", "reference"):
        side_curves = velocity.get(side) or {}
        if momentum := side_curves.get("com_velocity_per_chain"):
            out[f"com_velocity_{side}"] = float(np.mean(momentum))
        for group in GROUPS:
            if (curves := side_curves.get(group)) is None:
                continue
            if curves["vacf"]:
                out[f"{group}_vacf1_{side}"] = curves["vacf"][0]
            per_chain = curves["step_correlation_per_chain"]
            out[f"{group}_step_correlation_{side}"] = float(np.mean(per_chain))
    for group in GROUPS:
        for name in ("vacf1", "step_correlation"):
            model, reference = out.get(f"{group}_{name}_model"), out.get(f"{group}_{name}_reference")
            if model is not None and reference is not None:
                out[f"{group}_{name}_error"] = model - reference
    return out


def summary(report: dict) -> dict:
    """Ranking numbers of one scored report -> ``{section: {name: value}}``.

    Empty sections are omitted, e.g. without a rollout or when every chain diverged.
    """
    chains = report.get("rollout", {}).get("chains", {})
    reference_k = report.get("reference_temperature", 300.0)
    out = {}
    if chains.get("internal"):
        out["temperature"] = temperature_summary(chains["internal"], reference_k)
    if chains.get("displacement"):
        out["displacement"] = displacement_summary(chains["displacement"])
    if com_removed := chains.get("displacement_com_removed"):
        out["displacement_com_removed"] = displacement_summary(com_removed)
        # Peak drift per side. Chains differ in length, so curves are not stacked.
        out["com_drift_A"] = {
            side: float(max(np.linalg.norm(np.asarray(curve_S_3), axis=-1).max()
                            for curve_S_3 in com_removed[side]["com_displacement_per_chain"]))
            for side in ("model", "reference") if side in com_removed}
    if vibration := chains.get("solute_vibration_rms_A"):
        out["solute_vibration_rms_A"] = {side: float(np.mean(values)) for side, values in vibration.items()}
    if velocity := chains.get("velocity"):
        out["velocity"] = velocity_summary(velocity)
    if temperature_S := report.get("rollout", {}).get("kinetic_temperature"):
        target = report["rollout"].get("target_temperature", reference_k)  # per step on a quench
        out["kinetic_temperature"] = kinetic_temperature_summary(temperature_S, target)
    return out


def wandb_charts(report: dict, prefix: str = "eval") -> dict:
    """Charts for one scored report -> ``{key: wandb chart}``, ready for ``run.log``.

    ``prefix`` namespaces the keys so several eval lags coexist.
    """
    import wandb

    chains = report.get("rollout", {}).get("chains", {})
    reference_k = report.get("reference_temperature", 300.0)
    charts = {}

    if chains.get("internal"):
        rows = temperature_rows(chains["internal"], reference_k)
        # Scaled by the reference's own deviation, so a bar near 1 is at the noise level.
        table = wandb.Table(
            columns=["coordinate", "deviation_K", "deviation_over_reference"],
            data=[[r["coordinate"], r["deviation"],
                   r["deviation"] / r["deviation_reference"]
                   if r["deviation_reference"] else float("nan")] for r in rows],
        )
        charts[f"{prefix}/temperature_deviation"] = wandb.plot.bar(
            table, "coordinate", "deviation_K",
            title=f"internal-coordinate temperature - {reference_k:.0f} K (0 is right)",
        )
        charts[f"{prefix}/temperature_deviation_scaled"] = wandb.plot.bar(
            table, "coordinate", "deviation_over_reference",
            title="the same, over what the reference itself strays (1 = free)",
        )

    for section, suffix, note in (("displacement", "", ""),
                                  ("displacement_com_removed", "_com_removed", " (COM removed)")):
        displacement = chains.get(section, {})
        if not displacement.get("model"):
            continue
        step_ps = displacement.get("step_ps", 1.0)
        for name, title in (
            ("step_dispersion", "step size, in units of the data's own step (1 is right)"),
            ("msd", "mean squared displacement (A^2)"),
        ):
            xs, ys, keys = [], [], []
            for side in ("model", "reference"):
                for group in GROUPS:
                    curves = displacement.get(side, {}).get(group)
                    if curves is None:
                        continue
                    series = curves[name]
                    xs.append([(i + 1) * step_ps for i in range(len(series))])
                    ys.append(series)
                    keys.append(f"{group} {side}")
            charts[f"{prefix}/{name}{suffix}"] = wandb.plot.line_series(
                xs=xs, ys=ys, keys=keys, title=title + note, xname="rollout time (ps)")
    return charts

