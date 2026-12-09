"""Target normalisation and the straight-line flow-matching path.

Flow matching runs in normalised displacement space, not absolute coordinates:

    y1 = (x(t+tau) - x(t)) / sigma_x        (minimum image)
    y0 ~ N(0, I)                            (i.e. physical spread sigma_x)
    y_s = (1 - s) y0 + s y1 + sigma_min * eps_min
    u   = y1 - y0

The base is a scaled cloud of displacements around the current configuration,
so the model learns where each atom moves instead of transporting noise into a
liquid.  An optional second channel carries the future velocity, for rollouts
conditioned on ``v(t)``.
"""

from __future__ import annotations

import math

import torch
from torch import nn

#: Step length at which a scaler fitted in ps reports ``sigma_x`` (Config.time_units "ps").
TAU_FIT_PS = 0.1


def rms_per_species(values_R, z_R, z_table_Z: torch.Tensor) -> torch.Tensor:
    """RMS of one cartesian component per species, pooled over runs -> ``[Z]``.

    R ... runs, F ... frames, N ... atoms, Z ... species.  Pooled as
    sqrt(sum of squares / count), so each run weighs by its length.
    """
    ss_Z, n_Z = [], []
    for z in z_table_Z:
        of_species = [v_F_N_3[:, z_N == z] for v_F_N_3, z_N in zip(values_R, z_R)]
        ss_Z.append(sum(v.pow(2).sum() for v in of_species))
        n_Z.append(sum(v.numel() for v in of_species))
    # A count of 0 (a run with no frames) gives a zero scale, not nan.
    return (torch.stack(ss_Z) / torch.tensor(n_Z).clamp(min=1)).sqrt()


def thermal_factor(traj, i_F, j_F, fit_temperature: float):
    """``[F, 1, 1]`` sqrt of the mean thermostat target over frames i -> j over ``fit_temperature``.

    F ... frames.  The factor by which thermal spread exceeds its value at
    ``fit_temperature``, or 1 when that is 0, a scaler without temperature.
    """
    if not fit_temperature:
        return 1.0
    mean_F = (traj.temperature_at(i_F) + traj.temperature_at(j_F)) / 2
    return (mean_F / fit_temperature).sqrt()[:, None, None]


def fit_lag_exponent(trajs, idx_R, z_table_Z: torch.Tensor, min_lag: int,
                     max_lag: int, n_probes: int = 6, fit_temperature: float = 0.0) -> torch.Tensor:
    """Log-log slope of RMS displacement against lag, per species -> ``[Z]``.

    L ... probe lags, R ... runs, Z ... species.  Per species, since solid and
    liquid differ, and over the trained lag range, since it drifts with lag.
    With ``fit_temperature``, sqrt(T) is removed first, as for ``sigma_x``.
    """
    probe_L = torch.unique(torch.linspace(min_lag, max_lag, n_probes).round().long())  # [L]
    rms_L_Z = torch.stack([
        rms_per_species([t.displacement(i_F, i_F + int(k))
                         / thermal_factor(t, i_F, i_F + int(k), fit_temperature)
                         for t, i_F in zip(trajs, idx_R)],
                        [t.z for t in trajs], z_table_Z)
        for k in probe_L
    ])  # [L, Z]
    x_L = torch.log(probe_L.double())
    y_L_Z = torch.log(rms_L_Z.double())
    centred_L = x_L - x_L.mean()
    slope_Z = (centred_L[:, None] * (y_L_Z - y_L_Z.mean(0))).sum(0) / centred_L.pow(2).sum()
    return slope_Z.float()  # [Z]


def fit_step_law(trajs, idx_R, z_table_Z: torch.Tensor, min_lag: int, max_lag: int,
                 n_probes: int = 6, fit_temperature: float = 0.0):
    """Per species, RMS step = sigma_x (tau / TAU_FIT_PS)^alpha, tau in ps -> ``(sigma_x [Z], alpha [Z])``.

    P ... distinct step lengths, Z ... species.  For runs saved at different
    frame intervals (Config.time_units "ps").  Each run's probe lags sit at
    tau = lag x its frame interval.  Runs are pooled at equal tau and a weighted
    line of log RMS against log tau is fitted per species, with sigma_x read off
    the line.  A species seen at a single tau gets alpha 0.  sqrt(T) is removed
    first, as in :func:`fit_lag_exponent`.
    """
    probe_L = torch.unique(torch.linspace(min_lag, max_lag, n_probes).round().long())  # [L]
    ss, count = {}, {}  # tau -> [Z] sum of squares and number of components, pooled over runs
    for t, i_F in zip(trajs, idx_R):
        species_N = torch.searchsorted(z_table_Z, t.z)  # [N] row of each atom in z_table_Z
        for k in probe_L.tolist():
            d_F_N_3 = t.displacement(i_F, i_F + k) / thermal_factor(t, i_F, i_F + k, fit_temperature)
            tau = round(k * t.dt, 9)  # rounded, so equal steps of different runs pool
            ss.setdefault(tau, torch.zeros(len(z_table_Z), dtype=torch.float64)).index_add_(
                0, species_N, d_F_N_3.double().pow(2).sum(dim=(0, 2)))
            count.setdefault(tau, torch.zeros(len(z_table_Z), dtype=torch.float64)).index_add_(
                0, species_N, torch.full((t.n_atoms,), 3.0 * len(i_F), dtype=torch.float64))

    taus = sorted(ss)
    x_P_1 = torch.log(torch.tensor(taus, dtype=torch.float64))[:, None]  # [P, 1]
    w_P_Z = torch.stack([count[tau] for tau in taus])  # [P, Z], 0 where a species is absent
    rms_P_Z = (torch.stack([ss[tau] for tau in taus]) / w_P_Z.clamp(min=1)).sqrt()
    y_P_Z = torch.where(w_P_Z > 0, rms_P_Z.clamp(min=1e-30).log(), 0.0)
    w_Z = w_P_Z.sum(0).clamp(min=1e-300)  # [Z]
    x_mean_Z, y_mean_Z = (w_P_Z * x_P_1).sum(0) / w_Z, (w_P_Z * y_P_Z).sum(0) / w_Z
    var_Z = (w_P_Z * (x_P_1 - x_mean_Z) ** 2).sum(0)
    cov_Z = (w_P_Z * (x_P_1 - x_mean_Z) * (y_P_Z - y_mean_Z)).sum(0)
    # Counted, not tested on var_Z: at one tau, var_Z is rounding error, and so is the slope.
    sloped_Z = (w_P_Z > 0).sum(0) >= 2
    alpha_Z = torch.where(sloped_Z, cov_Z / var_Z.clamp(min=1e-300), 0.0)
    sigma_x_Z = torch.exp(y_mean_Z + alpha_Z * (math.log(TAU_FIT_PS) - x_mean_Z))
    # As in rms_per_species: a species whose runs gave no frames gets a zero scale.
    sigma_x_Z = torch.where(w_P_Z.sum(0) > 0, sigma_x_Z, 0.0)
    return sigma_x_Z.float(), alpha_Z.float()  # [Z], [Z]


class ChannelScaler(nn.Module):
    """Per-species scales for the displacement (and velocity) channels."""

    def __init__(self, z_table_Z: torch.Tensor, sigma_x: torch.Tensor, sigma_v: torch.Tensor | None,
                 fit_lag: float = 1.0, lag_alpha: float | torch.Tensor = 0.0,
                 fit_temperature: float = 0.0):
        super().__init__()
        self.register_buffer("z_table_Z", z_table_Z.long())
        self.register_buffer("sigma_x", sigma_x.float())
        self.register_buffer("sigma_v", torch.zeros(0) if sigma_v is None else sigma_v.float())
        # Buffers, so a checkpoint carries its normalisation.  `fit_lag` is where
        # sigma_x was measured (a lag in frames, or TAU_FIT_PS when fitted in ps).
        self.register_buffer("fit_lag", torch.tensor(float(fit_lag)))
        alpha_Z = torch.as_tensor(lag_alpha, dtype=torch.float32).reshape(-1)
        self.register_buffer("lag_alpha", alpha_Z.expand(len(z_table_Z)).contiguous())
        # The thermostat target sigma_x and sigma_v describe for a quench, which
        # `sigma` rescales per system, 0 for a fixed thermostat.
        self.register_buffer("fit_temperature", torch.tensor(float(fit_temperature)))
        self.n_channels = 1 if sigma_v is None else 2

    @property
    def predicts_velocity(self) -> bool:
        return self.n_channels == 2

    def species_index(self, z_M: torch.Tensor) -> torch.Tensor:
        """``[M]`` index into ``z_table_Z`` for each atom. An absent element silently gets 0."""
        return (z_M[:, None] == self.z_table_Z[None, :]).float().argmax(-1)  # [M, n_species (Z)] -> [M]

    def sigma(self, z_M: torch.Tensor, lag_M: torch.Tensor, temperature_M_2=None) -> torch.Tensor:
        """``[M, C]`` per-atom scale for each channel, at per-atom lag ``[M]``.

        Equals the fitted ``sigma_x`` at ``lag == fit_lag``.  ``lag_M`` is in
        frames, or tau in ps for a scaler fitted with ``time_units="ps"``.  Only
        channel 0 scales with lag, not channel 1, the target velocity.

        With ``fit_temperature`` both scale as sqrt(T) of the thermostat targets
        ``temperature_M_2`` = (T(t), T(t + lag)): the displacement at their mean,
        the velocity at T(t + lag).
        """
        z_table_idx_M = self.species_index(z_M)  # [M]
        scale_M = (lag_M / self.fit_lag).pow(self.lag_alpha[z_table_idx_M])  # [M]
        sigma_x_M = self.sigma_x[z_table_idx_M] * scale_M
        sigma_v_M = self.sigma_v[z_table_idx_M] if self.predicts_velocity else None
        if self.fit_temperature > 0:
            if temperature_M_2 is None:
                raise ValueError("this scaler was fitted on a quench and needs the thermostat target")
            ratio_M_2 = temperature_M_2 / self.fit_temperature
            sigma_x_M = sigma_x_M * ratio_M_2.mean(-1).sqrt()
            sigma_v_M = None if sigma_v_M is None else sigma_v_M * ratio_M_2[:, 1].sqrt()
        cols = [sigma_x_M] + ([sigma_v_M] if self.predicts_velocity else [])
        return torch.stack(cols, dim=-1)  # [M, C]

    def normalize(self, z_M: torch.Tensor, dx: torch.Tensor, lag_M: torch.Tensor, v1=None,
                  temperature_M_2=None) -> torch.Tensor:
        """``dx [M, 3]`` (+ ``v1 [M, 3]``) -> ``[M, C, 3]`` on a unit scale.

        One scale for all three components, which keeps equivariance.
        """
        channels = [dx] + ([v1] if self.predicts_velocity else [])
        sigma_M_C = self.sigma(z_M, lag_M, temperature_M_2)
        return torch.stack(channels, dim=1) / sigma_M_C[..., None]  # [M, C, 3] / [M, C, 1]

    def denormalize(self, z, y, lag_M, temperature_M_2=None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``y [M, C, 3]`` -> ``(dx [M, 3], v_next [M, 3] | None)``."""
        physical = y * self.sigma(z, lag_M, temperature_M_2)[..., None]  # [M, C, 3]
        return physical[:, 0], (physical[:, 1] if self.predicts_velocity else None)

    @classmethod
    def fit(cls, trajs, lag: int, starts, predict_velocity: bool, max_frames: int = 2000,
            max_lag: int | None = None, temperature_cond: bool = False, time_units: str = "frames"):
        """Per-species RMS displacement (and velocity) over every run's train block.

        R ... runs, F ... frames sampled, Z ... species.  Pooled over runs, and the
        species table is their union.

        Args:
            trajs: one trajectory, or several trained on jointly.
            starts: the train block, one array per run (a bare array for one).
            lag: the reference lag, where ``sigma_x`` is measured.
            max_frames: total probe frames, split evenly over runs.
            max_lag: top of the trained lag range.  ``lag_alpha`` is fitted over
                ``[lag, max_lag]``.  ``None`` gives a fixed-lag scaler (alpha 0).
            temperature_cond: for a quench, divides out each frame's sqrt(T),
                and ``sigma`` puts it back per system.
            time_units: "frames" fits against the lag, "ps" against tau = lag x
                each run's frame interval (:func:`fit_step_law`), and ``sigma``
                then takes tau in ps.
        """
        trajs = list(trajs) if isinstance(trajs, (list, tuple)) else [trajs]
        starts_R = list(starts) if isinstance(starts, (list, tuple)) else [starts]
        budget = max(1, max_frames // len(trajs))

        idx_R = []  # R x [F] trajectory frame indices, each within its own run
        for traj, starts_I in zip(trajs, starts_R):
            idx_F = torch.as_tensor(starts_I, dtype=torch.long)
            if len(idx_F) > budget:
                idx_F = idx_F[torch.linspace(0, len(idx_F) - 1, budget).long()]
            # Every fitted lag must stay inside the run, not just `lag`.
            idx_R.append(idx_F[idx_F + max(lag, max_lag or lag) < traj.n_frames])

        z_table_Z = torch.unique(torch.cat([t.z for t in trajs]))  # [Z], sorted
        z_R = [t.z for t in trajs]
        fit_temperature = (float(torch.cat([t.temperature_at(i_F) for t, i_F in zip(trajs, idx_R)]).mean())
                           if temperature_cond else 0.0)

        if time_units == "frames":
            # cell_at(idx_F) is [F, 3, 3], so each frame is imaged in its own box.
            # RMS of one cartesian component, so E|y1|^2 = 3 = E|y0|^2.
            sigma_x = rms_per_species(
                [t.displacement(i_F, i_F + lag) / thermal_factor(t, i_F, i_F + lag, fit_temperature)
                 for t, i_F in zip(trajs, idx_R)], z_R, z_table_Z
            )  # [Z]
            # A single training lag leaves no range to fit: alpha 0.
            variable_lag = max_lag is not None and max_lag > lag
            alpha_Z = (fit_lag_exponent(trajs, idx_R, z_table_Z, lag, max_lag, fit_temperature=fit_temperature)
                       if variable_lag else torch.zeros(len(z_table_Z)))
            fit_lag = lag
        elif time_units == "ps":
            # One lag is a different step in runs saved at different intervals.
            sigma_x, alpha_Z = fit_step_law(trajs, idx_R, z_table_Z, lag, max_lag or lag,
                                            fit_temperature=fit_temperature)  # [Z], [Z]
            fit_lag = TAU_FIT_PS
        else:
            raise ValueError(f"time_units must be 'frames' or 'ps', got {time_units!r}")

        sigma_v = None
        if predict_velocity:
            if not all(t.has_velocities for t in trajs):
                raise ValueError("predict_velocity=True requires velocities in every trajectory")
            # The target velocity v(t+lag): channel 1 predicts it absolutely, not as a delta.
            sigma_v = rms_per_species(
                [t.vel[i_F + lag] / thermal_factor(t, i_F + lag, i_F + lag, fit_temperature)
                 for t, i_F in zip(trajs, idx_R)], z_R, z_table_Z
            )  # [Z]

        return cls(z_table_Z, sigma_x, sigma_v, fit_lag=fit_lag, lag_alpha=alpha_Z,
                   fit_temperature=fit_temperature)


class AffineInterpolant(nn.Module):
    """The straight-line path ``y_s = (1-s) y0 + s y1``.

    ``sigma_min`` adds constant Gaussian smoothing with zero path derivative.
    """

    def __init__(self, sigma_min: float = 0.0):
        super().__init__()
        if sigma_min < 0:
            raise ValueError("sigma_min must be >= 0")
        self.sigma_min = float(sigma_min)

    def interpolate_and_target(self, s_per_node: torch.Tensor, y0, y1):
        """Return the interpolated state and its exact pathwise derivative."""
        s = s_per_node[:, None, None]
        y_s = (1 - s) * y0 + s * y1
        u_s = y1 - y0
        if self.sigma_min > 0:
            y_s = y_s + self.sigma_min * torch.randn_like(y_s)
        return y_s, u_s

    def sample(
        self,
        y1: torch.Tensor,
        batch: torch.Tensor,
        n_systems: int,
        y0: torch.Tensor | None = None,
    ):
        """``y1 [M,C,3]`` -> ``s [B], y_s [M,C,3], u_s [M,C,3]``."""
        s = torch.rand(n_systems, device=y1.device, dtype=y1.dtype)
        y0 = torch.randn_like(y1) if y0 is None else y0
        y_s, u_s = self.interpolate_and_target(s[batch], y0, y1)
        return s, y_s, u_s

    def interpolate(self, s_per_node: torch.Tensor, y0, y1):
        """Return only the interpolated state, primarily for diagnostics."""
        return self.interpolate_and_target(s_per_node, y0, y1)[0]
