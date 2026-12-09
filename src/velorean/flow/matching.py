
from __future__ import annotations

import math

import torch
from torch import nn

from velorean import pbc
from velorean.flow.interpolant import AffineInterpolant, ChannelScaler
from velorean.models.velocity_field import VeloField


def _per_atom_mse(pred_M_C_3: torch.Tensor, target_M_C_3: torch.Tensor,
                  weight_M: torch.Tensor | None = None) -> torch.Tensor:
    """Squared error summed over channels and components, averaged over atoms.

    ``[M, C, 3]`` x2 -> scalar.  Summed, so the velocity channel does not halve
    the position channel's weight.  ``weight_M`` (mean 1) weighs the atoms.
    """
    err_M = (pred_M_C_3 - target_M_C_3).square().sum((-2, -1))
    return err_M.mean() if weight_M is None else (weight_M * err_M).mean()


def mass_mean(x_M_3: torch.Tensor, mass_M: torch.Tensor,
              batch_M: torch.Tensor) -> torch.Tensor:
    """``[M, 3]`` -> ``[B, 3]``: each system's mass-weighted mean.

    The centre-of-mass velocity or translation, zero to machine precision in the reference.
    """
    return torch.stack([
        (mass_M[keep_M, None] * x_M_3[keep_M]).sum(0) / mass_M[keep_M].sum()
        for system in torch.unique(batch_M) if (keep_M := batch_M == system) is not None
    ])


def drop_momentum(x_M_3: torch.Tensor, mass_M: torch.Tensor,
                  batch_M: torch.Tensor) -> torch.Tensor:
    """``[M, 3]`` -> ``[M, 3]`` with each system's mass-weighted mean removed."""
    return x_M_3 - mass_mean(x_M_3, mass_M, batch_M)[batch_M]


def dpm_grid(n_steps: int, sigma_max: float = 20.0, sigma_min: float = 2e-3) -> list[float]:
    """Flow times of the ``dpm2m`` sampler -> ``n_steps + 1`` floats from 0 to 1.

    0, then ``n_steps - 1`` points evenly spaced in lambda = log(s / (1 - s)) from
    sigma = (1 - s) / s = ``sigma_max`` down to ``sigma_min``, then 1.

    The first step, to s = 1 / (1 + sigma_max), is one Euler step at any budget,
    so a small ``sigma_max`` loses step variance.  The final jump averages away
    fluctuations narrower than ~sigma_min, so it stays below the stiffest bond's
    conditional width over sigma_x.
    """
    if n_steps < 2:
        raise ValueError("dpm2m needs at least 2 steps")
    lam_K = torch.linspace(math.log(1 / sigma_max), math.log(1 / sigma_min), n_steps - 1, dtype=torch.float64)
    return [0.0, *torch.sigmoid(lam_K).tolist(), 1.0]


class Diverged(RuntimeError):
    """The ODE produced a non-finite state.  A rollout stops and reports how far it got,
    while other errors, such as a failed compile, still raise."""


class FlowMatching(nn.Module):
    """Ties together the scaler, the interpolant and the velocity field."""

    HISTORY_NOISE = ("current", "independent")
    SOLVERS = ("heun", "euler", "dpm2m")

    def __init__(self, field: VeloField, scaler: ChannelScaler, sigma_min: float = 0.0, cond_noise: float = 0.0,
                 min_lag: int = 1, max_lag: int = 10, eval_lag = 5,
                 cond_noise_history: str = "independent",
                 split_flow_loss: bool = False,
                 cond_velocity_scale: float = 0.0,
                 cond_noise_min: float = 0.0,
                 move_weight_power: float = 0.0):
        """
        Args:
            cond_noise: std of the training noise on the conditioning
                configuration, in units of sigma_x, 0 disables.
            cond_noise_min: see :attr:`Config.cond_noise_min`.
            split_flow_loss: see :attr:`Config.split_flow_loss`.
            cond_velocity_scale: see :attr:`Config.cond_velocity_scale`.
            move_weight_power: see :attr:`Config.move_weight_power`.
        """
        super().__init__()
        if cond_velocity_scale < 0:
            raise ValueError("velocity conditioning augmentation cannot be negative")
        if cond_velocity_scale >= 1:
            raise ValueError(f"cond_velocity_scale={cond_velocity_scale} reaches alpha <= 0, "
                             "which reverses or zeroes the conditioning velocity")
        if cond_velocity_scale and not field.velocity_cond:
            raise ValueError("cond_velocity_scale corrupts v(t), which this field "
                             "does not read without predict_velocity")
        if cond_noise_history not in self.HISTORY_NOISE:
            raise ValueError(
                f"cond_noise_history must be one of {self.HISTORY_NOISE}, got {cond_noise_history!r}"
            )
        if split_flow_loss and not field.split_denoising:
            raise ValueError(
                "split_flow_loss adds a term to the split training loss, but without "
                "split_denoising the loss is already that term alone"
            )
        if move_weight_power < 0:
            raise ValueError("move_weight_power cannot be negative")
        if move_weight_power and not field.use_history_cond:
            raise ValueError("move_weight_power weighs atoms by dx_prev, which this field "
                             "does not read without use_history_cond")

        self.field = field
        self.scaler = scaler
        # Inference-only, set by `evaluate.run`.  See `drop_momentum`.
        self.enforce_com = False
        self.split_flow_loss = bool(split_flow_loss)
        self.cond_noise = cond_noise
        if bool(cond_noise_min) != field.cond_level_input or cond_noise_min > cond_noise:
            raise ValueError("cond_noise_min needs a field with cond_level_input and a cond_noise above it")
        self.cond_noise_min = cond_noise_min
        # The level the field is told outside training, set by `evaluate.run`.
        self.cond_level = cond_noise_min
        # Inference-only: the level the denoising channel alone is told, or None for cond_level.
        self.repair_level = None
        # Inference-only: {atomic number: level} for elements told a level of their own.
        self.cond_level_by_z = {}
        self.cond_noise_history = cond_noise_history
        self.cond_velocity_scale = float(cond_velocity_scale)
        self.move_weight_power = float(move_weight_power)
        self.interpolant = AffineInterpolant(sigma_min=sigma_min)
        self.min_lag = min_lag
        self.max_lag = max_lag
        self.eval_lag = eval_lag

    def step_length(self, batch: dict) -> torch.Tensor:
        """``[M]`` the step as the scaler counts it: the lag in frames, or tau in ps (time_units "ps")."""
        return batch["tau_ps"] if self.field.time_units == "ps" else batch["lag"]

    def prepare(self, batch: dict) -> dict:
        """Attach what depends only on ``x(t)``, once per batch instead of per ODE step and sample."""
        batch = dict(batch)
        batch["sigma"] = self.scaler.sigma(batch["z"], self.step_length(batch), batch.get("temperature"))  # [M, C]
        if self.field.cond_level_input and "cond_level" not in batch:  # unless augment_conditioning drew one
            level_M = torch.full_like(batch["sigma"][:, 0], self.cond_level)  # [M]
            for z, level in self.cond_level_by_z.items():
                level_M[batch["z"] == z] = level
            batch["cond_level"] = level_M
        batch["cond_features"] = self.field.encode(batch)  # ([M, D], [M, V, 3] | None)
        if self.field.dynamic_graph:
            batch.pop("cond_graph", None)
            batch.pop("cond_bond", None)
            return batch
        batch["cond_graph"] = pbc.neighbor_list(  # ([2, E], [E, 3])
            batch["x0"], batch["cell"], self.field.cutoff, batch["batch"]
        )
        if self.field.backbone.uses_bonds:
            batch["cond_bond"] = self.field.bond_mask(batch, batch["cond_graph"][0])  # [E]

        return batch

    def base_sample(self, batch: dict) -> torch.Tensor:
        """Draw ``y0``, the flow's starting point -> ``[M, C, 3]`` unit white noise."""
        shape = (len(batch["z"]), self.scaler.n_channels, 3)
        return torch.randn(shape, device=batch["x0"].device, dtype=batch["x0"].dtype)

    def augment_conditioning(self, batch: dict) -> dict:
        """Perturb ``x(t)`` and correct the target so it still lands on ``x(t+tau)``.

        Perturbing only the input would train the model to land at
        ``x(t+tau) + noise``, which compounds over a rollout.

        Isotropic and per-atom.  The magnitude is fixed unless
        ``cond_noise_min`` is set (see :meth:`noise_level`).
        """
        # Training only, so the validation loss stays comparable across runs.
        if not self.training:
            return batch
        batch = dict(batch)
        sigma_M_C = self.scaler.sigma(batch["z"], self.step_length(batch), batch.get("temperature"))  # [M, C]

        if self.cond_noise > 0:
            sigma_x_M_1 = sigma_M_C[:, 0, None]  # [M, 1]
            level_M_1 = self.noise_level(batch)  # [M, 1]
            if self.field.cond_level_input:
                batch["cond_level"] = level_M_1[:, 0]  # [M]
            noise = level_M_1 * sigma_x_M_1 * torch.randn_like(batch["x0"])  # [M, 3]
            batch["x0"] = batch["x0"] + noise
            batch["dx"] = batch["dx"] - noise      # x0 + dx is invariant

            # dx_prev ends at the perturbed x(t) (see Config.cond_noise_history).
            if "dx_prev" in batch:
                shift = noise
                if self.cond_noise_history == "independent":
                    shift = noise - level_M_1 * sigma_x_M_1 * torch.randn_like(noise)
                batch["dx_prev"] = batch["dx_prev"] + shift

        # v(t+tau) is absolute, so jittering v(t) needs no target correction.
        if self.field.velocity_cond and self.cond_velocity_scale:
            batch["v0"] = self.velocity_jitter(batch) * batch["v0"]
        return batch

    def velocity_jitter(self, batch: dict) -> torch.Tensor:
        """``[M, 1]`` multiplier on v(t), drawn per species per system.

        Per species because the rollout's velocity deficit differs by species.
        Centred on 1, but E[alpha^2] = 1 + s^2/3 still runs the input 0.8% hot
        at s=0.15.
        """
        v0_M_3 = batch["v0"]
        if not self.cond_velocity_scale:
            return torch.ones((len(v0_M_3), 1), device=v0_M_3.device, dtype=v0_M_3.dtype)
        spread_B_Z = torch.rand(batch["n_systems"], len(self.scaler.z_table_Z), device=v0_M_3.device, dtype=v0_M_3.dtype)
        alpha_B_Z = 1 + self.cond_velocity_scale * (2 * spread_B_Z - 1)
        return alpha_B_Z[batch["batch"], self.scaler.species_index(batch["z"])][:, None]

    def noise_level(self, batch: dict) -> torch.Tensor:
        """``[M, 1]`` magnitude for :meth:`augment_conditioning`, one draw per system.

        Per system: a per-atom draw would only make the noise heavier-tailed.
        Fixed at ``cond_noise`` unless ``cond_noise_min``, which draws from a range
        and tells the field the level.
        """
        x0_M_3 = batch["x0"]
        if self.cond_noise_min:
            u_B = torch.rand(batch["n_systems"], device=x0_M_3.device, dtype=x0_M_3.dtype)
            return (self.cond_noise_min + (self.cond_noise - self.cond_noise_min) * u_B)[batch["batch"], None]
        return torch.full((len(x0_M_3), 1), self.cond_noise, device=x0_M_3.device, dtype=x0_M_3.dtype)

    def move_weight(self, batch: dict) -> torch.Tensor | None:
        """``[M]`` training-loss weight |dx_prev / sigma_x|**p, mean 1 per system, or None when off.

        ``batch`` is prepared, its dx_prev as the field reads it.  See
        :attr:`Config.move_weight_power`.
        """
        if not (self.move_weight_power and self.training):
            return None
        w_M = (batch["dx_prev"] / batch["sigma"][:, :1]).norm(dim=-1) ** self.move_weight_power
        sum_B = torch.zeros(batch["n_systems"], device=w_M.device, dtype=w_M.dtype).index_add_(0, batch["batch"], w_M)
        n_B = torch.bincount(batch["batch"], minlength=batch["n_systems"]).to(w_M.dtype)
        return w_M / (sum_B / n_B).clamp_min(1e-12)[batch["batch"]]

    def _combine_denoise_propagate(self, pred_M_R_3):
        """Combine C propagation channels and one positional correction channel."""
        if not self.field.split_denoising:
            return pred_M_R_3

        prop_M_C_3, denoise_M_1_3 = pred_M_R_3.split((self.scaler.n_channels, 1), dim=1)
        pos_M_1_3 = prop_M_C_3[:, :1] + denoise_M_1_3
        return torch.cat((pos_M_1_3, prop_M_C_3[:, 1:]), dim=1)

    def combined_velocity(self, s_B, y_M_C_3, batch):
        """The field's step. With ``repair_level`` the denoising channel is evaluated at that level.

        Decouples repair strength from propagation damping, at a second field call per ODE step.
        """
        pred_M_R_3 = self.field(s_B, y_M_C_3, batch)
        if self.repair_level is not None:
            level_M = torch.full_like(batch["cond_level"], self.repair_level)
            denoise_M_1_3 = self.field(s_B, y_M_C_3, {**batch, "cond_level": level_M})[:, -1:]
            pred_M_R_3 = torch.cat((pred_M_R_3[:, :-1], denoise_M_1_3), dim=1)
        return self._combine_denoise_propagate(pred_M_R_3)

    def loss_terms(self, batch):
        clean_dx_M_3 = batch["dx"]
        batch = self.augment_conditioning(batch)
        batch = self.prepare(batch)
        weight_M = self.move_weight(batch)

        y1_M_C_3 = self.scaler.normalize(batch["z"], batch["dx"], self.step_length(batch), batch.get("v1"),
                                         batch.get("temperature"))
        y0_M_C_3 = self.base_sample(batch)

        s_B, y_s_M_C_3, target_M_C_3 = self.interpolant.sample(y1_M_C_3, batch["batch"], batch["n_systems"], y0=y0_M_C_3)

        pred_M_R_3 = self.field(s_B, y_s_M_C_3, batch)
        terms = {}
        if self.field.split_denoising:
            sigma_x_M_1 = batch["sigma"][:, :1]

            denoise_target_M_1_3 = ((batch["dx"] - clean_dx_M_3) / sigma_x_M_1)[:, None, :]

            prop_target_M_C_3 = target_M_C_3.clone()
            # Both targets are normalized: (clean_dx - noise) / sigma - y0
            # minus (-noise / sigma) leaves clean_dx / sigma - y0.
            prop_target_M_C_3[:, :1] -= denoise_target_M_1_3

            prop_M_C_3, denoise_M_1_3 = pred_M_R_3.split((self.scaler.n_channels, 1), dim=1)

            terms["propagate"] = _per_atom_mse(prop_M_C_3, prop_target_M_C_3, weight_M)
            terms["denoise"] = _per_atom_mse(denoise_M_1_3, denoise_target_M_1_3, weight_M)
        comb_M_C_3 = self._combine_denoise_propagate(pred_M_R_3)
        terms["flow"] = _per_atom_mse(comb_M_C_3, target_M_C_3, weight_M)

        return terms

    def loss(self, batch: dict):
        """Conditional flow matching, whitened by each species' own spread.

        Dividing by ``sigma_x`` makes the loss ``dx^T diag(1/sigma_x^2) dx``.

        With split denoising, training supervises the two outputs separately and
        validation scores their sum on clean conditioning, and ``split_flow_loss``
        adds that sum to the training loss.
        """
        terms = self.loss_terms(batch)

        if self.field.split_denoising and self.training:
            total = terms["propagate"] + terms["denoise"]
            return total + terms["flow"] if self.split_flow_loss else total

        return terms["flow"]

    @torch.inference_mode()
    def sample(self, batch: dict, n_steps: int = 50, method: str = "heun", n_samples: int = 1):
        """Draw ``n_samples`` futures per system.

        ``method`` is one of :attr:`SOLVERS`: "heun" costs 2 field calls per step,
        "euler" and "dpm2m" 1 (see :meth:`_dpm2m`).

        Returns:
            ``x_next`` ``[n_samples, M, 3]`` wrapped positions, and ``v_next``
            (or ``None``) with the same leading shape.
        """
        if method not in self.SOLVERS:
            raise ValueError(f"method must be one of {self.SOLVERS}, got {method!r}")
        batch = self.prepare(batch)

        xs, vs = [], []
        for _ in range(n_samples):
            y_M_C_3 = self.base_sample(batch)  # [M, C, 3], the base at flow time s = 0
            if method == "dpm2m":  # integrate s: 0 -> 1
                y_M_C_3 = self._dpm2m(y_M_C_3, batch, n_steps)
            else:
                y_M_C_3 = self._uniform_steps(y_M_C_3, batch, n_steps, method)
            if not torch.isfinite(y_M_C_3).all():
                raise Diverged(
                    "the ODE produced non-finite state: the velocity field diverged "
                    "during integration"
                )
            dx, v_next = self.scaler.denormalize(  # [M, 3], [M, 3] | None
                batch["z"], y_M_C_3, self.step_length(batch), batch.get("temperature"))
            xs.append(pbc.wrap(batch["x0"] + dx, batch["cell"], batch["batch"]))  # [M, 3]
            vs.append(v_next)

        v_out = None if vs[0] is None else torch.stack(vs)  # [n_samples, M, 3] | None
        return torch.stack(xs), v_out  # [n_samples, M, 3]

    def _velocity(self, s: float, y_M_C_3, batch):
        return self.combined_velocity(torch.full((batch["n_systems"],), s, device=y_M_C_3.device), y_M_C_3, batch)

    def _uniform_steps(self, y_M_C_3, batch, n_steps: int, method: str):
        """Euler or Heun (explicit trapezoid) on ``n_steps`` equal steps in s."""
        dt = 1.0 / n_steps
        for i in range(n_steps):
            k1_M_C_3 = self._velocity(i * dt, y_M_C_3, batch)
            if method == "euler":
                y_M_C_3 = y_M_C_3 + dt * k1_M_C_3
            else:
                k2_M_C_3 = self._velocity((i + 1) * dt, y_M_C_3 + dt * k1_M_C_3, batch)
                y_M_C_3 = y_M_C_3 + 0.5 * dt * (k1_M_C_3 + k2_M_C_3)
        return y_M_C_3

    def _dpm2m(self, y_M_C_3, batch, n_steps: int):
        """DPM-Solver++(2M) on the straight-line path: ``n_steps`` field calls.

        With the endpoint estimate x1 = y + (1 - s) u the ODE is
        dy/ds = (x1 - y) / (1 - s).  Each step from s to t applies it exactly for
        fixed x1, y_t = ((1 - t) y_s + (t - s) x1) / (1 - s).  From the third step
        on, x1 is extrapolated linearly in lambda = log(s / (1 - s)) to the step's
        middle from the previous call.

        A stiff bond of conditional width w (over sigma_x) bends the flow within a
        few w of s = 1.  Even lambda steps resolve that for any w, while even s steps need ~1/w.
        """
        endpoint = lambda s, y: y + (1 - s) * self._velocity(s, y, batch)  # x1 estimate, one field call
        s_K = dpm_grid(n_steps)
        x1_prev = h_prev = None
        for s, t in zip(s_K[:-2], s_K[1:-1]):
            x1_M_C_3 = endpoint(s, y_M_C_3)
            h = math.log(t / (1 - t)) - math.log(s / (1 - s)) if s > 0 else None
            x1_step = x1_M_C_3 if x1_prev is None else x1_M_C_3 + 0.5 * h / h_prev * (x1_M_C_3 - x1_prev)
            y_M_C_3 = ((1 - t) * y_M_C_3 + (t - s) * x1_step) / (1 - s)
            # the step out of s = 0 has no lambda, so the second-order term starts one step later
            x1_prev, h_prev = (x1_M_C_3, h) if h is not None else (None, None)
        return endpoint(s_K[-2], y_M_C_3)  # the final jump to s = 1

    @torch.inference_mode()
    def rollout(self, batch: dict, n_steps_out: int, n_ode_steps: int = 50,
                method: str = "heun", record: list | None = None, temperature_S_2=None):
        """Chain the model ``n_steps_out`` times, each step advancing by ``tau``.

        With ``use_history_cond``, ``dx_prev`` is the step the model just took.

        Args:
            record: optional list that gets one dict per step with the model's
                momentum and centre-of-mass translation before correction.
            temperature_S_2: ``[S, 2]`` thermostat targets (T(t), T(t + tau))
                of each step, so a quench cools. ``None`` keeps the batch's.
        """
        if self.field.use_history_cond and "dx_prev" not in batch:
            raise RuntimeError(
                "rollout needs dx_prev when use_history_cond=True, which the loader "
                "supplies it for any start frame at least max_lag into the run."
            )
        state = dict(batch)
        traj = []
        for step in range(n_steps_out):
            if temperature_S_2 is not None:
                state["temperature"] = temperature_S_2[step].expand(len(state["z"]), 2)  # [M, 2]
            try:
                x_next, v_next = self.sample(state, n_steps=n_ode_steps, method=method)
            except Diverged as exc:
                # A result, not an error: return the steps so far.
                print(f"[velorean] rollout diverged at step {step + 1}: {exc}", flush=True)
                break
            state = dict(state)
            note = {}
            raw_step_M_3 = pbc.min_image(x_next[0] - state["x0"], state["cell"], state["batch"])
            # Vectors, so analysis can tell whether successive steps reinforce or cancel.
            note["com_displacement"] = mass_mean(
                raw_step_M_3, state["mass"], state["batch"]).tolist()
            if self.enforce_com:
                # Correct the displacement, not the position: the reference has
                # zero box translation, and wrapping hides it.
                x_next = pbc.wrap(
                    state["x0"] + drop_momentum(raw_step_M_3, state["mass"], state["batch"]),
                    state["cell"], state["batch"])[None]
            if self.field.use_history_cond:
                state["dx_prev"] = pbc.min_image(
                    x_next[0] - state["x0"], state["cell"], state["batch"]
                )
            state["x0"] = x_next[0]
            if v_next is not None:
                # Before v conditions the next step, so momentum cannot accumulate.
                v_M_3 = v_next[0]
                note["momentum_raw"] = mass_mean(
                    v_M_3, state["mass"], state["batch"]).tolist()
                if self.enforce_com:
                    v_M_3 = drop_momentum(v_M_3, state["mass"], state["batch"])
                state["v0"] = v_M_3
            if record is not None:
                record.append(note)
            traj.append((state["x0"].clone(), None if v_next is None else state["v0"].clone()))
        return traj
