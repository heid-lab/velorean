"""Evaluation metrics for a conditional generative model of MD.

The metrics assess ``p(x(t+tau) | x(t), v(t))``.  Each conditioning frame has
one ground-truth future, so they fall into three groups:

* **Proper scoring rules** (:func:`energy_score`): per conditioning frame,
  applicable to deterministic baselines and ensembles alike.
* **Calibration** (:func:`calibration`): whether the predicted spread is
  correct.  A low flow-matching loss does not rule out over- or under-dispersion.
* **Marginal / structural** (:func:`rdf`, :func:`wasserstein1`,
  :func:`min_pair_distance`): pooled over many frames, checks that samples
  are physically valid configurations.

Compare against :func:`baseline_predictions` (``gaussian`` and ballistic
``x + v tau``).
"""

from __future__ import annotations

import numpy as np
import torch

from velorean import pbc
from velorean.data.trajectory import Trajectory


def energy_score(samples: torch.Tensor, truth: torch.Tensor, max_pairs: int = 64) -> torch.Tensor:
    """Per-atom energy score (a strictly proper multivariate scoring rule).

    ``ES = E||X - y|| - 0.5 E||X - X'||``, lower is better.  With one sample it
    reduces to the distance, so deterministic baselines gain nothing from their
    zero spread.

    Args:
        samples: ``[K, M, 3]`` ensemble of predicted displacements.
        truth: ``[M, 3]`` ground-truth displacement.
    """
    k = samples.shape[0]
    term1 = (samples - truth[None]).norm(dim=-1).mean(0)  # [K, M, 3] -> [M]
    if k == 1:
        return term1
    # Monte-Carlo estimate of E||X - X'|| over distinct sample pairs.
    i = torch.randint(0, k, (min(max_pairs, k * k),), device=samples.device)  # [P]
    j = torch.randint(0, k, (len(i),), device=samples.device)  # [P]
    keep = i != j
    term2 = (samples[i[keep]] - samples[j[keep]]).norm(dim=-1).mean(0)  # [M]
    return term1 - 0.5 * term2  # [M]


def calibration(samples: torch.Tensor, truth: torch.Tensor) -> float:
    """Spread calibration, ``[K, M, 3]``, ``[M, 3]`` -> scalar.

    Standard deviation of the standardised residual: 1.0 is perfect, below 1
    over-dispersed, above 1 over-confident.
    """
    mean, std = samples.mean(0), samples.std(0).clamp(min=1e-8)  # [K,M,3] -> [M,3]
    return float(((truth - mean) / std).std())


def wasserstein1(a: torch.Tensor, b: torch.Tensor, n_quantiles: int = 256) -> float:
    """1-D Wasserstein distance between two empirical samples, via quantiles."""
    q = torch.linspace(0, 1, n_quantiles, device=a.device)
    return float((torch.quantile(a.flatten(), q) - torch.quantile(b.flatten(), q)).abs().mean())


ELEMENTS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}


def internal_topology(z_N, pos_N_3, cell_3_3, solute_N=None, tolerance: float = 1.3) -> dict:
    """Bonds and angles of one configuration -> ``{label: [A, K] int64}``.

    A bond is any pair :func:`~velorean.data.io.covalent_bonds` finds, an angle any
    two bonds sharing a central atom. A is 2 or 3, K the count of that type.

    No dihedrals: a near-free rotor such as methanol's H-C-O-H gives no signal
    above the W1 floor.
    """
    from velorean.data.io import covalent_bonds

    edge_2_E = covalent_bonds(z_N, pos_N_3, cell_3_3, tolerance)  # [2, E]
    sym = lambda i: ELEMENTS.get(int(z_N[i]), str(int(z_N[i])))
    side = lambda *ii: (
        " (solute)" if solute_N is not None and any(bool(solute_N[i]) for i in ii) else " (solvent)"
    )

    groups: dict[str, list] = {}              # label -> K tuples of A atom indices
    neighbours: dict[int, list[int]] = {}     # atom -> its bonded partners
    for a, b in edge_2_E.T.tolist():
        groups.setdefault("-".join(sorted((sym(a), sym(b)))) + side(a, b), []).append((a, b))
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)

    for b, partner_D in neighbours.items():
        for i, a in enumerate(partner_D):
            for c in partner_D[i + 1:]:
                lo, hi = sorted((sym(a), sym(c)))
                groups.setdefault(f"{lo}-{sym(b)}-{hi}" + side(a, b, c), []).append((a, b, c))

    return {label: torch.tensor(tuple_K_A).T for label, tuple_K_A in sorted(groups.items())}


def internal_coordinates(pos_S_N_3, cell_3_3, topology: dict) -> dict:
    """Coordinate values of every frame -> ``{label: [S*K] float}``, in A or deg.

    Flat over frames and over the copies of one label.  The copies are
    near-independent, so the pooled floor is only slightly understated.
    """
    out = {}
    for label, idx_A_K in topology.items():
        if len(idx_A_K) == 2:
            d_S_K_3 = pbc.min_image(pos_S_N_3[:, idx_A_K[1]] - pos_S_N_3[:, idx_A_K[0]], cell_3_3)
            out[label] = d_S_K_3.norm(dim=-1).flatten()
        else:
            u_S_K_3 = pbc.min_image(pos_S_N_3[:, idx_A_K[0]] - pos_S_N_3[:, idx_A_K[1]], cell_3_3)
            v_S_K_3 = pbc.min_image(pos_S_N_3[:, idx_A_K[2]] - pos_S_N_3[:, idx_A_K[1]], cell_3_3)
            cos_S_K = (u_S_K_3 * v_S_K_3).sum(-1) / (
                u_S_K_3.norm(dim=-1) * v_S_K_3.norm(dim=-1)
            ).clamp(min=1e-12)
            out[label] = torch.rad2deg(torch.acos(cos_S_K.clamp(-1, 1))).flatten()
    return out


def _subsample(x_Q, max_n: int, seed: int = 0):
    """Deterministic thinning to at most ``max_n`` elements -> ``[min(Q, max_n)]``."""
    if len(x_Q) <= max_n:
        return x_Q
    generator = torch.Generator().manual_seed(seed)
    pick_Q = torch.randperm(len(x_Q), generator=generator)[:max_n]
    return x_Q[pick_Q.to(x_Q.device)]


def internal_coordinate_report(model_S_N_3, reference_R_N_3, z_N, cell_3_3, solute_N=None,
                               temperature: float = 300.0, max_samples: int = 30_000,
                               tolerance: float = 1.3) -> dict:
    """Bond-length and angle distributions per coordinate type: bulk and tail.

    ``t_eff`` is the equipartition temperature of the bulk, from an IQR rather
    than a standard deviation, so a few broken bonds do not dominate it.
    ``tail`` is the fraction past the covalent tolerance.

    ``w1_floor`` and ``t_eff_reference`` are the same two statistics between two
    halves of the reference, at the model's sample size.  ``w1_floor`` is a
    lower bound.  ``t_eff_reference`` is the scatter a perfect model would show.
    ``iqr_model`` and ``iqr_reference`` are the spreads behind ``t_eff``, in A
    or deg.

    Args:
        max_samples: cap on the values entering ``t_eff``/``w1`` and their
            floors (a floor needs two disjoint reference samples of the model's
            size).  ``tail`` ignores the cap.
    """
    from velorean.data.io import COVALENT_RADII

    topology = internal_topology(z_N, reference_R_N_3[0], cell_3_3, solute_N, tolerance)
    model = internal_coordinates(model_S_N_3, cell_3_3, topology)
    reference = internal_coordinates(reference_R_N_3, cell_3_3, topology)
    iqr = lambda x_Q: torch.quantile(x_Q, 0.75) - torch.quantile(x_Q, 0.25)

    out = {}
    for label, idx_A_K in topology.items():
        model_X = _subsample(model[label], max_samples)                # [X]
        reference_Y = _subsample(reference[label], 2 * max_samples)    # [Y], Y <= 2X
        half = len(reference_Y) // 2
        temperature_of = lambda a_Q, b_Q: temperature * float(iqr(a_Q) / iqr(b_Q).clamp(min=1e-12)) ** 2
        row = {
            "t_eff": temperature_of(model_X, reference_Y),
            "t_eff_reference": temperature_of(reference_Y[:half], reference_Y[half:2 * half]),
            "iqr_model": float(iqr(model_X)),
            "iqr_reference": float(iqr(reference_Y)),
            "w1": wasserstein1(model_X, reference_Y),
            "w1_floor": wasserstein1(reference_Y[:half], reference_Y[half:2 * half]),
            "n": int(model[label].numel()),
            "n_reference": int(len(reference_Y)),
        }
        if len(idx_A_K) == 2:  # a bond has a covalent limit, an angle has none
            a, b = idx_A_K[:, 0].tolist()
            limit = tolerance * (COVALENT_RADII.get(int(z_N[a]), 0.8) + COVALENT_RADII.get(int(z_N[b]), 0.8))
            row["tail"] = float((model[label] > limit).float().mean())
            row["tail_reference"] = float((reference[label] > limit).float().mean())
            row["max"] = float(model[label].max())
        out[label] = row
    return out


def energies_of_each_frame(energy_fn, pos_S_N_3, z_N, cells):
    """Potential energy per frame, ``[S, N, 3] -> [S]`` on the CPU.

    ``cells`` is one shared ``[3, 3]`` box or one per frame (NPT).  CPU because
    ``torch.histogram`` runs only there.
    """
    if torch.is_tensor(cells) and cells.ndim == 2:
        cells = [cells] * len(pos_S_N_3)  # S x [3, 3]
    return torch.tensor([float(energy_fn(p, z_N, c)) for p, c in zip(pos_S_N_3, cells)])


def _energy_histograms(model_e_S, gt_e_S, bins: int, half_width_sigma: float = 5.0):
    """Two probability vectors over one shared set of bin edges -> ``[Bi]`` x2.

    The range is ``mean +- 5 sigma`` of the reference, with both samples
    clamped into it so the outer bins act as overflow.  Not a pooled min/max:
    one diverged frame would stretch it until every ordinary frame shares a
    bin.  Probabilities, not densities, to keep the ``log 2`` bound.
    """
    mu, sigma = float(gt_e_S.mean()), float(gt_e_S.std())
    sigma = sigma if sigma > 0 else 1.0  # reference with zero spread
    lo, hi = mu - half_width_sigma * sigma, mu + half_width_sigma * sigma
    counts = [
        torch.histogram(e_S.clamp(lo, hi), bins=bins, range=(lo, hi)).hist
        for e_S in (model_e_S, gt_e_S)
    ]
    return [c / c.sum() for c in counts]  # [Bi] x2


def kl_div(p_Bi, q_Bi) -> float:
    """``KL(p || q)`` in nats, summed over the support of ``p``.

    Empty bins are masked, since ``0 * log(0 / q)`` evaluates to ``nan``.
    """
    keep = p_Bi > 0  # [Bi]
    return float((p_Bi[keep] * torch.log(p_Bi[keep] / q_Bi[keep])).sum())


def jensen_shannon_div(model_e_S, gt_e_S, bins: int = 16) -> float:
    """Jensen-Shannon divergence between two energy samples, in nats [0, log 2].

    Each side is masked by its own support, so model-only bins still count.
    Read next to :func:`jsd_noise_floor`.
    """
    p_Bi, q_Bi = _energy_histograms(model_e_S, gt_e_S, bins)
    m_Bi = 0.5 * (p_Bi + q_Bi)  # [Bi]
    return 0.5 * (kl_div(p_Bi, m_Bi) + kl_div(q_Bi, m_Bi))


def _reference_halves(gt_e_S):
    """Contiguous halves of the reference, since interleaving would hide autocorrelation."""
    half = len(gt_e_S) // 2
    return (gt_e_S[:half], gt_e_S[half:]) if half >= 2 else (None, None)


def jsd_noise_floor(gt_e_S, bins: int = 16) -> float:
    """:func:`jensen_shannon_div` of two samples that are both correct.

    The plug-in estimator is biased upward by ~``(bins - 1) / (4 N_eff)``, and
    autocorrelated frames make ``N_eff`` small.  Two reference halves capture
    both.  The bias scales as ``1 / N``, so the half-split value is halved.
    """
    a, b = _reference_halves(gt_e_S)
    return float("nan") if a is None else 0.5 * jensen_shannon_div(a, b, bins)


def w1_noise_floor(gt_e_S) -> float:
    """The same floor for :func:`wasserstein1`, whose bias scales as ``1/sqrt(N)``."""
    a, b = _reference_halves(gt_e_S)
    return float("nan") if a is None else wasserstein1(a, b) / 2**0.5


def energy_distribution_divergence(
    energy_fn, model_pos_S_N_3, frames_Ss, cell, traj: Trajectory, device, bins: int = 16
) -> dict:
    """Compare generated and reference potential-energy distributions.

    Solute and solvent are scored separately, each as an isolated subsystem
    (solute-solvent terms are dropped), so the solute channel sees a changed
    solute topology directly.

    Args:
        frames_Ss: ``[S]`` reference frame indices, one per rollout step.
        cell: ``[3, 3]`` box the rollout ran in.
        bins: ~``sqrt(S)`` keeps the estimator's bias down.

    Returns:
        ``{"solute": {...}, "solvent": {...}}``, each with ``jsd``,
        ``jsd_noise_floor``, ``w1``, ``w1_sigma`` and ``w1_noise_floor``.
    """
    # traj tensors stay on the CPU, the rollout on `device`: one mask per side.
    solute_N = traj.solute                # [N] CPU, for the reference side
    solute_dev_N = solute_N.to(device)    # [N] on device, for the model side

    gt_pos_S_N_3 = traj.pos[frames_Ss]                            # [S, N, 3] CPU
    gt_cells = [traj.cell_at(int(f)) for f in frames_Ss]          # S x [3, 3], NPT-correct

    out = {}
    for name, mask_N, mask_dev_N in (
        ("solute", solute_N, solute_dev_N),
        ("solvent", ~solute_N, ~solute_dev_N),
    ):
        z_Nx = traj.z[mask_N]  # [Nsu] or [Nsv], sliced like the positions
        model_e_S = energies_of_each_frame(energy_fn, model_pos_S_N_3[:, mask_dev_N], z_Nx, cell)
        gt_e_S = energies_of_each_frame(energy_fn, gt_pos_S_N_3[:, mask_N], z_Nx, gt_cells)

        sigma = float(gt_e_S.std()) or 1.0  # `or` guards a reference with no spread
        w1 = wasserstein1(model_e_S, gt_e_S)
        out[name] = {
            "jsd": jensen_shannon_div(model_e_S, gt_e_S, bins),
            "jsd_noise_floor": jsd_noise_floor(gt_e_S, bins),
            "w1": w1,
            "w1_sigma": w1 / sigma,  # in units of the reference's own spread
            "w1_noise_floor": w1_noise_floor(gt_e_S),
        }
    return out


def rdf(pos, cell, mask_a, mask_b, r_max=8.0, n_bins=100):
    """Radial distribution function ``g_AB(r)`` for one configuration."""
    edge, shift = pbc.neighbor_list(pos, cell, r_max)  # [2, E], [E, 3]
    _, dist = pbc.edge_vectors(pos, edge, shift)  # [E]
    keep = mask_a[edge[1]] & mask_b[edge[0]]  # [E] centre in A, neighbour in B
    counts = torch.histc(dist[keep], bins=n_bins, min=0.0, max=r_max)  # [n_bins]

    edges = torch.linspace(0, r_max, n_bins + 1, device=pos.device)  # [n_bins + 1]
    centres = 0.5 * (edges[1:] + edges[:-1])  # [n_bins]
    shell = 4 * torch.pi * centres**2 * (r_max / n_bins)  # [n_bins] ideal-gas shell volume
    density = mask_b.sum() / pbc.volume(cell)  # scalar
    return centres, counts / (mask_a.sum() * density * shell).clamp(min=1e-12)  # [n_bins] x2


def _contact_pairs(pos_N_3, cell_3_3, cutoff, groups_N=None):
    """Unique nearby pairs, optionally excluding atoms in the same molecule."""
    edge_2_E, shift_E_3 = pbc.neighbor_list(pos_N_3, cell_3_3, cutoff)
    keep_E = edge_2_E[0] < edge_2_E[1]
    if groups_N is not None:
        keep_E &= groups_N[edge_2_E[0]] != groups_N[edge_2_E[1]]
    edge_2_E, shift_E_3 = edge_2_E[:, keep_E], shift_E_3[keep_E]
    return edge_2_E, pbc.edge_vectors(pos_N_3, edge_2_E, shift_E_3)[1]


def min_pair_distance(pos, cell, cutoff=3.0, groups=None) -> float:
    """Closest approach in a configuration.

    Args:
        groups: optional per-atom molecule id.  When given, only pairs in
            different groups are considered.

    Without ``groups`` this is the shortest covalent bond, and with it, the
    intermolecular minimum that detects clashes.  Compare with the reference.
    """
    _, distance_E = _contact_pairs(pos, cell, cutoff, groups)
    return float(distance_E.min()) if len(distance_E) else float(cutoff)


def contact_events(pos_N_3, previous_N_3, cell_3_3, groups_N):
    """Minimum contact plus every sub-1 A pair and its preceding separation."""
    edge_2_E, distance_E = _contact_pairs(pos_N_3, cell_3_3, 3.0, groups_N)
    minimum = float(distance_E.min()) if len(distance_E) else 3.0
    clash_E = distance_E < 1.0
    pair_P_2 = edge_2_E[:, clash_E].T
    previous_P = pbc.min_image(previous_N_3[pair_P_2[:, 0]] - previous_N_3[pair_P_2[:, 1]], cell_3_3).norm(dim=-1)
    events = [dict(atoms=pair, distance_A=distance, previous_distance_A=previous)
              for pair, distance, previous in zip(pair_P_2.tolist(), distance_E[clash_E].tolist(), previous_P.tolist())]
    return minimum, events


def remove_com(displacement_S_N_3, mass_N):
    """Subtract whole-system mass-weighted translation, in unwrapped coordinates."""
    com_S_3 = (displacement_S_N_3 * (mass_N / mass_N.sum())[None, :, None]).sum(-2)
    return displacement_S_N_3 - com_S_3[:, None], com_S_3


def vibration_rms(pos_S_N_3, cell_3_3, mass_N) -> float:
    """RMS about each atom's temporal mean after removing the group's translation [A].

    The group's own COM, so a slab's recoil against the water is not counted.
    """
    steps_S_N_3 = pbc.min_image(pos_S_N_3[1:] - pos_S_N_3[:-1], cell_3_3)
    cum_S_N_3 = torch.cat((torch.zeros_like(pos_S_N_3[:1]), steps_S_N_3.cumsum(0)))
    relative_S_N_3, _ = remove_com(cum_S_N_3, mass_N)
    return float((relative_S_N_3 - relative_S_N_3.mean(0)).square().sum(-1).mean().sqrt())


def msd(displacements: torch.Tensor) -> torch.Tensor:
    """Mean squared displacement vs lag from per-step displacements ``[T, N, 3] -> [T]``."""
    return torch.cumsum(displacements, dim=0).pow(2).sum(-1).mean(-1)


def step_dispersion(displacements_S_N_3: torch.Tensor, sigma_N: torch.Tensor) -> torch.Tensor:
    """Per-step displacement in units of the data's own step -> ``[S]``.

    Args:
        displacements_S_N_3: per-step displacements, already minimum-imaged.  A
            rollout wraps its positions, so a raw coordinate difference across a
            boundary is of the order of a box length.
        sigma_N: ``[N]`` per-atom sigma_x, the position channel of the scaler.
    """
    return (displacements_S_N_3.pow(2).sum(-1) / (3.0 * sigma_N.pow(2))).mean(-1)


def correlation_factor(displacements_S_N_3: torch.Tensor) -> float:
    """How far the chain departs from a free random walk -> scalar."""
    total = float(torch.cumsum(displacements_S_N_3, dim=0)[-1].pow(2).sum(-1).mean())
    per_step = float(displacements_S_N_3.pow(2).sum(-1).mean())
    return total / (len(displacements_S_N_3) * per_step) if per_step > 0 else float("nan")


def kinetic_temperature_per_species(velocities_S_N_3, mass_N, z_N) -> dict:
    """Kinetic temperature of each species over a track -> ``{Z: K}``.

    S ... frames, N ... atoms.  Per species because the overall value hides
    a cold species.  COM momentum is removed first, since bulk drift is not thermal.
    """
    from velorean.data.trajectory import KB

    velocities_S_N_3, _ = remove_com(velocities_S_N_3, mass_N)
    out = {}
    for z in torch.unique(z_N):
        keep_N = z_N == z
        energy = (mass_N[keep_N][None, :, None] * velocities_S_N_3[:, keep_N] ** 2).sum()
        out[int(z)] = float(energy / (3 * int(keep_N.sum()) * len(velocities_S_N_3) * KB))
    return out


def velocity_autocorrelation(velocities_S_N_3: torch.Tensor, max_lag: int) -> list[float]:
    """``<v(s).v(s+k)> / <v.v>`` for k = 1..max_lag -> ``[<= max_lag]``.

    S ... frames, N ... atoms.  Separates a correct velocity from one that
    ignores or copies its predecessor, which the velocity histogram cannot.
    """
    denominator = velocities_S_N_3.pow(2).sum(-1).mean()
    if denominator <= 0:
        return []
    return [float((velocities_S_N_3[:-k] * velocities_S_N_3[k:]).sum(-1).mean() / denominator)
            for k in range(1, min(max_lag, len(velocities_S_N_3) - 1) + 1)]


def velocity_step_correlation(velocities_S_N_3, displacements_S_N_3) -> float:
    """Cosine between ``v(s)`` and the step it precedes -> scalar.

    Both are zero-mean by isotropy, so this is their correlation.  Pass the
    velocities one frame short: entry ``s`` must precede displacement ``s``.
    """
    v_P_3 = velocities_S_N_3.reshape(-1, 3)
    d_P_3 = displacements_S_N_3.reshape(-1, 3)
    scale = v_P_3.norm() * d_P_3.norm()
    return float((v_P_3 * d_P_3).sum() / scale) if scale > 0 else float("nan")


def energy_drift(energy_fn, configurations, cell, traj, ref_frames, device="cpu") -> dict:
    """Potential energy of generated configurations against the reference band.

    Drift is in units of the reference energy's std over the same window.

    Args:
        configurations: generated positions, ``[N, 3]`` each.
        cell: ``[3, 3]`` box they live in.
        ref_frames: trajectory frame indices spanning the same time window.

    Returns:
        ``potential_energy`` (one per configuration), the band's
        ``..._reference_mean`` / ``..._reference_std``, and
        ``energy_drift_sigma``.
    """
    z = traj.z.to(device)
    ref = np.array([  # [len(ref_frames)] reference energies
        float(energy_fn(traj.pos[int(f)].to(device), z, traj.cell_at(int(f)).to(device)))
        for f in ref_frames
    ])
    energies = [float(energy_fn(x, z, cell)) for x in configurations]
    sigma = float(ref.std()) or 1.0  # `or` guards a band with no spread at all
    return {
        "potential_energy": energies,
        "potential_energy_reference_mean": float(ref.mean()),
        "potential_energy_reference_std": float(ref.std()),
        "energy_drift_sigma": [(e - ref.mean()) / sigma for e in energies],
    }


def kinetic_temperature(vel: torch.Tensor, mass: torch.Tensor) -> float:
    """Instantaneous kinetic temperature in K of generated velocities."""
    from velorean.data.trajectory import KB

    return float((mass[:, None] * vel**2).sum() / (3 * len(mass) * KB))


def baseline_predictions(batch: dict, sigma_x: torch.Tensor, lag_ps: float, n_samples: int):
    """Reference predictors of the displacement, shaped like model samples.

    * ``gaussian``: isotropic noise with the per-species variance, blind to the
      configuration.
    * ``ballistic``: ``v(t) * tau``, exact as ``tau -> 0``.
    """
    m = batch["x0"].shape[0]
    zeros = torch.zeros(n_samples, m, 3, device=batch["x0"].device)
    out = {"gaussian": torch.randn_like(zeros) * sigma_x[None, :, None]}
    if "v0" in batch:
        out["ballistic"] = batch["v0"][None].expand(n_samples, -1, -1) * lag_ps
    return out
