"""LaTeX tables for methanol in water: curriculum against no curriculum.

Reads ``eval_<tag>.json`` from every seed of both arms (``nocurr_seed<N>`` and
``curr_seed<N>`` under ``--sweep``, as written by systems/methanol/evaluate.py)
and prints the structure and kinetics tables, mean +- s.d. over seeds:

    python systems/methanol/paper_tables.py --require-seeds 3 --expected-rollout-chains 8
    python systems/methanol/paper_tables.py --summary     # + seed-paired read-out

The LaTeX goes to stdout and to ``<sweep>/paper_tables_<tag>.tex``.

All bonds are flexible, so all eight internal coordinates are reported as
T_eff.  The MD column compares two halves of the reference window with each
other and shows its sampling noise.
"""

import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: (column label, run-directory prefix), with runs named ``<prefix>_seed<N>``.
ARMS = (("No curr.", "nocurr"), ("Curr.", "curr"))

#: (group heading, [(LaTeX label, key in rollout.chains.internal)])
INTERNAL = (
    ("Methanol", (("C--O", "C-O (solute)"), ("C--O--H", "C-O-H (solute)"),
                  ("H--C--H", "H-C-H (solute)"), ("H--C--O", "H-C-O (solute)"),
                  ("C--H", "C-H (solute)"), ("O--H", "H-O (solute)"))),
    ("Water", (("O--H", "H-O (solvent)"), ("H--O--H", "H-O-H (solvent)"))),
)

def kinetics() -> tuple:
    """(label, report -> ratio to MD), where every row's target is 1."""
    return (
        ("Step dispersion, methanol", lambda r: r["summary"]["displacement"]["solute_step_dispersion_ratio"]),
        ("Step dispersion, water", lambda r: r["summary"]["displacement"]["solvent_step_dispersion_ratio"]),
        ("Diffusion, water", lambda r: r["summary"]["displacement"]["solvent_diffusion_ratio"]),
        # The unsuffixed correlation_factor is the solvent's (evaluate.rollout_report)
        # and the solute's is correlation_factor_solute.  Both are means over chains.
        ("$f$, water", lambda r: r["rollout"]["correlation_factor"] / r["rollout"]["correlation_factor_reference"]),
    )


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def internal(report: dict, key: str) -> dict:
    return report["rollout"]["chains"]["internal"][key]


def closest_q05(report: dict) -> float:
    return report["rollout"]["chains"]["min_pair_distance_q05"]


def closest_min(report: dict) -> float:
    return statistics.mean(report["rollout"]["chains"]["min_pair_distance"])


def load_arm(sweep: Path, prefix: str, tag: str) -> dict:
    """seed -> report for every ``<prefix>_seed*`` run in the sweep."""
    runs = sorted(sweep.glob(f"{prefix}_seed*"))
    if not runs:
        raise SystemExit(f"no runs matching {sweep}/{prefix}_seed*")
    missing = [r.name for r in runs if not (r / f"eval_{tag}.json").exists()]
    if missing:
        raise SystemExit(f"no eval_{tag}.json in: {', '.join(missing)}")
    return {int(r.name.rsplit("_seed", 1)[1]): json.loads((r / f"eval_{tag}.json").read_text()) for r in runs}


def parse_arm(value: str) -> tuple[str, str]:
    """An explicit display label and run prefix, e.g. ``Curriculum=curr``."""
    label, separator, prefix = value.partition("=")
    if not separator or not label.strip() or not prefix.strip():
        raise argparse.ArgumentTypeError("--arm must be LABEL=PREFIX with both parts nonempty")
    return label.strip(), prefix.strip()


def reference_metadata(report: dict) -> dict:
    """Available sampling/reference metadata, without generated-model statistics."""
    ro = report["rollout"]
    chains = ro["chains"]
    displacement = chains.get("displacement", {})
    reference = displacement.get("reference", {})
    return {
        **{key: report.get(key) for key in ("tau_ps", "eval_lag", "n_frames", "n_samples",
                                           "eval_seed", "rollout_seed", "reference_temperature")},
        "rollout_steps": ro.get("steps_requested"),
        "n_chains": chains.get("n_chains"),
        "start_frames": chains.get("start_frame"),
        "reference_step_ps": displacement.get("step_ps"),
        "reference_windows": displacement.get("n_windows"),
        "reference_window_steps": reference.get("n_steps_all"),
        "closest_reference_min": ro.get("min_pair_distance_reference_window"),
        "closest_reference_q05": ro.get("min_pair_distance_reference_q05"),
        "internal_reference": {k: v.get("t_eff_reference") for k, v in chains["internal"].items()},
    }


def validate_reports(arms: list, expected_rollout_chains: int | None = None) -> dict:
    """Require a shared MD reference and sampling protocol before pooling seeds."""
    reference = arms[0][1][0]
    expected = reference_metadata(reference)
    for label, reports in arms:
        for index, report in enumerate(reports):
            metadata = reference_metadata(report)
            differences = [key for key in expected if metadata[key] != expected[key]]
            if differences:
                raise SystemExit(f"reports disagree on the MD reference/sampling protocol "
                                 f"({label}, report {index + 1}): {', '.join(differences)}")
            if expected_rollout_chains is not None:
                chains = report["rollout"]["chains"]
                actual = chains.get("n_chains")
                if (actual != expected_rollout_chains
                        or len(chains.get("start_frame", [])) != expected_rollout_chains
                        or len(chains.get("steps_survived", [])) != expected_rollout_chains):
                    raise SystemExit(f"{label}, report {index + 1}: expected "
                                     f"{expected_rollout_chains} rollout chains, got {actual}")
    return reference


def mean_sd(values, fmt: str) -> str:
    return f"${statistics.mean(values):{fmt}} \\pm {statistics.stdev(values):{fmt}}$"


def tables(arms: list, reference: dict) -> str:
    """Both tables as one LaTeX string. ``arms`` is [(label, [report per seed])]."""
    n = len(arms[0][1])
    tau = f"{reference['tau_ps']:g}"
    ro = reference["rollout"]
    n_columns = 3 + len(arms)
    structure_columns = "ll" + "c" * (1 + len(arms))
    kinetics_columns = "l" + "c" * len(arms)
    n_runs = WORDS.get(n, n)
    # Full column headings for the two default arms.
    legacy_labels = {"No curr.": "No curriculum", "Curr.": "Curriculum"}
    kinetics_labels = [legacy_labels.get(label, label) for label, _ in arms]

    s = [r"\begin{table}[t]", r"\centering",
         r"\caption{Structural statistics from " f"{ro['steps_requested']}" r"-step rollouts at $\Delta = " f"{tau}" r"$\,ps,"
         r" using the held-out final 1\,ns of the MD trajectory as the reference. Internal-coordinate distribution widths are",
         r"summarized by $T_\mathrm{eff} = 300\,\mathrm{K}\,(\mathrm{IQR}_\mathrm{model}/\mathrm{IQR}_\mathrm{MD})^2$."
         r" The MD column compares the two halves of that reference and shows its sampling noise."
         r" RDF $L_1$ is the mean absolute difference between the all-atom $g(r)$ one step after an MD frame"
         r" and the MD's. Closest-approach minima are averaged over rollout chains. Mean $\pm$ s.d.\ across " f"{n_runs} training runs." "}",
         r"\label{tab:methanol-structure}", r"\begin{tabular}{" + structure_columns + "}", r"\toprule",
         " & & MD & " + " & ".join(label for label, _ in arms) + r" \\", r"\midrule"]
    for group, rows in INTERNAL:
        s.append(r"\multicolumn{" + str(n_columns) + r"}{l}{\emph{" f"{group}" r", $T_\mathrm{eff}$ (K)}} \\")
        for label, key in rows:
            md = f"{internal(reference, key)['t_eff_reference']:.0f}"
            cells = [mean_sd([internal(r, key)["t_eff"] for r in reports], ".0f") for _, reports in arms]
            s.append(f" & {label} & {md} & " + " & ".join(cells) + r" \\")
    s.append(r"\midrule")
    for label, md, fn, fmt in (
            (r"RDF $L_1$ (one step)", "0", lambda r: r["rdf_l1"], ".3f"),
            (r"Closest approach, q5\ (\AA)", f"{ro['min_pair_distance_reference_q05']:.2f}", closest_q05, ".2f"),
            (r"Closest approach, min (\AA)", f"{ro['min_pair_distance_reference_window']:.2f}", closest_min, ".2f")):
        cells = [mean_sd([fn(r) for r in reports], fmt) for _, reports in arms]
        s.append(f"\\multicolumn{{2}}{{l}}{{{label}}} & {md} & " + " & ".join(cells) + r" \\")
    s += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    s += [r"\begin{table}[t]", r"\centering",
          r"\caption{Kinetic statistics from the same " f"{ro['steps_requested']}" r"-step rollouts at $\Delta = " f"{tau}"
          r"$\,ps, expressed as model-to-MD ratios (MD $= 1$). $f$ is the translational correlation factor of water."
          + r" Results are means $\pm$ s.d.\ across " f"{n_runs} training runs." "}",
          r"\label{tab:methanol-dynamics}", r"\begin{tabular}{" + kinetics_columns + "}", r"\toprule",
          " & " + " & ".join(kinetics_labels) + r" \\", r"\midrule"]
    for label, fn in kinetics():
        s.append(f"{label} & " + " & ".join(mean_sd([fn(r) for r in reports], ".2f") for _, reports in arms) + r" \\")
    s += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(s)


def summary(seeds: list, arms: list, reference: dict) -> str:
    """Per-seed paired read-out: second arm minus first, and how many seeds it is closer to MD."""
    rows = [(f"T_eff {group} {label.replace('--', '-')}", lambda r, k=key: internal(r, k)["t_eff"], 300.0)
            for group, pairs in INTERNAL for label, key in pairs]
    ro = reference["rollout"]
    rows += [("RDF L1", lambda r: r["rdf_l1"], 0.0),
             ("closest q5", closest_q05, ro["min_pair_distance_reference_q05"]),
             ("closest min", closest_min, ro["min_pair_distance_reference_window"])]
    rows += [(label.replace("$", ""), fn, 1.0) for label, fn in kinetics()]
    if len(arms) > 2:
        return "\n\n".join(summary(seeds, [arms[0], other], reference) for other in arms[1:])
    if len(arms) == 1:
        label, reports = arms[0]
        out = [f"seeds {seeds}, {label}: mean +/- s.d. across training runs",
               f"{'metric':28s} {'target':>7s} {'mean':>10s} {'s.d.':>10s}"]
        for metric, fn, target in rows:
            values = [fn(report) for report in reports]
            out.append(f"{metric:28s} {target:7.3g} {statistics.mean(values):10.4g} {statistics.stdev(values):10.4g}")
        return "\n".join(out)
    (a_label, a), (b_label, b) = arms
    out = [f"seeds {seeds}, diff = {b_label} - {a_label}, closer = seeds where {b_label} is nearer the MD target",
           f"{'metric':28s} {'target':>7s} {a_label:>10s} {b_label:>10s}   per-seed diff            closer"]
    for label, fn, target in rows:
        va, vb = [fn(r) for r in a], [fn(r) for r in b]
        closer = sum(abs(y - target) < abs(x - target) for x, y in zip(va, vb))
        diffs = " ".join(f"{y - x:+.3g}" for x, y in zip(va, vb))
        out.append(f"{label:28s} {target:7.3g} {statistics.mean(va):10.4g} {statistics.mean(vb):10.4g}"
                   f"   {diffs:24s} {closer}/{len(va)}")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", type=Path, default=REPO / "runs/methanol")
    p.add_argument("--tag", default="paper", help="read eval_<tag>.json")
    p.add_argument("--out", type=Path, default=None, help="default <sweep>/paper_tables_<tag>.tex")
    p.add_argument("--summary", action="store_true", help="also print the seed-paired read-out")
    p.add_argument("--arm", action="append", type=parse_arm, metavar="LABEL=PREFIX",
                   help="repeat for one or more custom model arms (default: no curriculum and curriculum)")
    p.add_argument("--require-seeds", type=int, default=None,
                   help="require exactly this many independent training seeds per arm (e.g. 3 for the paper)")
    p.add_argument("--expected-rollout-chains", type=int, default=None,
                   help="require this many recorded rollout chains in every report (e.g. 8 for the paper)")
    args = p.parse_args()

    if args.require_seeds is not None and args.require_seeds < 2:
        p.error("--require-seeds must be at least 2 for a standard deviation")
    if args.expected_rollout_chains is not None and args.expected_rollout_chains < 1:
        p.error("--expected-rollout-chains must be positive")
    loaded = [(label, load_arm(args.sweep, prefix, args.tag)) for label, prefix in (args.arm or ARMS)]
    seeds = sorted(loaded[0][1])
    if any(sorted(by_seed) != seeds for _, by_seed in loaded):
        raise SystemExit("the arms were not run at the same seeds: " +
                         ", ".join(f"{label} {sorted(by_seed)}" for label, by_seed in loaded))
    if len(seeds) < 2:
        raise SystemExit("need at least two seeds per arm for a standard deviation")
    if args.require_seeds is not None and len(seeds) != args.require_seeds:
        raise SystemExit(f"expected {args.require_seeds} training seeds per arm, found {len(seeds)}: {seeds}")
    arms = [(label, [by_seed[s] for s in seeds]) for label, by_seed in loaded]

    # The MD column is taken from one report, so every report must agree on it.
    reference = validate_reports(arms, args.expected_rollout_chains)

    latex = tables(arms, reference)
    out = args.out or args.sweep / f"paper_tables_{args.tag}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex + "\n")
    print(latex)
    print(f"\n% written to {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    if args.summary:
        print("\n" + summary(seeds, arms, reference))


if __name__ == "__main__":
    main()
