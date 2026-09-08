"""
Full experimental protocol for the paper, run at a common replication level.

Every arm below is repeated over the same five seeds, so that no reported quantity rests on a
single draw and the arms are directly comparable:

  Arm A  Q-learning roster (2 Q-learners + AllC + AllD + majority-TFT), post-burn-in tail:
         sliding-window policy entropy, I(observation; action) per agent, and pairwise transfer
         entropy with surrogate significance testing.
  Arm B  Ablation: the identical transfer-entropy pipeline on the identical data with the
         burn-in exclusion switched off. This is the measured counterpart of the paper's
         stationarity precondition; it is what makes the "skipping burn-in inflates the
         false-positive rate" claim an experimental result rather than an anecdote.
  Arm C  Null control: agent pairs assembled post hoc from provably independent, non-interacting
         runs, so the true directed influence is zero by construction. Run both with burn-in
         (the recommended procedure) and without (the ablation), giving a 2x2 design with Arm A/B.
  Arm D  Evolved Markov-brain animats: an independent evolutionary run per seed, then
         I(observation; action) on the evolved roster, plus integrated information and causal
         autonomy of the fittest genome (the one architecture here exposing a full TPM).

Writes results/all_experiments_summary.json and regenerates the manuscript figures.

Run with the GameBrains venv interpreter:
    "<gametheoretic platform>/gamebrains/.venv/Scripts/python.exe" run_all_experiments.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from case_study import (
    QL_ROUNDS_DEFAULT,
    BURN_IN_DEFAULT,
    _entropy_bits_mm,
    bootstrap_ci_entropy,
    entropy_convergence,
    make_entropy_figure,
    phi_autonomy_illustration,
    run_markovbrain_experiment,
    run_qlearning_experiment,
    tail_records,
    te_validation,
)
from gamebrains.metrics.information import mutual_information_per_agent

SEEDS = list(range(100))
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
FIG_DIR = HERE.parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


def _stats(values) -> dict:
    arr = np.asarray(list(values), dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


# --- figures ------------------------------------------------------------------------------------

def make_mi_figure(labels, means, sds, out_path: Path) -> None:
    """MI per agent as mean +/- sd across seeds. Colour separates the three architectures so the
    figure carries the same architectural comparison the text makes."""
    colors = []
    for lab in labels:
        if lab.startswith("Q"):
            colors.append("#1f5c99")        # tabular RL
        elif lab.startswith("MB"):
            colors.append("#b5541f")        # evolved Markov brain
        else:
            colors.append("#5c8a6b")        # fixed rule
    plt.figure(figsize=(5.0, 3.0))
    plt.bar(labels, means, yerr=sds, capsize=4, color=colors,
            error_kw={"ecolor": "#333333", "elinewidth": 1})
    plt.ylabel("MI(observation; action)\n(bits)")
    plt.xticks(rotation=30, ha="right", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#1f5c99", "#5c8a6b", "#b5541f")]
    plt.legend(handles, ["tabular RL", "fixed rule", "evolved Markov brain"],
               fontsize=7, frameon=False, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def make_te_figure(real_bi, ctrl_bi, real_nb, ctrl_nb, out_path: Path) -> None:
    """2x2 design: real vs null control, recommended procedure vs burn-in ablation. The control
    bars are the ones that matter: with the precondition applied the null control sits at the
    nominal alpha, without it the same pairs are flagged almost every time."""
    x = np.arange(2)
    w = 0.36
    plt.figure(figsize=(4.6, 3.0))
    plt.bar(x - w / 2, [real_bi["mean"], ctrl_bi["mean"]], w,
            yerr=[real_bi["sd"], ctrl_bi["sd"]], capsize=4,
            color="#3d6b8a", label="burn-in excluded (recommended)",
            error_kw={"ecolor": "#333333", "elinewidth": 1})
    plt.bar(x + w / 2, [real_nb["mean"], ctrl_nb["mean"]], w,
            yerr=[real_nb["sd"], ctrl_nb["sd"]], capsize=4,
            color="#b5541f", label="burn-in included (ablation)",
            error_kw={"ecolor": "#333333", "elinewidth": 1})
    plt.axhline(0.05, color="gray", linestyle="--", linewidth=1)
    plt.text(1.42, 0.075, r"nominal $\alpha$=0.05", fontsize=7, color="gray", ha="right")
    plt.xticks(x, ["Real roster\n(true links present)", "Null control\n(no true link)"], fontsize=8)
    plt.ylabel("fraction of pairs\nsurrogate-significant")
    plt.ylim(0, 1.12)
    plt.legend(fontsize=7, frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# --- main ---------------------------------------------------------------------------------------

CHECKPOINT = OUT_DIR / "all_experiments_checkpoint.jsonl"


def _load_checkpoint() -> list[dict]:
    """Per-seed records already computed, one JSON object per line.

    A full 100-seed sweep takes over an hour, and an interrupted run previously lost everything.
    Each seed is appended as soon as it finishes, so a re-run resumes instead of restarting.
    Delete the checkpoint file to force a clean sweep.
    """
    if not CHECKPOINT.exists():
        return []
    done = []
    with open(CHECKPOINT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.append(json.loads(line))
    return done


def main() -> None:
    per_seed: list[dict] = _load_checkpoint()
    completed = {r["seed"] for r in per_seed}
    if completed:
        print(f"Resuming: {len(completed)} seed(s) already in {CHECKPOINT.name}")

    for seed in SEEDS:
        if seed in completed:
            continue
        print(f"[seed {seed}] Arm A/B/C: Q-learning roster + TE (burn-in and ablation)...")
        ql_records, ql_roster = run_qlearning_experiment(rounds=QL_ROUNDS_DEFAULT, seed=seed)
        ql_tail = tail_records(ql_records, burn_in=BURN_IN_DEFAULT)

        xs, ys = entropy_convergence(ql_records, agent_index=0, window=200, step=100)
        ci_low, ci_high = bootstrap_ci_entropy(ql_records["actions"][:, 0], window=200, seed=seed)
        mi_ql = mutual_information_per_agent(ql_tail)

        # Arm A + C(burn-in): recommended procedure.
        te_bi = te_validation(ql_tail, rounds=QL_ROUNDS_DEFAULT,
                              burn_in=BURN_IN_DEFAULT, seed=seed)
        # Arm B + C(no burn-in): identical pipeline, precondition switched off.
        te_nb = te_validation(ql_records, rounds=QL_ROUNDS_DEFAULT,
                              burn_in=0, seed=seed)

        print(f"[seed {seed}] Arm D: evolving Markov-brain animats (+ Phi/autonomy)...")
        mb_records, mb_roster, mb_best, mb_evo = run_markovbrain_experiment(rounds=5000, seed=seed)
        mi_mb = mutual_information_per_agent(mb_records)
        # Behavioural statistics for the animats. These are what make the near-zero MI
        # interpretable: MI(obs; action) <= H(action), so an agent whose action is almost
        # constant cannot show appreciable MI regardless of what it observes.
        mb_actions = mb_records["actions"]
        mb_coop = {a.name: float(mb_actions[:, i].mean()) for i, a in enumerate(mb_roster)}
        mb_hact = {a.name: float(_entropy_bits_mm(mb_actions[:, i]))
                   for i, a in enumerate(mb_roster)}
        try:
            phi = phi_autonomy_illustration(mb_best)
        except Exception as exc:                                  # pragma: no cover
            phi = {"error": str(exc)}

        def frac(res, key_n="n_significant_pairs", key_d="n_pairs"):
            return res[key_n] / res[key_d] if res[key_d] else 0.0

        per_seed.append({
            "seed": seed,
            "entropy_first_window_bits": float(ys[0]),
            "entropy_last_window_bits": float(ys[-1]),
            "entropy_tail_ci95": [ci_low, ci_high],
            "mi_qlearning_roster": dict(zip([a.name for a in ql_roster], mi_ql["bits_by_agent"])),
            "mi_markovbrain_roster": dict(zip([a.name for a in mb_roster], mi_mb["bits_by_agent"])),
            "markovbrain_cooperation_rate": mb_coop,
            "markovbrain_action_entropy_bits": mb_hact,
            "markovbrain_fitness_best": float(mb_evo.fitness.max()),
            "markovbrain_fitness_avg": float(mb_evo.fitness.mean()),
            "phi_autonomy_best_genome": phi,
            "te_burnin_real_fraction": frac(te_bi["real"]),
            "te_burnin_real_n_sig": te_bi["real"]["n_significant_pairs"],
            "te_burnin_real_n_pairs": te_bi["real"]["n_pairs"],
            "te_burnin_control_fraction": te_bi["control"]["fraction_significant"],
            "te_burnin_control_n_sig": te_bi["control"]["n_significant"],
            "te_burnin_control_n_pairs": te_bi["control"]["n_pairs"],
            "te_noburnin_real_fraction": frac(te_nb["real"]),
            "te_noburnin_real_n_sig": te_nb["real"]["n_significant_pairs"],
            "te_noburnin_real_n_pairs": te_nb["real"]["n_pairs"],
            "te_noburnin_control_fraction": te_nb["control"]["fraction_significant"],
            "te_noburnin_control_n_sig": te_nb["control"]["n_significant"],
            "te_noburnin_control_n_pairs": te_nb["control"]["n_pairs"],
            "te_burnin_real_by_pair": {f"{i}->{j}": v
                                       for (i, j), v in te_bi["real"]["by_pair"].items()},
        })
        with open(CHECKPOINT, "a", encoding="utf-8") as f:
            f.write(json.dumps(per_seed[-1]) + "\n")
        print(f"           burn-in:  real {te_bi['real']['n_significant_pairs']}"
              f"/{te_bi['real']['n_pairs']}, control {te_bi['control']['n_significant']}"
              f"/{te_bi['control']['n_pairs']}")
        print(f"           ablation: real {te_nb['real']['n_significant_pairs']}"
              f"/{te_nb['real']['n_pairs']}, control {te_nb['control']['n_significant']}"
              f"/{te_nb['control']['n_pairs']}")

    # --- aggregate -------------------------------------------------------------------------
    per_seed.sort(key=lambda r: r["seed"])
    ql_names = list(per_seed[0]["mi_qlearning_roster"].keys())
    mb_names = list(per_seed[0]["mi_markovbrain_roster"].keys())

    summary = {
        "seeds": SEEDS,
        "protocol": {
            "ql_training_rounds": QL_ROUNDS_DEFAULT,
            "burn_in_round": BURN_IN_DEFAULT,
            "surrogates_per_pair": 200,
            "alpha": 0.05,
            "control_pairs_per_seed": per_seed[0]["te_burnin_control_n_pairs"],
        },
        "entropy_first_window_bits": _stats(r["entropy_first_window_bits"] for r in per_seed),
        "entropy_last_window_bits": _stats(r["entropy_last_window_bits"] for r in per_seed),
        "mi_qlearning_roster": {n: _stats(r["mi_qlearning_roster"][n] for r in per_seed)
                                for n in ql_names},
        "mi_markovbrain_roster": {n: _stats(r["mi_markovbrain_roster"][n] for r in per_seed)
                                  for n in mb_names},
        "markovbrain_cooperation_rate_pooled": _stats(
            v for r in per_seed for v in r["markovbrain_cooperation_rate"].values()),
        "markovbrain_action_entropy_pooled_bits": _stats(
            v for r in per_seed for v in r["markovbrain_action_entropy_bits"].values()),
        "markovbrain_fitness_best": _stats(r["markovbrain_fitness_best"] for r in per_seed),
        "phi_best_genome": _stats(r["phi_autonomy_best_genome"]["phi"] for r in per_seed
                                  if "phi" in r["phi_autonomy_best_genome"]),
        "causal_autonomy_best_genome_bits": _stats(
            r["phi_autonomy_best_genome"]["causal_autonomy_bits"] for r in per_seed
            if "causal_autonomy_bits" in r["phi_autonomy_best_genome"]),
        "te_burnin_real_fraction": _stats(r["te_burnin_real_fraction"] for r in per_seed),
        "te_burnin_control_fraction": _stats(r["te_burnin_control_fraction"] for r in per_seed),
        "te_noburnin_real_fraction": _stats(r["te_noburnin_real_fraction"] for r in per_seed),
        "te_noburnin_control_fraction": _stats(r["te_noburnin_control_fraction"] for r in per_seed),
        "te_burnin_control_pooled": {
            "n_significant": sum(r["te_burnin_control_n_sig"] for r in per_seed),
            "n_pairs": sum(r["te_burnin_control_n_pairs"] for r in per_seed),
        },
        "te_noburnin_control_pooled": {
            "n_significant": sum(r["te_noburnin_control_n_sig"] for r in per_seed),
            "n_pairs": sum(r["te_noburnin_control_n_pairs"] for r in per_seed),
        },
        "per_seed": per_seed,
    }
    for k in ("te_burnin_control_pooled", "te_noburnin_control_pooled"):
        d = summary[k]
        d["fraction"] = d["n_significant"] / d["n_pairs"] if d["n_pairs"] else 0.0

    with open(OUT_DIR / "all_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- figures ---------------------------------------------------------------------------
    xs, ys = entropy_convergence(
        run_qlearning_experiment(rounds=QL_ROUNDS_DEFAULT, seed=SEEDS[0])[0],
        agent_index=0, window=200, step=100)
    ci = per_seed[0]["entropy_tail_ci95"]
    make_entropy_figure(xs, ys, ci[0], ci[1], BURN_IN_DEFAULT,
                        FIG_DIR / "case_study_entropy_convergence.png")

    labels = ql_names + mb_names
    means = [summary["mi_qlearning_roster"][n]["mean"] for n in ql_names] + \
            [summary["mi_markovbrain_roster"][n]["mean"] for n in mb_names]
    sds = [summary["mi_qlearning_roster"][n]["sd"] for n in ql_names] + \
          [summary["mi_markovbrain_roster"][n]["sd"] for n in mb_names]
    make_mi_figure(labels, means, sds, FIG_DIR / "case_study_mi_comparison.png")

    make_te_figure(summary["te_burnin_real_fraction"], summary["te_burnin_control_fraction"],
                   summary["te_noburnin_real_fraction"], summary["te_noburnin_control_fraction"],
                   FIG_DIR / "case_study_te_validation.png")

    # --- console report ----------------------------------------------------------------------
    print(f"\n=== Across seeds {SEEDS} ===")
    e0, e1 = summary["entropy_first_window_bits"], summary["entropy_last_window_bits"]
    print(f"  entropy first / last window : {e0['mean']:.3f}+/-{e0['sd']:.3f} -> "
          f"{e1['mean']:.3f}+/-{e1['sd']:.3f} bits")
    for n in ql_names:
        s = summary["mi_qlearning_roster"][n]
        print(f"  MI {n:6s} (QL roster)      : {s['mean']:.4f} +/- {s['sd']:.4f}")
    for n in mb_names:
        s = summary["mi_markovbrain_roster"][n]
        print(f"  MI {n:6s} (animat roster)  : {s['mean']:.4f} +/- {s['sd']:.4f}")
    cr = summary["markovbrain_cooperation_rate_pooled"]
    ha = summary["markovbrain_action_entropy_pooled_bits"]
    print(f"  animat cooperation rate     : {cr['mean']:.4f} +/- {cr['sd']:.4f} "
          f"(max {cr['max']:.4f})")
    print(f"  animat H(action)            : {ha['mean']:.4f} +/- {ha['sd']:.4f} bits "
          f"(max {ha['max']:.4f}) <- upper bound on their MI")
    p, a = summary["phi_best_genome"], summary["causal_autonomy_best_genome_bits"]
    print(f"  Phi (best genome)           : {p['mean']:.4f} +/- {p['sd']:.4f} "
          f"(range {p['min']:.4f}-{p['max']:.4f})")
    print(f"  causal autonomy             : {a['mean']:.3f} +/- {a['sd']:.3f} bits")
    tb, cb = summary["te_burnin_real_fraction"], summary["te_burnin_control_fraction"]
    tn, cn = summary["te_noburnin_real_fraction"], summary["te_noburnin_control_fraction"]
    print(f"  TE burn-in   real / control : {tb['mean']:.3f} / {cb['mean']:.3f}")
    print(f"  TE ablation  real / control : {tn['mean']:.3f} / {cn['mean']:.3f}")
    print(f"  control pooled  burn-in     : {summary['te_burnin_control_pooled']['n_significant']}"
          f"/{summary['te_burnin_control_pooled']['n_pairs']} = "
          f"{summary['te_burnin_control_pooled']['fraction']:.4f}")
    print(f"  control pooled  ablation    : "
          f"{summary['te_noburnin_control_pooled']['n_significant']}"
          f"/{summary['te_noburnin_control_pooled']['n_pairs']} = "
          f"{summary['te_noburnin_control_pooled']['fraction']:.4f}")
    print(f"\nWrote {OUT_DIR / 'all_experiments_summary.json'}")


if __name__ == "__main__":
    main()
