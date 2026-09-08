"""
Self-contained, reproducible case study for the information-theoretic measures reported in the
manuscript. Imports GameBrains (../../gametheoretic platform/gamebrains) purely as a
library for its game engine and agents -- no modifications made to that codebase. All
entropy/MI/TE analysis specific to this paper's illustrative examples lives in this file;
MI and TE themselves are computed by GameBrains' own validated metrics/information.py
(discrete plug-in + Miller-Madow, TE with 200-surrogate significance test), imported directly
rather than reimplemented, since that module already exists, is tested, and is the right tool.

Run with the GameBrains venv interpreter (already has numpy/scipy/matplotlib):
    "<gametheoretic platform>/gamebrains/.venv/Scripts/python.exe" case_study.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from gamebrains.agents.classic import AllC, AllD, MajorityTFT
from gamebrains.agents.markov_brain import MarkovBrainAgent
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.agents.markov_brain import crossover as mb_crossover
from gamebrains.agents.markov_brain import spawn as mb_spawn
from gamebrains.engine.evolution import EvolutionConfig, evolve
from gamebrains.engine.runner import run_match
from gamebrains.games.public_goods import PublicGoodsGame
from gamebrains.metrics.information import mutual_information_per_agent, transfer_entropy_pairwise

SEED = 0

# Training length and burn-in cutoff, shared with multiseed_robustness.py so both scripts run the
# identical protocol. epsilon_decay=0.9995 reaches epsilon_min=0.02 at ~7823 rounds; MI/TE are
# computed only on the post-burn-in tail (see run_qlearning_experiment).
QL_ROUNDS_DEFAULT = 12000
BURN_IN_DEFAULT = 8000
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "figures"
OUT_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


def _entropy_bits_mm(symbols: np.ndarray) -> float:
    """Miller-Madow-corrected discrete plug-in entropy, in bits -- same estimator as GameBrains'
    metrics/information.py, used here for the sliding-window policy-entropy curve (a per-agent,
    over-training-time use case that module does not cover).
    """
    n = symbols.size
    counts = np.bincount(symbols)
    counts = counts[counts > 0]
    p = counts / n
    h_plugin = float(-np.sum(p * np.log2(p)))
    k = counts.size
    correction = (k - 1) / (2.0 * n * np.log(2))
    return h_plugin + correction


# --- Experiment 1: Q-learning mixed roster (entropy convergence + MI comparison) -------------
#
# epsilon_decay=0.9995 needs ~7823 rounds to reach epsilon_min=0.02 (ln(0.02)/ln(0.9995)); training
# for only ~5000 rounds leaves a shared, deterministic non-stationary trend (exploration rate
# falling over time) in *every* Q-learning stream. Two independently-seeded Q-learners with the
# *same* decay schedule then share that trend even with zero real interaction, which a
# random-permutation surrogate does not null out (it destroys the very temporal structure the
# trend lives in) -- producing spurious "significant" TE. Fix: train long enough that epsilon
# actually reaches its floor, then analyze only the post-burn-in (stationary) tail for MI/TE.

def run_qlearning_experiment(rounds: int = 12000, seed: int = SEED):
    n_agents = 5
    game = PublicGoodsGame(n_agents=n_agents, rounds=rounds)
    labels = game.state_labels()
    action_names = game.action_names
    roster = [
        QLearningAgent(name="Q0", n_states=game.n_states, n_actions=game.n_actions,
                        alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                        seed=seed + 1, state_labels=labels, action_labels=action_names),
        QLearningAgent(name="Q1", n_states=game.n_states, n_actions=game.n_actions,
                        alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                        seed=seed + 2, state_labels=labels, action_labels=action_names),
        AllC("AllC"), AllD("AllD"), MajorityTFT("TFT", n_agents=n_agents),
    ]
    records = run_match(game, roster, rounds=rounds, seed=seed)
    return records, roster


def entropy_convergence(records: dict, agent_index: int = 0, window: int = 200, step: int = 100):
    actions = records["actions"][:, agent_index]
    rounds = actions.shape[0]
    xs, ys = [], []
    for start in range(0, rounds - window, step):
        w = actions[start:start + window]
        xs.append(start + window // 2)
        ys.append(_entropy_bits_mm(w))
    return np.array(xs), np.array(ys)


def tail_records(records: dict, burn_in: int) -> dict:
    """Post-burn-in (approximately stationary) slice of a records dict, for MI/TE analysis --
    keeps every key with a leading `rounds` axis in sync."""
    return {
        "actions": records["actions"][burn_in:],
        "cooperators": records["cooperators"][burn_in:],
    }


def bootstrap_ci_entropy(actions: np.ndarray, window: int, n_boot: int = 200, seed: int = SEED):
    """Bootstrap 95% CI for the entropy of the *last* `window` rounds (the converged regime),
    resampling rounds with replacement."""
    rng = np.random.default_rng(seed)
    tail = actions[-window:]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(tail, size=window, replace=True)
        boots[b] = _entropy_bits_mm(sample)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --- Experiment 2: evolved MarkovBrain roster (same measures, third architecture) -------------

def run_markovbrain_experiment(rounds: int = 5000, seed: int = SEED):
    n_agents = 4
    config = EvolutionConfig(population_size=20, generations=30, match_rounds=200,
                             n_hidden=2, seed=seed)

    def game_factory():
        return PublicGoodsGame(n_agents=n_agents)

    # spawn/crossover are required positionally by gamebrains.engine.evolution.evolve; the
    # library deliberately refuses to default them so that it need not import a concrete agent.
    result = evolve(game_factory, config, mb_spawn, mb_crossover)
    best = result.best

    # Evaluation match: 4 fresh clones of the fittest genome (independent stochastic dynamics).
    game = PublicGoodsGame(n_agents=n_agents, rounds=rounds)
    roster = [best.clone(name=f"MB{i}", seed=seed + 500 + i) for i in range(n_agents)]
    for a in roster:
        a.reset_state()
    records = run_match(game, roster, rounds=rounds, seed=seed + 501)
    return records, roster, best, result


def phi_autonomy_illustration(best: MarkovBrainAgent) -> dict:
    """Brief, secondary Family-B illustration: only meaningful here because MarkovBrainAgent
    exposes a full interventional TPM over a small (n_hidden=2, n_motor=1) network -- exactly
    the condition the paper's exclusion paragraph names as the gating criterion. Not run on
    Q-learning/classic agents: they have no TPM structure for PyPhi to operate on."""
    from gamebrains.metrics.phi_autonomy import causal_autonomy, compute_phi  # lazy: needs pyphi
    import pyphi

    # PyPhi defaults to PARALLEL_CUT_EVALUATION with NUMBER_OF_CORES = -1. Every spawned worker
    # re-imports the whole PyPhi and SciPy stack and reloads its Hamming and partition tables, so
    # on a many-core machine a 100-seed sweep exhausts RAM and dies with either a MemoryError or
    # "the paging file is too small". The network analysed here has six nodes, where parallel
    # evaluation buys essentially nothing, so we force serial evaluation and keep the sweep
    # able to finish.
    pyphi.config.PARALLEL_CUT_EVALUATION = False
    pyphi.config.PARALLEL_CONCEPT_EVALUATION = False
    pyphi.config.PARALLEL_COMPLEX_EVALUATION = False
    pyphi.config.NUMBER_OF_CORES = 1

    best.act(best.start_state)  # settle into one concrete, reachable state to analyze
    phi_result = compute_phi(best)
    autonomy = causal_autonomy(best, n_t=3)
    return {
        "phi": phi_result["phi"],
        "complex_nodes": phi_result["complex_nodes"],
        "causal_autonomy_bits": autonomy,
        "max_possible_bits": best.n_hidden + best.n_motor,
        "n_nodes": best.n_nodes,
        "n_sensor": best.n_sensor,
        "n_hidden": best.n_hidden,
        "n_motor": best.n_motor,
    }


# --- Experiment 3: TE guardrail validation (real interacting roster vs null control) ----------

def te_validation(real_records_tail: dict, rounds: int = 12000, burn_in: int = 7000,
                  seed: int = SEED, n_control_runs: int = 8):
    te_real = transfer_entropy_pairwise(real_records_tail, seed=seed, n_surrogates=200)

    # Control/null: independent, non-interacting 2-agent matches; pair up agents from *different*
    # runs post-hoc, so any apparent TE between them is provably not a real influence link. Same
    # burn-in as the real roster: without it, every stream still carries the shared epsilon-decay
    # trend and a permutation surrogate cannot null that out (see run_qlearning_experiment note).
    control_streams = []
    for k in range(n_control_runs):
        game = PublicGoodsGame(n_agents=2, rounds=rounds, mpcr=0.75)
        roster_k = [
            QLearningAgent(name=f"ctrlQ{k}", n_states=game.n_states, n_actions=game.n_actions,
                            alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                            epsilon_decay=0.9995, seed=seed + 100 + 10 * k),
            AllD(f"ctrlAllD{k}"),
        ]
        rec_k = run_match(game, roster_k, rounds=rounds, seed=seed + 200 + k)
        control_streams.append(rec_k["actions"][burn_in:, 0])  # stationary tail only

    rng = np.random.default_rng(seed + 999)
    pair_ids = [(i, j) for i in range(n_control_runs) for j in range(n_control_runs) if i != j]
    rng.shuffle(pair_ids)
    pair_ids = pair_ids[:30]

    control_pairs = []
    for (i, j) in pair_ids:
        fake_actions = np.stack([control_streams[i], control_streams[j]], axis=1)
        fake_records = {"actions": fake_actions, "cooperators": fake_actions.sum(axis=1)}
        te = transfer_entropy_pairwise(fake_records, seed=seed, n_surrogates=200)
        control_pairs.append(te["by_pair"][(0, 1)])

    control_bits = np.array([p["bits"] for p in control_pairs])
    control_sig = sum(1 for p in control_pairs if p["p_value"] < 0.05)

    return {
        "real": te_real,
        "control": {
            "n_pairs": len(control_pairs),
            "mean_bits": float(control_bits.mean()),
            "std_bits": float(control_bits.std()),
            "n_significant": control_sig,
            "fraction_significant": control_sig / len(control_pairs),
        },
    }


# --- Figures -----------------------------------------------------------------------------------

def make_entropy_figure(xs, ys, ci_low, ci_high, burn_in_round, out_path: Path):
    plt.figure(figsize=(4.4, 2.8))
    plt.plot(xs, ys, color="#1f5c99", linewidth=1.4)
    frac = burn_in_round / xs[-1]
    plt.axhspan(ci_low, ci_high, xmin=frac, xmax=1.0, color="#1f5c99", alpha=0.15,
               label="95% CI (post-burn-in tail)")
    plt.axvline(burn_in_round, color="gray", linestyle=":", linewidth=1)
    plt.xlabel("training round")
    plt.ylabel("H(action)\nin sliding window (bits)")
    plt.ylim(-0.02, 1.08)
    plt.legend(loc="lower left", fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def make_mi_figure(labels, values, out_path: Path):
    plt.figure(figsize=(4.4, 2.9))
    colors = ["#1f5c99"] * len(labels)
    plt.bar(labels, values, color=colors)
    plt.ylabel("MI(observation; action)\n(bits)")
    plt.xticks(rotation=30, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def make_te_validation_figure(real_frac, control_frac, out_path: Path):
    plt.figure(figsize=(3.6, 2.6))
    plt.bar(["Real roster\n(shared confound)", "Control\n(no true link)"],
            [real_frac, control_frac], color=["#b5541f", "#3d6b8a"])
    plt.axhline(0.05, color="gray", linestyle="--", linewidth=1, label=r"nominal $\alpha$=0.05")
    plt.ylabel("fraction of pairs\nsurrogate-significant")
    plt.legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# --- Main --------------------------------------------------------------------------------------

def main():
    summary = {}
    QL_ROUNDS = QL_ROUNDS_DEFAULT
    BURN_IN = BURN_IN_DEFAULT

    print("[1/3] Q-learning mixed roster (entropy convergence + MI)...")
    ql_records, ql_roster = run_qlearning_experiment(rounds=QL_ROUNDS, seed=SEED)
    xs, ys = entropy_convergence(ql_records, agent_index=0, window=200, step=100)
    ci_low, ci_high = bootstrap_ci_entropy(ql_records["actions"][:, 0], window=200)
    make_entropy_figure(xs, ys, ci_low, ci_high, BURN_IN,
                       FIG_DIR / "case_study_entropy_convergence.png")

    ql_tail = tail_records(ql_records, burn_in=BURN_IN)  # stationary regime for MI/TE
    mi = mutual_information_per_agent(ql_tail)
    ql_labels = [f"{a.name}\n({a.kind})" for a in ql_roster]
    summary["qlearning_entropy_first_window_bits"] = float(ys[0])
    summary["qlearning_entropy_last_window_bits"] = float(ys[-1])
    summary["qlearning_entropy_converged_ci95"] = [ci_low, ci_high]
    summary["qlearning_mi_by_agent"] = dict(zip([a.name for a in ql_roster], mi["bits_by_agent"]))
    summary["qlearning_mi_n_samples"] = mi["n_samples"]

    print("[2/3] Evolved MarkovBrain roster (MI + brief Phi/autonomy illustration)...")
    mb_records, mb_roster, mb_best, mb_evo = run_markovbrain_experiment(rounds=5000, seed=SEED)
    mb_mi = mutual_information_per_agent(mb_records)
    summary["markovbrain_fitness_best"] = float(mb_evo.fitness.max())
    summary["markovbrain_fitness_avg"] = float(mb_evo.fitness.mean())
    summary["markovbrain_mi_by_agent"] = dict(zip([a.name for a in mb_roster], mb_mi["bits_by_agent"]))

    all_labels = ql_labels + [f"{a.name}\n(markov_brain)" for a in mb_roster]
    all_values = list(mi["bits_by_agent"]) + list(mb_mi["bits_by_agent"])
    make_mi_figure(all_labels, all_values, FIG_DIR / "case_study_mi_comparison.png")

    try:
        phi_illustration = phi_autonomy_illustration(mb_best)
        summary["family_b_illustration"] = phi_illustration
        print(f"    Phi = {phi_illustration['phi']:.4f}, "
              f"causal autonomy = {phi_illustration['causal_autonomy_bits']:.4f} bits "
              f"(network: {phi_illustration['n_nodes']} nodes)")
    except Exception as e:
        summary["family_b_illustration_error"] = str(e)
        print(f"    [Phi/autonomy computation failed: {e}]")

    print("[3/3] TE guardrail validation (real vs control)...")
    te_result = te_validation(ql_tail, rounds=QL_ROUNDS, burn_in=BURN_IN, seed=SEED)
    real = te_result["real"]
    control = te_result["control"]
    real_frac = real["n_significant_pairs"] / real["n_pairs"] if real["n_pairs"] else 0.0
    make_te_validation_figure(real_frac, control["fraction_significant"],
                              FIG_DIR / "case_study_te_validation.png")

    summary["te_real_n_pairs"] = real["n_pairs"]
    summary["te_real_n_significant"] = real["n_significant_pairs"]
    summary["te_real_fraction_significant"] = real_frac
    summary["te_real_mean_bits_all_pairs"] = real["mean_bits"]
    summary["te_real_mean_bits_significant_only"] = real["mean_significant_bits"]
    summary["te_control_n_pairs"] = control["n_pairs"]
    summary["te_control_n_significant"] = control["n_significant"]
    summary["te_control_fraction_significant"] = control["fraction_significant"]
    summary["te_control_mean_bits"] = control["mean_bits"]
    summary["te_real_by_pair"] = {f"{i}->{j}": v for (i, j), v in real["by_pair"].items()}

    out_json = OUT_DIR / "case_study_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nWrote {out_json}")
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
