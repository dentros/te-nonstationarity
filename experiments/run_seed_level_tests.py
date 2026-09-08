"""Recompute the clustered claims with the seed as the unit, which is the paper's own rule.

Section IV-A states that "every inferential claim about a rate is accompanied by a seed-level
analysis, in which the seed is unambiguously the independent unit", and grants one exemption:
the paired tests are computed at the pair level "because the contrasts they address span an
order of magnitude and no plausible design effect changes them". That justification is sound for
every ablation contrast, which run from 100% to a few percent. It does not hold for three claims
that are not order-of-magnitude contrasts and are carried by pair-level tests anyway.

  1. Conditioning against exclusion in the titration's mid range, 46 against 27 at c = 0.04,
     exact McNemar p = 0.034, and 58 against 32 at c = 0.02, p = 0.008. Both are drawn from 200
     pairs over a six-run pool, so a trajectory appears in several pairs and the discordant
     counts are clustered. A design effect near 1.5 would take 0.034 to about 0.09.
  2. The stationarity gate's operating point: 6.36% at five of six and 9.50% at four of six,
     both exact binomials on pooled pairs, and the second described as "unambiguously above the
     size of the test". 440 pairs come from 22 seeds and 1,000 from 50.
  3. The same for the within-block surrogate's own titration contrasts, which are order-of-
     magnitude and should survive, included here as a control on the method: if the seed-level
     version of a contrast the paper calls overwhelming came out marginal, the exemption would
     be wrong everywhere rather than in three places.

Everything needed is stored per seed. For the titration, effect_size_titration_pairs.jsonl holds
per-pair p-values by seed, so each seed yields its own pair of rates and the contrast becomes a
paired test over seeds. For the gate, stationarity_vs_fpr.json holds each seed's stationary
fraction and its own late-window false-positive rate.

Writes results/seed_level_tests_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from provenance import stamp

ALPHA = 0.05
REALIZED_SIZE = 10 / 201
N_SERIES = 6
PAIRS_PER_SEED = 20
OUT = _HERE / "results" / "seed_level_tests_summary.json"


def _titration_pairs() -> list[dict]:
    p = _HERE / "results" / "effect_size_titration_pairs.jsonl"
    recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs.sort(key=lambda r: r["seed"])
    return recs


def paired_seed_test(recs, c: str, arm_a: str, arm_b: str) -> dict:
    """Per-seed detection rates for two arms, then a paired test over seeds.

    Wilcoxon signed-rank is the seed-level analogue of the pair-level McNemar here: both ask
    whether the two arms differ once the pairing is respected, and the seed is the unit the
    design makes independent. The sign test is reported beside it because ten seeds is few
    enough that the rank statistic's asymptotics are not automatic.
    """
    a = np.array([np.mean(np.asarray(r["p_values"][c][arm_a]) < ALPHA) for r in recs])
    b = np.array([np.mean(np.asarray(r["p_values"][c][arm_b]) < ALPHA) for r in recs])
    d = a - b
    nz = d[d != 0]
    wil = st.wilcoxon(a, b) if len(nz) else None
    n_pos = int((nz > 0).sum())
    return {
        "coupling": c, "arm_a": arm_a, "arm_b": arm_b, "n_seeds": len(recs),
        "mean_rate_a": float(a.mean()), "mean_rate_b": float(b.mean()),
        "mean_difference": float(d.mean()), "sd_difference": float(d.std(ddof=1)),
        "seeds_favouring_a": n_pos, "seeds_tied": int(len(d) - len(nz)),
        "wilcoxon_p": float(wil.pvalue) if wil is not None else 1.0,
        "sign_test_p": float(st.binomtest(n_pos, len(nz), 0.5).pvalue) if len(nz) else 1.0,
        "paired_t_p": float(st.ttest_rel(a, b).pvalue),
    }


def decomposition_seed_test(game: str, cell_a: str, cell_b: str) -> dict:
    """A paired contrast between two cells of the four-cell decomposition, over 100 seeds.

    Section IV-J quotes these as Wilcoxon p-values and nothing produced them: they were computed
    once and typed in, so neither the numbers nor the tie handling could be checked against the
    released code. Both matter here. The public-goods contrast has 39 tied seeds out of 100, and
    SciPy's default discards ties while `zsplit` splits them; the two give 0.87 and 0.41 on the
    same data. Both are far from rejecting, so the reading does not change, but the paper should
    not rest a claim of interchangeability on an invisible choice, so both are stored.
    """
    d = json.loads((_HERE / "results" / "blockwise_surrogate_summary.json")
                   .read_text(encoding="utf-8"))["results"][game]
    a = np.array(d[cell_a]["per_seed_rates"], dtype=float)
    b = np.array(d[cell_b]["per_seed_rates"], dtype=float)
    diff = a - b
    nz = diff[diff != 0]
    n_pos = int((nz > 0).sum())
    out = {
        "game": game, "cell_a": cell_a, "cell_b": cell_b, "n_seeds": len(a),
        "mean_rate_a": float(a.mean()), "mean_rate_b": float(b.mean()),
        "mean_difference": float(diff.mean()),
        "seeds_favouring_a": n_pos, "seeds_tied": int(len(diff) - len(nz)),
        "sign_test_p": float(st.binomtest(n_pos, len(nz), 0.5).pvalue) if len(nz) else 1.0,
        "paired_t_p": float(st.ttest_rel(a, b).pvalue),
    }
    for zm in ("wilcox", "zsplit", "pratt"):
        out[f"wilcoxon_p_{zm}"] = float(st.wilcoxon(a, b, zero_method=zm).pvalue)
    # The value the manuscript quotes, named so the trace is unambiguous.
    out["wilcoxon_p"] = out["wilcoxon_p_wilcox"]
    return out


def gate_seed_level() -> dict:
    """The gate's operating point with the seed as the unit rather than the pair."""
    d = json.loads((_HERE / "results" / "stationarity_vs_fpr.json").read_text(encoding="utf-8"))
    d = d["seed_level"]["congestion"]
    k_stat = np.rint(np.asarray(d["stationary_fraction"]) * N_SERIES).astype(int)
    fpr = np.asarray(d["late_fpr"], dtype=float)

    out = {}
    for k in (6, 5, 4, 3):
        m = k_stat >= k
        if m.sum() < 2:
            continue
        rates = fpr[m]
        # One-sample test of the seed-level rates against the realized size of the test.
        t = st.ttest_1samp(rates, REALIZED_SIZE)
        lo, hi = st.t.interval(0.95, len(rates) - 1, loc=rates.mean(),
                               scale=st.sem(rates)) if len(rates) > 1 else (np.nan, np.nan)
        out[f">={k}_of_6"] = {
            "n_seeds": int(m.sum()), "seed_mean_rate": float(rates.mean()),
            "seed_sd": float(rates.std(ddof=1)),
            "t_ci95": [float(lo), float(hi)],
            "t_p_vs_realized_size": float(t.pvalue),
            "wilcoxon_p_vs_realized_size": float(
                st.wilcoxon(rates - REALIZED_SIZE).pvalue) if np.any(rates != REALIZED_SIZE)
            else 1.0,
            "pooled_fraction": float(rates.mean()),
        }
    return out


def main() -> None:
    recs = _titration_pairs()
    titration = {}
    for c in ("0", "0.01", "0.02", "0.04", "0.08"):
        titration[f"conditioned_vs_recommended_c{c}"] = paired_seed_test(
            recs, c, "conditioned", "recommended")
        titration[f"within_block_vs_conditioned_c{c}"] = paired_seed_test(
            recs, c, "within_block", "conditioned")
        titration[f"within_block_vs_recommended_c{c}"] = paired_seed_test(
            recs, c, "within_block", "recommended")

    gate = gate_seed_level()

    decomposition = {}
    for game in ("public_goods", "congestion"):
        decomposition[f"{game}_surrogate_alone_vs_combination"] = decomposition_seed_test(
            game, "2_uncond_blockwise", "4_cond_blockwise")
        decomposition[f"{game}_surrogate_alone_vs_conditioning_alone"] = decomposition_seed_test(
            game, "2_uncond_blockwise", "3_cond_whole")

    payload = {
        "description": "The paper's clustered pair-level tests recomputed with the seed as the "
                       "independent unit, which is the rule Section IV-A states and the "
                       "exemption it grants does not cover for contrasts below an order of "
                       "magnitude. Re-analysis of stored per-seed and per-pair records only.",
        "provenance": stamp(), "alpha": ALPHA, "realized_test_size": REALIZED_SIZE,
        "titration_paired_over_seeds": titration,
        "gate_seed_level_congestion": gate,
        "decomposition_paired_over_seeds": decomposition,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Titration contrasts, paired over 10 seeds ===")
    print(f"  {'contrast':38s} {'mean diff':>10s} {'wilcoxon':>9s} {'sign':>8s} {'t':>9s}")
    for k, v in titration.items():
        print(f"  {k:38s} {100 * v['mean_difference']:+9.2f}pp "
              f"{v['wilcoxon_p']:9.3g} {v['sign_test_p']:8.3g} {v['paired_t_p']:9.3g}")

    print("\n=== Gate operating point, seed as the unit (congestion) ===")
    print(f"  {'gate':12s} {'seeds':>5s} {'seed mean':>10s} {'95% t CI':>18s} "
          f"{'t p':>10s} {'wilcoxon p':>11s}")
    for k, v in gate.items():
        ci = f"[{100 * v['t_ci95'][0]:.2f}, {100 * v['t_ci95'][1]:.2f}]%"
        print(f"  {k:12s} {v['n_seeds']:5d} {100 * v['seed_mean_rate']:9.2f}% {ci:>18s} "
              f"{v['t_p_vs_realized_size']:10.3g} {v['wilcoxon_p_vs_realized_size']:11.3g}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
