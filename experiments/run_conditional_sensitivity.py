"""Sensitivity of the block-conditioned statistic on the real roster.

Section IV-F reports that block conditioning keeps the signal it is meant to keep: on the real
five-agent roster, analysed on the full untrimmed series, it recovers all 60 of the 60
structurally connected pairs across ten seeds. That number was measured in an earlier session
through an inline command that never wrote a result file, so it could not be traced afterwards.
Everything about it is deterministic, so this script re-runs the same configuration and stores the
outcome.

The roster is the one from case_study.run_qlearning_experiment: two Q-learners, always-cooperate,
always-defect and majority tit-for-tat. Six of the twenty ordered pairs are structurally connected
through the public signal, namely both directions among the two Q-learners and the tit-for-tat
agent. The other fourteen have a constant strategy at one endpoint.

Those fourteen are reported here for completeness but should not be read as a specificity
measurement. Permuting a constant series returns that same series, so every surrogate reproduces
the observed statistic exactly, the surrogate distribution collapses to a point mass, and the
p-value is 1.0 whatever the transfer entropy happens to be. The result is fixed by the
construction rather than by the estimator.

Writes results/conditional_sensitivity_summary.json.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_conditional_sensitivity.py [n_seeds]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from case_study import QL_ROUNDS_DEFAULT, run_qlearning_experiment
from provenance import write_raw, write_summary
from run_conditional_te import _blocks, _p_value

N_SEEDS_DEFAULT = 10
BLOCK_COUNTS = (1, 8, 32)
ALPHA = 0.05

# Roster indices: 0 = Q0, 1 = Q1, 2 = AllC, 3 = AllD, 4 = majority TFT.
# A pair is structurally connected when both endpoints condition on the public signal.
CONNECTED = {(0, 1), (1, 0), (0, 4), (4, 0), (1, 4), (4, 1)}
N_AGENTS = 5

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS_DEFAULT
    raw_path = OUT / "conditional_sensitivity_pairs.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    zs = {nb: _blocks(QL_ROUNDS_DEFAULT, nb) for nb in BLOCK_COUNTS}
    hits = {nb: {"connected": 0, "unconnected": 0} for nb in BLOCK_COUNTS}
    totals = {"connected": 0, "unconnected": 0}

    for seed in range(n_seeds):
        t0 = time.time()
        records, _ = run_qlearning_experiment(rounds=QL_ROUNDS_DEFAULT, seed=seed)
        actions = records["actions"]
        rows = []
        for i in range(N_AGENTS):
            for j in range(N_AGENTS):
                if i == j:
                    continue
                kind = "connected" if (i, j) in CONNECTED else "unconnected"
                totals[kind] += 1
                row = {"seed": seed, "source": i, "target": j, "kind": kind}
                for nb in BLOCK_COUNTS:
                    # Same generator expression as the null-control sweep, so the two are paired.
                    p = _p_value(actions[:, j], actions[:, i], zs[nb],
                                 np.random.default_rng(seed * 977 + i * 31 + j))
                    row[f"p_{nb}"] = p
                    hits[nb][kind] += int(p < ALPHA)
                rows.append(row)
        write_raw(raw_path, rows, append=True)
        print(f"[seed {seed}] {time.time() - t0:.0f}s  " + "  ".join(
            f"{nb}:{hits[nb]['connected']}/{totals['connected']}" for nb in BLOCK_COUNTS),
            flush=True)

    results = {}
    for nb in BLOCK_COUNTS:
        results[str(nb)] = {
            "n_blocks": nb,
            "connected_recovered": hits[nb]["connected"],
            "connected_total": totals["connected"],
            "unconnected_flagged": hits[nb]["unconnected"],
            "unconnected_total": totals["unconnected"],
        }

    write_summary(OUT / "conditional_sensitivity_summary.json",
                  {"description": "Recovery of structurally connected pairs by block-conditioned "
                                  "transfer entropy on the real roster, full untrimmed series. "
                                  "The unconnected column is fixed by construction, since a "
                                  "constant endpoint collapses the surrogate distribution to a "
                                  "point mass and forces p = 1.0; it is not a specificity "
                                  "measurement.",
                   "seeds": list(range(n_seeds)), "rounds": QL_ROUNDS_DEFAULT, "alpha": ALPHA,
                   "connected_pairs": sorted(map(list, CONNECTED)),
                   "results": results},
                  raw_file=raw_path)

    print(f"\n=== Real roster, full series, {n_seeds} seeds ===")
    print(f"{'blocks':>7} {'connected recovered':>21} {'unconnected flagged':>21}")
    for nb in BLOCK_COUNTS:
        r = results[str(nb)]
        print(f"{nb:>7} {r['connected_recovered']:>10}/{r['connected_total']:<10} "
              f"{r['unconnected_flagged']:>10}/{r['unconnected_total']:<10}")
    print(f"\nWrote {OUT / 'conditional_sensitivity_summary.json'}")


if __name__ == "__main__":
    main()
