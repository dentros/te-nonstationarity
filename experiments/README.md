# Supplementary Material: Experimental Code and Data

Analysis code and output data for the experiment reported in Section VIII of:

**"Validating an Information-Theoretic Reporting Guardrail: Transfer Entropy in
Multi-Agent Reinforcement Learning"**
Nikolaos Al. Papadopoulos and Konstantinos E. Psannis

## Contents

- `run_all_experiments.py` -- the complete experimental protocol. Runs every arm over the same
  100 seeds and writes `results/all_experiments_summary.json` plus all three manuscript
  figures. Arms:
  - **A** Q-learning roster, post-burn-in tail: sliding-window policy entropy,
    I(observation; action) per agent, pairwise transfer entropy with surrogate testing.
  - **B** Ablation: identical transfer-entropy pipeline with the burn-in exclusion switched
    off. This is the measured counterpart of the paper's stationarity precondition.
  - **C** Null control: 30 agent pairs per seed assembled from provably independent,
    non-interacting runs, evaluated under both procedures (2x2 with arms A/B).
  - **D** Evolved Markov-brain animats: one evolutionary run per seed, then
    I(observation; action) on the evolved roster, plus integrated information and causal
    autonomy of the fittest genome.
- `run_second_game.py` -- generalization arm. Repeats the transfer-entropy comparison
  (recommended procedure vs burn-in ablation, real roster vs null control, 100 seeds) on a
  structurally different game from the same platform: the congestion / Honey-Jar game, an
  episodic coordination race rather than a social dilemma. Tests whether the failure mode
  tracks the training schedule, as diagnosed, rather than the payoff structure. Writes
  `results/second_game_summary.json`.
- `run_surrogate_comparison.py` -- tests whether the surrogate construction, rather than the
  data, is at fault. Compares random-permutation against circular time-shift surrogates on the
  null control of both games, with and without the burn-in exclusion. Writes
  `results/surrogate_comparison_summary.json`.
- `run_length_matched.py` -- equal-length control. Repeats the null-control measurement on
  three 4,000-round windows of the same runs (early, middle, late), holding sample size fixed
  so that the transient is the only thing that varies. Writes
  `results/length_matched_summary.json`.
- `run_effect_size_titration.py` -- effect-size titration. The null control measures calibration;
  this measures power. A genuine lag-1 link of controlled strength `c` is written into the
  null-control streams (the target copies the source's previous action with probability `c`,
  otherwise acts on its own), so the shared exploration-decay trend is retained at full strength
  and `c = 0` reproduces the null control exactly. Three procedures are compared on identical
  pairs: the ablation, the recommended transient exclusion, and 32-block conditioning. Because the
  arms share their pairs, the comparison between them is paired and is tested with exact McNemar.
  Writes `results/effect_size_titration_summary.json` and `figures/effect_size_titration.png`,
  checkpointing per seed. Takes an optional seed count: `run_effect_size_titration.py 10`.
- `run_cutoff_sensitivity.py` -- how much the burn-in cutoff's placement matters. Repeats the null
  control with the cutoff at round 7,000 instead of the schedule-derived 8,000, leaving roughly 800
  rounds of residual decay inside the window, paired on identical trajectories and pairs over 50
  seeds and tested with exact McNemar. Writes `results/cutoff_sensitivity_summary.json`.
- `run_epsilon_binning.py` -- whether conditioning blocks are better placed by the clock or by the
  driver. Compares equal-width-in-time against equal-width-in-epsilon partitions at matched block
  counts on the same null control, holding seeds, streams, pairs and surrogate fixed. Reproduces
  the uniform-time column of `conditional_te_summary.json` exactly, which serves as a cross-check
  of both scripts. Writes `results/epsilon_binning_summary.json`.
- `compute_statistics.py` -- formal statistical treatment of the recorded counts: Wilson score
  intervals on every proportion, exact McNemar tests for the paired procedure comparison, and
  exact binomial tests against the nominal significance level. Writes
  `results/statistics_summary.json`.
- `case_study.py` -- the underlying single-run experiment functions (roster construction, match
  execution, estimators, figure rendering) that `run_all_experiments.py` imports and sweeps.
  **Import it; do not run it.** Its `main()` writes the same three figure filenames the manuscript
  uses, but from one seed instead of the 100-seed aggregate, so running it replaces the paper's
  figures with single-seed versions. Its stored `results/case_study_summary.json` predates two
  upstream GameBrains changes and no longer reproduces; no number in the manuscript comes from it.
- `independent_verification.py` -- cross-check of the headline MI/TE values using a separately
  written implementation (sharing no code with the above or with GameBrains' metrics module),
  plus the third-party [`pyinform`](https://github.com/ELIFE-ASU/PyInform) toolkit.
- `results/all_experiments_summary.json` -- full numerical output; every headline number in the
  experimental section is drawn from this file.
- `results/case_study_summary.json` -- per-pair detail for the seed-0 pass.

## Provenance and verification

- `provenance.py` -- helpers used by the newer sweeps. `write_summary` stamps each result file with
  a UTC timestamp, the running script's name and SHA-256, the GameBrains commit the run used, and
  the versions of NumPy, SciPy, statsmodels, scikit-learn and PyTorch, so a number can always be
  tied to a specific state of the code. `write_raw` writes the per-unit observations to JSONL
  alongside the summary, appending as the sweep proceeds so that an interrupted run still leaves a
  usable record.
- `verify_paper_numbers.py` -- extracts every percentage and every "m of n" count from the
  manuscript source and matches each against the stored results, reporting what it could and could
  not trace. Requires only the standard library. At the time of submission it traces 201 of 203
  quantitative claims; the remaining two are Wilson intervals recomputed on demand from counts that
  are themselves stored.
- `results/*_pairs.jsonl` -- per-pair records behind the paired comparisons, one JSON object per
  directed pair, carrying the p-value under each procedure. These are what the exact McNemar tests
  in the manuscript are computed from.

## Dependencies

- Python 3.11+
- `numpy`, `scipy`, `matplotlib`
- `pyinform` (optional; only for the third-party cross-check --  `pip install pyinform`)
- [GameBrains](https://github.com/dentros/gamebrains) (GPLv3), used strictly as an external
  library and not included here. Clone it and set `_GAMEBRAINS_PARENT` near the top of
  `case_study.py`, or place it at the location the script already expects
  (`<...>/gametheoretic platform/gamebrains`, two levels above this folder).

## Reproducing

```
python run_all_experiments.py        # full protocol, all arms, seeds 0-4, all figures
python run_second_game.py            # generalization arm on the congestion game
python run_surrogate_comparison.py   # permutation vs time-shift surrogate
python run_length_matched.py         # equal-length windows: isolates transient from n
python run_effect_size_titration.py  # power vs coupling strength, with paired McNemar
python compute_statistics.py         # Wilson CIs, McNemar, binomial tests
python independent_verification.py   # cross-checks the headline MI/TE values
```

All four are deterministic given the seeds fixed in the scripts; rerunning should reproduce the
JSON files exactly. `run_all_experiments.py` includes five evolutionary runs and five PyPhi
computations and takes appreciably longer than the other scripts.

## Stationarity diagnostics

- `run_stationarity_tests.py` -- runs Augmented Dickey-Fuller and KPSS on every action series
  entering the transfer-entropy analysis, for the full series and for the post-transient window,
  and writes `results/stationarity_summary.json`. The two tests have opposite null hypotheses
  and are read together: agreement is what carries information.
- `compute_statistics.py` then relates those diagnostics to the residual false-positive rate and
  writes `results/stationarity_vs_fpr.json`.

## Running

Use the GameBrains virtual environment, not a bare interpreter: PyPhi is vendored with the
platform and resolves only from there. Run from this directory, since PyPhi's logging
configuration expects a writable path here. `compute_statistics.py` reads what the other scripts
write, so run it last.

A full 100-seed sweep of `run_all_experiments.py` takes roughly an hour. It appends each seed to
`results/all_experiments_checkpoint.jsonl` as that seed completes and skips completed seeds on a
re-run, so an interrupted sweep resumes rather than restarting. Delete the checkpoint to force a
clean sweep.
