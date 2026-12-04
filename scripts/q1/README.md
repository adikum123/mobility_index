# Q1 paper - supplementary analyses ("Q1 rad - dodatak")

One script per item of the "Postupak" list. Run from the project root with the project venv;
results go to `scripts/results/q1/<script>/` (gitignored).

| Item | Script | What it produces | Runtime* |
|---|---|---|---|
| 1 | `python -m scripts.q1.icc` | ICC(A,1) / ICC(A,k) (+ consistency ICCs) with 95% CI for both surveys, leave-one-expert-out ICC, per-expert diagnostics | seconds |
| 2 | `python -m scripts.q1.ablation` | 4-indicator survey: 4-input vs 3-input ANFIS on the same targets, default split + 1000 shuffled 8/3/3 splits, paired tests, AIC/BIC, lookup baselines, figure | ~15-20 min |
| 3 | `python -m scripts.q1.sensitivity [--cdr]` | index response to accessibility for all 27 base combinations (discrete + continuous), expert means, variance shares, figures; `--cdr` adds city-level IM with fixed accessibility | < 1 min (+1 min with `--cdr`) |
| 4 | `python -m scripts.q1.loeo` | leave-one-expert-out CV with inner validation (MF x epochs), models 3 / 4 / 4-ablation, per-expert RMSE, paired tests, figure | ~10 min |
| 5 | `python -m scripts.q1.cdr_application` | all dataset / filtering / Index-4 numbers, IM per interval on a proper 80/20 journey split (by user), alpha top pairs, Uk_mob, `cdr_application_report.md` | ~2 min |
| 6 | `python -m scripts.q1.triangular_vs_trapezoidal` | triangular vs trapezoidal on default, 1000 shuffled and LOEO splits, both surveys, figure | ~20-30 min |

\* measured on a small test run; the Mac will be faster. `--n-runs` lowers the number of shuffled splits.

`common.py` holds the shared code: survey loading (same coding and expert order as `src.engine.ANFIS`),
the 8/3/3 and seeded shuffled splits (same seeds as `scripts/split_experiment.py`), and `fit_anfis`, which
trains `ANFISRegressor` directly with the final-model hyper-parameters (gaussian, hybrid, 5 epochs, lr 0.01,
batch 256), so the experiments do not write to the model registry, `models/` or `plots/`.

## Notes found while testing

* **MF type has no effect at all** on this data: triangular, trapezoidal and gaussian give predictions
  identical to ~1e-15 (inputs sit on MF peaks, training = least squares on the consequents). Paired tests are
  therefore skipped and reported as "numerically identical"; the LOEO inner selection over MF / epochs is
  degenerate for the same reason (kept because the task asks for it).
* ANFIS predictions equal the per-combination mean of the training experts (the lookup baseline in
  `ablation.py` gives the same RMSE).
* `DataProcessor` is not reproducible between runs: `sorted(set(records), key=datetime)` keeps the set order
  for records of the same user with the same timestamp (~20k cases), and that order depends on
  `PYTHONHASHSEED`. `cdr_application.py` re-starts itself with `PYTHONHASHSEED=0`. A permanent fix would be a
  deterministic tie-break in `DataProcessor.compute_visits_and_journeys`, e.g.
  `key=lambda r: (r.datetime, r.switch_id)`, followed by recomputing the matrices.
