# scripts/q1 — supplementary analyses for the Q1 journal paper

Task source: `docs/Q1 rad - dodatak.docx` (Montenegrin). `README.md` in this folder has the run
table; this file adds status, results and rules. Admir reviews and runs these himself, one by one.

## Shared code: common.py
* `load_survey(n)` → `Survey` (experts, levels, X in {0,.5,1}, ratings experts×combos), validated
  (14 sheets, 3^n unique combinations, ratings 1..6).
* `default_split` (8/3/3 in sheet order = final models), `shuffled_split(seed)` (same shuffle as
  `ANFIS(split_seed=seed)`; seeds 10000.. reproduce `scripts/split_experiment.py`).
* `fit_anfis` trains `ANFISRegressor` directly with `FINAL_HPARAMS` (no DB, no plots, stdout
  silenced). `save_model` → `models/q1/<script>/q1_<script>__<run>.pkl`, slimmed (forward caches
  dropped; predictions bit-identical).
* `paired_comparison` (t-test, Wilcoxon, Cohen's d_z; flags `identical` if max |diff| < 1e-10),
  `parameter_count`, `information_criteria` (Gaussian AIC/BIC), `results_dir`, `save_json/csv`.
* **New analyses must reuse these helpers** so coding, splits and hyper-parameters stay identical.

## Status per task item (all implemented, results in `scripts/results/q1/<name>/`, logs `*.log`)

| # | Item | Script | Headline result |
|---|---|---|---|
| 1 | Expert agreement (ICC) → paragraph "Expert Assessment Reliability" | `icc.py` | ICC(A,1) 0.33 [0.21, 0.50] (3-ind), 0.31 [0.23, 0.40] (4-ind) — poor (Koo & Li); ICC(A,k) 0.88 / 0.86 — good. ICC(A,1) is primary because ANFIS trains on individual answers |
| 2 | Ablation, same 4-ind targets | `ablation.py` | 1000 splits: full_4 0.2395 ± 0.047 vs abl_3 0.2591 ± 0.036 test RMSE; Δ −0.0196, d_z −0.87, full_4 wins 80.7%. Default split: 0.1919 vs 0.2277. Params 429 vs 126; AIC/BIC favour abl_3 (complexity question stays open) |
| 3 | Sensitivity to accessibility | `sensitivity.py [--cdr]` | mean Δ(high−low) 0.254 model vs 0.258 experts (corr 0.88); non-monotone: low/high/high, low/low/low, low/medium/low; variance share accessibility 0.56 (experts 0.43); city IM range 18.9 pp |
| 4 | Robustness, LOEO with inner validation | `loeo.py` | 3: 0.231 ± 0.067; 4: 0.224 ± 0.082; 4_abl3: 0.250 ± 0.064. 4 vs 3 p=0.57; 4 vs 4_abl3 p=0.033, d_z −0.64. Inner selection degenerate (MF/epochs don't matter) |
| 5 | Document CDR application | `cdr_application.py` | see `results/q1/cdr_application/cdr_application_report.md` (paper-ready tables) |
| 6 | Triangular vs trapezoidal | `triangular_vs_trapezoidal.py` | identical to ~1e-15 on default, 1000 shuffled and LOEO splits |
| – | RMSE for all 8 MFs (Vidović's Matlab set) | `mf_comparison.py [--n-runs 1000]` | default split test 0.2219 (3) / 0.1919 (4) for every MF; LOEO 0.2313 / 0.2243. Max pred. diff vs triangular ≤ 5e-5 (3) / 3.5e-3 (4, sigmoid MFs). Supersedes `data/optimizer_comparison.json` (Aug, outdated: 0.2106 / 0.1800) |
| – | Index-4 map of one cell (diagram "one base station on the map") | `index4_station_map.py` | default cell 346 (D = 0.96, 250 amenities, most balanced) |
| – | Total-mobility matrix (paper Fig. 16–17, Table 7) | `total_mobility_matrix.py [--by tower]` | 348,409 pkm/day; recovers raw counts / km from normalised matrices (exact integer check) and saves them to `data/output/*_raw*` |
| – | GIS export for Teodora (QGIS Voronoi → VISUM, 18.12.2026) | `export_visum_gis.py` | `results/q1/visum_export/`: cells.csv (1,252, switch_id = matrix ID, raw + azimuth-adjusted coords, site_id), sites.csv (236 towers), OSM boundaries Podgorica city (97.5 km², 929 cells inside) / Glavni grad (993 km², 1,109 inside; rest in Zeta 109, Tuzi 32), cells convex hull. No boundary was ever used to clip the CDR data |
| – | Un-normalised OD matrices for Teodora (VISUM, 20.12.2026) | `export_visum_matrices.py` | `results/q1/visum_export/matrices/`: long CSV per cell and per tower (trips, mean_time_min, distance_km; intervals 0–7 + day) and 236×236 trip matrices. Durations recovered exactly as B·3600 s (min 0 / max 3600; trips·duration whole seconds, asserted). Saved matrices hold 170,796 trips (not 170,766: different hash-seed run) |

| – | Final Elsevier figures (task "Q1 rad - programer", 02.12.2026) | `paper_figures.py [2 3 4 5 6] [--no-basemap]` | `results/q1/paper_figures/Figure_2..6.pdf` (+ `_preview.png`): vector PDF, Times New Roman 10 pt, 19 cm wide, fonts embedded. Only reads existing results (index4 data, `loeo_rmse_per_expert.csv`, `total_mobility_day_pkm.npz`); Fig. 3/4 ANFIS diagrams drawn from the model structure; Fig. 6 orange-white-blue scale over all non-empty pairs of the full matrix |

`README.md` table lists items 1–6 only; the last two scripts were added later (they use `uv run`).

## Diagrams still requested in the task (no script yet)
Overall methodological framework; ANFIS architecture 3 vs 4 inputs; expert out-of-sample split
illustration; temporal OD heatmaps of trip counts for selected 3-hour intervals; RMSE comparison
of ANFIS models (normalised scale) / "RMSE comparison for 3 groups for both models".

## Rules / gotchas
* Never write to `models/<n>_<mf>.pkl`, `plots/` or the DB from here.
* `cdr_application.py` re-execs with `PYTHONHASHSEED=0`; its rebuilt full-set matrices differ
  slightly from the saved `data/output` ones (94,806 vs 94,839 active pairs) for that reason.
* Its calibration/validation split is by **user** (seeded 42), matrices rebuilt and normalised per
  set; C and D loaded from `data/output`. Difference metric = 1 − IM_cal / IM_val.
* Because predictions equal per-combination means, report MF/LR/epoch comparisons as
  "numerically identical", not as tested differences.
* `--n-runs` lowers the shuffled-split count for quick smoke tests.
