# CLAUDE.md — Urban mobility index (ANFIS + CDR), Podgorica

Start here. This file is the main handoff for Claude Code; every important folder has its own
`CLAUDE.md` with details (see "Map of the knowledge files" at the end).

## What this project is

Python implementation of an **urban mobility index** built from mobile-network CDR data
(Call Detail Records) for Podgorica, Montenegro, using **ANFIS** (first-order Takagi-Sugeno
adaptive neuro-fuzzy inference) trained on **expert survey ratings**.

* Methodological origin: Krešimir Vidović's 2018 PhD thesis (FPZ Zagreb) and the paper
  "Model for Estimating Urban Mobility Based on the Recordings of User Activities in
  Public Mobile Networks" (*Sustainability* 12:838, 2020). Both PDFs are in `docs/`.
  The owner sometimes calls Vidović "Velemir" — same person.
* **3-indicator model** (journey count, trip duration, distance; 27 combinations) =
  replication of Vidović.
* **4-indicator model** (+ accessibility, a "15-minute city" amenity score from
  OpenStreetMap = "Index-4"; 81 combinations) = the owner's own extension.
* Current phase (Nov 2026): supplementary analyses for a **Q1 journal paper**
  ("Q1 rad - dodatak", `docs/Q1 rad - dodatak.docx`), implemented in `scripts/q1/`.

People: **Admir** (owner, mathematician, writes all code). **Teodora Popović** — collaborator,
PhD student at the Faculty of Civil Engineering, *not a programmer*: anything written for her
must be non-technical.

## How the pipeline works (end to end)

1. **CDR input** `data/input/data.csv` — 1,887,711 records, 114,192 users, 1,252 cells
   (`SWITCH_ID`) on 236 tower locations, one day (2025-09-01). Columns:
   `ID_KORISNIKA, DATETIME (dd.mm.YYYY HH:MM:SS), TIP_SAOBRACAJA, SMJER, TRAJANJE_SEKUNDE,
   SWITCH_ID, LATITUDE, LONGITUDE, AZIMUTH (int | OMNI | INDOOR), ALTITUDE`.
2. **Journey identification** `src/engine/data_processor.py` (`DataProcessor`):
   records per user sorted by time → consecutive records on the same cell collapsed into
   *station visits* → a *journey* = transition between consecutive visits (start = last record
   of the departing visit, end = first record of the arriving visit). Filters
   (`Journey.remove_journey`): keep 10–60 min, distance ≥ 0.5 km, speed ≤ 100 km/h.
   772,964 candidates → 170,766 kept (22.1%). Interval = `hour // 3` → 8 three-hour intervals.
3. **Indicator matrices** `src/engine/matrices_processor.py` (`MatricesProcessor`), N×N over
   cells sorted by `switch_id`, saved as `.npz` with keys `values`, `switch_ids`:
   * A — journey counts per interval (min-max over all 8 intervals jointly)
   * B — mean travel time per interval (min-max over all 8 intervals jointly)
   * C — geodesic distance between azimuth-adjusted cell positions (own min-max)
   * D — Index-4 accessibility (`src/index4`), `dest` = D[j] or `mean` = (D[i]+D[j])/2
   There is **no driver script** for building A/B/C; call the `compute_*` methods from a REPL.
4. **ANFIS training** `src/engine/anfis.py` (`ANFIS` wrapper over `anfis_toolbox.ANFISRegressor`)
   on the survey Excel files in `data/mappers/real/` (14 experts = 14 sheets).
   Labels → {0, 0.5, 1}; rating 1..6 → (r−1)/5. Split: first 8 sheets train / next 3 val /
   last 3 test (`split_seed` shuffles sheet order reproducibly).
5. **Mobility index** `src/engine/mobility_index.py`: pIM(i,j) = ANFIS(A,B,C[,D]) for every
   ordered pair; IM_t = 100 · mean pIM over *active* pairs (≥ 1 journey); α = A·C/ΣA·C;
   Uk_mob_t = ΣA·C. The final, correct application is `scripts/q1/cdr_application.py`.

## Final models and fixed decisions (do not change without asking)

* Final models (decided 2026-12-04): `models/3_triangular.pkl` and `models/4_triangular.pkl`, 8/3/3 split — 3 MFs/input,
  hybrid optimizer, loss "rmse", lr 0.01, 5 epochs, batch 256, overlap 0.5, margin 0.1.
  Hyper-parameters are mirrored in `scripts/q1/common.py::FINAL_HPARAMS`.
* **RMSE is the only evaluation metric** reported (no MSE, no R²).
* Expert split **8 train / 3 validation / 3 test**.
* The CDR test/inference step must only **load** precomputed matrices (incl. the Index-4
  dest/mean pair matrices) and the final models, then compute the partial index.
* The project write-up (LaTeX "Mobility Index", `docs/mobility_index.pdf`) must **not reference
  Vidović's work**.
* Admir reviews code and **runs the long analyses himself**, one item at a time. Don't launch
  multi-minute experiment runs (1000-split sweeps, LOEO, full DataProcessor) unless asked;
  write/fix the code and tell him the command.
* Experiment scripts must not touch the registry DB, `models/<n>_<mf>.pkl` or `plots/`
  (that is why `scripts/q1/common.py::fit_anfis` bypasses `src.engine.ANFIS`).

## Structural facts about ANFIS on this data (important for interpreting anything)

* Inputs only take values {0, 0.5, 1}, which sit exactly on MF peaks/edges → premise gradients
  ≈ 0 → hybrid training is effectively **only the least-squares solve of the consequents**.
* Consequences, all confirmed empirically: learning rate is irrelevant (0.01 vs 0.1
  bit-identical); MF type is irrelevant (triangular/trapezoidal/gaussian predictions agree to
  ~1e-15); loss is flat over epochs; ANFIS prediction = per-combination mean of the training
  experts (a lookup table gives the same RMSE).
* With 14 experts, **which experts land in test dominates the variance** (test RMSE ≈ 0.15–0.40
  across splits). More than ~1000 Monte Carlo splits adds nothing.
* Model structure: 3 inputs → 27 rules, 108 linear consequent params; 4 inputs → 81 rules, 405.

## Key results so far (source files in brackets)

* Replication: 3-indicator test RMSE ≈ 0.2106 vs Vidović ≈ 0.2103; MF-shape insensitivity
  reproduces his Table 40; flat hybrid loss reproduced. [`data/mf_sweep_results.json`]
  ⚠ 0.2106 / 0.1800 (Aug 2026, `data/mf_sweep_results.json`, `data/optimizer_comparison.json`)
  used a **9/2/3 expert split in sheet order** (old 70/15/15 with int()); verified to 12 decimals by
  retraining on experts 1–9 / 10–11 / 12–14. The current 8/3/3 split gives **0.2219 / 0.1919**
  [`scripts/q1/mf_comparison.py`]. In both, all 8 MFs agree to ~1e-5 and dsigmf/sigmoid are lowest
  only in the 6th decimal — triangular/trapezoidal were never lowest; their choice follows the
  literature convention (Vidović thesis p. 130), not RMSE.
* Monte Carlo 8/3/3 splits (2000 runs, gaussian2): test RMSE 3-ind 0.2404 ± 0.0389,
  4-ind 0.2368 ± 0.0471. 3 vs 4 statistically significant but practically negligible
  (earlier 1000-run analysis: p≈0.0001, Cohen's d≈0.13). [`data/split_experiment_results.json`]
* Q1 item 1 — ICC: ICC(A,1) 0.33 (3-ind) / 0.31 (4-ind) = poor single-rater agreement;
  ICC(A,k) 0.88 / 0.86 = good consensus. [`scripts/results/q1/icc/`]
* Q1 item 2 — ablation (same 4-ind targets, 1000 splits): full_4 test RMSE 0.2395 vs
  abl_3 0.2591; Δ = −0.0196, d_z = −0.87, full_4 better in 80.7% of splits, p ≈ 3e-125.
  Lookup baselines give identical numbers. [`scripts/results/q1/ablation/`]
* Q1 item 3 — sensitivity: accessibility low→high raises pIM by 0.254 on average (experts:
  0.258; corr 0.88); 24/27 combinations monotone; first-order variance share of accessibility
  0.56 (model) vs 0.43 (expert means); city-level IM range low→high ≈ 18.9 pp.
  [`scripts/results/q1/sensitivity/`]
* Q1 item 4 — LOEO (14 folds): 3-ind 0.2313 ± 0.0672, 4-ind 0.2243 ± 0.0819,
  4_abl3 0.2497 ± 0.0639. 4 vs 3: p = 0.57 (n.s.); 4 vs 4_abl3: p = 0.033, 4 better in 11/14.
  [`scripts/results/q1/loeo/`]
* Q1 item 5 — CDR application (FINAL: triangular 8/3/3 models + Index-4 v2, run 2026-12-06):
  IM3 48.0–48.8%, IM4_dest 57.8–60.3% per interval (daily mean 48.5 / 59.6); cal/val max
  |difference| 0.5 pp. `scripts/results/q1/cdr_application_D27/paper_tables.md`. Older runs
  (`cdr_application/` = triangular + old D; paper draft Tables 10–11 = gaussian + old D) are superseded.
* Index-4 v2 (2026-12-06): D follows the paper exactly (D = α·G + H, presence δ, α 1.5→2.5 by
  distance from Trg nezavisnosti — centre point is an assumption awaiting Teodora's confirmation),
  27 Table-1 subgroups / 6 groups, 1,303 amenities. `scripts/q1/index4_v2.py`; old D backed up in
  `data/output/_backup_index4_v1_17subgroups/`.
* Q1 item 6 — triangular vs trapezoidal: numerically identical on every split scheme.
  [`scripts/results/q1/triangular_vs_trapezoidal/`]
* Total mobility (paper Fig. 16–17, Table 7): 348,409 pkm/day over 57,287 non-empty pairs;
  max cell distance 52.0 km. [`scripts/results/q1/total_mobility/`]

More detail: `scripts/q1/CLAUDE.md`.

## Running things

```bash
uv sync                                   # Python 3.12, deps in pyproject.toml / uv.lock
uv run python -m scripts.q1.icc           # always run as modules from the project root
uv run python -m scripts.q1.cdr_application
```
`.venv/` exists in the root (VS Code launch config sets `PYTHONPATH=${workspaceFolder}`).
`scipy` (used by `scripts/q1`) comes in transitively; `pingouin` is optional (ICC cross-check).

## Known issues / open TODOs

* **Non-determinism in `DataProcessor`**: `sorted(set(records), key=lambda r: r.datetime)` —
  same-user, same-timestamp records keep set order, which depends on `PYTHONHASHSEED`
  (~20k cases). `cdr_application.py` re-execs itself with `PYTHONHASHSEED=0`. Permanent fix:
  tie-break `key=lambda r: (r.datetime, r.switch_id)`, then **recompute all matrices** —
  ask Admir before doing this, it changes every saved number slightly.
* `scripts/cdr_inference.py` splits *station pairs* 80/20 in switch_id order (spatial, not
  random) — superseded by `scripts/q1/cdr_application.py` (journey split by user).
* `ANFIS.__init__` uses `random_state=random.randint(0, 100)` → init not reproducible
  (harmless for hybrid, see above). Its split log line says "70/15/15" but the split is 8/3/3.
* `scripts/split_experiment.py` writes `scripts/split_experiment_results.json`, but the copy
  that `scripts/q1/loeo.py` reads is `data/split_experiment_results.json`.
* `scripts/debug/` scripts are legacy (e.g. `diagnose_lse.py` passes an unsupported
  `input_jitter`). `tests/` is empty.
* `scripts/q1/` is **untracked in git** (not committed yet). Commit only when Admir asks.
* Q1 paper diagrams still listed in the task (`docs/CLAUDE.md`): overall methodological
  framework, ANFIS architecture 3 vs 4 inputs, expert out-of-sample split diagram, temporal
  OD heatmaps per interval, RMSE comparison figure. Existing figures: Index-4 cell map,
  ablation / LOEO / MF boxplots, total-mobility matrices.
* The git remote URL contains embedded credentials — never print `git remote -v` output into
  files, commits or chat.

## Git / ignore notes

`.gitignore` excludes `data/`, `docs/`, `models/`, `plots/`, `logs/`, `cache/`,
`scripts/results/`, `.vscode/`. The `CLAUDE.md` files inside those folders therefore exist only
on this machine; the root file and the ones under `src/`, `scripts/`, `tests/` are tracked.

## Map of the knowledge files

| File | Covers |
|---|---|
| `src/CLAUDE.md` | package layout, import conventions |
| `src/engine/CLAUDE.md` | DataProcessor, MatricesProcessor, ANFIS wrapper, mobility index |
| `src/index4/CLAUDE.md` | OSM amenity accessibility (Index-4) |
| `src/interfaces/CLAUDE.md` | CDR row / visit / journey / station dataclasses |
| `src/database/CLAUDE.md` | peewee/SQLite model & run registry |
| `scripts/CLAUDE.md` | top-level scripts (training sweep, split experiment, inference) |
| `scripts/q1/CLAUDE.md` | Q1 paper analyses: what each does, results, gotchas |
| `scripts/debug/CLAUDE.md` | legacy debugging scripts |
| `data/CLAUDE.md`, `data/mappers/CLAUDE.md`, `data/output/CLAUDE.md` | data files & formats |
| `models/CLAUDE.md` | saved models |
| `docs/CLAUDE.md` | reference PDFs and the Q1 task list |
| `tests/CLAUDE.md` | test status |
