# scripts/ — entry points

Run from the project root: `uv run python -m scripts.<name>`. Outputs in `scripts/results/`
(gitignored).

| Script | Purpose | Notes |
|---|---|---|
| `main.py` | trains 3- and 4-indicator ANFIS for 13 MF types (5 epochs, lr 0.01, loss rmse, `sheet_dir="real"`) | overwrites `models/<n>_<mf>.pkl`, writes plots + DB rows. This produced the final `*_gaussian.pkl` |
| `split_experiment.py` | Monte Carlo expert-split experiment, `N_RUNS=2000`, gaussian2, 1 epoch, seeds 10000+ | writes `scripts/split_experiment_results.json`; a copy lives at `data/split_experiment_results.json` (that one is read by `q1/loeo.py`) |
| `test.py` | paired 3 vs 4 summary over the split experiment | reads `scripts/split_experiment_results.json` |
| `compare_optimizers.py` | hybrid vs sgd × Vidović's 8 MFs × epochs 3/10/100 | Vidović MF name map inside; result copy in `data/optimizer_comparison.json` |
| `cdr_inference.py` | pIM/IM per interval for every MF model, `results/<mf>_cdr_im_by_interval.csv` | ⚠ 80/20 split of *active pairs in switch_id order* (spatial). Superseded by `q1/cdr_application.py` |
| `q1/` | Q1 paper supplementary analyses | see `q1/CLAUDE.md` and `q1/README.md` |
| `debug/` | legacy debugging of training stagnation | see `debug/CLAUDE.md` |

`results/old_minmax/` = IM CSVs from before the min-max normalisation fix; historical only.
