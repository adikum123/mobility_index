"""Q1 - RMSE of the 8 membership-function types considered (Vidovic's Matlab set).

Matlab name -> anfis_toolbox name:
  trimf -> triangular, trapmf -> trapezoidal, gbellmf -> bell, gaussmf -> gaussian,
  gauss2mf -> gaussian2, pimf -> pi, dsigmf -> diffsigmoidal, psigmf -> prodsigmoidal

Every model uses the final-model setting (scripts/q1/common.py::FINAL_HPARAMS:
hybrid, 3 MFs/input, loss rmse, lr 0.01, 5 epochs) and only the MF type changes.
Schemes, all with identical splits/seeds for every MF:
  * default  - experts 1-8 / 9-11 / 12-14 (= split of models/<n>_gaussian.pkl)
  * shuffled - N random 8/3/3 splits, seeds seed_base.. (as split_experiment.py)
  * loeo     - 13 train experts, 1 test expert (14 folds, no validation set)

Writes scripts/results/q1/mf_comparison/ (does not touch models/, plots/ or the DB):
  mf_runs.csv          one row per (survey, scheme, split, MF): train/val/test RMSE
  mf_table.csv         paper table: test RMSE per MF and scheme (mean +- sd for shuffled/loeo)
  mf_summary.json      full descriptive stats + max |prediction difference| vs triangular
                       over all indicator combinations (default split)

Supersedes data/optimizer_comparison.json (old code state, Aug 2026; its numbers
do not reproduce the current final models).

Run:  uv run python -m scripts.q1.mf_comparison [--n-runs 1000]
      --n-runs 0 -> default split + LOEO only (~1 min)
"""

from __future__ import annotations

import argparse
import itertools
import warnings

import numpy as np
import pandas as pd

from scripts.q1.common import (
    LEVELS,
    default_split,
    describe,
    fit_anfis,
    load_survey,
    model_rmse,
    parameter_count,
    results_dir,
    save_csv,
    save_json,
    shuffled_split,
)

MATLAB_TO_LIB = {
    "trimf": "triangular",
    "trapmf": "trapezoidal",
    "gbellmf": "bell",
    "gaussmf": "gaussian",
    "gauss2mf": "gaussian2",
    "pimf": "pi",
    "dsigmf": "diffsigmoidal",
    "psigmf": "prodsigmoidal",
}
MFS = list(MATLAB_TO_LIB.values())
SCHEMES = ("default", "shuffled", "loeo")


def main(n_runs: int, seed_base: int) -> None:
    # macOS Accelerate emits spurious divide/overflow warnings inside matmul; results are checked finite below.
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="anfis_toolbox")
    out = results_dir("mf_comparison")
    rows = []
    summary = {"config": {"mfs": MATLAB_TO_LIB, "n_shuffled_splits": n_runs, "seed_base": seed_base}}

    for num_indices in (3, 4):
        survey = load_survey(num_indices)
        grid = np.array(list(itertools.product(LEVELS, repeat=num_indices)))
        schemes = [("default", 0, *default_split(survey.experts))]
        schemes += [("shuffled", seed_base + i, *shuffled_split(survey.experts, seed_base + i)) for i in range(n_runs)]
        schemes += [("loeo", 30_000 + k, [x for x in survey.experts if x != e], [], [e])
                    for k, e in enumerate(survey.experts)]

        grid_pred = {}
        for n, (scheme, seed, tr, va, te) in enumerate(schemes):
            Xtr, ytr = survey.xy(tr)
            Xte, yte = survey.xy(te)
            val = survey.xy(va) if va else None
            for mf in MFS:
                model = fit_anfis(Xtr, ytr, mf=mf, seed=seed, validation=val)
                r = {"train": model_rmse(model, Xtr, ytr), "test": model_rmse(model, Xte, yte),
                     "val": model_rmse(model, *val) if val else np.nan}
                if not np.isfinite([r["train"], r["test"]]).all():
                    raise RuntimeError(f"non-finite RMSE: {num_indices} ind, {scheme} {seed}, {mf}")
                rows.append({"num_indices": num_indices, "scheme": scheme, "seed": seed,
                             "test_experts": ",".join(te), "mf": mf, **r})
                if scheme == "default":
                    grid_pred[mf] = model.predict(grid)
            if (n + 1) % 100 == 0:
                print(f"  {num_indices} indicators: {n + 1}/{len(schemes)} splits done")

        df = pd.DataFrame([r for r in rows if r["num_indices"] == num_indices])
        s = {
            "parameters": {mf: parameter_count(num_indices, mf) for mf in MFS},
            "max_abs_grid_prediction_diff_vs_triangular_default": {
                mf: float(np.abs(grid_pred[mf] - grid_pred["triangular"]).max()) for mf in MFS},
        }
        for scheme in SCHEMES:
            sub = df[df["scheme"] == scheme]
            if sub.empty:
                continue
            s[scheme] = {mf: {m: describe(sub[sub["mf"] == mf][m].dropna())
                              for m in ("train", "val", "test") if sub[sub["mf"] == mf][m].notna().any()}
                         for mf in MFS}
        summary[f"{num_indices}_indicators"] = s

    df_all = pd.DataFrame(rows)
    save_csv(df_all, out / "mf_runs.csv")

    table = []
    for num_indices in (3, 4):
        s = summary[f"{num_indices}_indicators"]
        for matlab, mf in MATLAB_TO_LIB.items():
            row = {"indicators": num_indices, "mf_matlab": matlab, "mf": mf,
                   "premise_params": s["parameters"][mf]["nonlinear"]}
            for scheme in SCHEMES:
                if scheme not in s:
                    continue
                t = s[scheme][mf]["test"]
                row[f"{scheme}_test_rmse"] = round(t["mean"], 4)
                if scheme != "default":
                    row[f"{scheme}_test_sd"] = round(t["std"], 4)
            table.append(row)
    table = pd.DataFrame(table)
    save_csv(table, out / "mf_table.csv")
    save_json(summary, out / "mf_summary.json")

    print("\n=== test RMSE per MF ===")
    print(table.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-runs", type=int, default=1000, help="shuffled 8/3/3 splits (0 = default + LOEO only)")
    p.add_argument("--seed-base", type=int, default=10_000)
    a = p.parse_args()
    main(a.n_runs, a.seed_base)
