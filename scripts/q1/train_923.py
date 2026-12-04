"""Q1 - final models on the 9 / 2 / 3 expert split (experts 1-9 train, 10-11 val, 12-14 test).

Trains the 3- and 4-indicator ANFIS with triangular and trapezoidal MFs (all other settings =
FINAL_HPARAMS, 5 epochs) and saves them to models/q1/final_923/q1_final_923__<n>_<mf>.pkl.
The models in models/<n>_<mf>.pkl are not touched.

Expected test RMSE (Aug 2026, data/mf_sweep_results.json): 0.2106 (3 ind.) / 0.1800 (4 ind.).

Use the models with:
    uv run python -m scripts.q1.sensitivity --model q1/final_923/q1_final_923__4_triangular.pkl \
        --model3 q1/final_923/q1_final_923__3_triangular.pkl --out sensitivity_923_triangular --cdr
    uv run python -m scripts.q1.cdr_application --model3 q1/final_923/q1_final_923__3_triangular.pkl \
        --model4 q1/final_923/q1_final_923__4_triangular.pkl --out cdr_application_923_triangular

Run:  uv run python -m scripts.q1.train_923
"""

from __future__ import annotations

import warnings

import pandas as pd

from scripts.q1.common import fit_anfis, load_survey, model_rmse, results_dir, save_csv, save_model

MFS = ("triangular", "trapezoidal")
N_TRAIN_923, N_VAL_923 = 9, 2


def split_923(experts):
    e = list(experts)
    return e[:N_TRAIN_923], e[N_TRAIN_923:N_TRAIN_923 + N_VAL_923], e[N_TRAIN_923 + N_VAL_923:]


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="anfis_toolbox")  # spurious macOS matmul warnings
    rows = []
    for n in (3, 4):
        survey = load_survey(n)
        tr, va, te = split_923(survey.experts)
        Xtr, ytr = survey.xy(tr)
        Xva, yva = survey.xy(va)
        Xte, yte = survey.xy(te)
        for mf in MFS:
            model = fit_anfis(Xtr, ytr, mf=mf, validation=(Xva, yva))
            path = save_model(model, "final_923", f"{n}_{mf}")
            rows.append({"indicators": n, "mf": mf, "train_experts": ",".join(tr), "val_experts": ",".join(va),
                         "test_experts": ",".join(te), "train_rmse": model_rmse(model, Xtr, ytr),
                         "val_rmse": model_rmse(model, Xva, yva), "test_rmse": model_rmse(model, Xte, yte),
                         "model_path": path})
    df = pd.DataFrame(rows)
    save_csv(df, results_dir("final_923") / "final_923_rmse.csv")
    print(df[["indicators", "mf", "train_rmse", "val_rmse", "test_rmse", "model_path"]].to_string(index=False))


if __name__ == "__main__":
    main()
