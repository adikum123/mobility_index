"""Q1 / stavka 2 - Ablation study: does the 4th (15-minute city) input help?

Everything uses the 4-indicator survey (81 combinations, 14 experts) and the
SAME target ratings, so the only difference between the two ANFIS models is
the input set:

    full_4  : inputs = trips, duration, distance, accessibility   (81 rules)
    abl_3   : inputs = trips, duration, distance                  (27 rules)

abl_3 sees each 3-indicator combination three times (once per accessibility
level) with different targets, so the best it can do is the mean over
accessibility. RMSE(abl_3) - RMSE(full_4) is therefore the information the 4th
input adds, measured on the same experts and the same evaluation procedure.

Evaluation:
  * default split (experts 1-8 train / 9-11 val / 12-14 test, as the final models)
  * N shuffled 8/3/3 splits (seeds seed_base.., same splits as split_experiment.py)
  Both models get identical splits and seeds -> paired comparison (t-test,
  Wilcoxon, Cohen's d_z, share of splits where full_4 wins).

Model-free references (same splits):
  * lookup_4 / lookup_3 : predict the mean training rating of the combination
    (4-key or 3-key). This is the best any model on these categorical inputs
    can do in-sample, so it shows how much of the gain is the data, not ANFIS.
  * global_mean         : predict the mean training rating.

Complexity (the open question in the task): full_4 has 81 rules / 405 linear
parameters vs 27 / 108. We report parameter counts and AIC / BIC on the
training data next to RMSE; test RMSE stays the primary metric.

Trained models: models/q1/ablation/q1_ablation__<default|seedN>__<full_4|abl_3>__<mf>-<E>ep.pkl
(path stored in ablation_runs.csv; --no-save-models to skip).

Run:  python -m scripts.q1.ablation [--n-runs 1000] [--mf gaussian] [--epochs 5]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.q1.common import (
    FINAL_EPOCHS,
    FINAL_MF,
    default_split,
    describe,
    fit_anfis,
    fmt,
    information_criteria,
    load_survey,
    paired_comparison,
    parameter_count,
    results_dir,
    rmse,
    save_model,
    save_csv,
    save_json,
    shuffled_split,
)

MODELS = {"full_4": 4, "abl_3": 3}  # name -> number of inputs taken from the 4-indicator survey


def lookup_predict(X_train: np.ndarray, y_train: np.ndarray, X: np.ndarray) -> np.ndarray:
    sums: dict[tuple, float] = {}
    counts: dict[tuple, int] = {}
    for r, y in zip(X_train, y_train):
        k = tuple(r)
        sums[k] = sums.get(k, 0.0) + y
        counts[k] = counts.get(k, 0) + 1
    fallback = float(y_train.mean())
    return np.array([sums[tuple(r)] / counts[tuple(r)] if tuple(r) in counts else fallback for r in X])


def run_split(survey, split, seed: int, mf: str, epochs: int, split_label: str, save_models: bool) -> dict:
    tr, va, te = split
    row = {"seed": seed, "train_experts": ",".join(tr), "val_experts": ",".join(va), "test_experts": ",".join(te)}
    for name, d in MODELS.items():
        Xtr, ytr = survey.xy(tr, d)
        Xva, yva = survey.xy(va, d)
        Xte, yte = survey.xy(te, d)
        model = fit_anfis(Xtr, ytr, mf=mf, epochs=epochs, seed=seed, validation=(Xva, yva))
        ptr = model.predict(Xtr)
        row[f"{name}_train"] = rmse(ytr, ptr)
        row[f"{name}_val"] = rmse(yva, model.predict(Xva))
        row[f"{name}_test"] = rmse(yte, model.predict(Xte))
        ic = information_criteria(ytr, ptr, parameter_count(d, mf)["total"])
        row[f"{name}_train_aic"], row[f"{name}_train_bic"] = ic["aic"], ic["bic"]
        if save_models:
            row[f"{name}_model_path"] = save_model(model, "ablation", f"{split_label}__{name}__{mf}-{epochs}ep")

        lk = f"lookup_{d}"
        row[f"{lk}_val"] = rmse(yva, lookup_predict(Xtr, ytr, Xva))
        row[f"{lk}_test"] = rmse(yte, lookup_predict(Xtr, ytr, Xte))
    Xtr, ytr = survey.xy(tr)
    Xte, yte = survey.xy(te)
    row["global_mean_test"] = rmse(yte, np.full_like(yte, ytr.mean()))
    return row


def main(n_runs: int, seed_base: int, mf: str, epochs: int, save_models: bool) -> None:
    out = results_dir("ablation")
    survey = load_survey(4)

    rows = [{"split": "default", **run_split(survey, default_split(survey.experts), 0, mf, epochs, "default", save_models)}]
    for i in range(n_runs):
        seed = seed_base + i
        rows.append({"split": "shuffled", **run_split(survey, shuffled_split(survey.experts, seed), seed, mf, epochs,
                                                      f"seed{seed}", save_models)})
        if (i + 1) % 50 == 0 or i + 1 == n_runs:
            print(f"  {i + 1}/{n_runs} shuffled splits done")
    df = pd.DataFrame(rows)
    save_csv(df, out / "ablation_runs.csv")

    mc = df[df["split"] == "shuffled"]
    metric_cols = [c for c in df.columns if c.endswith(("_train", "_val", "_test", "_aic", "_bic"))]
    summary = {
        "config": {"survey": "4 indicators / 81 combinations", "mf": mf, "epochs": epochs,
                   "n_shuffled_splits": n_runs, "seed_base": seed_base},
        "parameters": {name: parameter_count(d, mf) for name, d in MODELS.items()},
        "default_split": df[df["split"] == "default"].iloc[0][metric_cols].to_dict(),
        "shuffled_splits": {c: describe(mc[c]) for c in metric_cols},
        "paired_test_rmse": paired_comparison(mc["abl_3_test"], mc["full_4_test"], "abl_3", "full_4"),
        "paired_val_rmse": paired_comparison(mc["abl_3_val"], mc["full_4_val"], "abl_3", "full_4"),
        "paired_test_rmse_lookup": paired_comparison(mc["lookup_3_test"], mc["lookup_4_test"], "lookup_3", "lookup_4"),
    }
    save_json(summary, out / "ablation_summary.json")

    p = summary["paired_test_rmse"]
    d0 = summary["default_split"]
    print("\n=== Ablation on the 4-indicator survey (same targets) ===")
    print(f"default split : test RMSE abl_3 = {d0['abl_3_test']:.4f}, full_4 = {d0['full_4_test']:.4f}")
    print(f"{n_runs} splits  : test RMSE abl_3 = {p['mean_a']:.4f}, full_4 = {p['mean_b']:.4f}, "
          f"diff = {p['mean_diff_b_minus_a']:+.4f} ± {p['std_diff']:.4f}")
    print(f"               paired t p = {fmt(p['p_ttest'])}, Wilcoxon p = {fmt(p['p_wilcoxon'])}, d_z = {fmt(p['cohen_dz'])}, "
          f"full_4 better in {100 * p['share_b_better']:.1f}% of splits")
    pl = summary["paired_test_rmse_lookup"]
    print(f"lookup tables : 3-key {pl['mean_a']:.4f} vs 4-key {pl['mean_b']:.4f} (diff {pl['mean_diff_b_minus_a']:+.4f})")
    print(f"parameters    : {summary['parameters']}")

    # --- figure: test RMSE distribution and paired difference ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="tight")
    axes[0].boxplot([mc["abl_3_test"], mc["full_4_test"]], tick_labels=["3 inputs (ablation)", "4 inputs"], showmeans=True)
    axes[0].set_ylabel("Test RMSE (normalised rating)")
    axes[0].set_title(f"Same 4-indicator targets, {n_runs} expert splits")
    axes[0].grid(axis="y", alpha=0.3)
    diff = mc["full_4_test"] - mc["abl_3_test"]
    axes[1].hist(diff, bins=40, color="steelblue", edgecolor="white")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].axvline(diff.mean(), color="crimson", lw=1.5, ls="--", label=f"mean = {diff.mean():+.4f}")
    axes[1].set_xlabel("RMSE(4 inputs) - RMSE(3 inputs)   (< 0: 4th input helps)")
    axes[1].set_ylabel("Number of splits")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.savefig(out / "ablation_test_rmse.png", dpi=200)
    plt.close(fig)
    print(f"Saved {out / 'ablation_test_rmse.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-runs", type=int, default=1000)
    p.add_argument("--seed-base", type=int, default=10_000)
    p.add_argument("--mf", default=FINAL_MF)
    p.add_argument("--epochs", type=int, default=FINAL_EPOCHS)
    p.add_argument("--no-save-models", action="store_true",
                   help="do not save the trained models to models/q1/ablation/ (~75 MB for 1000 splits)")
    a = p.parse_args()
    main(a.n_runs, a.seed_base, a.mf, a.epochs, not a.no_save_models)
