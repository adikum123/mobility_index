"""Q1 / stavka 4 - Robustness: leave-one-expert-out cross-validation (LOEO).

Each of the 14 experts is held out once as the test set. On the remaining 13
experts the hyper-parameters are chosen by inner validation, the model is
refitted on all 13 with the chosen setting and evaluated on the held-out
expert:

  inner validation : R random 10 train / 3 validation splits of the 13
                     experts (same R splits for every candidate setting);
                     the setting with the lowest mean validation RMSE wins
  candidate grid   : membership function x number of epochs
                     (default gaussian, triangular, trapezoidal x 1, 5, 10)
  refit            : all 13 experts, chosen setting
  'fixed' variant  : the final-model setting (gaussian, 5 epochs) without any
                     selection, for comparison

Models (same 14 folds for all, so they can be compared pairwise per expert):
  3        : 3-indicator survey, 3 inputs
  4        : 4-indicator survey, 4 inputs
  4_abl3   : 4-indicator survey, first 3 inputs (ablation, see ablation.py)

Reported: mean, std, median and range of the held-out RMSE, RMSE per expert,
chosen settings, paired comparisons 4 vs 3 and 4 vs 4_abl3, and - if
data/split_experiment_results.json exists - the 8/3/3 Monte Carlo numbers for
context.

Trained models (the two refits per fold and model, not the inner-validation fits):
  models/q1/loeo/q1_loeo__<3|4|4_abl3>__test-<expert>__chosen-<mf>-<E>ep.pkl
  models/q1/loeo/q1_loeo__<3|4|4_abl3>__test-<expert>__fixed-gaussian-5ep.pkl
(paths stored in loeo_folds.csv; --no-save-models to skip).

Run:  python -m scripts.q1.loeo [--inner-repeats 5] [--mfs gaussian triangular trapezoidal] [--epochs 1 5 10]
"""

from __future__ import annotations

import argparse
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.q1.common import (
    FINAL_EPOCHS,
    FINAL_MF,
    PROJECT_ROOT,
    describe,
    fit_anfis,
    fmt,
    load_survey,
    model_rmse,
    paired_comparison,
    results_dir,
    save_csv,
    save_json,
    save_model,
)

MODELS = {"3": (3, 3), "4": (4, 4), "4_abl3": (4, 3)}  # name -> (survey, n_inputs)
N_INNER_VAL = 3


def inner_splits(experts: list[str], repeats: int, seed: int) -> list[tuple[list[str], list[str]]]:
    rng = random.Random(seed)
    splits = []
    for _ in range(repeats):
        e = list(experts)
        rng.shuffle(e)
        splits.append((e[N_INNER_VAL:], e[:N_INNER_VAL]))
    return splits


def run_fold(survey, n_inputs, test_expert, grid, repeats, seed, model_name: str, save_models: bool) -> dict:
    rest = [e for e in survey.experts if e != test_expert]
    splits = inner_splits(rest, repeats, seed)
    scores = {}
    for mf, epochs in grid:
        vals = []
        for r, (tr, va) in enumerate(splits):
            Xtr, ytr = survey.xy(tr, n_inputs)
            Xva, yva = survey.xy(va, n_inputs)
            m = fit_anfis(Xtr, ytr, mf=mf, epochs=epochs, seed=seed + r, validation=(Xva, yva))
            vals.append(model_rmse(m, Xva, yva))
        scores[(mf, epochs)] = float(np.mean(vals))
    best = min(scores, key=scores.get)

    Xtr, ytr = survey.xy(rest, n_inputs)
    Xte, yte = survey.xy([test_expert], n_inputs)
    chosen = fit_anfis(Xtr, ytr, mf=best[0], epochs=best[1], seed=seed)
    fixed = fit_anfis(Xtr, ytr, mf=FINAL_MF, epochs=FINAL_EPOCHS, seed=seed)
    paths = {}
    if save_models:  # only the refits on 13 experts; inner-validation fits are not kept
        stem = f"{model_name}__test-{test_expert}"
        paths["model_path_chosen"] = save_model(chosen, "loeo", f"{stem}__chosen-{best[0]}-{best[1]}ep")
        paths["model_path_fixed"] = save_model(fixed, "loeo", f"{stem}__fixed-{FINAL_MF}-{FINAL_EPOCHS}ep")
    return {
        **paths,
        "test_expert": test_expert,
        "chosen_mf": best[0],
        "chosen_epochs": best[1],
        "inner_val_rmse": scores[best],
        "train_rmse": model_rmse(chosen, Xtr, ytr),
        "test_rmse": model_rmse(chosen, Xte, yte),
        "test_rmse_fixed": model_rmse(fixed, Xte, yte),
        "inner_scores": {f"{k[0]}|{k[1]}": v for k, v in scores.items()},
    }


def monte_carlo_context() -> dict | None:
    path = PROJECT_ROOT / "data" / "split_experiment_results.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return {k: v["summary"]["test"]["rmse"] for k, v in d["by_num_indices"].items()} | {"config": d.get("config")}


def main(repeats: int, mfs: list[str], epochs: list[int], seed: int, save_models: bool) -> None:
    out = results_dir("loeo")
    grid = [(mf, ep) for mf in mfs for ep in epochs]
    surveys = {3: load_survey(3), 4: load_survey(4)}
    if surveys[3].experts != surveys[4].experts:
        raise ValueError("The two surveys do not have the same expert sheets in the same order")
    experts = surveys[3].experts

    rows = []
    for fold, expert in enumerate(experts):
        for name, (s, d) in MODELS.items():
            r = run_fold(surveys[s], d, expert, grid, repeats, seed + 100 * fold, name, save_models)
            rows.append({"fold": fold, "model": name, **r})
            print(f"fold {fold + 1:2d}/{len(experts)}  {expert:10s}  model {name:7s}  "
                  f"test RMSE {r['test_rmse']:.4f} (fixed {r['test_rmse_fixed']:.4f})  chosen {r['chosen_mf']}/{r['chosen_epochs']}")
    df = pd.DataFrame(rows)
    save_csv(df.drop(columns=["inner_scores"]), out / "loeo_folds.csv")
    save_json(rows, out / "loeo_folds_with_inner_scores.json")

    wide = df.pivot(index="test_expert", columns="model", values="test_rmse").loc[experts]
    wide_fixed = df.pivot(index="test_expert", columns="model", values="test_rmse_fixed").loc[experts]
    summary = {
        "config": {"inner_repeats": repeats, "inner_val_experts": N_INNER_VAL, "grid_mf": mfs, "grid_epochs": epochs,
                   "seed": seed, "fixed_variant": {"mf": FINAL_MF, "epochs": FINAL_EPOCHS}},
        "test_rmse": {m: describe(wide[m]) for m in MODELS},
        "test_rmse_fixed": {m: describe(wide_fixed[m]) for m in MODELS},
        "chosen_settings": {m: df[df["model"] == m].groupby(["chosen_mf", "chosen_epochs"]).size()
                            .rename("count").reset_index().to_dict("records") for m in MODELS},
        "paired_4_vs_3": paired_comparison(wide["3"], wide["4"], "3", "4"),
        "paired_4_vs_4_abl3": paired_comparison(wide["4_abl3"], wide["4"], "4_abl3", "4"),
        "paired_fixed_4_vs_3": paired_comparison(wide_fixed["3"], wide_fixed["4"], "3", "4"),
        "monte_carlo_8_3_3_context": monte_carlo_context(),
    }
    save_csv(wide.reset_index(), out / "loeo_rmse_per_expert.csv")
    save_json(summary, out / "loeo_summary.json")

    print("\n=== Leave-one-expert-out (held-out RMSE, normalised rating) ===")
    for m in MODELS:
        s, f = summary["test_rmse"][m], summary["test_rmse_fixed"][m]
        print(f"  {m:7s}: {s['mean']:.4f} ± {s['std']:.4f}  [{s['min']:.4f}, {s['max']:.4f}]   "
              f"fixed setting: {f['mean']:.4f} ± {f['std']:.4f}")
    for key in ("paired_4_vs_3", "paired_4_vs_4_abl3"):
        p = summary[key]
        print(f"  {key}: diff {p['mean_diff_b_minus_a']:+.4f}, t p = {fmt(p['p_ttest'])}, Wilcoxon p = {fmt(p['p_wilcoxon'])}, "
              f"4 better for {round(14 * p['share_b_better'])}/14 experts")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="tight", gridspec_kw={"width_ratios": [3, 1]})
    x = np.arange(len(experts))
    w = 0.27
    labels = {"3": "3 indicators", "4": "4 indicators", "4_abl3": "4-ind. survey, 3 inputs"}
    for i, m in enumerate(MODELS):
        axes[0].bar(x + (i - 1) * w, wide[m], width=w, label=labels[m])
    axes[0].set_xticks(x, [e.replace("Ekspert_", "E") for e in experts])
    axes[0].set_xlabel("Held-out expert")
    axes[0].set_ylabel("Test RMSE")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].boxplot([wide[m] for m in MODELS], tick_labels=["3", "4", "4 abl."], showmeans=True)
    axes[1].set_title("LOEO, 14 folds")
    axes[1].grid(axis="y", alpha=0.3)
    fig.savefig(out / "loeo_rmse_per_expert.png", dpi=200)
    plt.close(fig)
    print(f"Saved {out / 'loeo_rmse_per_expert.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inner-repeats", type=int, default=5)
    p.add_argument("--mfs", nargs="+", default=["gaussian", "triangular", "trapezoidal"])
    p.add_argument("--epochs", nargs="+", type=int, default=[1, 5, 10])
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--no-save-models", action="store_true", help="do not save the refitted models to models/q1/loeo/")
    a = p.parse_args()
    main(a.inner_repeats, a.mfs, a.epochs, a.seed, not a.no_save_models)
