"""Q1 / stavka 6 - RMSE comparison: triangular vs trapezoidal membership functions.

For the 3- and 4-indicator survey, ANFIS is trained with triangular and with
trapezoidal input MFs (everything else = final-model setting: hybrid learning,
3 MFs per input, 5 epochs) on identical expert splits and seeds:

  * default split (experts 1-8 / 9-11 / 12-14)
  * N shuffled 8/3/3 splits (seeds seed_base.., as split_experiment.py)
  * leave-one-expert-out (13 train experts, 1 test expert; fixed setting,
    no inner selection - selection is covered by loeo.py)

Reported per survey and scheme: train / val / test RMSE (mean, std, range),
paired comparison triangular vs trapezoidal (t-test, Wilcoxon, d_z, share of
splits where trapezoidal wins), number of premise parameters, and the maximum
absolute difference between the two models' predictions over all indicator
combinations on the default split. Optionally (--mfs) other MFs, e.g. the
final gaussian, can be added as a reference column.

Expected: near-identical RMSE. The inputs only take the values {0, 0.5, 1},
which fall on MF peaks / plateau edges, so the premise gradients are ~0 and
the hybrid learner is effectively the least-squares step on the consequents.

Trained models: models/q1/mf/q1_mf__<3|4>ind__<default|seedN|loeo-test-<expert>>__<mf>-<E>ep.pkl
(path stored in mf_runs.csv; ~150 MB for 1000 splits; --no-save-models to skip).

Run:  python -m scripts.q1.triangular_vs_trapezoidal [--n-runs 1000] [--mfs triangular trapezoidal gaussian]
"""

from __future__ import annotations

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.q1.common import (
    FINAL_EPOCHS,
    LEVELS,
    default_split,
    describe,
    fit_anfis,
    fmt,
    load_survey,
    model_rmse,
    paired_comparison,
    parameter_count,
    results_dir,
    save_csv,
    save_json,
    save_model,
    shuffled_split,
)


def evaluate(survey, tr, va, te, mf, epochs, seed) -> tuple[dict, object]:
    Xtr, ytr = survey.xy(tr)
    Xte, yte = survey.xy(te)
    validation = survey.xy(va) if va else None
    model = fit_anfis(Xtr, ytr, mf=mf, epochs=epochs, seed=seed, validation=validation)
    row = {"train": model_rmse(model, Xtr, ytr), "test": model_rmse(model, Xte, yte)}
    row["val"] = model_rmse(model, *validation) if validation else np.nan
    return row, model


def main(n_runs: int, seed_base: int, mfs: list[str], epochs: int, save_models: bool) -> None:
    out = results_dir("triangular_vs_trapezoidal")
    rows, summary = [], {"config": {"mfs": mfs, "epochs": epochs, "n_shuffled_splits": n_runs, "seed_base": seed_base}}

    for num_indices in (3, 4):
        survey = load_survey(num_indices)
        grid = np.array(list(itertools.product(LEVELS, repeat=num_indices)))
        schemes = [("default", 0, *default_split(survey.experts))]
        schemes += [("shuffled", seed_base + i, *shuffled_split(survey.experts, seed_base + i)) for i in range(n_runs)]
        schemes += [("loeo", 30_000 + k, [x for x in survey.experts if x != e], [], [e]) for k, e in enumerate(survey.experts)]

        grid_pred = {}
        for n, (scheme, seed, tr, va, te) in enumerate(schemes):
            for mf in mfs:
                r, model = evaluate(survey, tr, va, te, mf, epochs, seed)
                if save_models:
                    split_label = {"default": "default", "shuffled": f"seed{seed}", "loeo": f"loeo-test-{te[0]}"}[scheme]
                    r["model_path"] = save_model(model, "mf", f"{num_indices}ind__{split_label}__{mf}-{epochs}ep")
                rows.append({"num_indices": num_indices, "scheme": scheme, "seed": seed,
                             "test_experts": ",".join(te), "mf": mf, **r})
                if scheme == "default":
                    grid_pred[mf] = model.predict(grid)
            if (n + 1) % 100 == 0:
                print(f"  {num_indices} indicators: {n + 1}/{len(schemes)} splits done")

        df = pd.DataFrame([r for r in rows if r["num_indices"] == num_indices])
        s = {"parameters": {mf: parameter_count(num_indices, mf) for mf in mfs}}
        a, b = mfs[0], mfs[1]
        s["max_abs_grid_prediction_diff_default"] = float(np.abs(grid_pred[a] - grid_pred[b]).max())
        for scheme in ("default", "shuffled", "loeo"):
            sub = df[df["scheme"] == scheme]
            s[scheme] = {mf: {m: describe(sub[sub["mf"] == mf][m].dropna()) for m in ("train", "val", "test")
                              if sub[sub["mf"] == mf][m].notna().any()} for mf in mfs}
            if scheme != "default":
                wide = sub.pivot(index="seed", columns="mf", values="test")
                s[scheme]["paired_test"] = paired_comparison(wide[a], wide[b], a, b)
        summary[f"{num_indices}_indicators"] = s

        print(f"\n=== {num_indices} indicators: test RMSE ===")
        for scheme in ("default", "shuffled", "loeo"):
            line = "  ".join(f"{mf} {s[scheme][mf]['test']['mean']:.5f}" for mf in mfs)
            extra = ""
            if scheme != "default":
                p = s[scheme]["paired_test"]
                extra = (f"   diff({b}-{a}) {p['mean_diff_b_minus_a']:+.2e}, "
                         + ("numerically identical" if p["identical"] else f"t p = {fmt(p['p_ttest'])}"))
            print(f"  {scheme:8s}: {line}{extra}")
        print(f"  max |prediction difference| over all {len(grid)} combinations (default split): "
              f"{s['max_abs_grid_prediction_diff_default']:.2e}")

    df_all = pd.DataFrame(rows)
    save_csv(df_all, out / "mf_runs.csv")
    save_json(summary, out / "mf_summary.json")

    table = (df_all.groupby(["num_indices", "scheme", "mf"])["test"].agg(["mean", "std", "min", "max"])
             .reset_index())
    save_csv(table, out / "mf_test_rmse_table.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="tight", sharey=True)
    for ax, num_indices in zip(axes, (3, 4)):
        sub = df_all[(df_all["num_indices"] == num_indices) & (df_all["scheme"] == "shuffled")]
        ax.boxplot([sub[sub["mf"] == mf]["test"] for mf in mfs], tick_labels=mfs, showmeans=True)
        ax.set_title(f"{num_indices} indicators, {n_runs} expert splits")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test RMSE (normalised rating)")
    fig.savefig(out / "mf_test_rmse_boxplot.png", dpi=200)
    plt.close(fig)
    print(f"Saved {out / 'mf_test_rmse_boxplot.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-runs", type=int, default=1000)
    p.add_argument("--seed-base", type=int, default=10_000)
    p.add_argument("--mfs", nargs="+", default=["triangular", "trapezoidal"],
                   help="first two are compared pairwise; extra MFs are reported as reference")
    p.add_argument("--epochs", type=int, default=FINAL_EPOCHS)
    p.add_argument("--no-save-models", action="store_true", help="do not save the trained models to models/q1/mf/")
    a = p.parse_args()
    if len(a.mfs) < 2:
        p.error("need at least two membership functions")
    main(a.n_runs, a.seed_base, a.mfs, a.epochs, not a.no_save_models)
