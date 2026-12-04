"""Q1 / stavka 3 - Sensitivity of the index to the 4th (accessibility) indicator.

Uses the final 4-indicator model (models/4_gaussian.pkl) and, for reference,
the final 3-indicator model (models/3_gaussian.pkl).

1. Discrete one-at-a-time analysis: for each of the 27 combinations of
   trips / duration / distance (low / medium / high = 0 / 0.5 / 1) keep them
   fixed and set accessibility to low, medium, high. Reported per combination:
   pIM_4 for each level, delta (high - low), the 3-indicator model output for
   the same combination, and the mean expert rating (14 experts) for each
   level, so the model response can be checked against the survey.
   Example from the task: medium / medium / medium with accessibility
   low -> medium -> high.

2. Continuous sweep: accessibility from 0 to 1 (101 steps) for all 27 base
   combinations; monotonicity check; line plot for selected combinations.

3. First-order variance decomposition over the full 3^4 grid: share of the
   index variance explained by each indicator alone, Var(E[pIM | x_i]) / Var(pIM),
   computed for the model and, as a reference, for the mean expert ratings.

4. Optional (--cdr): city level. IM per 3-hour interval on the real CDR pairs
   with the actual accessibility D (dest and mean variants) vs. D forced to
   0, 0.5 and 1 for all pairs. Needs the precomputed matrices in data/output.

The index is given on the model scale [0, 1] and as % (x 100, the IM scale).

Run:  python -m scripts.q1.sensitivity [--model 4_gaussian.pkl] [--cdr]
"""

from __future__ import annotations

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anfis_toolbox import ANFISRegressor

from scripts.q1.common import (
    INDICATOR_NAMES_EN,
    LEVEL_NAMES_EN,
    LEVELS,
    MODELS_DIR,
    load_survey,
    normalise_rating,
    results_dir,
    save_csv,
    save_json,
)

DEFAULT_HIGHLIGHT = ["medium/medium/medium", "high/low/high", "low/high/low", "medium/low/medium"]


def base_name(x) -> str:
    return "/".join(LEVEL_NAMES_EN[float(v)] for v in x)


def expert_means(survey) -> dict[tuple[float, ...], float]:
    means = normalise_rating(survey.ratings).mean(axis=0)
    return {tuple(row): float(m) for row, m in zip(survey.X, means)}


def first_order_shares(grid: np.ndarray, values: np.ndarray, names: list[str]) -> dict[str, float]:
    total = float(values.var())
    df = pd.DataFrame(grid, columns=names).assign(v=values)
    return {n: float(df.groupby(n)["v"].mean().var(ddof=0) / total) for n in names}


def discrete_table(model4, model3, emeans) -> pd.DataFrame:
    rows = []
    for base in itertools.product(LEVELS, repeat=3):
        X = np.array([[*base, d] for d in LEVELS])
        p4 = model4.predict(X)
        p3 = float(model3.predict(np.array([base]))[0])
        row = {
            "trips": LEVEL_NAMES_EN[base[0]], "duration": LEVEL_NAMES_EN[base[1]], "distance": LEVEL_NAMES_EN[base[2]],
            "base": base_name(base), "pIM3": p3,
        }
        for d, v in zip(LEVELS, p4):
            lvl = LEVEL_NAMES_EN[d]
            row[f"pIM4_acc_{lvl}"] = float(v)
            row[f"expert_mean_acc_{lvl}"] = emeans[(*base, d)]
        row["delta_model_high_minus_low"] = row["pIM4_acc_high"] - row["pIM4_acc_low"]
        row["delta_expert_high_minus_low"] = row["expert_mean_acc_high"] - row["expert_mean_acc_low"]
        row["monotone_discrete"] = bool(np.all(np.diff(p4) >= -1e-9))
        rows.append(row)
    return pd.DataFrame(rows)


def continuous_sweep(model4, steps: int = 101) -> pd.DataFrame:
    d = np.linspace(0, 1, steps)
    frames = []
    for base in itertools.product(LEVELS, repeat=3):
        X = np.column_stack([np.tile(base, (steps, 1)), d])
        frames.append(pd.DataFrame({"base": base_name(base), "accessibility": d, "pIM4": model4.predict(X)}))
    return pd.concat(frames, ignore_index=True)


def plot_sweep(sweep: pd.DataFrame, table: pd.DataFrame, highlight: list[str], path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="tight")
    for i, name in enumerate(highlight):
        s = sweep[sweep["base"] == name]
        if s.empty:
            print(f"  (skipping unknown combination {name})")
            continue
        line, = ax.plot(s["accessibility"], 100 * s["pIM4"], lw=2, label=f"{name}")
        t = table[table["base"] == name].iloc[0]
        ax.scatter(LEVELS, [100 * t[f"expert_mean_acc_{LEVEL_NAMES_EN[d]}"] for d in LEVELS],
                   color=line.get_color(), marker="o", edgecolor="black", zorder=3)
        ax.axhline(100 * t["pIM3"], color=line.get_color(), lw=1, ls=":")
    ax.set_xlabel("Accessibility indicator (0 = low, 0.5 = medium, 1 = high)")
    ax.set_ylabel("Partial mobility index [%]")
    ax.set_title("Index response to accessibility\n(trips / duration / distance fixed; dots = expert mean, dotted = 3-input model)")
    ax.legend(title="trips / duration / distance", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def plot_heatmap_and_delta(table: pd.DataFrame, path) -> None:
    t = table.sort_values("delta_model_high_minus_low")
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="tight", gridspec_kw={"width_ratios": [1.1, 1]})
    mat = 100 * t[[f"pIM4_acc_{LEVEL_NAMES_EN[d]}" for d in LEVELS]].to_numpy()
    im = axes[0].imshow(mat, aspect="auto", cmap="viridis")
    axes[0].set_yticks(range(len(t)), t["base"], fontsize=7)
    axes[0].set_xticks(range(3), ["low", "medium", "high"])
    axes[0].set_xlabel("Accessibility")
    axes[0].set_ylabel("trips / duration / distance")
    for (r, c), v in np.ndenumerate(mat):
        axes[0].text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=axes[0], label="pIM [%]")
    y = np.arange(len(t))
    axes[1].barh(y - 0.2, 100 * t["delta_model_high_minus_low"], height=0.4, label="ANFIS (4 inputs)")
    axes[1].barh(y + 0.2, 100 * t["delta_expert_high_minus_low"], height=0.4, label="Expert mean", alpha=0.7)
    axes[1].set_yticks(y, t["base"], fontsize=7)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Change high - low accessibility [percentage points]")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def city_level(model4) -> pd.DataFrame:
    from src.engine.mobility_index import INTERVAL_LABELS, NUM_INTERVALS, CDRIndicators

    ind = CDRIndicators()
    rows = []
    for t in range(NUM_INTERVALS):
        pairs = ind.pairs(t)
        act = pairs[pairs["active"]]
        abc = act[["A", "B", "C"]].to_numpy(dtype=np.float64)
        row = {"interval": INTERVAL_LABELS[t], "n_active_pairs": len(act)}
        for mode in ("dest", "mean"):
            X = np.column_stack([abc, act[f"D_{mode}"].to_numpy()])
            row[f"IM_actual_D_{mode}"] = 100 * float(model4.predict(X).mean())
        for d in LEVELS:
            X = np.column_stack([abc, np.full(len(act), d)])
            row[f"IM_D_fixed_{LEVEL_NAMES_EN[d]}"] = 100 * float(model4.predict(X).mean())
        row["IM_range_low_to_high_pp"] = row["IM_D_fixed_high"] - row["IM_D_fixed_low"]
        rows.append(row)
        print(f"  {INTERVAL_LABELS[t]}: done ({len(act)} active pairs)")
    return pd.DataFrame(rows)


def main(model4_name: str, model3_name: str, highlight: list[str], cdr: bool, out_name: str = "sensitivity") -> None:
    out = results_dir(out_name)
    model4 = ANFISRegressor.load(MODELS_DIR / model4_name)
    model3 = ANFISRegressor.load(MODELS_DIR / model3_name)
    survey4 = load_survey(4)
    emeans = expert_means(survey4)

    table = discrete_table(model4, model3, emeans)
    save_csv(table, out / "sensitivity_discrete.csv")
    sweep = continuous_sweep(model4)
    save_csv(sweep, out / "sensitivity_continuous.csv")
    mono = sweep.groupby("base")["pIM4"].apply(lambda s: bool(np.all(np.diff(s.to_numpy()) >= -1e-9)))

    grid = np.array(list(itertools.product(LEVELS, repeat=4)))
    model_shares = first_order_shares(grid, model4.predict(grid), INDICATOR_NAMES_EN)
    expert_shares = first_order_shares(survey4.X, np.array([emeans[tuple(r)] for r in survey4.X]), INDICATOR_NAMES_EN)

    dm = table["delta_model_high_minus_low"]
    de = table["delta_expert_high_minus_low"]
    summary = {
        "model_4": model4_name,
        "model_3": model3_name,
        "delta_high_minus_low_model": {"mean": float(dm.mean()), "min": float(dm.min()), "max": float(dm.max()),
                                       "n_positive": int((dm > 0).sum()), "n_combinations": len(dm)},
        "delta_high_minus_low_expert": {"mean": float(de.mean()), "min": float(de.min()), "max": float(de.max()),
                                        "n_positive": int((de > 0).sum())},
        "corr_model_vs_expert_delta": float(np.corrcoef(dm, de)[0, 1]),
        "n_monotone_continuous": int(mono.sum()),
        "non_monotone_combinations": mono[~mono].index.tolist(),
        "first_order_variance_share_model": model_shares,
        "first_order_variance_share_expert_means": expert_shares,
    }

    print("\n=== Sensitivity to accessibility (4-indicator model) ===")
    show = ["base", "pIM3", "pIM4_acc_low", "pIM4_acc_medium", "pIM4_acc_high", "delta_model_high_minus_low", "delta_expert_high_minus_low"]
    print((table[show].set_index("base") * 100).round(1).to_string())
    print(f"\nmean change low->high: model {100 * dm.mean():+.1f} pp, experts {100 * de.mean():+.1f} pp "
          f"(model > 0 in {summary['delta_high_minus_low_model']['n_positive']}/27 combinations)")
    print(f"monotone in accessibility (continuous): {summary['n_monotone_continuous']}/27")
    print("first-order variance shares (model):  " + ", ".join(f"{k} {v:.2f}" for k, v in model_shares.items()))
    print("first-order variance shares (experts): " + ", ".join(f"{k} {v:.2f}" for k, v in expert_shares.items()))

    plot_sweep(sweep, table, highlight, out / "sensitivity_accessibility_sweep.png")
    plot_heatmap_and_delta(table, out / "sensitivity_heatmap_delta.png")

    if cdr:
        print("\nCity level (real CDR pairs):")
        city = city_level(model4)
        save_csv(city, out / "sensitivity_city_level_im.csv")
        summary["city_level_mean_range_low_to_high_pp"] = float(city["IM_range_low_to_high_pp"].mean())
        print(city.round(2).to_string(index=False))

    save_json(summary, out / "sensitivity_summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="4_gaussian.pkl", help="4-indicator model in models/")
    p.add_argument("--model3", default="3_gaussian.pkl", help="3-indicator reference model in models/")
    p.add_argument("--highlight", nargs="*", default=DEFAULT_HIGHLIGHT,
                   help="trips/duration/distance combinations to plot, e.g. medium/medium/medium")
    p.add_argument("--cdr", action="store_true", help="also compute city-level IM with fixed accessibility")
    p.add_argument("--out", default="sensitivity", help="results subfolder in scripts/results/q1/")
    a = p.parse_args()
    main(a.model, a.model3, a.highlight, a.cdr, a.out)
