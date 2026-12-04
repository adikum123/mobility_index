"""Q1 / section 5.4 - full variance (functional ANOVA / Sobol) decomposition of the index.

sensitivity.py reports only first-order shares Var(E[pIM | x_i]) / Var(pIM). On the balanced
3^4 grid the variance splits exactly into main effects + all interactions, so the first-order
shares sum to less than 100 % and the rest is interaction. This script computes every term
(4 main effects, 6 two-way, 4 three-way, 1 four-way) so that the shares sum to exactly 100 %.

Decomposition (balanced full factorial, inclusion-exclusion of conditional means):
    V_S = Var(E[f | x_S]) - sum over proper subsets T of S of V_T

Run:  uv run python -m scripts.q1.sensitivity_anova
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from anfis_toolbox import ANFISRegressor

from scripts.q1.common import (
    INDICATOR_NAMES_EN,
    LEVELS,
    MODELS_DIR,
    load_survey,
    normalise_rating,
    results_dir,
    save_csv,
    save_json,
)

MODELS = {
    "4_gaussian (8/3/3, paper 5.4)": "4_gaussian.pkl",
    "4_triangular (8/3/3, paper Table 7)": "4_triangular.pkl",
    "final_923 4_triangular (9/2/3)": "q1/final_923/q1_final_923__4_triangular.pkl",
}


def anova_shares(grid: np.ndarray, values: np.ndarray, names: list[str]) -> dict[str, float]:
    df = pd.DataFrame(grid, columns=names).assign(v=values)
    total = float(df["v"].var(ddof=0))
    closed: dict[tuple[str, ...], float] = {}  # Var(E[f | x_S])
    terms: dict[tuple[str, ...], float] = {}
    for k in range(1, len(names) + 1):
        for S in itertools.combinations(names, k):
            closed[S] = float(df.groupby(list(S))["v"].mean().var(ddof=0)) if k < len(names) else total
            terms[S] = closed[S] - sum(terms[T] for j in range(1, k) for T in itertools.combinations(S, j))
    return {" x ".join(S): v / total for S, v in terms.items()}


def summarise(label: str, shares: dict[str, float], names: list[str]) -> dict:
    first = {n: shares[n] for n in names}
    inter = {k: v for k, v in shares.items() if " x " in k}
    top = max(inter, key=inter.get)
    return {
        "source": label,
        **{f"first_{n}": v for n, v in first.items()},
        "first_order_sum": sum(first.values()),
        "two_way_sum": sum(v for k, v in inter.items() if k.count(" x ") == 1),
        "three_way_sum": sum(v for k, v in inter.items() if k.count(" x ") == 2),
        "four_way": sum(v for k, v in inter.items() if k.count(" x ") == 3),
        "interactions_total": sum(inter.values()),
        "largest_interaction": top,
        "largest_interaction_share": inter[top],
        "check_sum_all": sum(shares.values()),
    }


def main() -> None:
    out = results_dir("sensitivity_anova")
    names = INDICATOR_NAMES_EN
    grid = np.array(list(itertools.product(LEVELS, repeat=4)))
    full, rows = {}, []

    for label, path in MODELS.items():
        if not (MODELS_DIR / path).exists():
            print(f"skip {label}: {path} not found")
            continue
        shares = anova_shares(grid, ANFISRegressor.load(MODELS_DIR / path).predict(grid), names)
        full[label] = {"model": path, "shares": shares}
        rows.append(summarise(label, shares, names))

    survey = load_survey(4)
    means = normalise_rating(survey.ratings).mean(axis=0)
    shares = anova_shares(survey.X, means, names)
    full["expert means (14 experts)"] = {"model": None, "shares": shares}
    rows.append(summarise("expert means (14 experts)", shares, names))

    table = pd.DataFrame(rows)
    save_csv(table, out / "anova_summary.csv")
    long = pd.DataFrame([{"source": s, "term": t, "share": v} for s, d in full.items() for t, v in d["shares"].items()])
    save_csv(long, out / "anova_all_terms.csv")
    save_json(full, out / "anova_shares.json")
    pd.set_option("display.width", 200)
    print((table.set_index("source").drop(columns="largest_interaction").T * 1).round(4).to_string())
    print(table[["source", "largest_interaction"]].to_string(index=False))


if __name__ == "__main__":
    main()
