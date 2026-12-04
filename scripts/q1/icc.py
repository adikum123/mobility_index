"""Q1 / stavka 1 - Expert Assessment Reliability (ICC).

For each survey (27 combinations x 14 experts and 81 combinations x 14 experts)
the ratings form an n x k matrix (targets = indicator combinations, raters =
experts). We compute the intraclass correlation coefficient for a two-way
random-effects model with ABSOLUTE AGREEMENT (McGraw & Wong 1996, case 2A):

    ICC(A,1) - single rater. PRIMARY measure: ANFIS is trained on every
               individual expert answer (each row of each sheet is one
               training pair), not on the per-combination mean.
    ICC(A,k) - mean of k raters. Reported for completeness: reliability of the
               14-expert consensus.

Consistency ICCs, ICC(C,1) and ICC(C,k), are added as a reference only: the gap
between A and C shows how much of the disagreement is a systematic per-expert
offset (some experts rate everything higher).

95% confidence intervals use the F-based formulas of McGraw & Wong (1996), the
same formulas as pingouin.intraclass_corr (cross-checked if pingouin is
installed). Interpretation thresholds: Koo & Li (2016) - < 0.50 poor,
0.50-0.75 moderate, 0.75-0.90 good, > 0.90 excellent.

Extra diagnostics:
  * ICC(A,1) with each expert left out (does one expert drive the disagreement?)
  * per expert: mean rating, Spearman correlation with the mean of the others

Run:  python -m scripts.q1.icc
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from scripts.q1.common import load_survey, results_dir, save_csv, save_json


def _mean_squares(Y: np.ndarray) -> tuple[float, float, float, int, int]:
    n, k = Y.shape
    grand = Y.mean()
    ss_rows = k * float(((Y.mean(axis=1) - grand) ** 2).sum())
    ss_cols = n * float(((Y.mean(axis=0) - grand) ** 2).sum())
    ss_err = float(((Y - grand) ** 2).sum()) - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    return msr, msc, mse, n, k


def icc_all(Y: np.ndarray, alpha: float = 0.05) -> dict[str, dict[str, float]]:
    """ICC(A,1), ICC(A,k), ICC(C,1), ICC(C,k) with (1 - alpha) CIs. Y: n targets x k raters."""
    msr, msc, mse, n, k = _mean_squares(Y)
    q = 1 - alpha / 2

    # --- absolute agreement, two-way random (case 2A) ---
    a1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    ak = (msr - mse) / (msr + (msc - mse) / n)
    a = k * a1 / (n * (1 - a1))
    b = 1 + k * a1 * (n - 1) / (n * (1 - a1))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    f_lo = stats.f.ppf(q, n - 1, v)
    f_hi = stats.f.ppf(q, v, n - 1)
    a1_lo = n * (msr - f_lo * mse) / (f_lo * (k * msc + (k * n - k - n) * mse) + n * msr)
    a1_hi = n * (f_hi * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f_hi * msr)
    ak_lo = a1_lo * k / (1 + a1_lo * (k - 1))
    ak_hi = a1_hi * k / (1 + a1_hi * (k - 1))

    # --- consistency (case 3C), reference only ---
    f_obs = msr / mse
    df1, df2 = n - 1, (n - 1) * (k - 1)
    c1 = (msr - mse) / (msr + (k - 1) * mse)
    ck = (msr - mse) / msr
    fl = f_obs / stats.f.ppf(q, df1, df2)
    fu = f_obs * stats.f.ppf(q, df2, df1)
    p_value = float(stats.f.sf(f_obs, df1, df2))  # H0: ICC = 0

    def row(est, lo, hi):
        return {"icc": float(est), "ci_low": float(lo), "ci_high": float(hi), "F": float(f_obs),
                "df1": df1, "df2": df2, "p_value": p_value}

    return {
        "ICC(A,1)": row(a1, a1_lo, a1_hi),
        "ICC(A,k)": row(ak, ak_lo, ak_hi),
        "ICC(C,1)": row(c1, (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)),
        "ICC(C,k)": row(ck, 1 - 1 / fl, 1 - 1 / fu),
    }


def koo_li(icc: float) -> str:
    if icc < 0.5:
        return "poor"
    if icc < 0.75:
        return "moderate"
    if icc < 0.9:
        return "good"
    return "excellent"


def pingouin_check(Y: np.ndarray) -> dict | None:
    try:
        import pingouin as pg
    except ImportError:
        return None
    n, k = Y.shape
    long = pd.DataFrame({"target": np.repeat(np.arange(n), k), "rater": np.tile(np.arange(k), n), "rating": Y.reshape(-1)})
    res = pg.intraclass_corr(data=long, targets="target", raters="rater", ratings="rating").set_index("Type")
    return {t: {"icc": float(res.loc[t, "ICC"]), "ci95": [float(x) for x in res.loc[t, "CI95%"]]} for t in ("ICC2", "ICC2k", "ICC3", "ICC3k")}


def expert_diagnostics(Y: np.ndarray, experts: list[str], alpha: float) -> pd.DataFrame:
    full = icc_all(Y, alpha)["ICC(A,1)"]["icc"]
    rows = []
    for j, name in enumerate(experts):
        rest = np.delete(Y, j, axis=1)
        loo = icc_all(rest, alpha)["ICC(A,1)"]
        rho = stats.spearmanr(Y[:, j], rest.mean(axis=1)).statistic
        rows.append({
            "expert": name,
            "mean_rating": float(Y[:, j].mean()),
            "mean_rating_minus_others": float(Y[:, j].mean() - rest.mean()),
            "spearman_vs_mean_of_others": float(rho),
            "icc_a1_without_expert": loo["icc"],
            "icc_a1_change_when_removed": loo["icc"] - full,
        })
    return pd.DataFrame(rows)


def main(alpha: float) -> None:
    out = results_dir("icc")
    summary_rows, all_results = [], {}

    for num_indices in (3, 4):
        survey = load_survey(num_indices)
        Y = survey.ratings.T  # n combinations x k experts, raw 1..6 (ICC is invariant to the linear rescaling)
        n, k = Y.shape
        res = icc_all(Y, alpha)
        diag = expert_diagnostics(Y, survey.experts, alpha)
        save_csv(diag, out / f"expert_diagnostics_{num_indices}.csv")

        all_results[f"{num_indices}_indicators"] = {
            "n_combinations": n,
            "n_experts": k,
            "alpha": alpha,
            "icc": res,
            "pingouin_crosscheck": pingouin_check(Y),
        }
        for name, r in res.items():
            summary_rows.append({
                "survey": f"{num_indices} indicators ({n} combinations)",
                "measure": name,
                "icc": r["icc"],
                f"ci{int(100 * (1 - alpha))}_low": r["ci_low"],
                f"ci{int(100 * (1 - alpha))}_high": r["ci_high"],
                "F": r["F"], "df1": r["df1"], "df2": r["df2"], "p_value": r["p_value"],
                "koo_li": koo_li(r["icc"]),
                "role": "primary" if name == "ICC(A,1)" else ("consensus" if name == "ICC(A,k)" else "reference"),
            })

        a1, ak = res["ICC(A,1)"], res["ICC(A,k)"]
        worst = diag.loc[diag["icc_a1_change_when_removed"].idxmax()]
        print(f"\n=== {num_indices}-indicator survey: {n} combinations x {k} experts ===")
        for name, r in res.items():
            print(f"  {name}: {r['icc']:.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  ({koo_li(r['icc'])})")
        print(f"  F({res['ICC(A,1)']['df1']}, {res['ICC(A,1)']['df2']}) = {a1['F']:.2f}, p = {a1['p_value']:.2e}")
        print(f"  removing {worst['expert']} changes ICC(A,1) by {worst['icc_a1_change_when_removed']:+.3f}")
        print(
            f"  Text: single-expert absolute agreement ICC(A,1) = {a1['icc']:.2f} "
            f"(95% CI {a1['ci_low']:.2f}-{a1['ci_high']:.2f}, {koo_li(a1['icc'])}); "
            f"the 14-expert mean ICC(A,k) = {ak['icc']:.2f} (95% CI {ak['ci_low']:.2f}-{ak['ci_high']:.2f}, {koo_li(ak['icc'])})."
        )

    save_csv(pd.DataFrame(summary_rows), out / "icc_summary.csv")
    save_json(all_results, out / "icc_results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alpha", type=float, default=0.05)
    main(p.parse_args().alpha)
