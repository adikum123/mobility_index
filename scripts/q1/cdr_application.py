"""Q1 / stavka 5 - Documentation of the application to real CDR data.

Re-runs the CDR pipeline (src.engine.DataProcessor) and collects every number
needed to describe the application in the paper, then computes the urban
mobility index with the final models on a proper calibration / validation
split.

Calibration / validation split (fix of scripts/cdr_inference.py)
    scripts/cdr_inference.py splits the ACTIVE STATION PAIRS 80/20 in matrix
    order, i.e. by switch_id, which is a spatial (not random) split. The
    methodology splits the DATASET (the identified journeys) 80/20 before the
    indicator matrices are built and then repeats every step on both parts.
    Here the journeys are split 80/20 - by default by USER (all journeys of a
    user end up in the same part, seeded), optionally by journey - and the trip
    matrix A and travel-time matrix B are rebuilt and normalised separately for
    each part (global min-max over the 8 intervals, as in MatricesProcessor).
    Distance C and accessibility D do not depend on journeys and are loaded
    from data/output.

For every set (full / calibration / validation) and 3-hour interval:
    pIM(i, j) = ANFIS(A, B, C[, D])     for active pairs (>= 1 journey)
    IM        = mean pIM  [%]
    alpha     = A*C / sum(A*C),  Uk_mob = sum(A*C)  (raw journeys x km = pkm)
    difference = 1 - IM_cal / IM_val  [%] (same definition as cdr_inference.py)

Sanity checks: (1) the vectorised matrix builder must reproduce the original
MatricesProcessor code exactly on the same journeys; (2) the rebuilt full-set
matrices are compared with the saved data/output matrices. (2) is not exact:
DataProcessor's journey identification depends on PYTHONHASHSEED (records of
one user with identical timestamps keep set order), so this script re-starts
itself with PYTHONHASHSEED=0 to be reproducible.

Outputs (scripts/results/q1/cdr_application/): dataset & filter statistics,
journeys per interval, Index-4 statistics, IM table, alpha top pairs, Uk_mob,
and cdr_application_report.md with all numbers in paper-ready tables.

Run:  python -m scripts.q1.cdr_application [--split-unit user|journey] [--val-share 0.2] [--seed 42]
(slow part = DataProcessor, the same as building the matrices)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from anfis_toolbox import ANFISRegressor
from geopy.distance import geodesic

from scripts.q1.common import MODELS_DIR, describe, results_dir, save_csv, save_json
from src.engine.data_processor import DATA_FILE_PATH, DataProcessor
from src.engine.matrices_processor import (
    DISTANCE_MATRIX_FILENAME,
    OUTPUT_BASE,
    MatricesProcessor,
    interval_journey_counts_matrix_filename,
    interval_time_matrix_filename,
)
from src.engine.mobility_index import INDEX4_MATRIX_FILENAMES, INTERVAL_LABELS, NUM_INTERVALS
from src.index4.compute_index import BASE_PATH as INDEX4_BASE, INDEX4_PATH, RADIUS_KM

# Filter thresholds as implemented in src/interfaces/journey.py::Journey.remove_journey
FILTERS = {"min_duration_min": 10, "max_duration_min": 60, "min_distance_km": 0.5, "max_speed_kmh": 100}


# --------------------------------------------------------------------------- matrices
class MatrixBuilder:
    def __init__(self, switch_ids: list[int]):
        self.switch_ids = np.asarray(switch_ids, dtype=np.int64)
        self.index = {int(s): i for i, s in enumerate(switch_ids)}
        self.n = len(switch_ids)

    def raw(self, journeys) -> tuple[np.ndarray, np.ndarray]:
        """Raw trip count and mean travel time [s] matrices (diagonal 0), vectorised."""
        n = self.n
        cnt = np.zeros((n, n))
        tsum = np.zeros((n, n))
        if journeys:
            o = np.fromiter((self.index[j.start.switch_id] for j in journeys), dtype=np.int64, count=len(journeys))
            d = np.fromiter((self.index[j.end.switch_id] for j in journeys), dtype=np.int64, count=len(journeys))
            dt = np.fromiter((j.datetime_diff_seconds for j in journeys), dtype=np.float64, count=len(journeys))
            np.add.at(cnt, (o, d), 1.0)
            np.add.at(tsum, (o, d), dt)
        mean_t = np.divide(tsum, cnt, out=np.zeros_like(tsum), where=cnt > 0)
        np.fill_diagonal(cnt, 0.0)
        np.fill_diagonal(mean_t, 0.0)
        return cnt, mean_t

    def interval_set(self, by_interval: dict[int, list]) -> dict:
        """Raw and normalised A, B for the 8 intervals (global min-max, as MatricesProcessor)."""
        raw = [self.raw(by_interval.get(t, [])) for t in range(NUM_INTERVALS)]
        A_raw = [r[0] for r in raw]
        B_raw = [r[1] for r in raw]
        out = {"A_raw": A_raw, "B_raw": B_raw}
        for key, mats in (("A", A_raw), ("B", B_raw)):
            lo = min(m.min() for m in mats)
            hi = max(m.max() for m in mats)
            out[key] = [MatricesProcessor.normalize_matrix(m, lo, hi) for m in mats]
        return out


def load_npz(path, switch_ids) -> np.ndarray:
    values, ids = MatricesProcessor.load_matrix_npz(path)
    if not np.array_equal(ids, switch_ids):
        raise ValueError(f"{path} uses a different station order than DataProcessor")
    return values


# --------------------------------------------------------------------------- statistics
def dataset_statistics(dp: DataProcessor) -> dict:
    raw = pd.read_csv(DATA_FILE_PATH, usecols=["ID_KORISNIKA", "TIP_SAOBRACAJA"], encoding="utf-8-sig")
    times = [r.datetime for r in dp.processed_raw_data]
    per_user = np.array([len(v) for v in dp.by_user.values()])
    towers = {(s.latitude, s.longitude) for s in dp.stations}
    return {
        "raw_rows": int(len(raw)),
        "parsed_rows": len(dp.processed_raw_data),
        "unparsed_rows": int(len(raw) - len(dp.processed_raw_data)),
        "traffic_types": raw["TIP_SAOBRACAJA"].value_counts().to_dict(),
        "users": len(dp.by_user),
        "records_per_user": describe(per_user),
        "cells_switch_ids": len(dp.switch_ids),
        "tower_locations": len(towers),
        "time_from": min(times).isoformat(),
        "time_to": max(times).isoformat(),
        "station_visits": len(dp.visits),
        "bbox": {
            "lat_min": min(s.latitude for s in dp.stations), "lat_max": max(s.latitude for s in dp.stations),
            "lon_min": min(s.longitude for s in dp.stations), "lon_max": max(s.longitude for s in dp.stations),
        },
    }


def filter_statistics(dp: DataProcessor) -> dict:
    stats = defaultdict(int)
    for j in dp.journeys_all:
        j.remove_journey(filter_statistics=stats)  # sequential: time -> distance -> speed
    total = len(dp.journeys_all)
    kept = len(dp.journeys)
    return {
        "thresholds": FILTERS,
        "candidate_journeys": total,
        "removed_time": stats["time"],
        "removed_distance": stats["distance"],
        "removed_speed": stats["speed"],
        "kept": kept,
        "kept_share": kept / total if total else None,
        "note": "filters applied in order time, distance, speed; a journey is counted under the first filter it fails",
    }


def journeys_per_interval(dp: DataProcessor) -> pd.DataFrame:
    rows = []
    candidates = Counter(j.interval_num for j in dp.journeys_all)
    for t in range(NUM_INTERVALS):
        js = dp.by_interval.get(t, [])
        dur = np.array([j.datetime_diff_seconds / 60 for j in js])
        dist = np.array([j.vincents_distance for j in js])
        spd = np.array([j.average_speed for j in js])
        cand = candidates.get(t, 0)
        rows.append({
            "interval": INTERVAL_LABELS[t],
            "candidate_journeys": cand,
            "journeys": len(js),
            "kept_share": len(js) / cand if cand else np.nan,
            "users": len({j.start.user_id for j in js}),
            "median_duration_min": float(np.median(dur)) if len(js) else np.nan,
            "median_distance_km": float(np.median(dist)) if len(js) else np.nan,
            "median_speed_kmh": float(np.median(spd)) if len(js) else np.nan,
        })
    return pd.DataFrame(rows)


def index4_statistics(switch_ids) -> dict:
    config = json.loads((INDEX4_BASE / "config.json").read_text())
    amenities = {}
    for group, subgroups in config.items():
        for sub in subgroups:
            path = INDEX4_BASE / f"{group}__{sub}.csv"
            amenities[f"{group}/{sub}"] = int(len(pd.read_csv(path))) if path.exists() else None
    with np.load(INDEX4_PATH) as z:
        scores = np.asarray(z["scores"], dtype=np.float64)
        ids = np.asarray(z["switch_ids"], dtype=np.int64)
    if not np.array_equal(ids, switch_ids):
        raise ValueError("index4_array.npz uses a different station order")
    return {
        "radius_km": RADIUS_KM,
        "n_groups": len(config),
        "n_subgroups": sum(len(v) for v in config.values()),
        "amenities_per_subgroup": amenities,
        "amenities_total": int(sum(v for v in amenities.values() if v)),
        "station_score": describe(scores),
        "share_stations_score_lt_0_33": float(np.mean(scores < 1 / 3)),
        "share_stations_score_gt_0_66": float(np.mean(scores > 2 / 3)),
    }


# --------------------------------------------------------------------------- split
def split_journeys(journeys, unit: str, val_share: float, seed: int):
    rng = np.random.default_rng(seed)
    if unit == "user":
        users = np.array(sorted({j.start.user_id for j in journeys}))
        val_users = set(rng.choice(users, size=round(val_share * len(users)), replace=False).tolist())
        is_val = np.array([j.start.user_id in val_users for j in journeys])
    elif unit == "journey":
        is_val = np.zeros(len(journeys), dtype=bool)
        is_val[rng.choice(len(journeys), size=round(val_share * len(journeys)), replace=False)] = True
    else:
        raise ValueError(unit)
    cal = [j for j, v in zip(journeys, is_val) if not v]
    val = [j for j, v in zip(journeys, is_val) if v]
    return cal, val


def group_by_interval(journeys) -> dict[int, list]:
    out = defaultdict(list)
    for j in journeys:
        out[j.interval_num].append(j)
    return out


# --------------------------------------------------------------------------- index
def index_for_set(name, mats, C, C_km, D, models, switch_ids) -> tuple[list[dict], list[dict]]:
    rows, top = [], []
    for t in range(NUM_INTERVALS):
        A, B, A_raw = mats["A"][t], mats["B"][t], mats["A_raw"][t]
        i, j = np.nonzero(A_raw > 0)
        X3 = np.column_stack([A[i, j], B[i, j], C[i, j]])
        ac_raw = A_raw[i, j] * C_km[i, j]
        row = {
            "set": name, "interval": INTERVAL_LABELS[t], "active_pairs": int(len(i)),
            "journeys": int(A_raw.sum()), "Uk_mob_pkm": float(ac_raw.sum()),
            "Uk_mob_normalised": float((A[i, j] * C[i, j]).sum()),
        }
        preds = {"3": models["3"].predict(X3)}
        for mode, Dm in D.items():
            preds[f"4_{mode}"] = models["4"].predict(np.column_stack([X3, Dm[i, j]]))
        for k, p in preds.items():
            row[f"IM{k}"] = 100 * float(p.mean())
            row[f"pIM{k}_median"] = float(np.median(p))
        rows.append(row)

        if name == "full" and len(i):
            alpha = ac_raw / ac_raw.sum()
            for r in np.argsort(alpha)[::-1][:10]:
                top.append({
                    "interval": INTERVAL_LABELS[t], "origin": int(switch_ids[i[r]]), "dest": int(switch_ids[j[r]]),
                    "journeys": int(A_raw[i[r], j[r]]), "distance_km": float(C_km[i[r], j[r]]),
                    "alpha": float(alpha[r]), "pIM3": float(preds["3"][r]), "pIM4_dest": float(preds["4_dest"][r]),
                })
    return rows, top


# --------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, ds, fs, jpi, i4, im, sanity, split_info) -> None:
    models = [c for c in im.columns if c.startswith("IM") and c.endswith("_cal")]
    parts = [
        "# Application to real CDR data - numbers for the paper\n",
        "## Dataset\n",
        f"- {ds['raw_rows']:,} CDR records ({ds['parsed_rows']:,} parsed), {ds['users']:,} anonymised users, "
        f"{ds['cells_switch_ids']} cells (switch IDs) on {ds['tower_locations']} tower locations",
        f"- period: {ds['time_from']} - {ds['time_to']}",
        f"- records per user: median {ds['records_per_user']['median']:.0f}, mean {ds['records_per_user']['mean']:.1f}",
        f"- traffic types: {ds['traffic_types']}",
        f"- station visits (consecutive records on the same cell collapsed): {ds['station_visits']:,}\n",
        "## Journey identification and filtering\n",
        f"- candidate journeys (transitions between consecutive visits, dt > 0): {fs['candidate_journeys']:,}",
        f"- removed by duration outside {FILTERS['min_duration_min']}-{FILTERS['max_duration_min']} min: {fs['removed_time']:,}",
        f"- removed by distance < {FILTERS['min_distance_km']} km: {fs['removed_distance']:,}",
        f"- removed by speed > {FILTERS['max_speed_kmh']} km/h: {fs['removed_speed']:,}",
        f"- kept: {fs['kept']:,} ({100 * fs['kept_share']:.2f}%)\n",
        md_table(jpi) + "\n",
        "## Accessibility indicator (Index-4)\n",
        f"- {i4['amenities_total']:,} OSM amenities in {i4['n_subgroups']} subgroups / {i4['n_groups']} groups, "
        f"counted within {i4['radius_km']} km of the (azimuth-adjusted) cell position",
        f"- station score: median {i4['station_score']['median']:.2f}, mean {i4['station_score']['mean']:.2f}; "
        f"{100 * i4['share_stations_score_lt_0_33']:.1f}% of cells < 0.33, {100 * i4['share_stations_score_gt_0_66']:.1f}% > 0.66\n",
        "## Urban mobility index by interval\n",
        f"Calibration / validation split: {split_info}\n",
        md_table(im[["interval", "active_pairs_cal", "active_pairs_val"] + [c for m in models for c in (m, m.replace('_cal', '_val'), m.replace('_cal', '_difference_pct'))]]) + "\n",
        "Mean absolute difference over intervals: "
        + ", ".join(f"{m.replace('_cal', '')} {im[m.replace('_cal', '_difference_pct')].abs().mean():.2f}%" for m in models) + "\n",
        "## Sanity checks\n",
        f"- vectorised matrices vs original MatricesProcessor code (same journeys): max |dA| = "
        f"{sanity['builder_vs_matrices_processor_A']:.1e}, max |dB| = {sanity['builder_vs_matrices_processor_B']:.1e}",
        f"- rebuilt vs saved data/output matrices: max |dA| = {sanity['vs_saved_A']:.3e}, max |dB| = {sanity['vs_saved_B']:.3e}; "
        f"active pairs {sanity['active_pairs_rebuilt']:,} rebuilt vs {sanity['active_pairs_saved']:,} saved",
        f"- PYTHONHASHSEED = {sanity['python_hash_seed']}. {sanity['note']}\n",
    ]
    path.write_text("\n".join(parts))
    print(f"Saved {path}")


def main(split_unit: str, val_share: float, seed: int, model3: str, model4: str, out_name: str = "cdr_application") -> None:
    out = results_dir(out_name)
    print("Loading CDR data and identifying journeys (DataProcessor)...")
    dp = DataProcessor()
    switch_ids = np.asarray(dp.switch_ids, dtype=np.int64)
    builder = MatrixBuilder(dp.switch_ids)

    ds = dataset_statistics(dp)
    fs = filter_statistics(dp)
    jpi = journeys_per_interval(dp)
    i4 = index4_statistics(switch_ids)
    save_json({"dataset": ds, "filtering": fs, "index4": i4}, out / "cdr_dataset_statistics.json")
    save_csv(jpi, out / "journeys_per_interval.csv")

    C = load_npz(OUTPUT_BASE / "distance_matrices" / DISTANCE_MATRIX_FILENAME, switch_ids)
    a, b = np.unravel_index(np.argmax(C), C.shape)
    coords = {s.switch_id: s.adjusted_coordinates() for s in dp.stations}
    d_max_km = geodesic(coords[int(switch_ids[a])], coords[int(switch_ids[b])]).kilometers
    C_km = C * d_max_km  # C is min-max normalised with min 0 -> exact rescaling
    D = {mode: load_npz(OUTPUT_BASE / "index4_matrices" / fn, switch_ids) for mode, fn in INDEX4_MATRIX_FILENAMES.items()}
    models = {"3": ANFISRegressor.load(MODELS_DIR / model3), "4": ANFISRegressor.load(MODELS_DIR / model4)}

    full = builder.interval_set(dp.by_interval)

    # (1) vectorised builder == original MatricesProcessor code on the same journeys (must be exactly 0)
    mp = MatricesProcessor.__new__(MatricesProcessor)
    mp.data_processor = dp
    sanity = {"builder_vs_matrices_processor_A": 0.0, "builder_vs_matrices_processor_B": 0.0}
    for t in (1, 7):  # two small intervals; the original code loops over all n^2 pairs in Python
        js = dp.by_interval.get(t, [])
        rA, rB = builder.raw(js)
        sanity["builder_vs_matrices_processor_A"] = max(sanity["builder_vs_matrices_processor_A"], float(np.abs(
            mp.compute_single_journey_count_matrix_from_journeys(js) - rA).max()))
        sanity["builder_vs_matrices_processor_B"] = max(sanity["builder_vs_matrices_processor_B"], float(np.abs(
            mp.compute_single_time_matrix_from_journeys(js) - rB).max()))
    # (2) rebuilt full-set matrices vs the saved data/output matrices (informational, see note)
    sanity["vs_saved_A"], sanity["vs_saved_B"] = 0.0, 0.0
    sanity["active_pairs_saved"], sanity["active_pairs_rebuilt"] = 0, 0
    for t in range(NUM_INTERVALS):
        sA = load_npz(OUTPUT_BASE / "journey_counts_matrices" / interval_journey_counts_matrix_filename(t), switch_ids)
        sB = load_npz(OUTPUT_BASE / "time_matrices" / interval_time_matrix_filename(t), switch_ids)
        sanity["vs_saved_A"] = max(sanity["vs_saved_A"], float(np.abs(full["A"][t] - sA).max()))
        sanity["vs_saved_B"] = max(sanity["vs_saved_B"], float(np.abs(full["B"][t] - sB).max()))
        sanity["active_pairs_saved"] += int((sA > 0).sum())
        sanity["active_pairs_rebuilt"] += int((full["A_raw"][t] > 0).sum())
    sanity["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    sanity["note"] = (
        "DataProcessor orders each user's records with sorted(set(records), key=datetime). Records of the same user "
        "with the same timestamp (different cells) keep the set iteration order, which depends on PYTHONHASHSEED "
        "(datetime hashes are salted). The identified journeys therefore change slightly between interpreter runs, "
        "so the saved matrices need not match exactly. This script fixes PYTHONHASHSEED for reproducibility."
    )
    print(f"Sanity check: builder vs MatricesProcessor max|dA| = {sanity['builder_vs_matrices_processor_A']:.1e}, "
          f"max|dB| = {sanity['builder_vs_matrices_processor_B']:.1e} (must be 0)")
    print(f"              rebuilt vs saved data/output: max|dA| = {sanity['vs_saved_A']:.2e}, max|dB| = {sanity['vs_saved_B']:.2e}, "
          f"active pairs {sanity['active_pairs_rebuilt']} vs {sanity['active_pairs_saved']} saved (see note in summary JSON)")

    cal_j, val_j = split_journeys(dp.journeys, split_unit, val_share, seed)
    split_info = (f"by {split_unit}, {100 * (1 - val_share):.0f}/{100 * val_share:.0f}, seed {seed}: "
                  f"{len(cal_j):,} calibration / {len(val_j):,} validation journeys; "
                  f"matrices rebuilt and normalised separately per set")
    print(split_info)
    sets = {"full": full, "cal": builder.interval_set(group_by_interval(cal_j)), "val": builder.interval_set(group_by_interval(val_j))}

    rows, top = [], []
    for name, mats in sets.items():
        r, tp = index_for_set(name, mats, C, C_km, D, models, switch_ids)
        rows += r
        top += tp
    long = pd.DataFrame(rows)
    save_csv(long, out / "im_by_interval_long.csv")
    save_csv(pd.DataFrame(top), out / "alpha_top10_pairs_full.csv")

    wide = long.pivot(index="interval", columns="set").loc[INTERVAL_LABELS]
    wide.columns = [f"{c}_{s}" for c, s in wide.columns]
    wide = wide.reset_index()
    for m in [c[: -len("_cal")] for c in wide.columns if c.startswith("IM") and c.endswith("_cal")]:
        wide[f"{m}_difference_pct"] = 100 * (1 - wide[f"{m}_cal"] / wide[f"{m}_val"])
        wide[f"{m}_difference_pp"] = wide[f"{m}_val"] - wide[f"{m}_cal"]
    save_csv(wide, out / "im_by_interval.csv")

    show = ["interval"] + [c for c in wide.columns if c.startswith("IM") and (c.endswith("_full") or c.endswith("_difference_pct"))]
    print("\n" + wide[show].round(2).to_string(index=False))
    write_report(out / "cdr_application_report.md", ds, fs, jpi, i4, wide, sanity,
                 f"{split_info}. Models: {model3} (3 ind.), {model4} (4 ind.)")
    save_json({"models": {"3": model3, "4": model4}, "split": split_info, "sanity_check": sanity, "d_max_km": d_max_km,
               "uk_mob_pkm_full": long[long["set"] == "full"][["interval", "Uk_mob_pkm"]].to_dict("records")},
              out / "cdr_application_summary.json")


if __name__ == "__main__":
    # Journey identification depends on set iteration order (see sanity note), which depends on the hash seed.
    # Re-start the interpreter once with a fixed seed so that every run gives the same journeys.
    if os.environ.get("PYTHONHASHSEED") is None:
        os.execve(sys.executable, [sys.executable, "-m", "scripts.q1.cdr_application", *sys.argv[1:]],
                  {**os.environ, "PYTHONHASHSEED": "0"})
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-unit", choices=["user", "journey"], default="user")
    p.add_argument("--val-share", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model3", default="3_gaussian.pkl")
    p.add_argument("--model4", default="4_gaussian.pkl")
    p.add_argument("--out", default="cdr_application", help="results subfolder in scripts/results/q1/")
    a = p.parse_args()
    main(a.split_unit, a.val_share, a.seed, a.model3, a.model4, a.out)
