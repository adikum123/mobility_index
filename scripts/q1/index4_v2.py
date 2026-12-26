"""Q1 - recompute indicator D (Index-4) exactly as defined in the paper (Section 4.7, Table 1).

Checks before saving:
    * the worked example of Section 4.7.7 (2 banks, 3 kindergartens): D = 19.04 / 15.04 / 27.04
      for alpha = 1 / 0.5 / 2
    * every weight in data/index4/config.json equals Table 1 of the paper (parsed from the docx)
    * the station order equals the order of the saved CDR matrices

Then saves data/output/index4/index4_array.npz and the dest/mean pair matrices (src.index4.save_index4)
and writes scripts/results/q1/index4_v2/{summary.json, cells.csv}. The previous (17-subgroup) outputs
are kept in data/output/_backup_index4_v1_17subgroups/.

Run from the project root:  uv run python -m scripts.q1.index4_v2
"""

from __future__ import annotations

import json
import math
import re
import zipfile

import numpy as np
import pandas as pd

from scripts.q1.common import PROJECT_ROOT, results_dir, save_json
from src.engine.matrices_processor import OUTPUT_BASE, MatricesProcessor, interval_journey_counts_matrix_filename
from src.index4.compute_index import (
    BASE_PATH,
    CITY_CENTRE,
    RADIUS_KM,
    _load_config,
    indicator_d_components,
    indicator_d_value,
    save_index4,
)
from src.interfaces import Station

PAPER = PROJECT_ROOT / "docs" / "Q1.docx"
BACKUP = OUTPUT_BASE / "_backup_index4_v1_17subgroups" / "index4" / "index4_array.npz"


def paper_table1() -> list[tuple[str, str, float, float, float, int]]:
    """Rows of Table 1 (group, subgroup, wG, wH, beta, c) read from the paper docx."""
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    from xml.etree import ElementTree as ET

    root = ET.fromstring(zipfile.ZipFile(PAPER).read("word/document.xml"))
    for tbl in root.iter(W + "tbl"):
        rows = [["".join(t.text or "" for t in tc.iter(W + "t")).strip() for tc in tr.findall(W + "tc")]
                for tr in tbl.iter(W + "tr")]
        if rows and rows[0][:2] == ["Group", "Subgroup"]:
            return [(g, s, float(a), float(b), float(c), int(d)) for g, s, a, b, c, d in rows[1:]]
    raise ValueError("Table 1 not found in the paper")


def check_example() -> dict:
    w = {"bank": {"wG": 3.0, "wH": 1.8, "beta": 0.90, "c_cap": 3},
         "kind": {"wG": 5.0, "wH": 3.0, "beta": 1.30, "c_cap": 2}}
    out = {}
    for alpha, expected in ((1.0, 19.04), (0.5, 15.04), (2.0, 27.04)):
        G, H, D = indicator_d_value({"bank": 2, "kind": 3}, w, alpha)
        assert math.isclose(D, expected, abs_tol=1e-9), (alpha, D, expected)
        out[f"alpha_{alpha}"] = {"G": G, "H": H, "D": round(D, 6)}
    print(f"Section 4.7.7 example OK: {out}")
    return out


def check_weights() -> pd.DataFrame:
    config = _load_config()
    flat = {(sub): (cfg["paper_label"], cfg["weights"]) for subs in config.values() for sub, cfg in subs.items()}
    rows = []
    for g, s, wG, wH, b, c in paper_table1():
        match = [k for k, (label, _) in flat.items() if label == f"{g} / {s}"]
        assert len(match) == 1, (g, s, match)
        w = flat[match[0]][1]
        ok = (w["wG"], w["wH"], w["beta"], w["c_cap"]) == (wG, wH, b, c)
        rows.append({"paper_group": g, "paper_subgroup": s, "csv_subgroup": match[0], "wG": wG, "wH": wH, "beta": b,
                     "c": c, "config_equals_table1": ok})
    df = pd.DataFrame(rows)
    assert len(df) == 27 and df["config_equals_table1"].all() and len(flat) == 27, "config differs from Table 1"
    print(df.to_string(index=False))
    print("All 27 weights equal Table 1; config has exactly the 27 Table-1 subgroups.")
    return df


def load_stations_in_order() -> tuple[list[Station], np.ndarray]:
    ids = np.load(BACKUP)["switch_ids"]
    _, mat_ids = MatricesProcessor.load_matrix_npz(
        OUTPUT_BASE / "journey_counts_matrices" / interval_journey_counts_matrix_filename(0))
    assert np.array_equal(ids, mat_ids), "station order differs from the saved matrices"
    df = pd.read_csv(OUTPUT_BASE / "stations.csv").set_index("switch_id")
    stations = []
    for sid in ids:
        r = df.loc[int(sid)]
        az = pd.to_numeric(r["azimuth"], errors="coerce")
        stations.append(Station(int(sid), float(r["latitude"]), float(r["longitude"]),
                                None if math.isnan(az) else int(az), int(r["altitude"])))
    return stations, ids


def describe(v: np.ndarray) -> dict:
    return {"min": float(v.min()), "median": float(np.median(v)), "mean": float(v.mean()), "max": float(v.max()),
            "share_below_0.33": float((v < 0.33).mean()), "share_above_0.66": float((v > 0.66).mean())}


def main() -> None:
    out = results_dir("index4_v2")
    example = check_example()
    weights = check_weights()
    stations, ids = load_stations_in_order()

    comp = indicator_d_components(stations)
    raw = comp["D_raw"]
    D = (raw - raw.min()) / (raw.max() - raw.min())
    save_index4(D, ids)

    old = np.load(BACKUP)["scores"]
    config = _load_config()
    total = {sub: len(pd.read_csv(BASE_PATH / f"{g}__{sub}.csv")[["lat", "lon"]].dropna())
             for g, subs in config.items() for sub in subs}
    n_within = sum(comp["counts"].values())
    cells = pd.DataFrame({"switch_id": ids, "dist_centre_km": comp["dist_centre_km"], "alpha": comp["alpha"],
                          "G": comp["G"], "H": comp["H"], "D_raw": raw, "D": D, "D_old_17subgroups": old,
                          "n_amenities_within_1_5km": n_within}
                         | {f"n_{k}": v for k, v in comp["counts"].items()})
    cells.to_csv(out / "cells.csv", index=False)
    weights.to_csv(out / "table1_weight_check.csv", index=False)

    k346 = int(np.where(ids == 346)[0][0])
    summary = {
        "formula": "D = alpha*G + H; G = sum wG*delta; H = sum beta*wH*min(n, c); min-max normalised",
        "city_centre_assumption": {"name": "Trg nezavisnosti (Independence Square), Podgorica",
                                   "lat": CITY_CENTRE[0], "lon": CITY_CENTRE[1]},
        "alpha_rule": "1.5 up to 1 km from the centre, 2.5 at the max centre distance over all cells, linear",
        "max_centre_distance_km": float(comp["dist_centre_km"].max()),
        "radius_km": RADIUS_KM,
        "section_4_7_7_example": example,
        "n_groups": len(config), "n_subgroups": len(total),
        "amenities_total": int(sum(total.values())), "amenities_per_subgroup": total,
        "D_raw_range": [float(raw.min()), float(raw.max())],
        "D_new": describe(D), "D_old_17subgroups": describe(old),
        "corr_old_new": float(np.corrcoef(old, D)[0, 1]),
        "spearman_old_new": float(pd.Series(old).corr(pd.Series(D), method="spearman")),
        "cell_346": {"D": float(D[k346]), "D_old": float(old[k346]), "D_raw": float(raw[k346]),
                     "G": float(comp["G"][k346]), "H": float(comp["H"][k346]), "alpha": float(comp["alpha"][k346]),
                     "dist_centre_km": float(comp["dist_centre_km"][k346]),
                     "amenities_within_1_5km": int(n_within[k346]),
                     "per_subgroup": {k: int(v[k346]) for k, v in comp["counts"].items()}},
    }
    save_json(summary, out / "summary.json")
    print(json.dumps({k: summary[k] for k in ("amenities_total", "D_new", "D_old_17subgroups", "corr_old_new",
                                              "max_centre_distance_km")}, indent=1))
    print("cell 346:", json.dumps(summary["cell_346"], indent=1))


if __name__ == "__main__":
    main()
