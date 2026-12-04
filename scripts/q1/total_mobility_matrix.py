"""Q1 - Total-mobility matrix (trips x distance, pkm) summed over the day, as in the
reference paper's Figures 16-17 and Table 7.

Procedure (same as the paper):
    1. A_t(i, j) = raw number of journeys from cell i to cell j in interval t (t = 0..7)
    2. C(i, j)   = distance between the cells in km
    3. Uk_t(i, j) = A_t(i, j) * C(i, j)                    [passenger-km, pkm]
    4. U(i, j)   = sum over the 8 intervals of Uk_t(i, j)  -> one N x N matrix for the day
    5. Uk_mob_t  = sum over all pairs of Uk_t              -> Table 7 (total mobility per interval)
    6. Figure 16: the first 40 rows / columns of U with their values, coloured red (smallest)
       -> white (50th percentile) -> green (largest) over all non-zero pairs (Excel's
       red-white-green colour scale); empty cells = no journeys
       Figure 17: the whole matrix U with the same colour scale

Raw matrices: data/output only holds min-max normalised matrices. They are inverted exactly:
    * journey counts were normalised with the global min (0) and max over the 8 intervals,
      so A_raw = A_norm / s with s = the smallest non-zero normalised value (= 1 journey);
      the script checks that every recovered count is an integer
    * the distance matrix was normalised with min 0 and its own max, so
      C_km = C_norm * d_max with d_max = geodesic distance of the arg-max pair
      (azimuth-adjusted positions, as MatricesProcessor.compute_distance_matrix)
    The recovered raw matrices are saved next to the normalised ones:
      data/output/journey_counts_matrices_raw/interval_<t>_journey_counts_raw.npz
      data/output/distance_matrices/distance_matrix_km.npz

Run from the project root:
    uv run python -m scripts.q1.total_mobility_matrix                  # cells, first 40 x 40
    uv run python -m scripts.q1.total_mobility_matrix --by tower       # 236 tower locations
    uv run python -m scripts.q1.total_mobility_matrix --start 100 --size 40 --decimal-comma
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geopy.distance import geodesic
from matplotlib.colors import LinearSegmentedColormap

from scripts.q1.common import results_dir, save_csv, save_json
from src.engine.matrices_processor import (
    DISTANCE_MATRIX_FILENAME,
    OUTPUT_BASE,
    MatricesProcessor,
    interval_journey_counts_matrix_filename,
)
from src.engine.mobility_index import INTERVAL_LABELS, NUM_INTERVALS
from src.interfaces import Station

STATIONS_CSV = OUTPUT_BASE / "stations.csv"
RAW_COUNTS_DIR = OUTPUT_BASE / "journey_counts_matrices_raw"
DIST_KM_PATH = OUTPUT_BASE / "distance_matrices" / "distance_matrix_km.npz"

# Excel "Red - White - Green" colour scale (min / 50th percentile / max)
RED, WHITE, GREEN = "#F8696B", "#FCFCFF", "#63BE7B"
INK, MUTED = "#1a1a19", "#6b6b65"


# --------------------------------------------------------------------------- raw matrices
def load_stations() -> dict[int, Station]:
    df = pd.read_csv(STATIONS_CSV)
    az = pd.to_numeric(df["azimuth"], errors="coerce")  # INDOOR / OMNI -> no azimuth shift
    return {
        int(r.switch_id): Station(int(r.switch_id), float(r.latitude), float(r.longitude),
                                  None if math.isnan(a) else int(a), int(r.altitude))
        for r, a in zip(df.itertuples(), az)
    }


def save_npz(path, values, switch_ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, values=np.asarray(values, dtype=np.float64),
                        switch_ids=np.asarray(switch_ids, dtype=np.int64))
    print(f"Saved {path}")


def raw_journey_counts() -> tuple[list[np.ndarray], np.ndarray, dict]:
    norm, ids = [], None
    for t in range(NUM_INTERVALS):
        v, sid = MatricesProcessor.load_matrix_npz(
            OUTPUT_BASE / "journey_counts_matrices" / interval_journey_counts_matrix_filename(t))
        if ids is not None and not np.array_equal(ids, sid):
            raise ValueError("journey-count matrices use different station orders")
        norm.append(v)
        ids = sid
    if min(m.min() for m in norm) != 0.0:
        raise ValueError("expected a global minimum of 0 (empty pairs / diagonal)")
    s = min(m[m > 0].min() for m in norm if (m > 0).any())
    raw = [m / s for m in norm]
    err = max(float(np.abs(r - np.rint(r)).max()) for r in raw)
    if err > 1e-6:
        raise ValueError(f"recovered counts are not integers (max deviation {err:.2e}); rebuild the "
                         "matrices with MatricesProcessor.compute_journey_count_matrices instead")
    raw = [np.rint(r) for r in raw]
    for t, r in enumerate(raw):
        save_npz(RAW_COUNTS_DIR / f"interval_{t}_journey_counts_raw.npz", r, ids)
    info = {"max_journeys_per_pair_interval": int(round(1 / s)), "integer_check_max_dev": err,
            "journeys_per_interval": [int(r.sum()) for r in raw]}
    return raw, ids, info


def distance_km(ids: np.ndarray, stations: dict[int, Station]) -> tuple[np.ndarray, dict]:
    C, sid = MatricesProcessor.load_matrix_npz(OUTPUT_BASE / "distance_matrices" / DISTANCE_MATRIX_FILENAME)
    if not np.array_equal(sid, ids):
        raise ValueError("distance matrix uses a different station order")
    a, b = np.unravel_index(np.argmax(C), C.shape)
    pos = lambda k: stations[int(ids[k])].adjusted_coordinates()  # noqa: E731
    d_max = geodesic(pos(a), pos(b)).kilometers
    C_km = C * d_max
    # spot check: a few random pairs must match a direct geodesic computation
    rng = np.random.default_rng(0)
    check = []
    for i, j in rng.integers(0, len(ids), size=(20, 2)):
        if i != j:
            check.append(abs(C_km[i, j] - geodesic(pos(i), pos(j)).kilometers))
    dev = max(check)
    if dev > 1e-6:
        raise ValueError(f"distance rescaling check failed (max deviation {dev:.2e} km)")
    save_npz(DIST_KM_PATH, C_km, ids)
    return C_km, {"d_max_km": d_max, "spot_check_max_dev_km": dev}


# --------------------------------------------------------------------------- aggregation
def to_towers(M: np.ndarray, ids: np.ndarray, stations: dict[int, Station]) -> tuple[np.ndarray, list[str]]:
    """Sum cells that sit on the same tower (same lat/lon); diagonal (same tower) set to 0."""
    keys = [(stations[int(s)].latitude, stations[int(s)].longitude) for s in ids]
    towers = list(dict.fromkeys(keys))  # tower order = first appearance in switch_id order
    k = {t: n for n, t in enumerate(towers)}
    idx = np.array([k[t] for t in keys])
    P = np.zeros((len(towers), len(ids)))
    P[idx, np.arange(len(ids))] = 1.0
    T = P @ M @ P.T
    np.fill_diagonal(T, 0.0)
    return T, [f"{la:.5f},{lo:.5f}" for la, lo in towers]


# --------------------------------------------------------------------------- figures
def colour_fn(values: np.ndarray):
    """Excel 3-colour scale: min -> red, 50th percentile -> white, max -> green."""
    lo, mid, hi = np.min(values), np.percentile(values, 50), np.max(values)
    cmap = LinearSegmentedColormap.from_list("rwg", [RED, WHITE, GREEN])

    def f(v):
        v = np.asarray(v, dtype=float)
        pos = np.where(v <= mid, 0.5 * (v - lo) / max(mid - lo, 1e-12),
                       0.5 + 0.5 * (v - mid) / max(hi - mid, 1e-12))
        return cmap(np.clip(pos, 0, 1))

    return f, (lo, mid, hi)


def fmt_value(v: float, comma: bool) -> str:
    s = f"{v:.1f}" if v < 10 else f"{v:.0f}"  # 2.7 / 23 / 259, as in the paper
    return s.replace(".", ",") if comma else s


def figure_segment(U, start, size, colour, labels, comma, title, out_stem) -> float:
    S = U[start:start + size, start:start + size]
    n = S.shape[0]
    fig, ax = plt.subplots(figsize=(0.33 * n + 1.2, 0.27 * n + 1.2))
    rgba = np.ones((n, n, 4))
    nz = S > 0
    rgba[nz] = colour(S[nz])
    ax.imshow(rgba, interpolation="nearest", aspect="auto")
    for i, j in zip(*np.nonzero(nz)):
        ax.text(j, i, fmt_value(S[i, j], comma), ha="center", va="center", fontsize=5.6, color=INK)
    ticks = np.arange(n)
    ax.set_xticks(ticks, labels[start:start + n], fontsize=6.2)
    ax.set_yticks(ticks, labels[start:start + n], fontsize=6.2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(ticks - 0.5, minor=True)
    ax.set_yticks(ticks - 0.5, minor=True)
    ax.grid(which="minor", color="#ececea", lw=0.4)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Destination", fontsize=8, color=MUTED, labelpad=4)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Origin", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.04)
    fig.suptitle(title, fontsize=9.5, fontweight="bold", y=0.01, va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {out_stem}.{ext}")
    plt.close(fig)
    return float(nz.mean())


def figure_full(U, colour, title, out_stem) -> None:
    n = U.shape[0]
    rgba = np.ones((n, n, 4))
    nz = U > 0
    rgba[nz] = colour(U[nz])
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(rgba, interpolation="nearest")
    ax.set_xlabel("Destination (matrix index)", fontsize=8.5)
    ax.set_ylabel("Origin (matrix index)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {out_stem}.{ext}")
    plt.close(fig)


def colour_key(scale, out_stem) -> None:
    lo, mid, hi = scale
    fig, ax = plt.subplots(figsize=(4.2, 0.55))
    ax.imshow(LinearSegmentedColormap.from_list("rwg", [RED, WHITE, GREEN])(np.linspace(0, 1, 256))[None],
              aspect="auto", extent=(0, 1, 0, 1))
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1], [f"{lo:.2g}\n(min)", f"{mid:.3g}\n(median)", f"{hi:.4g}\n(max)"], fontsize=7)
    ax.set_title("pkm per pair (sum over 8 intervals)", fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(by: str, start: int, size: int, comma: bool) -> None:
    out = results_dir("total_mobility")
    stations = load_stations()
    A, ids, a_info = raw_journey_counts()
    C_km, c_info = distance_km(ids, stations)

    Uk = [a * C_km for a in A]  # pkm per pair, per interval
    U = np.sum(Uk, axis=0)  # pkm per pair, whole day
    save_npz(OUTPUT_BASE / "total_mobility" / "total_mobility_day_pkm.npz", U, ids)

    table7 = pd.DataFrame({
        "interval": INTERVAL_LABELS,
        "journeys": [int(a.sum()) for a in A],
        "active_pairs": [int((a > 0).sum()) for a in A],
        "Uk_mob_pkm": [float(u.sum()) for u in Uk],
    })
    save_csv(table7, out / "table7_total_mobility_per_interval.csv")
    print("\n" + table7.round(1).to_string(index=False))

    if by == "tower":
        M, labels = to_towers(U, ids, stations)
        tick_labels = [str(k + 1) for k in range(len(labels))]
        pd.DataFrame({"tower": tick_labels, "lat_lon": labels}).to_csv(out / "tower_index.csv", index=False)
        unit = "tower locations"
    else:
        M, tick_labels, unit = U, [str(int(s)) for s in ids], "cells (switch_id)"

    colour, scale = colour_fn(M[M > 0])
    suffix = f"{by}_{start}_{start + size}"
    fill = figure_segment(
        M, start, size, colour, tick_labels, comma,
        f"Total mobility (pkm) per origin-destination pair, sum of intervals O1-O8 — "
        f"{unit} {start + 1}-{min(start + size, len(M))}",
        out / f"fig16_total_mobility_segment_{suffix}")
    figure_full(M, colour, f"Total mobility per pair, sum of O1-O8 ({len(M)} x {len(M)} {unit})",
                out / f"fig17_total_mobility_full_{by}")
    colour_key(scale, out / f"colour_key_{by}")

    summary = {
        "level": by, "matrix_size": int(len(M)), "segment": [start, start + size],
        "segment_non_empty_share": fill, "non_empty_pairs": int((M > 0).sum()),
        "colour_scale_pkm": {"min": scale[0], "median": scale[1], "max": scale[2]},
        "total_day_pkm": float(U.sum()), **a_info, **c_info,
    }
    save_json(summary, out / f"summary_{by}.json")
    print(f"\nSegment {start + 1}-{start + size}: {100 * fill:.1f}% of cells non-empty "
          f"(use --start to show a busier block, or --by tower)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--by", choices=["cell", "tower"], default="cell",
                   help="cell = matrix as used by the model (default); tower = cells on one tower summed")
    p.add_argument("--start", type=int, default=0, help="first row/column of the segment (0-based)")
    p.add_argument("--size", type=int, default=40)
    p.add_argument("--decimal-comma", action="store_true", help="write 2,7 instead of 2.7 (as in the paper)")
    a = p.parse_args()
    main(a.by, a.start, a.size, a.decimal_comma)
