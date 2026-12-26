import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..interfaces import Station

BASE_PATH = Path(__file__).parents[2] / "data" / "index4"
OUTPUT_BASE = Path(__file__).parents[2] / "data" / "output"
INDEX4_PATH = OUTPUT_BASE / "index4" / "index4_array.npz"
INDEX4_MATRICES_DIR = OUTPUT_BASE / "index4_matrices"
INDEX4_DEST_MATRIX_PATH = INDEX4_MATRICES_DIR / "index4_dest_matrix.npz"
INDEX4_MEAN_MATRIX_PATH = INDEX4_MATRICES_DIR / "index4_mean_matrix.npz"

RADIUS_KM = 1.5
_EARTH_RADIUS_KM = 6371.0


def _load_config() -> dict:
    with open(BASE_PATH / "config.json", "r") as f:
        return json.load(f)


def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance (km); broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


# Indicator D as defined in the paper (Section 4.7, Table 1):
#     D_i = alpha_i * G_i + H_i
#     G_i = sum_j wG_j * delta_ij          delta_ij = 1 if n_ij >= 1, else 0   (diversity)
#     H_i = sum_j beta_j * wH_j * min(n_ij, c_j)                             (abundance)
# n_ij = amenities of subgroup j within RADIUS_KM of location i. alpha_i = 1.5 up to 1 km from the
# city centre, 2.5 at the maximum distance from the centre, linear in between. The resulting values
# are min-max normalised to [0, 1].
#
# ASSUMPTION (not stated in the paper): the city centre is Trg nezavisnosti (Independence Square),
# Podgorica; the maximum distance is the largest centre distance over all cells.
CITY_CENTRE = (42.4410, 19.2627)
ALPHA_MIN, ALPHA_MAX = 1.5, 2.5
ALPHA_INNER_KM = 1.0


def indicator_d_value(counts: dict[str, int], weights: dict[str, dict], alpha: float) -> tuple[float, float, float]:
    """(G, H, D) for one location: ``counts`` = subgroup -> n, ``weights`` = subgroup -> {wG, wH, beta, c_cap}."""
    G = sum(weights[j]["wG"] * (1 if n >= 1 else 0) for j, n in counts.items())
    H = sum(weights[j]["beta"] * weights[j]["wH"] * min(n, weights[j]["c_cap"]) for j, n in counts.items())
    return G, H, alpha * G + H


def alpha_by_distance(dist_km: np.ndarray) -> np.ndarray:
    """alpha = 1.5 up to 1 km from the centre, 2.5 at the maximum distance, linear in between."""
    dist_km = np.asarray(dist_km, dtype=np.float64)
    d_max = float(dist_km.max())
    if d_max <= ALPHA_INNER_KM:
        return np.full_like(dist_km, ALPHA_MIN)
    frac = np.clip((dist_km - ALPHA_INNER_KM) / (d_max - ALPHA_INNER_KM), 0.0, 1.0)
    return ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * frac


def indicator_d_components(stations: list[Station], radius_km: float = RADIUS_KM) -> dict[str, np.ndarray]:
    """Raw components per station: counts per subgroup, G, H, alpha, distance to centre, D (unnormalised)."""
    config = _load_config()
    coords = np.array([s.adjusted_coordinates() for s in stations])  # (n, 2)
    dist_centre = _haversine_km(coords[:, 0], coords[:, 1], CITY_CENTRE[0], CITY_CENTRE[1])
    alpha = alpha_by_distance(dist_centre)
    G = np.zeros(len(stations))
    H = np.zeros(len(stations))
    counts = {}

    for group, subgroups in config.items():
        for subgroup, subgroup_config in subgroups.items():
            w = subgroup_config["weights"]
            path = BASE_PATH / f"{group}__{subgroup}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing amenity file {path.name}")
            amen = pd.read_csv(path)[["lat", "lon"]].dropna().to_numpy()
            if len(amen) == 0:
                num = np.zeros(len(stations), dtype=int)
            else:
                d = _haversine_km(
                    coords[:, None, 0], coords[:, None, 1], amen[None, :, 0], amen[None, :, 1]
                )
                num = (d <= radius_km).sum(axis=1)
            counts[subgroup] = num
            G += w["wG"] * (num >= 1)
            H += w["beta"] * w["wH"] * np.minimum(num, w["c_cap"])

    return {"counts": counts, "G": G, "H": H, "alpha": alpha, "dist_centre_km": dist_centre,
            "D_raw": alpha * G + H}


def station_accessibility_scores(
    stations: list[Station], radius_km: float = RADIUS_KM
) -> np.ndarray:
    """Indicator D (amenity accessibility) per station, as in the paper, normalised to [0, 1].

    D = alpha * G + H with G = sum wG * delta (subgroup present within ``radius_km`` of the
    station's azimuth-adjusted position) and H = sum beta * wH * min(n, c_cap); alpha depends on
    the distance from the city centre (see ``alpha_by_distance``). Min-max normalised.
    """
    scores = indicator_d_components(stations, radius_km)["D_raw"]
    lo, hi = scores.min(), scores.max()
    if hi != lo:
        scores = (scores - lo) / (hi - lo)
    return scores


def save_index4(scores: np.ndarray, switch_ids: list[int] | np.ndarray) -> None:
    """Save the per-station scores and the two station-pair matrices.

    Pair matrices use the same .npz format as the other indicator matrices
    (``values``, ``switch_ids``), with entry (i, j) for origin i, destination j:
      * index4_dest_matrix.npz: D[j]               (accessibility of the destination)
      * index4_mean_matrix.npz: (D[i] + D[j]) / 2  (mean of origin and destination)
    """
    scores = np.asarray(scores, dtype=np.float64)
    switch_ids = np.asarray(switch_ids, dtype=np.int64)

    os.makedirs(INDEX4_PATH.parent, exist_ok=True)
    np.savez_compressed(INDEX4_PATH, scores=scores, switch_ids=switch_ids)
    print(f"Saved index4 array to {INDEX4_PATH}")

    os.makedirs(INDEX4_MATRICES_DIR, exist_ok=True)
    n = len(scores)
    matrices = {
        INDEX4_DEST_MATRIX_PATH: np.broadcast_to(scores[None, :], (n, n)),
        INDEX4_MEAN_MATRIX_PATH: (scores[:, None] + scores[None, :]) / 2,
    }
    for path, values in matrices.items():
        values = np.array(values, dtype=np.float64)
        np.fill_diagonal(values, 0.0)  # no journeys within a station, as in the other matrices
        np.savez_compressed(path, values=values, switch_ids=switch_ids)
        print(f"Saved index4 matrix to {path}")


def compute_and_save_index4(azimuth_offset_km: float = 0.0):
    """Compute Index-4 for all CDR stations (ordered by switch_id) and save the
    per-station array plus the destination and mean pair matrices."""
    from ..engine.data_processor import DataProcessor

    print("Computing index...")
    data_processor = DataProcessor()
    scores = station_accessibility_scores(data_processor.stations)
    save_index4(scores, data_processor.switch_ids)


if __name__ == "__main__":
    compute_and_save_index4()
