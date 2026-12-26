"""Export un-normalised OD matrices as CSV for Teodora (VISUM), at cell and tower (site) level.

Raw values come from the saved matrices, no DataProcessor run:
  * trips      = data/output/journey_counts_matrices_raw (integer counts, recovered exactly by
                 q1/total_mobility_matrix.py)
  * duration   = B_norm * 3600 s. B was min-max normalised over all 8 intervals with min 0
                 (pairs without trips) and max 3600 s (the 60-min journey filter limit); this is
                 verified below: for every pair trips * duration must be a whole number of seconds.
  * distance   = cell level: data/output/distance_matrices/distance_matrix_km.npz (azimuth-adjusted
                 cell positions, as in the paper); tower level: geodesic distance between the tower
                 coordinates of sites.csv (= the Voronoi generator points).

Tower level aggregates cells by site_id (scripts/results/q1/visum_export/cells.csv): trips are
summed, mean duration is trip-weighted. Trips between two cells of the same tower do not exist
(removed by the 0.5 km filter), so the tower diagonal is empty.

Interval t = 0..7 covers hours 3t..3t+3 (journey assigned by arrival time); "day" = all 8 summed.

Outputs (scripts/results/q1/visum_export/matrices/):
  od_sites_long.csv     interval, from_site, to_site, trips, mean_time_min, distance_km  (trips > 0)
  od_cells_long.csv     interval, from_cell, to_cell, trips, mean_time_min, distance_km  (trips > 0)
  trips_sites_<t>.csv   236 x 236 trip matrix (rows = from_site, columns = to_site), t = 0..7, day
  README.txt            short non-technical description (Montenegrin)

Run: uv run python -m scripts.q1.export_visum_matrices   (needs export_visum_gis.py run first)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from geopy.distance import geodesic

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "output"
GIS = ROOT / "scripts" / "results" / "q1" / "visum_export"
OUT = GIS / "matrices"
T_MAX_S = 3600.0
INTERVALS = list(range(8))


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    return z["values"], z["switch_ids"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(GIS / "cells.csv")
    sites = pd.read_csv(GIS / "sites.csv").sort_values("site_id")

    A, B = {}, {}
    ids_ref = None
    for t in INTERVALS:
        a, ids_a = load(OUTPUT / "journey_counts_matrices_raw" / f"interval_{t}_journey_counts_raw.npz")
        b, ids_b = load(OUTPUT / "time_matrices" / f"interval_{t}_time_matrix.npz")
        ids_ref = ids_a if ids_ref is None else ids_ref
        assert np.array_equal(ids_a, ids_ref) and np.array_equal(ids_b, ids_ref), "switch_id order differs"
        A[t], B[t] = a, b * T_MAX_S
    C, ids_c = load(OUTPUT / "distance_matrices" / "distance_matrix_km.npz")
    assert np.array_equal(ids_c, ids_ref)
    assert np.array_equal(np.sort(cells.switch_id.to_numpy()), ids_ref)

    # sanity checks of the duration recovery
    for t in INTERVALS:
        a, b = A[t], B[t]
        assert ((a > 0) == (b > 0)).all(), f"trips/duration mismatch in interval {t}"
        assert np.abs(a * b - np.rint(a * b)).max() < 1e-6, f"durations not whole seconds in {t}"
        assert (b[a > 0] >= 600 - 1e-9).all() and (b <= T_MAX_S + 1e-9).all()
        assert np.allclose(a, np.rint(a))

    # total seconds per pair (additive) -> aggregation-friendly
    S = {t: np.rint(A[t] * B[t]) for t in INTERVALS}
    A["day"] = sum(A[t] for t in INTERVALS)
    S["day"] = sum(S[t] for t in INTERVALS)
    keys = INTERVALS + ["day"]

    # ---- cell level, long format
    rows = []
    for k in keys:
        i, j = np.nonzero(A[k])
        rows.append(pd.DataFrame({
            "interval": k, "from_cell": ids_ref[i], "to_cell": ids_ref[j],
            "trips": A[k][i, j].astype(int),
            "mean_time_min": np.round(S[k][i, j] / A[k][i, j] / 60, 3),
            "distance_km": np.round(C[i, j], 3)}))
    cell_long = pd.concat(rows, ignore_index=True)
    cell_long.to_csv(OUT / "od_cells_long.csv", index=False)

    # ---- tower level
    site_of = cells.set_index("switch_id").loc[ids_ref, "site_id"].to_numpy()
    site_ids = sites.site_id.to_numpy()
    n = len(site_ids)
    pos = {s: k for k, s in enumerate(site_ids)}
    idx = np.array([pos[s] for s in site_of])

    def to_sites(m: np.ndarray) -> np.ndarray:
        """Sum a cell x cell matrix into site x site (exact, no float matmul)."""
        out = np.zeros((n, n))
        np.add.at(out, (idx[:, None], idx[None, :]), m)
        return out

    coords = list(zip(sites.latitude, sites.longitude))
    D = np.zeros((n, n))
    for p in range(n):
        for q in range(p + 1, n):
            D[p, q] = D[q, p] = geodesic(coords[p], coords[q]).km

    rows = []
    for k in keys:
        As = to_sites(A[k])
        Ss = to_sites(S[k])
        assert np.trace(As) == 0, "intra-tower trips found"
        assert As.sum() == A[k].sum()
        pd.DataFrame(As.astype(int), index=pd.Index(site_ids, name="from_site\\to_site"),
                     columns=site_ids).to_csv(OUT / f"trips_sites_{k}.csv")
        p, q = np.nonzero(As)
        rows.append(pd.DataFrame({
            "interval": k, "from_site": site_ids[p], "to_site": site_ids[q],
            "trips": As[p, q].astype(int),
            "mean_time_min": np.round(Ss[p, q] / As[p, q] / 60, 3),
            "distance_km": np.round(D[p, q], 3)}))
    site_long = pd.concat(rows, ignore_index=True)
    site_long.to_csv(OUT / "od_sites_long.csv", index=False)

    (OUT / "README.txt").write_text(README, encoding="utf-8")

    per_t = cell_long.groupby("interval", sort=False).trips.sum()
    print("trips per interval:", per_t.to_dict())
    print(f"cell pairs (day) {int((A['day'] > 0).sum())}, tower pairs (day) "
          f"{int((site_long.interval == 'day').sum())}")
    print(f"written to {OUT}")


README = """Matrice izvor-odredište (OD) iz CDR podataka - Podgorica, ponedjeljak 1.9.2025.
Vrijednosti NISU normalizovane.

Fajlovi
- od_sites_long.csv : po lokacijama baznih stanica (site_id iz sites.csv = Voronoi zone).
- od_cells_long.csv : isto, ali po ćelijama (switch_id iz cells.csv).
- trips_sites_<interval>.csv : matrica broja putovanja 236 x 236 (red = izvorište, kolona = odredište).

Kolone
- interval : 0 = 00-03h, 1 = 03-06h, 2 = 06-09h, 3 = 09-12h, 4 = 12-15h, 5 = 15-18h,
             6 = 18-21h, 7 = 21-24h (po vremenu dolaska); day = cijeli dan (zbir).
- trips : broj putovanja osoba (korisnika jednog operatera, bez ekspanzije, svi vidovi prevoza).
- mean_time_min : prosječno trajanje putovanja u minutama.
- distance_km : vazdušna udaljenost (kod lokacija između lokacija stanica; kod ćelija između
  tačaka pomjerenih 500 m u smjeru antene).

U fajlovima su samo parovi sa bar jednim putovanjem; parovi kojih nema = 0 putovanja.
Putovanja unutar iste lokacije nisu obuhvaćena. Zadržana su putovanja od 10 do 60 min,
dužine najmanje 0,5 km i brzine najviše 100 km/h.
"""


if __name__ == "__main__":
    main()
