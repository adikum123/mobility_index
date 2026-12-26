"""Export base-station coordinates and boundary polygons for QGIS / VISUM (Teodora's request).

Outputs (scripts/results/q1/visum_export/):
  cells.csv            one row per cell (switch_id = row/column ID of every OD matrix), raw and
                       azimuth-adjusted coordinates (the adjusted ones are used for the distance
                       matrix C and Index-4), site_id of the tower location.
  sites.csv            one row per tower location (236), with the list of its cells — Voronoi
                       input (cells of one site share coordinates, so Voronoi on cells.csv raw
                       coordinates would contain duplicate points).
  podgorica_city.geojson         OSM admin boundary "Podgorica" (relation 8882104, settlement).
  glavni_grad_podgorica.geojson  OSM admin boundary "Glavni grad Podgorica" (relation 2319360).
  cells_convex_hull.geojson      convex hull of all cell positions (extent of the CDR data).

Run: uv run python -m scripts.q1.export_visum_gis   (needs network for the OSM boundaries)
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from src.interfaces.station import Station

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scripts" / "results" / "q1" / "visum_export"
BOUNDARIES = {
    "podgorica_city": "R8882104",
    "glavni_grad_podgorica": "R2319360",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ROOT / "data" / "output" / "stations.csv")

    az = s["azimuth"].astype(str)
    s["azimuth_type"] = az.where(az.isin(["OMNI", "INDOOR"]), "SECTOR")
    az_num = pd.to_numeric(s["azimuth"], errors="coerce")
    # same convention as DataProcessor: OMNI -> 360, INDOOR -> None
    az_station = [360 if t == "OMNI" else (None if t == "INDOOR" else int(a))
                  for t, a in zip(s["azimuth_type"], az_num)]
    adj = [Station(int(i), la, lo, a, int(al)).adjusted_coordinates()
           for i, la, lo, a, al in zip(s.switch_id, s.latitude, s.longitude, az_station, s.altitude)]
    s["latitude_adj"] = [round(p[0], 6) for p in adj]
    s["longitude_adj"] = [round(p[1], 6) for p in adj]

    site_keys = s.groupby(["latitude", "longitude"], sort=True).ngroup() + 1
    s.insert(1, "site_id", site_keys)

    cells = s[["switch_id", "site_id", "longitude", "latitude", "azimuth", "azimuth_type",
               "longitude_adj", "latitude_adj", "altitude"]].sort_values("switch_id")
    cells.to_csv(OUT / "cells.csv", index=False)

    sites = (s.groupby("site_id")
             .agg(longitude=("longitude", "first"), latitude=("latitude", "first"),
                  n_cells=("switch_id", "size"),
                  switch_ids=("switch_id", lambda x: " ".join(map(str, sorted(x)))))
             .reset_index())
    sites.to_csv(OUT / "sites.csv", index=False)

    pts = gpd.GeoSeries(gpd.points_from_xy(s.longitude, s.latitude), crs=4326)
    hull = gpd.GeoDataFrame({"name": ["CDR cells convex hull"]},
                            geometry=[pts.union_all().convex_hull], crs=4326)
    hull.to_file(OUT / "cells_convex_hull.geojson", driver="GeoJSON")

    import osmnx as ox  # lazy: network needed
    for name, osm_id in BOUNDARIES.items():
        g = ox.geocode_to_gdf(osm_id, by_osmid=True)[["display_name", "osm_id", "geometry"]]
        g.to_file(OUT / f"{name}.geojson", driver="GeoJSON")
        inside = pts.within(g.geometry.iloc[0]).sum()
        area = g.to_crs(32634).area.iloc[0] / 1e6
        print(f"{name}: {area:.1f} km2, cells inside {inside}/{len(s)}")

    print(f"cells {len(cells)}, sites {len(sites)}, "
          f"unique adjusted positions {s[['latitude_adj', 'longitude_adj']].drop_duplicates().shape[0]}")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
