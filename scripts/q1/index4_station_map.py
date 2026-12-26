"""Q1 - Index-4 accessibility around one cell, drawn on a street map of Podgorica.

For the chosen cell (switch_id) the figure shows the 1.5 km (~15 min walk) circle
around the cell's azimuth-adjusted position (the same position compute_index.py
uses), with:
    (a) a map: OSM streets / water / parks as the base layer, the amenity-density
        heatmap inside the circle, and every amenity counted by Index-4, marked by group
    (b) the number of amenities per subgroup inside the circle

The street base layer is downloaded from OpenStreetMap with osmnx (cached by osmnx
in ./cache). Amenities, weights and the radius come from data/index4 exactly as in
src/index4/compute_index.py, so the score D in the title is the Index-4 score.

Run from the project root:
    uv run python -m scripts.q1.index4_station_map                 # cell 346 (default)
    uv run python -m scripts.q1.index4_station_map --switch-id 26538
    uv run python -m scripts.q1.index4_station_map --rank-only     # list well-balanced cells

Default cell 346: high score (D = 0.96, 250 amenities) and the most even spread of
amenities around the centre (centroid of amenities 81 m from the centre; every
45-degree sector holds at least 20 amenities).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon as MplPolygon

from scripts.q1.common import results_dir
from src.index4.compute_index import BASE_PATH, RADIUS_KM, _haversine_km, station_accessibility_scores
from src.interfaces import Station

STATIONS_CSV = BASE_PATH.parent / "output" / "stations.csv"
VIEW_KM = 1.9  # half-width of the map window
BW_KM = 0.15  # heatmap kernel bandwidth

# Groups and subgroups of indicator D, named as in Table 1 of the paper (27 subgroups, 6 groups).
GROUPS = {
    "Obrazovanje_i_briga_o_djeci": ("Education & Childcare", "#2a78d6", "o"),
    "Zdravlje_i_socijalna_zastita": ("Health & protection", "#eb6834", "s"),
    "Administracija_i_javne_sluzbe": ("Administration & public services", "#1baf7a", "D"),
    "Trgovina_i_usluge": ("Retail & Services", "#cc79a7", "P"),
    "Rekreacija_i_kultura": ("Recreation & Culture", "#8c564b", "v"),
    "Mobilnost_i_povezanost": ("Mobility & Connectivity", "#eda100", "^"),
}
SUBGROUP_LABELS = {
    "Vrtici_i_jaslice": "Kindergartens / nurseries", "Osnovne_skole": "Primary schools",
    "Srednje_skole": "Secondary schools", "Biblioteke": "Libraries",
    "Bolnice": "Hospitals", "Domovi_zdravlja_i_ambulante": "Health centers / clinics", "Apoteke": "Pharmacies",
    "Centri_za_socijalni_rad": "Social work centers", "Poliklinike": "Polyclinics",
    "Posta": "Post offices", "Opstina_i_gradske_sluzbe": "Municipality / city services",
    "Banke_i_bankomati": "Banks / ATMs", "Policija_i_vatrogasci": "Police / fire service",
    "Trzni_centri": "Shopping centers", "Pekare_mesare_i_pijace": "Bakeries, butchers, markets",
    "Vece_trgovine": "Larger stores", "Drogerije": "Drugstores", "Servisi": "Services",
    "Ugostiteljski_objekti": "Hospitality", "Parkovi_i_zelene_povrsine": "Parks and green spaces",
    "Sportski_kompleksi": "Sports complexes", "Sportski_tereni_i_teretane": "Sports fields / gyms",
    "Kulturni_objekti": "Cultural facilities", "Vjerski_objekti": "Religious facilities",
    "Stanice_javnog_prevoza": "Public transport stops", "Biciklisticka_infrastruktura": "Cycling infrastructure",
    "Parking": "Parking areas",
}
# Public Overpass servers, tried in turn; overpass-api.de is often at capacity.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary",
               "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}

INK, INK2, MUTED, SURFACE = "#1a1a19", "#3d3d3a", "#6b6b65", "#fcfcfb"


# --------------------------------------------------------------------------- data
def load_stations() -> list[Station]:
    df = pd.read_csv(STATIONS_CSV)
    az = pd.to_numeric(df["azimuth"], errors="coerce")  # INDOOR / OMNI -> NaN -> no shift
    return [
        Station(int(r.switch_id), float(r.latitude), float(r.longitude),
                None if math.isnan(a) else int(a), int(r.altitude))
        for r, a in zip(df.itertuples(), az)
    ]


def load_amenities() -> pd.DataFrame:
    config = json.loads((BASE_PATH / "config.json").read_text())
    frames = []
    for group, subgroups in config.items():
        for sub in subgroups:
            path = BASE_PATH / f"{group}__{sub}.csv"
            if not path.exists():
                continue
            d = pd.read_csv(path)[["lat", "lon"]].dropna()
            d["group"], d["subgroup"] = group, sub
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def spread_table(stations: list[Station], scores: np.ndarray, amen: pd.DataFrame, min_n: int = 40) -> pd.DataFrame:
    """Per distinct cell position: amenity count and how evenly amenities surround it."""
    rows, seen = [], set()
    la, lo = amen["lat"].to_numpy(), amen["lon"].to_numpy()
    for s, sc in zip(stations, scores):
        lat0, lon0 = s.adjusted_coordinates()
        key = (round(lat0, 6), round(lon0, 6))
        if key in seen:
            continue
        seen.add(key)
        m = _haversine_km(lat0, lon0, la, lo) <= RADIUS_KM
        if m.sum() < min_n:
            continue
        x, y = to_km(la[m], lo[m], lat0, lon0)
        th = np.arctan2(y, x)
        sectors = np.histogram(np.mod(th, 2 * np.pi), bins=8, range=(0, 2 * np.pi))[0]
        rows.append({
            "switch_id": s.switch_id, "D": sc, "n": int(m.sum()),
            "centroid_offset_m": 1000 * float(np.hypot(x.mean(), y.mean())),
            "min_sector": int(sectors.min()), "max_sector": int(sectors.max()),
            "resultant_length": float(np.hypot(np.cos(th).mean(), np.sin(th).mean())),
        })
    df = pd.DataFrame(rows)
    df["balance_score"] = df["n"] * (1 - df["resultant_length"]) * df["min_sector"] / df["max_sector"]
    return df.sort_values("balance_score", ascending=False)


def to_km(lat, lon, lat0, lon0):
    """Local east/north coordinates in km (equirectangular; exact enough at 2 km)."""
    kx = 111.320 * math.cos(math.radians(lat0))
    return (np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * 110.574


# --------------------------------------------------------------------------- base map
def _parts(geom):
    """Yield (kind, lon/lat array) for shapely Points/Lines/Polygons and their multi-parts."""
    t = geom.geom_type
    if t in ("LineString", "LinearRing"):
        yield "line", np.asarray(geom.coords)
    elif t == "Polygon":
        yield "poly", np.asarray(geom.exterior.coords)
    elif t.startswith("Multi") or t == "GeometryCollection":
        for g in geom.geoms:
            yield from _parts(g)


def _overpass(fn, *args, rounds: int = 3, **kwargs):
    """Call an osmnx download function, rotating Overpass servers with exponential backoff.

    A query that simply matches nothing (InsufficientResponseError) is re-raised at once.
    """
    import osmnx as ox

    wait, last = 5, None
    for r in range(rounds):
        for url in OVERPASS_ENDPOINTS:
            ox.settings.overpass_url = url
            # the /status rate-limit check only exists on overpass-api.de
            ox.settings.overpass_rate_limit = url == OVERPASS_ENDPOINTS[0]
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if e.__class__.__name__ == "InsufficientResponseError":
                    raise
                last = e
                print(f"  {url} failed ({e.__class__.__name__}); trying next server")
        if r < rounds - 1:
            print(f"  all servers failed, waiting {wait} s before retrying")
            time.sleep(wait)
            wait *= 2
    raise RuntimeError("Could not reach any Overpass server; try again later or use --no-basemap") from last


def fetch_basemap(lat0: float, lon0: float, dist_m: float) -> dict[str, list[np.ndarray]]:
    """Streets, water and parks around the point from OSM (lon/lat arrays)."""
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.requests_timeout = 90
    layers = {"major": [], "minor": [], "water_poly": [], "water_line": [], "park": []}

    G = _overpass(ox.graph_from_point, (lat0, lon0), dist=dist_m, network_type="all", simplify=True)
    edges = ox.graph_to_gdfs(G, nodes=False)
    for hw, geom in zip(edges["highway"], edges.geometry):
        hws = set(hw) if isinstance(hw, list) else {hw}
        key = "major" if hws & MAJOR_ROADS else "minor"
        layers[key] += [c for k, c in _parts(geom) if k == "line"]

    for tags, poly_key, line_key in (
        ({"natural": "water", "waterway": ["river", "riverbank"]}, "water_poly", "water_line"),
        ({"leisure": ["park", "garden"], "landuse": ["grass", "forest"], "natural": "wood"}, "park", None),
    ):
        try:
            feats = _overpass(ox.features_from_point, (lat0, lon0), tags=tags, dist=dist_m)
        except Exception as e:  # osmnx raises when nothing matches
            print(f"  no OSM features for {tags}: {e.__class__.__name__}")
            continue
        for geom in feats.geometry:
            for k, c in _parts(geom):
                if k == "poly":
                    layers[poly_key].append(c)
                elif k == "line" and line_key:
                    layers[line_key].append(c)
    print("  base map: " + ", ".join(f"{k} {len(v)}" for k, v in layers.items()))
    return layers


def draw_basemap(ax, layers, lat0, lon0) -> None:
    def xy(c):
        x, y = to_km(c[:, 1], c[:, 0], lat0, lon0)
        return np.column_stack([x, y])

    for c in layers["park"]:
        ax.add_patch(MplPolygon(xy(c), closed=True, fc="#e3eedc", ec="none", zorder=0.2))
    for c in layers["water_poly"]:
        ax.add_patch(MplPolygon(xy(c), closed=True, fc="#d3e4f2", ec="none", zorder=0.3))
    for c in layers["water_line"]:
        p = xy(c)
        ax.plot(p[:, 0], p[:, 1], color="#b7d0e6", lw=2.2, solid_capstyle="round", zorder=0.35)
    for c in layers["minor"]:
        p = xy(c)
        ax.plot(p[:, 0], p[:, 1], color="#dcdbd5", lw=0.45, zorder=0.4)
    for c in layers["major"]:
        p = xy(c)
        ax.plot(p[:, 0], p[:, 1], color="#bdbcb5", lw=1.15, solid_capstyle="round", zorder=0.5)


# --------------------------------------------------------------------------- figure
def make_figure(station: Station, score: float, amen: pd.DataFrame, layers, out_stem) -> None:
    lat0, lon0 = station.adjusted_coordinates()
    ax_all, ay_all = to_km(amen["lat"].to_numpy(), amen["lon"].to_numpy(), lat0, lon0)
    amen = amen.assign(x=ax_all, y=ay_all,
                       d=_haversine_km(lat0, lon0, amen["lat"].to_numpy(), amen["lon"].to_numpy()))
    inside = amen[amen["d"] <= RADIUS_KM]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#9a9a93",
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(14.5, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.75], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(SURFACE)
    L = VIEW_KM

    if layers is not None:
        draw_basemap(ax, layers, lat0, lon0)

    # density heatmap, only inside the circle, transparent where density is low
    g = np.linspace(-L, L, 420)
    X, Y = np.meshgrid(g, g)
    Z = np.zeros_like(X)
    for x0, y0 in zip(ax_all, ay_all):
        if abs(x0) < L + 0.6 and abs(y0) < L + 0.6:
            Z += np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * BW_KM ** 2))
    Z /= 2 * np.pi * BW_KM ** 2  # amenities per km^2
    ramp = LinearSegmentedColormap.from_list(
        "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    zmax = np.nanpercentile(Z[np.hypot(X, Y) <= RADIUS_KM], 99.5)
    rgba = ramp(np.clip(Z / zmax, 0, 1))
    rgba[..., 3] = 0.78 * np.clip(Z / zmax, 0, 1) ** 0.75
    rgba[np.hypot(X, Y) > RADIUS_KM, 3] = 0
    ax.imshow(rgba, extent=(-L, L, -L, L), origin="lower", zorder=1, interpolation="bilinear")

    # amenities: outside the circle muted, inside by group
    out = amen[amen["d"] > RADIUS_KM]
    ax.scatter(out["x"], out["y"], s=7, c="#b9b8b0", lw=0, zorder=2)
    for grp, (label, color, marker) in GROUPS.items():
        d = inside[inside["group"] == grp]
        ax.scatter(d["x"], d["y"], s=26, c=color, marker=marker, edgecolors=INK, linewidths=0.45,
                   zorder=4, label=f"{label} ({len(d)})")

    # circle, cell position, tower
    ax.add_patch(Circle((0, 0), RADIUS_KM, fill=False, ls=(0, (5, 3)), lw=1.5, ec=INK, zorder=5))
    tx, ty = to_km(station.latitude, station.longitude, lat0, lon0)
    if abs(tx) + abs(ty) > 1e-6:
        ax.annotate("", xy=(0, 0), xytext=(tx, ty), zorder=6,
                    arrowprops=dict(arrowstyle="->", lw=1.1, color=INK))
    ax.plot(tx, ty, marker="1", ms=13, mew=2.2, color=INK, zorder=7)
    ax.plot(0, 0, marker="*", ms=17, mfc="#ffffff", mec=INK, mew=1.3, zorder=8)

    # scale bar + north arrow, no coordinate ticks (it is a map)
    sb_x, sb_y = L - 0.15 - 0.5, -L + 0.17
    ax.plot([sb_x, sb_x + 0.5], [sb_y, sb_y], color=INK, lw=2.4, solid_capstyle="butt", zorder=9)
    ax.text(sb_x + 0.25, sb_y + 0.06, "500 m", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=9)
    ax.annotate("N", xy=(L - 0.2, L - 0.12), xytext=(L - 0.2, L - 0.48), ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=INK, zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK))
    ax.text(0, -RADIUS_KM - 0.07, f"r = {RADIUS_KM:g} km (≈15 min walk)", ha="center", va="top",
            fontsize=8.5, color=INK2, zorder=9,
            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.8))
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c3c2b7")
    ax.set_title("(a) Amenities and amenity density within 1.5 km", loc="left", fontweight="bold")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False,
                    fontsize=8.8, handletextpad=0.3, columnspacing=1.2)
    for h in leg.legend_handles:
        h.set_sizes([40])

    # density colour key (small, inside the map, top-left)
    cax = ax.inset_axes([0.035, 0.93, 0.28, 0.025])
    cax.imshow(ramp(np.linspace(0, 1, 256))[None, :, :], aspect="auto", extent=(0, zmax, 0, 1))
    cax.set_yticks([])
    cax.tick_params(axis="x", labelsize=7.5, length=2, pad=1)
    cax.set_xlabel("amenities per km²", fontsize=7.5, labelpad=1)
    for sp in cax.spines.values():
        sp.set_visible(False)

    # (b) counts per subgroup
    bx = fig.add_subplot(gs[1])
    config = json.loads((BASE_PATH / "config.json").read_text())
    rows = [(GROUPS[g][1], SUBGROUP_LABELS.get(s, s), int((inside["subgroup"] == s).sum()))
            for g, subs in config.items() for s in subs][::-1]
    yy = np.arange(len(rows))
    bx.barh(yy, [r[2] for r in rows], color=[r[0] for r in rows], height=0.68, edgecolor=SURFACE, lw=1)
    bx.set_yticks(yy, [r[1] for r in rows])
    bx.tick_params(axis="y", length=0)
    for i, r in enumerate(rows):
        bx.text(r[2] + max(0.4, 0.01 * max(x[2] for x in rows)), i, str(r[2]), va="center", fontsize=8.5, color=INK2)
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    bx.xaxis.grid(True, color="#e6e5e0", lw=0.8)
    bx.set_axisbelow(True)
    bx.set_xlabel(f"Amenities within {RADIUS_KM:g} km")
    bx.set_title("(b) Count per subgroup", loc="left", fontweight="bold")

    fig.suptitle(f"Cell {station.switch_id}, Podgorica — accessibility score D = {score:.2f}  ·  "
                 f"{len(inside)} of {len(amen)} amenities within {RADIUS_KM:g} km",
                 x=0.07, ha="left", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.07, -0.015,
             "★ circle centre = cell position (tower shifted 500 m along the antenna azimuth, as in Index-4)   "
             "⅄ tower   grey dots: amenities outside the circle.   Map data © OpenStreetMap contributors.",
             fontsize=8.2, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=250 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {out_stem}.{ext}")
    plt.close(fig)


def main(switch_id: int, rank_only: bool, no_basemap: bool) -> None:
    out = results_dir("index4_map")
    stations = load_stations()
    scores = station_accessibility_scores(stations)
    amen = load_amenities()

    ranking = spread_table(stations, scores, amen)
    ranking.to_csv(out / "cells_by_amenity_balance.csv", index=False)
    print("Most balanced cell positions (amenities evenly around the centre):")
    print(ranking.head(10).round(3).to_string(index=False))
    if rank_only:
        return

    idx = next((i for i, s in enumerate(stations) if s.switch_id == switch_id), None)
    if idx is None:
        raise SystemExit(f"switch_id {switch_id} not in {STATIONS_CSV}")
    station, score = stations[idx], float(scores[idx])
    lat0, lon0 = station.adjusted_coordinates()

    layers = None
    if not no_basemap:
        print("Downloading OSM base map (cached after the first run)...")
        # graph_from_point / features_from_point use a square bbox of half-side dist, so this covers the view
        layers = fetch_basemap(lat0, lon0, dist_m=1000 * VIEW_KM + 150)
    make_figure(station, score, amen, layers, out / f"index4_map_cell{switch_id}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--switch-id", type=int, default=346)
    p.add_argument("--rank-only", action="store_true", help="only print / save the balance ranking")
    p.add_argument("--no-basemap", action="store_true", help="skip the OSM street layer")
    a = p.parse_args()
    main(a.switch_id, a.rank_only, a.no_basemap)
