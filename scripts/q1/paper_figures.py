"""Q1 paper - final figures in the Elsevier format (task "Q1 rad - programer", 02.12.2026).

Builds Figure_2.pdf ... Figure_6.pdf in scripts/results/q1/paper_figures/ (plus a PNG preview of
each) from already computed data; nothing is retrained or recomputed:

    Figure_2  Index-4 accessibility around cell 346 (map + count per subgroup)
              data: data/index4, data/output/stations.csv, OSM base map (osmnx cache in ./cache)
    Figure_3  ANFIS architecture, 3 inputs (27 rules)  - drawn from the model structure
    Figure_4  ANFIS architecture, 4 inputs (81 rules)
    Figure_5  LOEO test RMSE per held-out expert, 3 vs 4 indicators
              data: scripts/results/q1/loeo/loeo_rmse_per_expert.csv (from loeo.py)
    Figure_6  total mobility (pkm) per OD pair, cells 1-40, with colour key below
              data: data/output/total_mobility/total_mobility_day_pkm.npz (from total_mobility_matrix.py)

Format (Elsevier artwork guidelines, as requested): vector PDF, TrueType fonts embedded
(pdf.fonttype 42), Times New Roman, 10 pt text at final size (Figure 6 cell values 7 pt),
full width 19 cm, white background, RGB, raster parts (Figure 2 density layer) at 600 dpi.
The figures are saved without bbox_inches="tight", so the PDF is exactly 19 cm wide.

Run from the project root:
    uv run python -m scripts.q1.paper_figures            # all figures
    uv run python -m scripts.q1.paper_figures 3 4 5      # selected figures
    uv run python -m scripts.q1.paper_figures 2 --no-basemap
"""

from __future__ import annotations

import argparse
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon as MplPolygon

from scripts.q1.common import RESULTS_ROOT, results_dir

CM = 1 / 2.54  # inches per cm
WIDTH_CM = 19.0
FONT = "Times New Roman"
TEXT_PT = 10
INK, INK2, MUTED, SURFACE = "#1a1a19", "#3d3d3a", "#6b6b65", "#ffffff"


def elsevier_style() -> None:
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": TEXT_PT,
        "axes.titlesize": TEXT_PT,
        "axes.labelsize": TEXT_PT,
        "xtick.labelsize": TEXT_PT,
        "ytick.labelsize": TEXT_PT,
        "legend.fontsize": TEXT_PT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.fallback": "stix",  # symbols missing in Times New Roman (e.g. the element sign)
        "pdf.fonttype": 42,  # embed TrueType fonts
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#9a9a93",
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
    })


def save(fig, out, name: str) -> None:
    pdf = out / f"{name}.pdf"
    fig.savefig(pdf, dpi=600)  # dpi only affects raster parts (images) inside the vector PDF
    fig.savefig(out / f"{name}_preview.png", dpi=200)
    w, h = fig.get_size_inches() / CM
    print(f"Saved {pdf}  ({w:.1f} x {h:.1f} cm)")
    plt.close(fig)


def axes_cm(fig, left, bottom, width, height):
    """Add axes positioned in cm from the lower-left corner of the figure."""
    W, H = fig.get_size_inches() / CM
    return fig.add_axes((left / W, bottom / H, width / W, height / H))


# =========================================================================== Figure 2
def figure_2(out, switch_id: int = 346, no_basemap: bool = False) -> None:
    from scripts.q1 import index4_station_map as m
    from src.index4.compute_index import BASE_PATH, RADIUS_KM, _haversine_km, station_accessibility_scores

    stations = m.load_stations()
    scores = station_accessibility_scores(stations)
    idx = next(i for i, s in enumerate(stations) if s.switch_id == switch_id)
    station, score = stations[idx], float(scores[idx])
    amen = m.load_amenities()
    lat0, lon0 = station.adjusted_coordinates()
    layers = None if no_basemap else m.fetch_basemap(lat0, lon0, dist_m=1000 * m.VIEW_KM + 150)

    ax_all, ay_all = m.to_km(amen["lat"].to_numpy(), amen["lon"].to_numpy(), lat0, lon0)
    amen = amen.assign(x=ax_all, y=ay_all,
                       d=_haversine_km(lat0, lon0, amen["lat"].to_numpy(), amen["lon"].to_numpy()))
    inside = amen[amen["d"] <= RADIUS_KM]
    print(f"  cell {switch_id}: D = {score:.4f}, {len(inside)} of {len(amen)} amenities within {RADIUS_KM} km")

    H = 17.0
    fig = plt.figure(figsize=(WIDTH_CM * CM, H * CM))
    map_size, map_bottom = 10.5, 5.75
    ax = axes_cm(fig, 0.15, map_bottom, map_size, map_size)
    L = m.VIEW_KM
    if layers is not None:
        m.draw_basemap(ax, layers, lat0, lon0)

    # amenity density inside the circle (same kernel as index4_station_map.py)
    g = np.linspace(-L, L, 420)
    X, Y = np.meshgrid(g, g)
    Z = np.zeros_like(X)
    for x0, y0 in zip(ax_all, ay_all):
        if abs(x0) < L + 0.6 and abs(y0) < L + 0.6:
            Z += np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * m.BW_KM ** 2))
    Z /= 2 * np.pi * m.BW_KM ** 2  # amenities per km^2
    ramp = LinearSegmentedColormap.from_list(
        "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    zmax = np.nanpercentile(Z[np.hypot(X, Y) <= RADIUS_KM], 99.5)
    rgba = ramp(np.clip(Z / zmax, 0, 1))
    rgba[..., 3] = 0.78 * np.clip(Z / zmax, 0, 1) ** 0.75
    rgba[np.hypot(X, Y) > RADIUS_KM, 3] = 0
    ax.imshow(rgba, extent=(-L, L, -L, L), origin="lower", zorder=1, interpolation="bilinear")

    out_c = amen[amen["d"] > RADIUS_KM]
    h_out = ax.scatter(out_c["x"], out_c["y"], s=5, c="#b9b8b0", lw=0, zorder=2)
    handles = []
    for grp, (label, color, marker) in m.GROUPS.items():
        d = inside[inside["group"] == grp]
        handles.append(ax.scatter(d["x"], d["y"], s=13, c=color, marker=marker, edgecolors=INK,
                                  linewidths=0.3, alpha=0.95, zorder=4, label=f"{label} ({len(d)})"))

    ax.add_patch(Circle((0, 0), RADIUS_KM, fill=False, ls=(0, (5, 3)), lw=1.1, ec=INK, zorder=5))
    tx, ty = m.to_km(station.latitude, station.longitude, lat0, lon0)
    if abs(tx) + abs(ty) > 1e-6:
        ax.annotate("", xy=(0, 0), xytext=(tx, ty), zorder=6, arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
    ax.plot(tx, ty, marker="1", ms=10, mew=1.8, color=INK, zorder=7)
    ax.plot(0, 0, marker="*", ms=13, mfc="#ffffff", mec=INK, mew=1.0, zorder=8)

    sb_x, sb_y = L - 0.15 - 0.5, -L + 0.17
    ax.plot([sb_x, sb_x + 0.5], [sb_y, sb_y], color=INK, lw=2.0, solid_capstyle="butt", zorder=9)
    ax.text(sb_x + 0.25, sb_y + 0.06, "500 m", ha="center", va="bottom", color=INK, zorder=9)
    ax.annotate("N", xy=(L - 0.2, L - 0.1), xytext=(L - 0.2, L - 0.48), ha="center", va="center",
                fontweight="bold", color=INK, zorder=9, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK))
    ax.text(0.12, -RADIUS_KM - 0.07, f"r = {RADIUS_KM:g} km (≈15 min walk)", ha="center", va="top", color=INK,
            zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    # indicator value and amenity count (requested by the co-author; formerly in the removed main title)
    ax.text(-L + 0.1, -L + 0.1, f"D = {score:.3f}\n{len(inside):,} of {len(amen):,} amenities\nwithin {RADIUS_KM:g} km",
            ha="left", va="bottom", color=INK, zorder=9, linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9a9a93", lw=0.6, alpha=0.92))
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9a9a93")
    ax.set_title(f"(a) Amenities and amenity density within {RADIUS_KM:g} km", loc="left", pad=5)

    cax = ax.inset_axes([0.035, 0.925, 0.30, 0.028])
    cax.imshow(ramp(np.linspace(0, 1, 256))[None, :, :], aspect="auto", extent=(0, zmax, 0, 1))
    cax.set_yticks([])
    cax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))
    cax.tick_params(axis="x", length=2, pad=1)
    cax.set_xlabel("amenities per km²", labelpad=1)
    for sp in cax.spines.values():
        sp.set_visible(False)

    # (b) count per subgroup
    config = json.loads((BASE_PATH / "config.json").read_text())
    rows = [(m.GROUPS[g][1], m.SUBGROUP_LABELS.get(s, s), int((inside["subgroup"] == s).sum()))
            for g, subs in config.items() for s in subs][::-1]
    bx_left = 15.0
    bx = axes_cm(fig, bx_left, 1.75, WIDTH_CM - bx_left - 0.2, map_bottom + map_size - 1.75)
    yy = np.arange(len(rows))
    bx.barh(yy, [r[2] for r in rows], color=[r[0] for r in rows], height=0.68)
    bx.set_yticks(yy, [r[1] for r in rows])
    bx.set_ylim(-0.6, len(rows) - 0.4)
    bx.tick_params(axis="y", length=0, pad=2)
    xmax = max(r[2] for r in rows)
    for i, r in enumerate(rows):
        bx.text(r[2] + 0.015 * xmax, i, str(r[2]), va="center", color=INK2)
    bx.set_xlim(0, xmax * 1.2)
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    bx.xaxis.grid(True, color="#e6e5e0", lw=0.6)
    bx.set_axisbelow(True)
    bx.set_xlabel(f"Amenities within {RADIUS_KM:g} km")
    bx.set_title("(b) Count per subgroup", loc="left", pad=5)

    # legend + data source (replace the former main title / footnote)
    star = Line2D([], [], marker="*", ms=11, mfc="white", mec=INK, mew=1.0, ls="none",
                  label="Cell position (tower shifted 500 m along the azimuth)")
    tower = Line2D([], [], marker="1", ms=9, mew=1.6, color=INK, ls="none", label="Antenna tower")
    h_out.set_label("Amenities outside the circle")
    order = handles + [h_out, star, tower]
    fig.legend(handles=order, loc="upper left", bbox_to_anchor=(0.15 / WIDTH_CM, (map_bottom - 0.25) / H), ncol=1,
               frameon=False, handletextpad=0.3, labelspacing=0.28, borderaxespad=0)
    fig.text(0.15 / WIDTH_CM, 0.1 / H, "Base map and amenity data © OpenStreetMap contributors (ODbL).",
             color=INK2, va="bottom")
    save(fig, out, "Figure_2")


# =========================================================================== Figures 3, 4
ARCH = {  # colours: Okabe-Ito (colour-blind safe), shapes also differ per node type
    "mf": "#0072B2", "cons": "#D55E00", "sum": "#009E73", "edge": "#8c8c8c", "faint": "#d4d4d4",
    "feed": "#D55E00",
}
INPUT_NAMES = ["Number of trips", "Trip duration", "Distance", "Accessibility"]
MF_LETTERS = "ABCD"
MF_LEVELS = ["low", "med", "high"]


def figure_architecture(out, n_inputs: int, name: str) -> None:
    n_mf = 3
    n_rules = n_mf ** n_inputs
    H = 12.0
    fig = plt.figure(figsize=(WIDTH_CM * CM, H * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_CM)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    X_IN, X_L1, X_L2, X_L3, X_L4, X_L5 = 2.95, 5.25, 8.3, 11.35, 14.4, 17.4
    TOP, BOTTOM = 8.65, 2.45  # vertical span of the node columns (cm)
    R_NODE, LW = 0.24, 0.6

    # ---- layer headers
    headers = [(X_IN, "Inputs", "Indicators", f"{n_inputs} nodes"),
               (X_L1, "Layer 1", "Fuzzification", f"{n_inputs * n_mf} nodes"),
               (X_L2, "Layer 2", "Rule firing (Π)", f"{n_rules} nodes"),
               (X_L3, "Layer 3", "Normalisation (N)", f"{n_rules} nodes"),
               (X_L4, "Layer 4", "Consequent (linear)", f"{n_rules} nodes"),
               (X_L5, "Layer 5", "Output (Σ)", "1 node")]
    for x, t1, t2, t3 in headers:
        ax.text(x, 11.6, t1, ha="center", va="center", fontweight="bold")
        ax.text(x, 11.15, t2, ha="center", va="center", color=INK2)
        ax.text(x, 10.7, t3, ha="center", va="center", color=INK2)

    # ---- layer 1: membership-function nodes, inputs centred on their three MFs
    n_l1 = n_inputs * n_mf
    y_l1 = np.linspace(TOP, BOTTOM, n_l1)
    y_in = [y_l1[k * n_mf:(k + 1) * n_mf].mean() for k in range(n_inputs)]

    # ---- layer 2-4: shown rules R1-R4, ellipsis, R(n-1), Rn
    shown = [0, 1, 2, 3, n_rules - 2, n_rules - 1]
    slots = np.linspace(TOP, BOTTOM, 7)
    y_rule = dict(zip(shown, np.r_[slots[:4], slots[5:]]))
    y_dots = slots[4]
    combos = list(itertools.product(range(n_mf), repeat=n_inputs))  # rule order of the model

    # edges first (under the nodes)
    for k in range(n_inputs):
        for j in range(n_mf):
            ax.plot([X_IN + 0.3, X_L1 - R_NODE], [y_in[k], y_l1[k * n_mf + j]], color=ARCH["edge"], lw=LW, zorder=1)
    for r in shown:
        for k, j in enumerate(combos[r]):
            ax.plot([X_L1 + R_NODE, X_L2 - R_NODE], [y_l1[k * n_mf + j], y_rule[r]], color=ARCH["edge"], lw=LW, zorder=1)
        for r2 in shown:
            same = r == r2
            ax.plot([X_L2 + R_NODE, X_L3 - R_NODE], [y_rule[r], y_rule[r2]],
                    color=ARCH["edge"] if same else ARCH["faint"], lw=LW if same else 0.4, zorder=0.9)
        ax.plot([X_L3 + R_NODE, X_L4 - R_NODE], [y_rule[r]] * 2, color=ARCH["edge"], lw=LW, zorder=1)
        ax.plot([X_L4 + R_NODE, X_L5 - 0.3], [y_rule[r], (TOP + BOTTOM) / 2], color=ARCH["edge"], lw=LW, zorder=1)

    # inputs feed every consequent node (first-order Sugeno: f_r = p_r . x + r_r)
    y_feed = 9.6
    ax.plot([X_IN, X_IN, X_L4, X_L4], [y_in[0] + 0.3, y_feed, y_feed, BOTTOM],
            color=ARCH["feed"], lw=0.8, ls=(0, (4, 3)), zorder=0.8)
    ax.text((X_L1 + X_L2) / 2, y_feed + 0.12, "inputs x feed every consequent node", ha="center", va="bottom",
            color=ARCH["feed"])

    # nodes
    for k in range(n_inputs):
        ax.add_patch(FancyBboxPatch((X_IN - 0.3, y_in[k] - 0.3), 0.6, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.8, zorder=3))
        ax.text(X_IN, y_in[k], f"$x_{k + 1}$", ha="center", va="center", zorder=4)
        ax.text(X_IN - 0.45, y_in[k], INPUT_NAMES[k], ha="right", va="center")
    for i, y in enumerate(y_l1):
        k, j = divmod(i, n_mf)
        ax.add_patch(Circle((X_L1, y), R_NODE, fc=ARCH["mf"], ec="none", zorder=3))
        ax.text(X_L1, y, f"{MF_LETTERS[k]}{j + 1}", ha="center", va="center", color="white", zorder=4,
                fontsize=TEXT_PT - 1)
        ax.text(X_L1 - R_NODE - 0.06, y, MF_LEVELS[j], ha="right", va="center", color=INK2, zorder=4,
                bbox=dict(boxstyle="square,pad=0.02", fc="white", ec="none"))
    for r in shown:
        y = y_rule[r]
        ax.add_patch(Circle((X_L2, y), R_NODE, fc="white", ec=INK, lw=0.8, zorder=3))
        ax.text(X_L2, y, "Π", ha="center", va="center", zorder=4)
        ax.text(X_L2 + R_NODE + 0.06, y + 0.17, f"R{r + 1}", ha="left", va="bottom", color=INK2)
        ax.add_patch(Circle((X_L3, y), R_NODE, fc="white", ec=INK, lw=0.8, zorder=3))
        ax.text(X_L3, y, "N", ha="center", va="center", zorder=4)
        ax.add_patch(FancyBboxPatch((X_L4 - 0.3, y - 0.24), 0.6, 0.48, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=ARCH["cons"], ec="none", zorder=3))
        ax.text(X_L4, y, f"$f_{{{r + 1}}}$", ha="center", va="center", color="white", zorder=4)
    for x in (X_L2, X_L3, X_L4):
        ax.plot([x] * 3, y_dots + np.array([0.22, 0, -0.22]), ls="none", marker="o", ms=2.0, color=INK, zorder=4)
    ax.text(X_L2 + 0.25, y_dots, f"{n_rules - len(shown)} more", ha="left", va="center", color=INK2, zorder=4,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ym = (TOP + BOTTOM) / 2
    ax.add_patch(Circle((X_L5, ym), 0.32, fc=ARCH["sum"], ec="none", zorder=3))
    ax.text(X_L5, ym, "Σ", ha="center", va="center", color="white", fontweight="bold", zorder=4)
    ax.text(X_L5, ym - 0.45, r"pIM $\in$ [0, 1]", ha="center", va="top", zorder=4,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))

    # legend (inside the figure)
    leg = [Line2D([], [], marker="o", ls="none", ms=8, mfc=ARCH["mf"], mec="none",
                  label="Membership function (low / med / high)"),
           Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec=INK, mew=0.8,
                  label="Fixed node (Π product, N normalisation)"),
           Line2D([], [], marker="s", ls="none", ms=8, mfc=ARCH["cons"], mec="none", label="Adaptive linear consequent"),
           Line2D([], [], marker="o", ls="none", ms=8, mfc=ARCH["sum"], mec="none", label="Weighted sum")]
    ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
              handletextpad=0.2, columnspacing=2.0, borderaxespad=0.2, labelspacing=0.3)
    save(fig, out, name)


# =========================================================================== Figure 5
def figure_5(out) -> None:
    df = pd.read_csv(RESULTS_ROOT / "loeo" / "loeo_rmse_per_expert.csv")
    df["expert"] = df["test_expert"].str.replace("Ekspert_", "Expert ", regex=False)
    df = df.sort_values("4", ascending=False).reset_index(drop=True)  # same order as the paper draft
    mean4 = float(df["4"].mean())
    c4, c3 = "#2872BE", "#A0A0A0"

    fig = plt.figure(figsize=(WIDTH_CM * CM, 11.5 * CM), layout="constrained")
    ax = fig.add_subplot()
    y = np.arange(len(df))[::-1]
    ax.hlines(y, df[["3", "4"]].min(axis=1), df[["3", "4"]].max(axis=1), color="#B6B6B6", lw=1.2, zorder=2)
    ax.scatter(df["3"], y, s=36, color=c3, zorder=3, label="3 indicators (original model)")
    ax.scatter(df["4"], y, s=36, color=c4, zorder=4, label="4 indicators")
    ax.axvline(mean4, color="#555555", ls=(0, (4, 3)), lw=1.0, zorder=1,
               label=f"Mean RMSE, 4 indicators ({mean4:.3f})")
    for e in ("Expert 1", "Expert 11"):  # the two highest-error experts discussed in the text
        r = df.index[df["expert"] == e][0]
        v = max(df.loc[r, "3"], df.loc[r, "4"])
        ax.text(v + 0.006, y[r], f"{df.loc[r, '4']:.2f}", va="center", ha="left", color=c4)
    ax.set_yticks(y, df["expert"])
    ax.set_xlim(0, 0.5)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.set_xticks(np.arange(0, 0.51, 0.1))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel("RMSE")
    ax.xaxis.grid(True, color="#E2E2E2", lw=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#222222")
    ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="#E2E2E2", fancybox=False)
    save(fig, out, "Figure_5")


# =========================================================================== Figure 6
ORANGE, WHITE, BLUE = "#F4A259", "#FFFFFF", "#5B9BD5"  # low -> median -> high


def figure_6(out, start: int = 0, size: int = 40) -> None:
    from scripts.q1.total_mobility_matrix import colour_fn  # same 3-point (min / median / max) scale
    from src.engine.matrices_processor import OUTPUT_BASE, MatricesProcessor

    U, ids = MatricesProcessor.load_matrix_npz(OUTPUT_BASE / "total_mobility" / "total_mobility_day_pkm.npz")
    _, scale = colour_fn(U[U > 0])  # scale over ALL non-empty pairs of the full 1252 x 1252 matrix
    lo, mid, hi = scale
    cmap = LinearSegmentedColormap.from_list("owb", [ORANGE, WHITE, BLUE])

    def colour(v):
        v = np.asarray(v, dtype=float)
        pos = np.where(v <= mid, 0.5 * (v - lo) / max(mid - lo, 1e-12), 0.5 + 0.5 * (v - mid) / max(hi - mid, 1e-12))
        return cmap(np.clip(pos, 0, 1))

    S = U[start:start + size, start:start + size]
    labels = [str(int(s)) for s in ids[start:start + size]]
    n = S.shape[0]

    W = WIDTH_CM
    left, right = 1.25, 0.15
    cell_w = (W - left - right) / n
    cell_h = 0.78 * cell_w
    mat_h = cell_h * n
    bottom_mat = 2.15
    H = bottom_mat + mat_h + 1.25  # room above the matrix for the rotated tick labels + axis label
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = axes_cm(fig, left, bottom_mat, cell_w * n, mat_h)
    rgba = np.ones((n, n, 4))
    nz = S > 0
    rgba[nz] = colour(S[nz])
    # one vector rectangle per cell (pcolormesh with an explicit RGBA face colour)
    mesh = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), np.zeros((n, n)), edgecolors="#e3e3e0", linewidth=0.3)
    mesh.set_array(None)
    mesh.set_facecolor(rgba.reshape(-1, 4))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    for i, j in zip(*np.nonzero(nz)):
        v = S[i, j]
        txt = f"{v:.1f}" if round(v, 1) < 10 else f"{v:.0f}"
        ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7, color=INK)
    ticks = np.arange(n) + 0.5
    ax.set_xticks(ticks, labels, fontsize=7.5, rotation=90)
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Destination cell (switch_id)", labelpad=5)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Origin cell (switch_id)", labelpad=4)

    # colour key below the matrix (vector strips)
    kw = 8.0
    cax = axes_cm(fig, (W - kw) / 2, 0.75, kw, 0.45)
    xs = np.linspace(0, 1, 257)
    cax.pcolormesh(xs, [0, 1], xs[:-1][None, :] + 0.5 / 256, cmap=cmap, vmin=0, vmax=1, shading="flat",
                   edgecolors="face", linewidth=0)
    cax.set_xlim(0, 1)
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1], [f"{lo:.2g} (min)", f"{mid:.3g} (median)", f"{hi:.4g} (max)"])
    cax.tick_params(axis="x", length=3, pad=2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title("Total mobility per OD pair, sum over the eight 3-hour intervals (pkm)", pad=4)
    save(fig, out, "Figure_6")


# =========================================================================== main
def main(which: list[int], no_basemap: bool) -> None:
    elsevier_style()
    out = results_dir("paper_figures")
    jobs = {
        2: lambda: figure_2(out, no_basemap=no_basemap),
        3: lambda: figure_architecture(out, 3, "Figure_3"),
        4: lambda: figure_architecture(out, 4, "Figure_4"),
        5: lambda: figure_5(out),
        6: lambda: figure_6(out),
    }
    for k in which:
        print(f"Figure {k}")
        jobs[k]()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figures", nargs="*", type=int, default=[2, 3, 4, 5, 6], choices=[2, 3, 4, 5, 6])
    p.add_argument("--no-basemap", action="store_true", help="Figure 2 without the OSM street layer")
    a = p.parse_args()
    main(a.figures, a.no_basemap)
