# src/index4 — 4th indicator: amenity accessibility ("15-minute city")

Since 2026-12-06 indicator D follows the paper **exactly** (`docs/Q1.docx`, Section 4.7 + Table 1;
the paper is the source of truth). The previous version (wG·n instead of wG·δ, no α, 4 groups /
17 subgroups incl. universities, weights not equal to Table 1) is kept in
`data/index4/config_v1_17subgroups.json` and `data/output/_backup_index4_v1_17subgroups/`.

## fetch_data.py
Downloads amenities for `"Podgorica, Montenegro"` with osmnx per group/subgroup from
`data/index4/config.json`, takes centroids (projected via EPSG:32634), filters by tag values and
`filters.exclude_names`, writes `data/index4/<Group>__<Subgroup>.csv`. Config keys `weights`,
`filters`, `paper_label` are not OSM tags. Needs network + osmnx; imported lazily.

## config.json
Exactly the 27 subgroups of Table 1 in 6 groups (Education, Health, Administration,
Trgovina_i_usluge = Retail & Services, Rekreacija_i_kultura = Recreation & Culture, Mobility);
`paper_label` = "Group / Subgroup" as in Table 1; `weights` = wG, wH, beta, c_cap equal to Table 1.
`Fakulteti_i_univerziteti.csv` is not in Table 1 and therefore not used. OSM tags of the 11
Retail/Recreation subgroups were reconstructed from the values present in their CSVs.
1,303 amenities in total.

## compute_index.py
* D_i = α_i·G_i + H_i, G_i = Σ wG_j·δ_ij (δ = 1 if ≥ 1 amenity of subgroup j within 1.5 km),
  H_i = Σ β_j·wH_j·min(n_ij, c_j); n_ij counted (vectorised haversine) around the cell's
  **azimuth-adjusted** position; then min-max normalised to [0, 1].
* α_i = 1.5 up to 1 km from the city centre, 2.5 at the maximum centre distance over all cells
  (34.8 km), linear in between (`alpha_by_distance`).
* ⚠ **Assumption**: the paper gives no centre point; `CITY_CENTRE = (42.4410, 19.2627)` =
  Trg nezavisnosti — to be confirmed by Teodora.
* `indicator_d_value` (one location, used for the Section 4.7.7 check: 19.04 / 15.04 / 27.04),
  `indicator_d_components` (counts, G, H, α, raw D per station), `station_accessibility_scores`
  (normalised D), `save_index4` (writes `data/output/index4/index4_array.npz` and the pair
  matrices `index4_dest_matrix.npz` = D[j], `index4_mean_matrix.npz` = (D[i]+D[j])/2, diagonal 0).
* `scripts/q1/index4_v2.py` recomputes D for the 1,252 cells (station order from the saved
  matrices, no DataProcessor), checks the example and Table 1, saves, and writes
  `scripts/results/q1/index4_v2/` (summary.json, cells.csv, table1_weight_check.csv).
* Index-4 is used **only at inference** on CDR pairs. ANFIS training uses the survey column
  `Dostupnost`.
* Result (v2): median 0.61, mean 0.53; 37.3% of cells < 0.33, 48.5% > 0.66; corr with v1 0.90.
  Cell 346: D = 0.996 (v1 0.955), 756 amenities within 1.5 km, all 27 subgroups present.
