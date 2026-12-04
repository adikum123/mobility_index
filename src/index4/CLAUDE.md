# src/index4 — 4th indicator: amenity accessibility ("15-minute city")

## fetch_data.py
Downloads amenities for `"Podgorica, Montenegro"` with osmnx per group/subgroup from
`data/index4/config.json`, takes centroids (projected via EPSG:32634), filters by tag values and
`filters.exclude_names`, writes `data/index4/<Group>__<Subgroup>.csv`. Needs network + osmnx;
imported lazily from `src/index4/__init__.py` so the rest works without osmnx.

## compute_index.py
* `station_accessibility_scores(stations, radius_km=1.5)`: for each subgroup in the config,
  n = amenities within 1.5 km (vectorised haversine) of the cell's **azimuth-adjusted** position
  (`Station.adjusted_coordinates`, 500 m along the azimuth); score += `wG·n + beta·wH·min(n, c_cap)`;
  summed over subgroups, then min-max normalised to [0, 1].
* Only subgroups listed in `config.json` count (4 groups / 17 subgroups, 416 amenities); the folder
  has 28 CSVs, the extra ones are ignored. Missing files are skipped with a message.
* `save_index4` writes `data/output/index4/index4_array.npz` (`scores`, `switch_ids`) and the pair
  matrices `data/output/index4_matrices/index4_dest_matrix.npz` (D[j]) and
  `index4_mean_matrix.npz` ((D[i]+D[j])/2), diagonal 0.
* `compute_and_save_index4()` builds a `DataProcessor` (slow) for the station list; `python -m src.index4.compute_index`.
* Index-4 is used **only at inference** on CDR pairs. ANFIS training uses the survey column
  `Dostupnost` (`availability_category`).
* Result: station score median 0.17, mean 0.31; 59.7% of cells < 0.33, 22.1% > 0.66.
