# src/interfaces — dataclasses

* `CSVDataRow` (frozen, hashable — used in `set(records)`): user_id, datetime, latitude,
  longitude, switch_id, azimuth (int | None, 360 = OMNI), altitude, interval_num.
* `StationVisit`: contiguous run of one user's records on one cell; arrival/departure, dwell,
  `records`. `from_records(run)`.
* `Journey`: start/end `CSVDataRow`, `datetime_diff_seconds`, `vincents_distance` (geodesic km
  between raw cell coordinates), `interval_num` (of the **arrival**), `average_speed` km/h.
  `remove_journey(stats)` filters: duration outside [10, 60] min, distance < 0.5 km,
  speed > 100 km/h (counted in `stats["time"|"distance"|"speed"]`).
  Filter counts on the real data: time 500,046 / distance 102,083 / speed 69.
* `Station`: `adjusted_coordinates()` shifts the position 0.5 km along the azimuth (unchanged for
  OMNI/None) — used for the distance matrix and Index-4, not for `Journey` distance.

Changing any filter or the offset changes every downstream matrix and number in the paper —
confirm with Admir first.
