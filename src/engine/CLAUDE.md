# src/engine — pipeline core

## data_processor.py — `DataProcessor`
* Loads `data/input/data.csv` on construction (slow: ~1.9M rows, the slowest step of anything).
* `process_raw_data`: lower-cases keys, parses `%d.%m.%Y %H:%M:%S`, `interval_num = hour // 3`;
  azimuth `OMNI` → 360, `INDOOR` → None.
* `compute_visits_and_journeys`: per user, `sorted(set(records), key=datetime)` → visits
  (runs on the same `switch_id`) → journeys between consecutive visits (`Journey.from_records`,
  zero-dt transitions dropped). Keeps `self.journeys_all` (pre-filter) and filtered `self.journeys`.
* `by_interval`: journeys grouped by the **arrival** record's interval.
* `stations`, `switch_ids`: sorted by `switch_id`.
* ⚠ Non-deterministic tie order for same-timestamp records (depends on `PYTHONHASHSEED`);
  see root `CLAUDE.md` → Known issues. Run with `PYTHONHASHSEED=0` for reproducible numbers.

## matrices_processor.py — `MatricesProcessor`
* Builds and saves into `data/output/<subdir>/`:
  `compute_time_matrices()` (mean journey duration s, per interval),
  `compute_journey_count_matrices()` (counts per interval),
  `compute_distance_matrix()` (geodesic km between `Station.adjusted_coordinates()`).
* Normalisation: counts and times use **one global min/max across all 8 intervals**; distance
  its own min/max. Pairs with no journeys hold 0. Diagonal = 0.
* `load_matrix_npz(path)` validates squareness and axis length.
* No script calls these builders; invoke from a REPL if matrices must be rebuilt.

## anfis.py — `ANFIS` (training wrapper)
* Args: `num_indices` (3|4), `num_epochs`, `learning_rate`, `membership_functions` (anfis_toolbox
  mf_type), `loss_function`, `sheet_dir` (`"real"` = real surveys; `"fabricated"` = synthetic,
  legacy), `batch_size=256`, `overlap=0.5`, `margin=0.1`, `optimizer="hybrid"`, `n_mfs=3`,
  `split_seed=None`.
* Survey columns: `Broj putovanja`, `Trajanje`, `Udaljenost`, [`Dostupnost`], `Ocjena`; `Br` dropped.
* `_INDICATOR_CODES`: Mali/Kratko/Kratka/Niska = 0.0, Srednji/Srednje/Srednja/Umjerena = 0.5,
  Veliki/Dugo/Velika/Visoka = 1.0. Rating → `(r − 1) / 5` (`rating_max = 6`).
  These two were bug fixes — do not revert.
* Split: sheets in file order (or `random.Random(split_seed).shuffle`) → 8 / 3 / 3.
* Side effects on every instance: registers the model in the DB, `train()` **overwrites**
  `models/<n>_<mf>.pkl`, writes a loss plot `plots/<id>.png`, saves a train run; `test()` saves a
  test run. Hence `scripts/q1` uses its own `fit_anfis` for experiments.
* `random_state=random.randint(0,100)` (not reproducible; irrelevant for hybrid).

## mobility_index.py
* `CDRIndicators`: loads A (8), B (8), C, D{dest,mean}; checks every file has the same
  `switch_ids`; `pairs(t)` → DataFrame of all ordered pairs with `active = A > 0` and `alpha`.
* `MobilityIndexCalculator(model, num_indices, index4_mode)`: `partial_indices(pairs)` predicts in
  batches of 200k with columns `A, B, C[, D_<mode>]`.
* IM must be averaged over **active pairs only**.

## scheduled_trainer.py — `ScheduledHybridTrainer`
Experimental HybridTrainer subclass with LR schedules (exponential/cosine/step/linear). Not used by
the final models (LR has no effect under hybrid on this data anyway).

## plotter.py
`plot_anfis_training_loss`, `plot_journey_inter_station_distances` (Agg backend).
