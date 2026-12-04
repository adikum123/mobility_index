# src/database — run registry (peewee + SQLite)

DB file: `data/mobility_index.db` (gitignored). Tables:
* `anfis_model` (`model_id` uuid hex, `path`, `config` JSON = all `ANFIS.__init__` args)
* `train_run` (`run_id`, `model_id`, `train_config`, `metrics`: final_loss, loss histories, duration)
* `test_run` (`run_id` = train run, `model_id`, `metrics`: r2, mse, rmse)

`ModelRegistry`, `TrainRunRegistry`, `TestRunRegistry` each call `init_database()` (creates tables
if missing). Only `src.engine.ANFIS` writes here; `scripts/q1` deliberately does not.
To find the config of a final model, query `anfis_model` by `path` ending in `3_gaussian.pkl` /
`4_gaussian.pkl` (latest `updated_at`). The `database.py` docstring mentions "embedders/detectors" —
copy-pasted from another project, ignore.
