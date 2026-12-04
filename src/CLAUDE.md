# src/ — library code

Installed as package `src` (hatchling, `[tool.hatch.build.targets.wheel] packages = ["src"]`).
Import as `from src.engine import ANFIS`; scripts are run with `python -m scripts.<name>` from the
project root so `src` resolves.

| Subpackage | Role |
|---|---|
| `engine/` | the pipeline: `DataProcessor` → `MatricesProcessor` → `ANFIS` → `mobility_index` |
| `index4/` | 4th indicator: OSM amenities → per-cell accessibility score + pair matrices |
| `interfaces/` | frozen/plain dataclasses: `CSVDataRow`, `StationVisit`, `Journey`, `Station` |
| `database/` | peewee + SQLite registry (`data/mobility_index.db`) of models and runs |
| `utils/` | `load_data(path)` → `list[dict]` via `csv.DictReader` (utf-8-sig) |

Conventions
* Paths are resolved from the file location: `Path(__file__).parents[2]` = project root.
* All N×N matrices use cells sorted by `switch_id` (1,252 cells); `.npz` with `values`, `switch_ids`.
* Code comments/docstrings are English; some OSM helpers and survey labels are Montenegrin.
* Keep `src.engine.ANFIS` behaviour stable: the final models and the DB configs were produced with it.
