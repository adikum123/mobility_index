# Urban mobility index for Podgorica (ANFIS + CDR)

Estimates an urban mobility index from one day of mobile-network CDR data (Podgorica,
2025-09-01) with an ANFIS model trained on expert survey ratings.

* **3-indicator model**: number of trips, trip duration, distance (27 rule combinations).
* **4-indicator model**: + accessibility of amenities within 1.5 km ("15-minute city",
  OpenStreetMap; 81 combinations).

## Setup

```bash
uv sync            # Python >= 3.12
```

Run every script from the project root as a module, e.g.

```bash
uv run python -m scripts.main                    # train all MF variants (writes models/, plots/, DB)
uv run python -m scripts.q1.cdr_application      # index on the real CDR data + paper tables
```

## Layout

| Path | Contents |
|---|---|
| `src/engine/` | CDR processing, indicator matrices, ANFIS wrapper, mobility index |
| `src/index4/` | OSM amenity download and accessibility score |
| `src/interfaces/` | dataclasses for CDR rows, visits, journeys, stations |
| `src/database/` | SQLite registry of models and train/test runs |
| `scripts/` | training, experiments, inference |
| `scripts/q1/` | supplementary analyses for the journal paper (see its README) |
| `data/`, `models/`, `docs/` | local only (gitignored) |

Developer/agent notes: see `CLAUDE.md`.
