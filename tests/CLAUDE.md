# tests/ — empty

`tests/test.py` is a placeholder; there is no test suite and no pytest config. Validation so far
was empirical (reproducing Vidović's numbers, sanity checks inside `scripts/q1/cdr_application.py`).

Worthwhile first tests if asked: survey loading/coding (`scripts.q1.common.load_survey` vs
`src.engine.ANFIS._load_survey_pairs` must give the same X/y), `Journey.remove_journey` filters,
`Station.adjusted_coordinates`, `MatricesProcessor.normalize_matrix`, and that
`CDRIndicators` rejects mismatched `switch_ids`. Keep tests fast: never construct `DataProcessor`
on the full CSV in a unit test.
