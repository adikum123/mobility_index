"""Shared helpers for the Q1-paper supplementary analyses (scripts/q1/*).

Every script in this folder trains ``anfis_toolbox.ANFISRegressor`` directly,
with exactly the hyper-parameters of the final models (models/3_gaussian.pkl,
models/4_gaussian.pkl; see ``anfis_model.config`` in data/mobility_index.db),
instead of going through ``src.engine.ANFIS``. ``src.engine.ANFIS`` registers
every fit in the database, overwrites models/<n>_<mf>.pkl and writes a loss
plot to plots/, which is not wanted for hundreds of experimental fits.

Data handling is identical to ``src.engine.ANFIS``:
  * indicator labels -> {0.0, 0.5, 1.0} via ``ANFIS._INDICATOR_CODES``
  * rating r in 1..6  -> (r - 1) / 5
  * expert sheets are concatenated sheet by sheet (expert-major order)
  * default split = first 8 / next 3 / last 3 sheets (split_seed=None)
  * shuffled split = random.Random(seed).shuffle(sheet_names), then 8 / 3 / 3
    (so seeds 10000.. reproduce the splits of scripts/split_experiment.py)

Run every script from the project root, e.g.  ``python -m scripts.q1.icc``.
Results go to scripts/results/q1/<script>/ (scripts/results is gitignored).
Trained experiment models go to models/q1/<script>/q1_<script>__<run>.pkl
(models/ is gitignored); the final models in models/ are never touched.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from anfis_toolbox import ANFISRegressor
from scipy import stats

from src.engine.anfis import ANFIS

logging.getLogger("anfis_toolbox").setLevel(logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SURVEY_DIR = PROJECT_ROOT / "data" / "mappers" / "real"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_Q1_DIR = MODELS_DIR / "q1"  # experiment models, see save_model()
RESULTS_ROOT = PROJECT_ROOT / "scripts" / "results" / "q1"

SURVEY_FILES = {
    3: "anketa_3_indikatora_27_kombinacija.xlsx",
    4: "anketa_4_indikatora_81_kombinacija.xlsx",
}
INDICATOR_COLUMNS = ["Broj putovanja", "Trajanje", "Udaljenost", "Dostupnost"]
INDICATOR_NAMES_EN = ["Number of trips", "Trip duration", "Distance", "Accessibility"]
RATING_COLUMN = "Ocjena"
RATING_MIN, RATING_MAX = 1, 6

INDICATOR_CODES: dict[str, float] = ANFIS._INDICATOR_CODES
LEVELS = (0.0, 0.5, 1.0)
LEVEL_NAMES_EN = {0.0: "low", 0.5: "medium", 1.0: "high"}

# Final-model hyper-parameters (identical for the 3- and 4-indicator model).
FINAL_MF = "gaussian"
FINAL_EPOCHS = 5
FINAL_HPARAMS = dict(
    n_mfs=3,
    optimizer="hybrid",
    loss="rmse",
    learning_rate=0.01,
    batch_size=256,
    shuffle=True,
    overlap=0.5,
    margin=0.1,
)
N_TRAIN, N_VAL = 8, 3  # remaining 3 experts are the test set

# Number of premise (non-linear) parameters per membership function.
MF_PARAM_COUNT = {
    "triangular": 3,
    "trapezoidal": 4,
    "gaussian": 2,
    "gaussian2": 4,
    "bell": 3,
    "pi": 4,
    "diffsigmoidal": 4,
    "prodsigmoidal": 4,
    "sigmoidal": 2,
    "sshape": 2,
    "zshape": 2,
    "linsshape": 2,
    "linzshape": 2,
}


# --------------------------------------------------------------------------- data
@dataclass
class Survey:
    """One survey file, aligned across experts.

    levels  : (n_combo, d) text labels in survey order
    X       : (n_combo, d) coded inputs in {0, 0.5, 1}
    ratings : (n_expert, n_combo) raw ratings 1..6, column j belongs to row j of X
    """

    num_indices: int
    experts: list[str]
    levels: pd.DataFrame
    X: np.ndarray
    ratings: np.ndarray

    def xy(self, experts: Sequence[str], n_inputs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Stacked (X, y) for the given experts, expert-major like src.engine.ANFIS.

        ``n_inputs`` < num_indices keeps only the first n_inputs indicators
        (used by the ablation: 4-indicator survey targets, 3 inputs).
        """
        d = self.num_indices if n_inputs is None else n_inputs
        idx = [self.experts.index(e) for e in experts]
        X = np.tile(self.X[:, :d], (len(idx), 1))
        y = normalise_rating(self.ratings[idx].reshape(-1))
        return X, y

    def combo_labels(self) -> list[str]:
        return [" / ".join(str(v) for v in row) for row in self.levels.itertuples(index=False)]


def normalise_rating(r: np.ndarray) -> np.ndarray:
    return (np.asarray(r, dtype=np.float64) - RATING_MIN) / (RATING_MAX - RATING_MIN)


def load_survey(num_indices: int) -> Survey:
    """Read all expert sheets and align them on the indicator combination."""
    path = SURVEY_DIR / SURVEY_FILES[num_indices]
    sheets: dict[str, pd.DataFrame] = pd.read_excel(path, sheet_name=None)
    cols = INDICATOR_COLUMNS[:num_indices]

    experts = list(sheets)
    ref_keys: list[tuple[str, ...]] | None = None
    ratings = []
    for name, df in sheets.items():
        df = df.drop(columns=["Br"], errors="ignore")
        keys = [tuple(str(v).strip() for v in row) for row in df[cols].itertuples(index=False)]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{path.name}/{name}: duplicate indicator combinations")
        if ref_keys is None:
            ref_keys = keys
        elif set(keys) != set(ref_keys):
            raise ValueError(f"{path.name}/{name}: different set of combinations than {experts[0]}")
        r = dict(zip(keys, df[RATING_COLUMN].astype(float)))
        row = np.array([r[k] for k in ref_keys])
        if np.isnan(row).any() or row.min() < RATING_MIN or row.max() > RATING_MAX:
            raise ValueError(f"{path.name}/{name}: ratings missing or outside {RATING_MIN}..{RATING_MAX}")
        ratings.append(row)

    assert ref_keys is not None
    expected = len(LEVELS) ** num_indices
    if len(ref_keys) != expected:
        raise ValueError(f"{path.name}: expected {expected} combinations, found {len(ref_keys)}")

    levels = pd.DataFrame(ref_keys, columns=cols)
    X = np.array([[INDICATOR_CODES[v] for v in k] for k in ref_keys], dtype=np.float64)
    return Survey(num_indices, experts, levels, X, np.vstack(ratings))


# --------------------------------------------------------------------------- splits
def default_split(experts: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """Split used for the final models (src.engine.ANFIS with split_seed=None)."""
    e = list(experts)
    return e[:N_TRAIN], e[N_TRAIN : N_TRAIN + N_VAL], e[N_TRAIN + N_VAL :]


def shuffled_split(experts: Sequence[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    """Same shuffle as src.engine.ANFIS._set_data_expert_split(split_seed=seed)."""
    e = list(experts)
    random.Random(seed).shuffle(e)
    return default_split(e)


# --------------------------------------------------------------------------- model
def fit_anfis(
    X: np.ndarray,
    y: np.ndarray,
    *,
    mf: str = FINAL_MF,
    epochs: int = FINAL_EPOCHS,
    seed: int = 0,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> ANFISRegressor:
    model = ANFISRegressor(mf_type=mf, epochs=epochs, random_state=seed, verbose=False, **FINAL_HPARAMS)
    kwargs = {"validation_data": validation} if validation is not None else {}
    # anfis_toolbox/optim/hybrid.py prints the loss every epoch; keep the script output readable
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(X, y, verbose=False, **kwargs)
    return model


def save_model(model: ANFISRegressor, script: str, name: str) -> str:
    """Save a fitted experiment model as models/q1/<script>/q1_<script>__<name>.pkl.

    The prefix keeps these models apart from the final models/<n>_<mf>.pkl.
    The forward-pass caches (``layer.last``, ``mf.last_input/last_output``) are dropped from a copy
    before pickling: they are only needed for back-propagation, make up ~90%
    of the file size and are rebuilt on the next predict (predictions are
    bit-identical). Returns the path relative to the project root, which the
    scripts store next to the metrics of the run.
    """
    path = MODELS_Q1_DIR / script / f"q1_{script}__{name}.pkl"
    slim = copy.deepcopy(model)
    for layer in vars(slim.model_).values():
        if isinstance(getattr(layer, "last", None), dict):
            layer.last = {}
    for mfs in slim.model_.membership_layer.input_mfs.values():
        for mf in mfs:
            for attr in ("last_input", "last_output"):
                if hasattr(mf, attr):
                    setattr(mf, attr, None)
    slim.save(path)
    return str(path.relative_to(PROJECT_ROOT))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def model_rmse(model: ANFISRegressor, X: np.ndarray, y: np.ndarray) -> float:
    return rmse(y, model.predict(X))


def parameter_count(n_inputs: int, mf: str, n_mfs: int = FINAL_HPARAMS["n_mfs"]) -> dict[str, int]:
    """Grid-partition first-order Sugeno ANFIS: rules = n_mfs^d, linear = rules*(d+1)."""
    rules = n_mfs**n_inputs
    linear = rules * (n_inputs + 1)
    nonlinear = n_inputs * n_mfs * MF_PARAM_COUNT[mf]
    return {"rules": rules, "linear": linear, "nonlinear": nonlinear, "total": linear + nonlinear}


def information_criteria(y: np.ndarray, y_pred: np.ndarray, n_params: int) -> dict[str, float]:
    """Gaussian-likelihood AIC / BIC on the data the model was fitted on."""
    n = len(y)
    rss = float(np.sum((np.asarray(y) - np.asarray(y_pred)) ** 2))
    ll_term = n * np.log(rss / n)
    return {"aic": float(ll_term + 2 * n_params), "bic": float(ll_term + n_params * np.log(n))}


# --------------------------------------------------------------------------- statistics
def describe(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def paired_comparison(a: Sequence[float], b: Sequence[float], name_a: str, name_b: str) -> dict:
    """Paired comparison of two error vectors (lower = better). diff = b - a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    out = {
        "a": name_a,
        "b": name_b,
        "n": int(d.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_b_minus_a": float(d.mean()),
        "std_diff": float(d.std(ddof=1)) if d.size > 1 else 0.0,
        "share_b_better": float(np.mean(d < 0)),
        "share_equal": float(np.mean(np.isclose(d, 0.0, atol=1e-12))),
    }
    out["identical"] = bool(np.max(np.abs(d)) < 1e-10)  # floating-point noise only -> tests are meaningless
    if out["identical"]:
        out.update(t_stat=None, p_ttest=None, cohen_dz=None, wilcoxon_stat=None, p_wilcoxon=None,
                   note="all paired differences < 1e-10: the two models are numerically identical")
    elif d.size > 1 and out["std_diff"] > 0:
        t = stats.ttest_rel(b, a)
        out.update(t_stat=float(t.statistic), p_ttest=float(t.pvalue), cohen_dz=float(d.mean() / out["std_diff"]))
        try:
            w = stats.wilcoxon(b, a)
            out.update(wilcoxon_stat=float(w.statistic), p_wilcoxon=float(w.pvalue))
        except ValueError as exc:  # e.g. all differences zero
            out.update(wilcoxon_stat=None, p_wilcoxon=None, wilcoxon_note=str(exc))
    else:
        out.update(t_stat=None, p_ttest=None, cohen_dz=None, wilcoxon_stat=None, p_wilcoxon=None)
    return out


def fmt(x, spec: str = ".3g") -> str:
    """Format a number that may be None (e.g. a p-value that was not computed)."""
    return "n/a" if x is None else format(x, spec)


# --------------------------------------------------------------------------- io
def results_dir(name: str) -> Path:
    path = RESULTS_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))
    print(f"Saved {path}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Saved {path}")
