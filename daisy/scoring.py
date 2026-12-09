"""Score out-of-time data on a fitted model: read the data, score it and measure the predictions.

Pure logic (no Shiny), used by the Scoring tab:

* :func:`read_csv_with_progress` reads a cleaned CSV in chunks and reports progress;
* GBMs are scored from a ``model.pkl`` (:func:`read_gbm_pickle`, :func:`gbm_scoring_offset`);
* GLMs are scored from a ratebook (:func:`read_ratebook`, :func:`score_ratebook`): the base prediction
  multiplied by the relativity of each feature's level, as written by *Ratebook (.xlsx)*;
* models already built in the app are scored directly.
"""
from __future__ import annotations
import io
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
from .gbm import GBMModel, normalise_objective, prediction_performance_metrics, score_gbm

DATASET_LABEL = "Unseen Data"
__all__ = [
    "DATASET_LABEL",
    "Ratebook",
    "iter_csv_chunks",
    "read_csv_with_progress",
    "read_gbm_pickle",
    "read_ratebook",
    "score_ratebook",
    "score_gbm",
    "model_objective",
    "score_metrics",
    "scored_frame",
]


# ---------------------------------------------------------------- data
def iter_csv_chunks(
    path,
    chunksize: int = 50_000,
):
    """Yield ``(chunk, fraction_read, rows_so_far)`` while reading a CSV in chunks (so callers can show progress)."""
    file = Path(str(path).strip().strip("\"'")).expanduser()
    if not file.is_file():
        raise FileNotFoundError(f"File not found: {file}")
    total = max(file.stat().st_size, 1)
    compression = "gzip" if file.suffix.lower() == ".gz" else None
    rows = 0
    with open(file, "rb") as handle:
        for chunk in pd.read_csv(handle, chunksize=chunksize, compression=compression):
            rows += len(chunk)
            yield chunk, min(handle.tell() / total, 0.99), rows


def read_csv_with_progress(
    path,
    on_progress: Callable[[float, int], None] | None = None,
    chunksize: int = 50_000,
) -> pd.DataFrame:
    """Read a CSV in chunks, calling ``on_progress(fraction_read, rows_so_far)`` after each chunk."""
    chunks = []
    for chunk, fraction, rows in iter_csv_chunks(path, chunksize):
        chunks.append(chunk)
        if on_progress:
            on_progress(fraction, rows)
    data = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if data.empty:
        raise ValueError(f"{Path(str(path)).name} has no rows")
    if on_progress:
        on_progress(1.0, len(data))
    return data


# ---------------------------------------------------------------- GBM (model.pkl)
def read_gbm_pickle(path) -> GBMModel:
    """Load a GBM from ``model.pkl`` (or from the *Model bundle (.zip)* that contains it).

    Only open model files you trust: unpickling can run code.
    """
    file = Path(path)
    if file.suffix.lower() == ".zip":
        with zipfile.ZipFile(file) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith("model.pkl")]
            if not names:
                raise ValueError("the zip file has no model.pkl")
            payload = archive.read(names[0])
        model = pickle.load(io.BytesIO(payload))
    else:
        with open(file, "rb") as handle:
            model = pickle.load(handle)
    if not isinstance(model, GBMModel):
        raise ValueError("the file does not contain a Daisy GBM (expected the model.pkl written by Daisy)")
    return model


def read_external_model(path):
    """Load a model built outside Daisy from a pickle file: any object with a ``predict`` method that takes a
    DataFrame of the feature columns and returns one prediction per row (for example a fitted scikit-learn or
    LightGBM model).

    Only open model files you trust: unpickling can run code.
    """
    with open(path, "rb") as handle:
        model = pickle.load(handle)
    if not callable(getattr(model, "predict", None)):
        raise ValueError("the pickle has no predict method, so it cannot score data")
    # A LightGBM scikit-learn regressor pickled without its class count (None) fails in predict on some LightGBM
    # versions. -1 is what LightGBM itself uses for a model that is not a classifier.
    if hasattr(model, "_n_classes") and getattr(model, "_n_classes") is None:
        model._n_classes = -1
    return model


def model_feature_names(estimator) -> list[str]:
    """The feature names a fitted model stores, in the order it uses them, or ``[]`` when it stores none.

    Covers scikit-learn (``feature_names_in_``), LightGBM (the scikit-learn wrapper's ``feature_name_`` and the
    Booster's ``feature_name()``) and XGBoost (the booster's ``feature_names``).
    """
    names = getattr(estimator, "feature_names_in_", None)
    if names is None:
        names = getattr(estimator, "feature_name_", None)
    if names is None and callable(getattr(estimator, "feature_name", None)):
        names = estimator.feature_name()
    if names is None and callable(getattr(estimator, "get_booster", None)):
        try:
            names = estimator.get_booster().feature_names
        except Exception:
            names = None
    return [str(name) for name in names] if names is not None else []


def weighted_average_response(response, weight=None) -> float:
    """The weighted average of a response: sum(response x weight) / sum(weight), over rows with a response and a
    positive weight. Without a weight (None) it is the plain average."""
    y = pd.to_numeric(pd.Series(np.asarray(response)), errors="coerce").to_numpy(dtype=float)
    w = (
        np.ones(len(y))
        if weight is None
        else pd.to_numeric(pd.Series(np.asarray(weight)), errors="coerce").to_numpy(dtype=float)
    )
    usable = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not usable.any():
        raise ValueError("no rows with a response and a positive weight, so the base cannot be worked out")
    return float(np.sum(y[usable] * w[usable]) / np.sum(w[usable]))


def base_for_rows(
    d: pd.DataFrame,
    base_estimator=None,
    base_features: list[str] | None = None,
    response: str | None = None,
    weight: str | None = None,
):
    """The base that a model's prediction is multiplied by: the base model's prediction for each row when a base
    model is given, otherwise the weighted average of ``response`` on ``d`` (one value for every row)."""
    if base_estimator is not None:
        return score_external_model(base_estimator, d, base_features or [])
    if response is None or response not in d.columns:
        raise ValueError("choose the response column to work out the base (or give a base model file)")
    if weight not in (None, "N") and weight not in d.columns:
        raise ValueError(f"the data has no '{weight}' weight column for the base")
    return weighted_average_response(d[response], None if weight in (None, "N") else d[weight])


def score_external_model(
    model,
    d: pd.DataFrame,
    features: list[str],
    weight_column: str | None = None,
    base=None,
) -> np.ndarray:
    """Predictions of an external model on ``d``, using only the ``features`` columns.

    The model's output is taken as totals. When ``base`` is given (a number, or one value per row) the output is
    multiplied by it first. When ``weight_column`` is given, the output is taken per unit of weight and multiplied
    by that column, to give expected totals.
    """
    if not features:
        raise ValueError("choose the feature columns the model was fitted on")
    missing = [feature for feature in features if feature not in d.columns]
    if missing:
        raise ValueError("the scoring data is missing model features: " + ", ".join(missing))
    raw = np.asarray(model.predict(d[features].reset_index(drop=True)), dtype=float)
    if raw.size != len(d):
        raise ValueError(f"the model returned {raw.size:,} predictions for {len(d):,} rows")
    predictions = raw.reshape(len(d))
    if base is not None:
        predictions = predictions * np.broadcast_to(np.asarray(base, dtype=float), predictions.shape)
    if weight_column is not None:
        if weight_column not in d.columns:
            raise ValueError(f"the scoring data has no '{weight_column}' weight column")
        predictions = predictions * pd.to_numeric(d[weight_column], errors="coerce").to_numpy(dtype=float)
    return predictions


@dataclass
class ExternalModel:
    """A model built outside Daisy, with the settings the overlays need: its feature columns, the response and weight
    columns of the data it is scored on, how its output is scaled, and its objective for PoDE.

    It has the same attributes as a Daisy GLM or GBM (``name``, ``features``, ``response``, ``weight``, ``objective``,
    ``var_power`` and ``weight_basis``), so the overlay code can use it like the others."""

    estimator: object
    name: str
    features: list
    response: str
    weight: str = "N"
    scale: str = "total"  # "total": output is totals; "unit": output per unit of weight, scaled by the weight
    objective: str | None = None
    var_power: float | None = 1.5
    multiply_by_base: bool = False  # multiply the output by a base: a base model's prediction, or the weighted average
    base_estimator: object = None  # the base model, when one is given; None uses the weighted average response
    base_features: list = field(default_factory=list)

    @property
    def weight_basis(self) -> str:
        """``average`` only when the output is per unit and no weight column is set; otherwise the predictions are
        totals, which Daisy records as ``rate_weighted`` (the basis that gives totals)."""
        return "average" if self.scale == "unit" and self.weight == "N" else "rate_weighted"

    def score(self, d: pd.DataFrame, weight: str | None = None, base=None) -> np.ndarray:
        """Expected totals on ``d``: the estimator's output, multiplied by ``base`` when given, and scaled by a per-unit
        model's weight column. ``weight`` is the column to scale by (default: the model's own weight)."""
        column = self.weight if weight is None else weight
        scaled = self.scale == "unit" and column != "N"
        return score_external_model(self.estimator, d, self.features, column if scaled else None, base=base)


# ---------------------------------------------------------------- GLM (ratebook)
@dataclass
class Ratebook:
    """Base prediction and per-feature relativities read from a ratebook workbook."""

    base_prediction: float
    features: dict[str, pd.DataFrame]  # feature -> DataFrame(level, relativity)
    base_levels: dict[str, str] = field(default_factory=dict)
    model_name: str = ""
    weight_basis: str | None = None  # how the model used its weight; None for ratebooks written before it was recorded
    weight: str = "N"
    # (feature_a, feature_b, DataFrame(level_a, level_b, factor)) for each interaction between two features
    interactions: list = field(default_factory=list)


def read_ratebook(path) -> Ratebook:
    """Read a ratebook written by Daisy (*Ratebook (.xlsx)*): a Summary sheet and one sheet per feature."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        if "Summary" not in workbook.sheetnames:
            raise ValueError("this does not look like a Daisy ratebook: there is no 'Summary' sheet")
        rows = [list(row) for row in workbook["Summary"].iter_rows(values_only=True)]
        title = str(rows[0][0] or "") if rows else ""
        base_prediction, base_levels, in_table = None, {}, False
        weight_basis, weight = None, "N"
        pair_sheets, in_pairs = [], False
        for row in rows[1:]:
            first = row[0] if row else None
            if first == "Base prediction":
                base_prediction = row[1]
                if len(row) > 5 and row[2] == "Weight basis" and row[4] == "Weight" and row[3] and row[5]:
                    weight_basis, weight = str(row[3]), str(row[5])
            elif first == "feature":
                in_table = True
            elif first == "interaction":
                in_table, in_pairs = False, True
            elif in_pairs:
                if row[1] not in (None, "") and row[2] not in (None, "") and row[3] not in (None, ""):
                    pair_sheets.append((str(row[1]), str(row[2]), str(row[3])))
            elif in_table and first not in (None, ""):
                base_levels[str(first)] = "" if row[1] is None else str(row[1])
        if base_prediction is None or not np.isfinite(float(base_prediction)) or float(base_prediction) <= 0:
            raise ValueError("the ratebook has no positive 'Base prediction' on its Summary sheet")
        features = {}
        for feature in base_levels:
            sheet = feature[:31]  # Excel limits sheet names to 31 characters
            if sheet not in workbook.sheetnames:
                raise ValueError(f"the ratebook has no sheet for feature '{feature}'")
            table = pd.DataFrame(
                list(workbook[sheet].iter_rows(values_only=True))[1:], columns=["level", "prediction", "relativity"]
            )
            table = table.dropna(subset=["level", "relativity"])
            if table.empty:
                raise ValueError(f"the ratebook sheet for '{feature}' has no relativities")
            features[feature] = table[["level", "relativity"]].reset_index(drop=True)
        interactions = []
        for feature_a, feature_b, sheet in pair_sheets:
            if sheet not in workbook.sheetnames:
                raise ValueError(f"the ratebook has no sheet for the interaction {feature_a} x {feature_b}")
            pairs = pd.DataFrame(
                list(workbook[sheet].iter_rows(values_only=True))[1:], columns=["level_a", "level_b", "factor"]
            )
            pairs = pairs.dropna(subset=["level_a", "level_b", "factor"]).reset_index(drop=True)
            interactions.append((feature_a, feature_b, pairs))
    finally:
        workbook.close()
    return Ratebook(
        float(base_prediction),
        features,
        base_levels,
        title.removesuffix(" ratebook"),
        weight_basis,
        weight,
        interactions,
    )


def ratebook_weight_basis(ratebook: Ratebook) -> str:
    """The weight basis for metrics on a ratebook's predictions: ``total`` where ``score_ratebook`` scales the rates
    to totals, otherwise ``average``. A ratebook with no recorded basis (for example one without a weight column) was
    never scaled, so its predictions are per unit."""
    return "total" if ratebook.weight_basis in ("total", "rate_weighted") else "average"


def _match_feature(feature: str, table: pd.DataFrame, d: pd.DataFrame, notes: list[str]):
    """Relativity of each row for one feature, and the ratebook level each row matched (None where none matched)."""
    relativity = table["relativity"].to_numpy(dtype=float)
    levels_numeric = pd.to_numeric(table["level"], errors="coerce")
    if levels_numeric.notna().all() and pd.api.types.is_numeric_dtype(d[feature]):
        order = np.argsort(levels_numeric.to_numpy())
        levels, relativity = levels_numeric.to_numpy()[order], relativity[order]
        values = pd.to_numeric(d[feature], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        position = np.clip(
            np.searchsorted(levels, np.where(finite, values, levels[0]), side="right") - 1, 0, len(levels) - 1
        )
        applied = np.where(finite, relativity[position], 1.0)
        matched = np.where(finite, levels[position], None).astype(object)
        outside = int(np.sum(finite & ((values < levels[0]) | (values > levels[-1]))))
        if outside:
            notes.append(
                f"{feature}: {outside:,} rows are outside the ratebook range "
                f"({levels[0]:g} to {levels[-1]:g}) and use the nearest band."
            )
        if (~finite).sum():
            notes.append(f"{feature}: {int((~finite).sum()):,} missing values use a relativity of 1.")
        return applied, matched
    lookup = dict(zip(table["level"].astype(str), relativity))
    names = dict(zip(table["level"].astype(str), table["level"]))
    keys = d[feature].astype(str)
    mapped = keys.map(lookup)
    unseen = mapped.isna()
    if unseen.any():
        examples = ", ".join(sorted(d.loc[unseen, feature].astype(str).unique())[:5])
        notes.append(
            f"{feature}: {int(unseen.sum()):,} rows have levels not in the ratebook "
            f"({examples}) and use a relativity of 1."
        )
    return mapped.fillna(1.0).to_numpy(dtype=float), keys.map(names).to_numpy(dtype=object)


def _pair_factor(pairs: pd.DataFrame, matched_a, matched_b) -> np.ndarray:
    """Interaction factor for each row: the pair table's factor for the two levels the row matched. Rows whose
    level for either feature is not in the ratebook, or has no cell in the pair table, get a factor of 1."""
    cells = pd.Series(
        pairs["factor"].to_numpy(dtype=float),
        index=pd.MultiIndex.from_arrays([pairs["level_a"].to_numpy(), pairs["level_b"].to_numpy()]),
    )
    rows = pd.MultiIndex.from_arrays(
        [pd.Series(matched_a, dtype=object).to_numpy(), pd.Series(matched_b, dtype=object).to_numpy()]
    )
    return cells.reindex(rows).fillna(1.0).to_numpy(dtype=float)


def score_ratebook(
    ratebook: Ratebook,
    d: pd.DataFrame,
    weight_column: str = "N",
) -> tuple[np.ndarray, list[str]]:
    """Score rows as base prediction x the relativity of each feature's level.

    A ratebook is per unit of weight. When its model used the weight as an offset or fitted per unit of weight
    (the response was a total), the rates are multiplied by ``weight_column`` to give expected totals, like the
    model's own predictions; ``Average response`` ratebooks, and ratebooks written before the setting was recorded,
    stay as they are.

    Numeric features use the band that starts at the nearest ratebook level at or below the value (values
    outside the range take the first / last band). Levels that are not in the ratebook get a relativity of 1
    and are listed in the returned notes.

    Interactions in the ratebook (pair sheets) multiply in the factor for the pair of levels each row matched.
    """
    missing = [feature for feature in ratebook.features if feature not in d.columns]
    if missing:
        raise ValueError("the scoring data is missing ratebook features: " + ", ".join(missing))
    notes, log_total, matched = [], np.zeros(len(d)), {}
    for feature, table in ratebook.features.items():
        applied, matched[feature] = _match_feature(feature, table, d, notes)
        with np.errstate(divide="ignore"):
            log_total += np.log(applied)
    for feature_a, feature_b, pairs in ratebook.interactions:
        factor = _pair_factor(pairs, matched[feature_a], matched[feature_b])
        with np.errstate(divide="ignore"):
            log_total += np.log(factor)
    predictions = ratebook.base_prediction * np.exp(log_total)
    if ratebook.weight_basis in ("total", "rate_weighted"):
        if weight_column == "N":
            notes.append(
                "This ratebook is per unit of weight but no weight column is selected, so the predictions "
                "are per unit and are not scaled to totals."
            )
        elif weight_column not in d.columns:
            raise ValueError(f"the scoring data has no '{weight_column}' weight column to scale the ratebook to totals")
        else:
            predictions = predictions * pd.to_numeric(d[weight_column], errors="coerce").to_numpy(dtype=float)
            notes.append(f"Predictions are the ratebook rates multiplied by {weight_column} (expected totals).")
    return predictions, notes


# ---------------------------------------------------------------- objective, metrics, output
def model_objective(model) -> tuple[str | None, float | None]:
    """``(objective, tweedie power)`` of a GLM or GBM, or ``(None, None)`` when unknown."""
    if isinstance(model, GBMModel):
        params = model.params or {}
        return params.get("objective"), params.get("tweedie_variance_power")
    return getattr(model, "objective", None), getattr(model, "var_power", None)


def score_metrics(
    d: pd.DataFrame,
    response: str,
    predictions: np.ndarray,
    weight: str = "N",
    objective: str | None = None,
    tweedie_power: float = 1.5,
    weight_basis: str = "total",
) -> pd.DataFrame:
    """The standard Daisy metrics table (GINI, PoDE, RMSE, Within ...) for one out-of-time dataset."""
    if response not in d.columns:
        raise ValueError(f"the scoring data has no '{response}' column to compare the predictions with")
    if weight != "N" and weight not in d.columns:
        raise ValueError(f"the scoring data has no '{weight}' weight column")
    return prediction_performance_metrics(
        d.reset_index(drop=True),
        response,
        predictions,
        weight,
        objective=normalise_objective(objective),
        tweedie_power=float(tweedie_power or 1.5),
        dataset_label=DATASET_LABEL,
        weight_basis=weight_basis,
    )


def scored_frame(
    d: pd.DataFrame,
    predictions: np.ndarray,
    prediction_name: str = "prediction",
) -> pd.DataFrame:
    """The scoring data with the predictions added as the last column (the file users download)."""
    out = d.reset_index(drop=True).copy()
    out[prediction_name] = np.asarray(predictions, dtype=float)
    return out
