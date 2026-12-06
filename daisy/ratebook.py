"""Convert GLMs / GBMs to tabular 'ratebooks' (one-way relativities, plus two-way factors for interactions)
and export to Excel.

Method: for every feature, build a grid of levels
(numeric features: min..max in ``banding`` steps from the feature spec; categorical: observed levels),
hold all other features at their *base level*, predict, and express each level relative to the base level.
This is exact for additive log-link GLMs when there are no interactions, and a standard approximation for GBMs.

An interaction between two features (a GLM term that uses both) is written as a pair sheet: for every pair of levels,
the factor ``prediction(a, b) / (base x relativity(a) x relativity(b))``. The factor is 1 where the features do not
interact, so multiplying the one-way relativities by the pair factor reproduces the GLM exactly on the grid.
"""
from __future__ import annotations
from typing import Callable
import numpy as np
import pandas as pd
from .specs import numeric_or_none

# a pair sheet is written for every combination of levels, so cap its size
MAX_PAIR_CELLS = 250_000


def _mode(s: pd.Series):
    """Most common value of a series, ignoring missing values."""
    return s.mode(dropna=True).iloc[0]


def _base_value(
    d: pd.DataFrame,
    feature: str,
    spec_row: dict,
):
    """Base level for a feature: the spec's base level when set, otherwise a default."""
    b = spec_row.get("base_level", "")
    s = d[feature]
    if b not in ("", None):
        if pd.api.types.is_numeric_dtype(s):
            v = numeric_or_none(b)
            if v is not None:
                return v
        else:
            return str(b)
    return float(s.median()) if pd.api.types.is_numeric_dtype(s) else _mode(s.astype(str))


def _grid(
    d: pd.DataFrame,
    feature: str,
    spec_row: dict,
    max_levels: int = 2000,
):
    """Grid of levels to tabulate for a feature: min to max in banding steps for numbers, observed levels for categories."""
    s = d[feature]
    if pd.api.types.is_numeric_dtype(s):
        lo = numeric_or_none(spec_row.get("min"))
        hi = numeric_or_none(spec_row.get("max"))
        step = numeric_or_none(spec_row.get("banding"))
        lo = s.min() if lo is None else lo
        hi = s.max() if hi is None else hi
        if not step or step <= 0:
            from .banding import banding_guesser

            step = banding_guesser(s)
        n = int(np.floor((hi - lo) / step)) + 1
        if n > max_levels:
            # too many levels: widen the bands by a whole multiple, so levels stay on the specified banding
            step = step * int(np.ceil(n / max_levels))
            n = int(np.floor((hi - lo) / step)) + 1
        return list(lo + step * np.arange(n))
    return sorted(s.astype(str).unique())


def _level_column(
    d: pd.DataFrame,
    feature: str,
    values,
    categories,
):
    """``values`` as a column with the same type as ``feature`` in the data (numbers stay numeric, categoricals
    keep their categories)."""
    if pd.api.types.is_numeric_dtype(d[feature]):
        dtype = d[feature].dtype if pd.api.types.is_float_dtype(d[feature]) else float
        return np.asarray(values, dtype=float).astype(dtype)
    if isinstance(d[feature].dtype, pd.CategoricalDtype):
        return pd.Categorical(values, categories=categories)
    return list(values)


def check_ratebook_link(link: str | None) -> None:
    """A ratebook multiplies relativities together, which only reproduces a log-link model."""
    if link is not None and link != "log":
        raise ValueError(
            f"a ratebook multiplies relativities, so it needs a log-link model (this model's link is "
            f"'{link}'): use Poisson, quasi-Poisson, Gamma, Tweedie or Gaussian (log link)"
        )


def tabulate_model(
    d: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    features: list[str],
    feature_spec: pd.DataFrame,
    link: str | None = None,
    pairs: list[tuple[str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return {feature: DataFrame(level, prediction, relativity)} plus 'base' info under key '__base__'.

    ``pairs`` are feature pairs with an interaction (from ``GLMModel.interaction_pairs``). When given, their two-way
    factors are returned under ``'__interactions__'`` as a list of ``(feature_a, feature_b, DataFrame(level_a,
    level_b, factor))``.

    ``link`` (the model's link, when known) is checked: relativities are only meaningful for a log link.
    """
    check_ratebook_link(link)
    spec = {r["feature"]: r for r in feature_spec.to_dict("records")}
    bases = {f: _base_value(d, f, spec.get(f, {})) for f in features}
    base_row = d.iloc[[0]].copy()
    for f in features:
        base_row[f] = bases[f]
    base_pred = float(predict_fn(base_row)[0])
    out = {"__base__": pd.DataFrame({"feature": list(bases), "base_level": [str(v) for v in bases.values()]})}
    out["__base__"].attrs["base_prediction"] = base_pred
    for f in features:
        levels = _grid(d, f, spec.get(f, {}))
        grid = pd.concat([base_row] * len(levels), ignore_index=True)
        grid[f] = _level_column(d, f, levels, levels)
        pred = predict_fn(grid)
        out[f] = pd.DataFrame({"level": levels, "prediction": pred, "relativity": pred / base_pred})
    if pairs:
        out["__interactions__"] = tabulate_interactions(d, predict_fn, pairs, out, base_row, base_pred, features)
    return out


def tabulate_interactions(
    d: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    pairs: list[tuple[str, str]],
    tables: dict[str, pd.DataFrame],
    base_row: pd.DataFrame,
    base_pred: float,
    features: list[str],
) -> list[tuple[str, str, pd.DataFrame]]:
    """Two-way factors for each feature pair: the prediction at every pair of levels, over the base prediction and
    the two one-way relativities. Uses the same levels as the one-way tables, so the two agree on the grid."""
    out = []
    for a, b in pairs:
        if a not in features or b not in features:
            raise ValueError(f"interaction {a} x {b} uses a feature that is not in the model")
        la, lb = list(tables[a]["level"]), list(tables[b]["level"])
        cells = len(la) * len(lb)
        if cells > MAX_PAIR_CELLS:
            raise ValueError(
                f"the interaction {a} x {b} would have {cells:,} cells (limit {MAX_PAIR_CELLS:,}): "
                "use a wider banding for one of the features"
            )
        ia = np.repeat(np.arange(len(la)), len(lb))
        ib = np.tile(np.arange(len(lb)), len(la))
        grid = pd.concat([base_row] * cells, ignore_index=True)
        grid[a] = _level_column(d, a, [la[i] for i in ia], la)
        grid[b] = _level_column(d, b, [lb[i] for i in ib], lb)
        pred = predict_fn(grid)
        ra = tables[a]["relativity"].to_numpy(dtype=float)[ia]
        rb = tables[b]["relativity"].to_numpy(dtype=float)[ib]
        factor = pred / (base_pred * ra * rb)
        out.append(
            (
                a,
                b,
                pd.DataFrame(
                    {"level_a": [la[i] for i in ia], "level_b": [lb[i] for i in ib], "factor": factor}
                ),
            )
        )
    return out


def _plain(value):
    """A level or number as a plain Python value for the workbook."""
    return float(value) if isinstance(value, (np.floating, float)) else value


def write_ratebook_excel(
    tables: dict[str, pd.DataFrame],
    path: str,
    model_name: str = "model",
    weight_basis: str | None = None,
    weight: str = "N",
) -> str:
    """Write the ratebook workbook. ``weight_basis`` / ``weight`` (how the model used its weight) are recorded
    beside the base prediction so scoring can turn the per-unit rates back into totals. Interaction factors
    (``'__interactions__'`` in ``tables``) go on one sheet per pair, listed on the Summary sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    base = tables["__base__"]
    ws.append([f"{model_name} ratebook"])
    ws["A1"].font = Font(bold=True, size=13)
    base_row = ["Base prediction", base.attrs.get("base_prediction")]
    if weight_basis and weight != "N":
        base_row += ["Weight basis", weight_basis, "Weight", weight]
    ws.append(base_row)
    ws.append([])
    ws.append(["feature", "base_level"])
    for c in ws[4]:
        c.font = Font(bold=True)
    for r in base.itertuples(index=False):
        ws.append(list(r))
    interactions = tables.get("__interactions__") or []
    sheet_names = [f"{a} x {b}"[:31] for a, b, _ in interactions]
    taken = {f[:31] for f in tables if not f.startswith("__")}
    clashes = sorted({n for n in sheet_names if sheet_names.count(n) > 1 or n in taken})
    if clashes:
        raise ValueError(
            "these interactions share a sheet name in Excel (names are cut to 31 characters): "
            + ", ".join(clashes)
        )
    if interactions:
        ws.append([])
        ws.append(["interaction", "feature A", "feature B", "sheet"])
        for c in ws[ws.max_row]:
            c.font = Font(bold=True)
        for (a, b, _), name in zip(interactions, sheet_names):
            ws.append(["", a, b, name])
    for f, t in tables.items():
        if f.startswith("__"):
            continue
        w = wb.create_sheet(f[:31])
        w.append(["level", "prediction", "relativity"])
        for c in w[1]:
            c.font = Font(bold=True)
        for r in t.itertuples(index=False):
            w.append([_plain(r.level), float(r.prediction), float(r.relativity)])
    for a, b, t in interactions:
        w = wb.create_sheet(f"{a} x {b}"[:31])
        w.append(["level_a", "level_b", "factor"])
        for c in w[1]:
            c.font = Font(bold=True)
        for r in t.itertuples(index=False):
            w.append([_plain(r.level_a), _plain(r.level_b), float(r.factor)])
    wb.save(path)
    return path
