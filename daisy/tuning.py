"""Hyperparameter tuning for LightGBM models (Optuna: Bayesian TPE or random search).

The search only sees the training rows. A seeded share of them is held out as a validation set, and the test rows
(train_test == 1) are never used, so the test metrics of the final model are not used to choose its settings.

Each trial is a full ``build_gbm`` run with early stopping on the validation rows, so the offset, weight basis,
monotonicity, interaction groups and treatments behave exactly as they do in the final model. The score is the
validation loss at the best iteration of the trial. The starting settings (the ones on the GBMs tab when the tuning
starts) are run first, so the result always says how much the search improved on them.

A run stops at the trial limit, at the time limit, or when something outside the trials fails. Whichever way it
stops, the best settings found so far are written to a JSON file in ``save_dir``.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from .gbm import build_gbm

# Parameters the search changes: (type, low or choices, high, log scale). Objective, the tree limit and early stopping
# stay as set on the GBMs tab. Depth -1 means no limit; a tree of depth d has at most 2^d leaves, so when a depth is
# set the leaf search is capped at 2^d.
SEARCH_SPACE = {
    "max_depth": ("choice", [-1, 2, 3, 4, 5, 6, 7, 8], None, False),
    "learning_rate": ("float", 0.01, 0.2, True),
    "num_leaves": ("int", 2, 64, True),
    "min_data_in_leaf": ("int", 20, 2000, True),
    "bagging_fraction": ("float", 0.5, 1.0, False),
    "feature_fraction": ("float", 0.5, 1.0, False),
    "lambda_l1": ("float", 0.0, 5.0, False),
    "lambda_l2": ("float", 0.0, 10.0, False),
}
METHODS = ("tpe", "random")
# the project folder (the one holding pyproject.toml) when Daisy runs from its source; otherwise the folder it runs from
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _PROJECT_ROOT if (_PROJECT_ROOT / "pyproject.toml").exists() else Path.cwd()
DEFAULT_SAVE_DIR = PROJECT_ROOT / "tuning_results"


@dataclass
class TuningResult:
    """Outcome of a tuning run: the best settings, the baseline score, every trial and how the run stopped."""

    best_params: dict
    best_value: float
    baseline_value: float
    trials: pd.DataFrame
    n_trials: int
    validation_rows: int
    training_rows: int
    method: str = "tpe"
    stop_reason: str = "finished"  # "finished", "timeout" or "error"
    error: str | None = None
    saved_to: str | None = None
    elapsed: float = 0.0
    notes: list[str] = field(default_factory=list)


def resolve_space(ranges: dict | None) -> dict:
    """SEARCH_SPACE with the ranges the user chose. ``ranges`` maps a setting to (low, high), or for max_depth to a
    list of depths (-1 = no limit). Settings left out keep their default range."""
    space = dict(SEARCH_SPACE)
    for name, value in (ranges or {}).items():
        if name not in space:
            raise ValueError(f"unknown setting to search: {name}")
        kind, low, high, log = space[name]
        if kind == "choice":
            choices = sorted({int(v) for v in value})
            if not choices:
                raise ValueError("max_depth needs at least one depth to try")
            space[name] = ("choice", choices, None, log)
            continue
        low, high = float(value[0]), float(value[1])
        if not low < high:
            raise ValueError(f"{name}: the low end ({low:g}) must be below the high end ({high:g})")
        if log and low <= 0:
            raise ValueError(f"{name}: the low end must be above 0 on a log scale")
        if name in ("bagging_fraction", "feature_fraction") and (low <= 0 or high > 1):
            raise ValueError(f"{name}: the range must lie between 0 and 1")
        if name.startswith("lambda") and low < 0:
            raise ValueError(f"{name}: the low end cannot be negative")
        if kind == "int":
            low, high = int(round(low)), int(round(high))
            if low < 1 or low >= high:
                raise ValueError(f"{name}: whole numbers from {low} to {high} leave nothing to search")
        space[name] = (kind, low, high, log)
    return space


def validation_split(d: pd.DataFrame, seed: int, holdout: float) -> pd.DataFrame:
    """The rows the search may use: the training rows, with a seeded share marked train_test = 1 as validation.

    The test rows (train_test == 1 in the data) are dropped, so they cannot influence the search.
    """
    if not 0 < holdout < 1:
        raise ValueError("the validation share must be between 0 and 1")
    train = d[d["train_test"].astype(float) == 0].reset_index(drop=True)
    if train.empty:
        raise ValueError("there are no training rows (train_test == 0) to tune on")
    rng = np.random.default_rng(seed)
    is_validation = rng.random(len(train)) < holdout
    out = train.copy()
    out["train_test"] = is_validation.astype(int)
    return out


def _params_from_trial(trial: optuna.Trial, space: dict) -> dict:
    params = {}
    for name, (kind, low, _high, _log) in space.items():
        if kind == "choice":
            params[name] = trial.suggest_categorical(name, low)
    depth = params.get("max_depth")
    for name, (kind, low, high, log) in space.items():
        if kind == "choice":
            continue
        if name == "num_leaves" and depth is not None and depth != -1:
            high = max(low, min(high, 2**depth))  # a tree of this depth cannot have more leaves than this
        if kind == "int":
            params[name] = trial.suggest_int(name, int(low), int(high), log=log)
        else:
            params[name] = trial.suggest_float(name, low, high, log=log)
    return params


def _validation_loss(model) -> float:
    """Validation loss at the model's best iteration (the value early stopping uses)."""
    curve = model.evaluation_log.get("test")  # the loss per iteration on the validation rows (named "test")
    if not curve:
        raise ValueError("the validation rows gave no loss curve")
    return float(curve[model.best_iteration - 1])


def trials_figure(trials: pd.DataFrame):
    """Validation loss of every finished trial, with the best value found so far (a plotly figure)."""
    from plotly import graph_objects as go

    fig = go.Figure()
    if trials is not None and not trials.empty and "state" in trials.columns:
        finished = trials[trials["state"] == "COMPLETE"]
        if not finished.empty:
            fig.add_scatter(x=finished["trial"], y=finished["validation loss"], mode="markers", name="Trial")
            fig.add_scatter(
                x=finished["trial"], y=finished["validation loss"].cummin(), mode="lines", name="Best so far"
            )
    fig.update_layout(
        xaxis_title="Trial", yaxis_title="Validation loss", height=420, margin=dict(l=10, r=10, t=30, b=10)
    )
    return fig


def save_tuning_bundle(record: dict, trials: pd.DataFrame, folder: str | Path) -> Path:
    """Save one tuning run as a zip in ``folder``: the best settings and how the run stopped (JSON), every trial
    (CSV), and the validation loss plot (a self-contained HTML page)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"gbm_tuning_{stamp}.zip"
    counter = 1
    while path.exists():  # two runs in the same second keep separate files
        path = folder / f"gbm_tuning_{stamp}_{counter}.zip"
        counter += 1
    table = trials if trials is not None else pd.DataFrame()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("best_params.json", json.dumps(record, indent=2, default=str))
        bundle.writestr("trials.csv", table.to_csv(index=False))
        bundle.writestr(
            "validation_loss.html", trials_figure(table).to_html(include_plotlyjs=True, full_html=True)
        )
    return path


def read_best_parameters(path: str | Path) -> dict:
    """The best settings from a tuning result: a best_params JSON file, or a tuning zip holding one. A plain JSON
    object of settings is also accepted. Raises ValueError when no settings are found."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as bundle:
            if "best_params.json" not in bundle.namelist():
                raise ValueError("this zip has no best_params.json")
            record = json.loads(bundle.read("best_params.json").decode("utf-8-sig"))
    else:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict):
        raise ValueError("the file does not hold a settings object")
    params = record["best_params"] if "best_params" in record else record
    if not isinstance(params, dict) or not params:
        raise ValueError("the file has no best parameters (the run may have finished without a best trial)")
    return params


# Running searches: run id -> the event that asks it to stop, and the event set when it has finished saving.
_RUNS: dict[str, dict] = {}
_RUNS_LOCK = threading.Lock()


def request_stop(run_id: str) -> bool:
    """Ask one running search to stop after its current trial. It still saves the best settings found so far."""
    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
    if run is None:
        return False
    run["stop"].set()
    return True


def stop_all_runs(wait: float = 180.0) -> int:
    """Ask every running search to stop and save, then wait up to ``wait`` seconds for them to finish.

    Returns how many searches were running. Used when Daisy is shut down (for example with Ctrl+C) so that the best
    settings found so far are saved, not lost. A trial already running is allowed to finish first.
    """
    with _RUNS_LOCK:
        runs = list(_RUNS.values())
    for run in runs:
        run["stop"].set()
    deadline = time.time() + wait
    for run in runs:
        run["done"].wait(max(0.0, deadline - time.time()))
    return len(runs)


def _write_checkpoint(folder: Path, stamp: str, study) -> None:
    """Save the best settings so far after each trial, so a hard kill still leaves them on disk."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return
    best = min(completed, key=lambda t: t.value)
    record = {
        "status": "in progress (checkpoint: the run has not finished saving)",
        "best_params": {k: v for k, v in best.params.items()},
        "best_validation_loss": float(best.value),
        "trials_run": len(study.trials),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "starting_validation_loss": (
            float(study.trials[0].value)
            if study.trials and study.trials[0].state == optuna.trial.TrialState.COMPLETE
            else None
        ),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"gbm_tuning_{stamp}_checkpoint.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def tune_gbm(
    d: pd.DataFrame,
    response: str,
    weight: str,
    features: list[str],
    baseline_params: dict,
    *,
    n_trials: int = 30,
    seed: int = 1,
    holdout: float = 0.2,
    method: str = "tpe",
    ranges: dict | None = None,
    timeout: float | None = None,
    save_dir: str | Path | None = DEFAULT_SAVE_DIR,
    on_trial=None,
    run_id: str | None = None,
    **build_kwargs,
) -> TuningResult:
    """Search the LightGBM settings (see ``_tune_gbm``). Register the run so it can be stopped with ``request_stop``
    or ``stop_all_runs`` (for example on Ctrl+C); the best settings found so far are saved in every case."""
    run_id = run_id or uuid.uuid4().hex
    stop, done = threading.Event(), threading.Event()
    with _RUNS_LOCK:
        _RUNS[run_id] = {"stop": stop, "done": done}
    try:
        return _tune_gbm(
            d, response, weight, features, baseline_params,
            n_trials=n_trials, seed=seed, holdout=holdout, method=method, ranges=ranges, timeout=timeout,
            save_dir=save_dir, on_trial=on_trial, stop=stop, **build_kwargs,
        )
    finally:
        done.set()
        with _RUNS_LOCK:
            _RUNS.pop(run_id, None)


def _tune_gbm(
    d: pd.DataFrame,
    response: str,
    weight: str,
    features: list[str],
    baseline_params: dict,
    *,
    n_trials: int,
    seed: int,
    holdout: float,
    method: str,
    ranges: dict | None,
    timeout: float | None,
    save_dir: str | Path | None,
    on_trial,
    stop: threading.Event,
    **build_kwargs,
) -> TuningResult:
    """Search the LightGBM settings with Bayesian optimisation (``method="tpe"``) or random search (``"random"``).

    ``ranges`` narrows or widens the search (see ``resolve_space``). ``n_trials`` is the most trials to run and
    ``timeout`` (seconds, None or 0 for no limit) stops the search early; a trial already running is allowed to
    finish. ``baseline_params`` are the starting settings and are always the first trial. ``build_kwargs`` go to
    ``build_gbm`` unchanged. ``on_trial`` is called with the number of trials run so far. The best settings found are
    saved as JSON in ``save_dir`` whether the run finishes, times out or fails (``save_dir=None`` skips saving).
    """
    if method not in METHODS:
        raise ValueError(f"the search method must be one of {', '.join(METHODS)}")
    if n_trials < 1:
        raise ValueError("the number of trials must be at least 1")
    if timeout is not None and timeout <= 0:
        timeout = None
    space = resolve_space(ranges)
    data = validation_split(d, seed, holdout)
    validation_rows = int(data["train_test"].sum())
    training_rows = int(len(data) - validation_rows)
    if validation_rows == 0 or training_rows == 0:
        raise ValueError("the validation share leaves no rows to train or validate on")

    started = time.time()
    errors: list[str] = []

    def evaluate(params: dict):
        settings = {**baseline_params, **params}
        try:
            model = build_gbm(data, response, weight, features, settings, shap_sample="No", **build_kwargs)
            return _validation_loss(model)
        except (ValueError, RuntimeError, MemoryError) as error:
            errors.append(str(error) or type(error).__name__)
            raise

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if method == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, max(1, n_trials // 3)))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    # the starting settings go first, so the search always has a baseline to beat
    baseline_point = {name: baseline_params[name] for name in space if name in baseline_params}
    if "max_depth" in baseline_point and baseline_point["max_depth"] not in space["max_depth"][1]:
        choices = sorted(space["max_depth"][1] + [int(baseline_point["max_depth"])])
        space["max_depth"] = ("choice", choices, None, False)  # a starting depth must be a choice to be enqueued
    study.enqueue_trial(baseline_point)

    def objective(trial: optuna.Trial) -> float:
        return evaluate(_params_from_trial(trial, space))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = Path(save_dir) if save_dir is not None else None

    def callback(study_, trial_):
        if on_trial is not None:
            on_trial(len(study_.trials))
        if checkpoint_dir is not None:
            _write_checkpoint(checkpoint_dir, stamp, study_)
        if stop.is_set():
            study_.stop()  # finishes after this trial, then the best so far is saved

    stop_reason, error = "finished", None
    try:
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            callbacks=[callback],
            catch=(ValueError, RuntimeError, MemoryError),
        )
        if stop.is_set():
            stop_reason = "cancelled"
        elif timeout is not None and len(study.trials) < n_trials:
            stop_reason = "timeout"
    except KeyboardInterrupt:  # Ctrl+C while the search runs in this process: keep the best found so far
        stop_reason = "interrupted"
    except Exception as crash:  # something outside the caught trial errors: keep the best found so far
        stop_reason = "error"
        error = str(crash) or type(crash).__name__

    elapsed = time.time() - started
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    baseline_trial = study.trials[0] if study.trials else None
    baseline_ok = baseline_trial is not None and baseline_trial.state == optuna.trial.TrialState.COMPLETE
    if error is None and not baseline_ok:
        error = errors[0] if errors else "the starting settings could not be built"
    if error is None and not completed:
        error = errors[0] if errors else "no tuning trial finished"

    best_params: dict = {}
    best_value = None
    if completed:
        best = min(completed, key=lambda t: t.value)
        best_params = {name: best.params[name] for name in space if name in best.params}
        best_value = float(best.value)

    trials = study.trials_dataframe()
    if not trials.empty:
        trials = trials.rename(columns={"number": "trial", "value": "validation loss"})
        trials["trial"] = trials["trial"] + 1
        keep = ["trial", "validation loss", "state"] + [c for c in trials.columns if c.startswith("params_")]
        trials = trials[keep]
        trials.columns = [c.replace("params_", "") for c in trials.columns]

    record = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "stop_reason": stop_reason,
        "error": error,
        "method": method,
        "best_params": best_params,
        "best_validation_loss": best_value,
        "starting_validation_loss": float(baseline_trial.value) if baseline_ok else None,
        "trials_run": len(study.trials),
        "trials_requested": n_trials,
        "timeout_seconds": timeout,
        "elapsed_seconds": round(elapsed, 1),
        "seed": seed,
        "validation_share": holdout,
        "validation_rows": validation_rows,
        "training_rows": training_rows,
        "search_ranges": {name: spec[1] if spec[0] == "choice" else [spec[1], spec[2]] for name, spec in space.items()},
        "starting_settings": {name: baseline_params[name] for name in space if name in baseline_params},
    }
    saved = None
    if save_dir is not None:
        saved = str(save_tuning_bundle(record, trials, save_dir))
        checkpoint = Path(save_dir) / f"gbm_tuning_{stamp}_checkpoint.json"
        if checkpoint.exists():
            checkpoint.unlink()  # the zip now holds the final record

    if not completed:
        raise RuntimeError(f"no tuning settings were found: {error}" + (f" (saved to {saved})" if saved else ""))
    return TuningResult(
        best_params=best_params,
        best_value=best_value,
        baseline_value=float(baseline_trial.value) if baseline_ok else float("nan"),
        trials=trials,
        n_trials=len(study.trials),
        validation_rows=validation_rows,
        training_rows=training_rows,
        method=method,
        stop_reason=stop_reason,
        error=error,
        saved_to=saved,
        elapsed=elapsed,
    )
