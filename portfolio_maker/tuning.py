"""Parameter tuning with an honest out-of-sample check.

Walk-forward: for each year Y from WF_START_YEAR on, parameters are tuned using only rebalances
and returns before 1 Jan Y, then used for the rebalances made during Y. Stitching those years
together gives an out-of-sample track record of the *tuning procedure*.

Overfitting guards
* Development period vs hold-out: results from HOLDOUT_START on are not computed unless asked
  for, and the gate below only looks at the development period.
* Gate: the final portfolio uses tuned parameters only if the procedure beat the fixed defaults
  out of sample (development period).
* Robust objective: each trial is scored on its yearly metrics (mean, penalised by their spread),
  so a parameter set that wins one lucky year does not win the search.
* Consensus: tuned parameters are the consensus of the best TOP_K_AVERAGE trials, not the single
  best one (numbers averaged, choices by majority).
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd

from . import config
from .backtest import METRIC_FNS, build_schedule, equal_weight_fn, metrics, portfolio_returns, rebalance_grid


def _suggest(trial, space):
    params = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "cat":
            params[name] = trial.suggest_categorical(name, spec[1])
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        else:
            params[name] = trial.suggest_float(name, spec[1], spec[2])
    return params


def _is_grid(space):
    return all(spec[0] == "cat" for spec in space.values())


def score_returns(returns, metric, direction, objective=config.TUNE_OBJECTIVE):
    """Plain: the metric over the whole period. Robust: yearly metric mean -/+ penalty x spread."""
    fn = METRIC_FNS[metric]
    if objective != "robust":
        return fn(returns)
    yearly = [fn(r) for _, r in returns.groupby(returns.index.year) if len(r) >= 100]
    yearly = [v for v in yearly if pd.notna(v)]
    if len(yearly) < 2:
        return fn(returns)
    spread = config.ROBUST_PENALTY * float(np.std(yearly))
    return float(np.mean(yearly)) - spread if direction == "maximize" else float(np.mean(yearly)) + spread


def backtest(model, params, dates, end=None, start=None):
    schedule = build_schedule(lambda d: model.weights(d, params), dates)
    return portfolio_returns(model.prices_for_backtest, schedule, start=start, end=end)


def consensus(study, space, k):
    """Average the numeric parameters and take the majority choice over the best `k` trials."""
    done = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    done.sort(key=lambda t: t.value, reverse=study.direction == optuna.study.StudyDirection.MAXIMIZE)
    top = done[:max(1, k)]
    params = {}
    for name, spec in space.items():
        values = [t.params[name] for t in top if name in t.params]
        if spec[0] == "cat":
            params[name] = Counter(values).most_common(1)[0][0]   # ties -> the better-ranked trial
        elif spec[0] == "int":
            params[name] = int(round(np.mean(values)))
        else:
            params[name] = float(np.mean(values))
    return params


def tune(model, dates, end, n_trials, defaults, seed=config.TUNE_SEED,
         objective=config.TUNE_OBJECTIVE, top_k=config.TOP_K_AVERAGE):
    """Tuned parameters on the rebalances in `dates`, with returns up to `end` only."""
    space = model.space
    if _is_grid(space):
        sampler = optuna.samplers.GridSampler({k: v[1] for k, v in space.items()}, seed=seed)
        n_trials = int(np.prod([len(v[1]) for v in space.values()]))
        top_k = 1                                  # grids are small; take the best cell
    else:
        sampler = optuna.samplers.TPESampler(seed=seed)

    worst = float("-inf") if model.direction == "maximize" else float("inf")

    def trial_score(trial):
        returns = backtest(model, model.Params(**_suggest(trial, space)), dates, end=end)
        value = score_returns(returns, model.metric, model.direction, objective)
        return worst if pd.isna(value) else value

    study = optuna.create_study(direction=model.direction, sampler=sampler)
    if not _is_grid(space):
        study.enqueue_trial({k: v for k, v in defaults.as_dict().items() if k in space})
    study.optimize(trial_score, n_trials=n_trials)

    params = model.Params(**consensus(study, space, top_k))
    value = score_returns(backtest(model, params, dates, end=end), model.metric, model.direction, objective)
    return params, value


@dataclass
class WalkForward:
    fold_params: dict                 # year -> params used for rebalances in that year
    dev_start: pd.Timestamp
    dev_end: pd.Timestamp
    returns: dict = field(default_factory=dict)          # label -> daily development-period returns
    table: pd.DataFrame = None                           # development period
    holdout_returns: dict = field(default_factory=dict)
    holdout_table: pd.DataFrame = None                   # only when asked for
    use_tuned: bool = False
    final_params: object = None
    in_sample_score: float = None


def walk_forward(model, n_trials, holdout=False, objective=config.TUNE_OBJECTIVE, top_k=config.TOP_K_AVERAGE,
                 start_year=config.WF_START_YEAR, final=True, log=print):
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # per-trial logs are too noisy
    defaults = model.Params()
    end = model.latest_date()
    grid = rebalance_grid(model.dates, model.first_date())
    holdout_start = pd.Timestamp(config.HOLDOUT_START)

    dev_years = list(range(start_year, holdout_start.year))
    hold_years = list(range(holdout_start.year, end.year + 1)) if holdout else []
    fold_params = {}
    for y in dev_years + hold_years:
        cutoff = pd.Timestamp(f"{y}-01-01")
        train = grid[grid < cutoff]
        params, score = tune(model, train, cutoff, n_trials, defaults, objective=objective, top_k=top_k)
        fold_params[y] = params
        tag = " [hold-out]" if y in hold_years else ""
        log(f"  {y}{tag}: tuned on {train[0].date()} -> {cutoff.date()} (score {score:.3f}): {_fmt(params)}")

    years = sorted(fold_params)

    def params_for(d):
        return fold_params[min(max(d.year, years[0]), years[-1])]

    dev_start = pd.Timestamp(f"{dev_years[0]}-01-01")
    dev_end = holdout_start - pd.Timedelta(days=1)
    result = WalkForward(fold_params=fold_params, dev_start=dev_start, dev_end=dev_end)
    result.returns = _compare(model, grid, params_for, defaults, dev_start, dev_end)
    result.table = pd.DataFrame({k: metrics(v) for k, v in result.returns.items()}).T
    if holdout:
        result.holdout_returns = _compare(model, grid, params_for, defaults, holdout_start, end)
        result.holdout_table = pd.DataFrame({k: metrics(v) for k, v in result.holdout_returns.items()}).T

    col = metric_column(model)
    tuned, default = result.table.loc["Tuned (walk-forward)", col], result.table.loc["Default parameters", col]
    margin = config.GATE_MARGIN[model.metric]
    better = tuned > default + margin if model.direction == "maximize" else tuned < default - margin
    result.use_tuned = bool(better)
    if not final:
        return result
    if result.use_tuned:
        result.final_params, result.in_sample_score = tune(model, grid, None, n_trials, defaults,
                                                           objective=objective, top_k=top_k)
    else:
        result.final_params = defaults
    return result


def _compare(model, grid, params_for, defaults, start, end):
    """Tuned, default and equal-weight returns over [start, end], schedules starting early enough
    that every tranche is invested from `start`."""
    first = int(grid.searchsorted(start))
    dates = grid[max(0, first - (config.TRANCHES - 1)):]
    dates = dates[dates <= end]
    prices = model.prices_for_backtest
    schedules = {
        "Tuned (walk-forward)": build_schedule(lambda d: model.weights(d, params_for(d)), dates),
        "Default parameters": build_schedule(lambda d: model.weights(d, defaults), dates),
        "Equal-weight universe": build_schedule(equal_weight_fn(prices), dates),
    }
    return {k: portfolio_returns(prices, s, start=start, end=end) for k, s in schedules.items()}


def metric_column(model):
    return "Sharpe" if model.metric == "Sharpe" else "Annual volatility"


def _fmt(params):
    return ", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in params.as_dict().items())
