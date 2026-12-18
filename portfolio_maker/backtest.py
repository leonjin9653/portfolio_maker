"""Staggered buy-and-hold backtests and performance metrics.

A schedule maps rebalance dates to target weights. The dates are split into TRANCHES
interleaved sub-schedules; each tranche buys at its date and holds (letting weights drift)
until its next date, i.e. HOLD_DAYS later. The strategy's daily return is the average of the
tranches, which is what you get by investing 1/TRANCHES of the money every REBALANCE_STEP days.
"""
import warnings

import numpy as np
import pandas as pd

from . import config


def rebalance_grid(index, start, end=None, step=config.REBALANCE_STEP):
    """Every `step`-th trading day from `start` (inclusive) to `end` (exclusive)."""
    dates = index[index >= start]
    if end is not None:
        dates = dates[dates < end]
    return dates[::step]


def build_schedule(weight_fn, dates):
    """{date: weights}. A date whose weights cannot be built keeps the previous weights."""
    schedule, last = {}, None
    for d in dates:
        try:
            last = weight_fn(d)
        except ValueError:
            if last is None:
                continue
        schedule[d] = last
    return schedule


def _tranche_returns(P, col, pos, dates, schedule, end_pos):
    """Daily returns of one buy-and-hold tranche, NaN where it is not invested."""
    out = np.full(P.shape[0], np.nan)
    for k, d in enumerate(dates):
        a = pos[d]
        b = pos[dates[k + 1]] if k + 1 < len(dates) else end_pos
        b = min(b, end_pos)
        if b <= a:
            continue
        w = schedule[d]
        cols = [col[t] for t in w.index]
        seg = P[a:b + 1, cols]
        rel = seg / seg[0]
        rel = np.where(np.isnan(rel), 1.0, rel)
        weights = w.to_numpy()
        cash = max(0.0, 1.0 - weights.sum())               # weights below 100% leave cash
        cash_growth = (1 + config.CASH_RATE / config.TRADING_DAYS) ** np.arange(len(rel))
        value = rel @ weights + cash * cash_growth
        out[a + 1:b + 1] = value[1:] / value[:-1] - 1
    return out


def portfolio_returns(prices, schedule, start=None, end=None, tranches=config.TRANCHES):
    """Daily strategy returns over (start, end], averaging the staggered tranches."""
    dates = sorted(schedule)
    if not dates:
        return pd.Series(dtype=float)
    idx = prices.index
    pos = {d: i for i, d in enumerate(idx)}
    col = {t: j for j, t in enumerate(prices.columns)}
    P = prices.to_numpy(dtype=float)
    end_pos = len(idx) - 1 if end is None else int(idx.searchsorted(end, side="right")) - 1

    parts = [_tranche_returns(P, col, pos, dates[k::tranches], schedule, end_pos)
             for k in range(min(tranches, len(dates)))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN days before the first tranche
        combined = np.nanmean(np.vstack(parts), axis=0) if parts else np.full(len(idx), np.nan)
    returns = pd.Series(combined, index=idx)

    # only count days when every tranche is invested
    live_from = dates[min(tranches, len(dates)) - 1]
    if start is not None:
        live_from = max(live_from, start)
    returns = returns[(returns.index > live_from) & (returns.index <= idx[end_pos])]
    return returns.dropna()


def equal_weight_fn(prices, min_history=config.MIN_HISTORY_DAYS):
    """Benchmark: equal weight in every universe stock with at least `min_history` days of prices."""
    counts = prices.notna().cumsum()

    def fn(date):
        ok = counts.loc[date] >= min_history
        names = ok[ok].index
        if len(names) == 0:
            raise ValueError("no stocks")
        return pd.Series(1 / len(names), index=names)
    return fn


# ---------------------------------------------------------------- metrics

def sharpe(returns, rf=config.RISK_FREE_RATE):
    if len(returns) < 2 or returns.std() == 0:
        return np.nan
    excess = returns - rf / config.TRADING_DAYS
    return float(excess.mean() / excess.std() * np.sqrt(config.TRADING_DAYS))


def annual_vol(returns):
    return float(returns.std() * np.sqrt(config.TRADING_DAYS)) if len(returns) > 1 else np.nan


def max_drawdown(returns):
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min()) if len(returns) else np.nan


def metrics(returns, hold=config.HOLD_DAYS):
    wealth = (1 + returns).cumprod()
    years = len(returns) / config.TRADING_DAYS
    hold_ret = wealth.shift(-hold) / wealth - 1
    return {
        "Annual return": float(wealth.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan,
        "Annual volatility": annual_vol(returns),
        "Sharpe": sharpe(returns),
        "Max drawdown": max_drawdown(returns),
        "Avg 6-month return": float(hold_ret.mean()),
        "Worst 6-month return": float(hold_ret.min()),
    }


METRIC_FNS = {"Sharpe": sharpe, "Volatility": annual_vol}
