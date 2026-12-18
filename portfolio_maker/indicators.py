"""Point-in-time indicators. Every value at date d uses only data up to and including d.

ADX is computed on each ticker's own trading calendar (dividend-adjusted CAD prices), then placed
on the shared calendar. Beta is a rolling regression on daily returns, so it changes over time
instead of being today's Yahoo figure copied onto every historical date.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config

ADX_COLS = ["adx", "+DI", "-DI", "DI spread"]


def _recursive(seed, x, decay):
    """y[0] = seed, y[i] = decay * y[i-1] + x[i-1]  (vectorised with lfilter)."""
    if len(x) == 0:
        return np.array([seed])
    y, _ = lfilter([1.0], [1.0, -decay], x, zi=[decay * seed])
    return np.concatenate([[seed], y])


def wilder_smoothing(values, period):
    """Wilder's running-sum smoothing. Output aligned to input; first value at index `period`."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) <= period:
        return out
    seed = values[1:period + 1].sum()
    out[period:] = _recursive(seed, values[period + 1:], 1 - 1 / period)
    return out


def calculate_adx(frame, period=14, high="AdjHigh_CAD", low="AdjLow_CAD", close="AdjClose_CAD"):
    """Average Directional Index with +DI / -DI on one ticker's own calendar."""
    out = pd.DataFrame(np.nan, index=frame.index, columns=ADX_COLS)
    if len(frame) < 2 * period:
        return out

    h, l, c = (frame[col].to_numpy(dtype=float) for col in (high, low, close))
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev_c), np.abs(l - prev_c)]), axis=0)
    up = np.concatenate([[np.nan], np.diff(h)])
    down = np.concatenate([[np.nan], -np.diff(l)])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    s_tr = wilder_smoothing(tr, period)
    with np.errstate(invalid="ignore", divide="ignore"):
        plus_di = 100 * wilder_smoothing(plus_dm, period) / s_tr
        minus_di = 100 * wilder_smoothing(minus_dm, period) / s_tr
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)

    adx = np.full(len(frame), np.nan)
    start = 2 * period - 1
    seed = np.nanmean(dx[period:2 * period])
    adx[start:] = _recursive(seed, dx[2 * period:] / period, (period - 1) / period)

    out["adx"], out["+DI"], out["-DI"] = adx, plus_di, minus_di
    out["DI spread"] = plus_di - minus_di
    return out


def adx_tables(universe, periods=config.ADX_PERIODS):
    """{'adx 3M': wide table, 'DI spread 3M': wide table, ...} on the shared calendar."""
    index = universe.adj_close.index
    tables = {}
    for label, period in periods.items():
        per_ticker = {t: calculate_adx(f, period) for t, f in universe.frames.items()}
        for col in ("adx", "DI spread"):
            wide = pd.DataFrame({t: d[col] for t, d in per_ticker.items()})
            tables[f"{col} {label}"] = wide.reindex(index).ffill()
    return tables


def rolling_beta(returns, window=config.BETA_WINDOW):
    """Beta of each stock against the equal-weight average of the universe, over a rolling window."""
    market = returns.mean(axis=1)
    cov = returns.rolling(window, min_periods=int(window * 0.8)).cov(market)
    var = market.rolling(window, min_periods=int(window * 0.8)).var()
    return cov.div(var, axis=0)


def build_indicators(universe):
    tables = adx_tables(universe)
    tables["Beta"] = rolling_beta(universe.returns)
    return tables
