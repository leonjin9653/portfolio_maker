import numpy as np
import pandas as pd
import pytest

from portfolio_maker.indicators import calculate_adx, wilder_smoothing


def naive_wilder(values, period):
    out = np.full(len(values), np.nan)
    out[period] = sum(values[1:period + 1])
    for i in range(period + 1, len(values)):
        out[i] = out[i - 1] - out[i - 1] / period + values[i]
    return out


def naive_adx(h, l, c, period):
    """The original loop implementation, kept as the reference."""
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev_c), np.abs(l - prev_c)]), axis=0)
    up, down = np.diff(h, prepend=np.nan), -np.diff(l, prepend=np.nan)
    pdm = np.where((up > down) & (up > 0), up, 0.0)
    mdm = np.where((down > up) & (down > 0), down, 0.0)
    pdi = 100 * naive_wilder(pdm, period) / naive_wilder(tr, period)
    mdi = 100 * naive_wilder(mdm, period) / naive_wilder(tr, period)
    dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    adx = np.full(len(h), np.nan)
    adx[2 * period - 1] = np.mean(dx[period:2 * period])
    for i in range(2 * period, len(h)):
        adx[i] = ((period - 1) * adx[i - 1] + dx[i]) / period
    return adx, pdi - mdi


@pytest.fixture
def frame():
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    h = c * (1 + rng.uniform(0, 0.01, 300))
    l = c * (1 - rng.uniform(0, 0.01, 300))
    idx = pd.bdate_range("2020-01-01", periods=300)
    return pd.DataFrame({"AdjHigh_CAD": h, "AdjLow_CAD": l, "AdjClose_CAD": c}, index=idx)


def test_wilder_matches_loop():
    x = np.random.default_rng(0).uniform(0, 1, 100)
    np.testing.assert_allclose(wilder_smoothing(x, 14), naive_wilder(x, 14), equal_nan=True)


def test_adx_matches_reference(frame):
    out = calculate_adx(frame, 14)
    adx, spread = naive_adx(*(frame[c].to_numpy() for c in ["AdjHigh_CAD", "AdjLow_CAD", "AdjClose_CAD"]), 14)
    np.testing.assert_allclose(out["adx"].to_numpy(), adx, equal_nan=True)
    np.testing.assert_allclose(out["DI spread"].to_numpy(), spread, equal_nan=True)


def test_adx_is_point_in_time(frame):
    full = calculate_adx(frame, 14)
    cut = calculate_adx(frame.iloc[:200], 14)
    np.testing.assert_allclose(full["adx"].iloc[:200].to_numpy(), cut["adx"].to_numpy(), equal_nan=True)
