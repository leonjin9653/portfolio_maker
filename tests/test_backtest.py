import numpy as np
import pandas as pd
import pytest

from portfolio_maker.backtest import max_drawdown, portfolio_returns, sharpe


def test_buy_and_hold_drift():
    idx = pd.bdate_range("2021-01-01", periods=5)
    prices = pd.DataFrame({"A": [100, 110, 121, 121, 121], "B": [100, 100, 100, 50, 50]}, index=idx, dtype=float)
    schedule = {idx[0]: pd.Series({"A": 0.5, "B": 0.5})}
    r = portfolio_returns(prices, schedule, tranches=1)
    wealth = (1 + r).cumprod()
    # value path: 1.0, 1.05, 1.105, 0.855, 0.855 (no rebalancing)
    np.testing.assert_allclose(wealth.to_numpy(), [1.05, 1.105, 0.855, 0.855])


def test_tranches_average_and_skip_warmup():
    idx = pd.bdate_range("2021-01-01", periods=6)
    prices = pd.DataFrame({"A": [1, 2, 4, 8, 16, 32], "B": [1, 1, 1, 1, 1, 1]}, index=idx, dtype=float)
    schedule = {idx[0]: pd.Series({"A": 1.0}), idx[2]: pd.Series({"B": 1.0})}
    r = portfolio_returns(prices, schedule, tranches=2)
    assert r.index[0] == idx[3]                     # first day both tranches are invested
    assert r.iloc[0] == pytest.approx(0.5)          # mean of +100% (A) and 0% (B)


def test_metrics():
    r = pd.Series([0.01, -0.02, 0.01, 0.0])
    assert max_drawdown(r) == pytest.approx(-0.02)
    assert np.isnan(sharpe(pd.Series([0.01, 0.01])))


def test_cash_share_earns_cash_rate():
    idx = pd.bdate_range("2021-01-01", periods=3)
    prices = pd.DataFrame({"A": [100, 120, 120]}, index=idx, dtype=float)
    schedule = {idx[0]: pd.Series({"A": 0.5})}           # half in stock, half in cash (CASH_RATE = 0)
    r = portfolio_returns(prices, schedule, tranches=1)
    assert r.iloc[0] == pytest.approx(0.10)
