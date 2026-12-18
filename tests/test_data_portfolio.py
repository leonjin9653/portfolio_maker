import numpy as np
import pandas as pd
import pytest

from portfolio_maker import config
from portfolio_maker.data import Universe, average_daily_volume, to_cad
from portfolio_maker.portfolio import build_portfolio, fees_cad, validate_portfolio


def test_volume_ignores_partial_months():
    idx = pd.bdate_range("2024-01-01", "2024-02-05")
    vol = pd.Series(1000.0, index=idx)
    vol[idx.month == 2] = 1e9                        # only 4 days in February: ignored
    assert average_daily_volume(vol) == pytest.approx(1000)


def test_fees_capped_and_converted():
    np.testing.assert_allclose(fees_cad([100, 10_000], fx=0.5), [0.2, config.FEE_CAP / 0.5])


def _frame(price, n=300):
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"High": price, "Low": price, "Close": price, "Adj Close": price * 0.98}, index=idx)


def test_to_cad_uses_adjusted_and_unadjusted():
    t = _frame(100.0)
    rates = pd.Series(0.8, index=t.index)
    out = to_cad(t, "USD", rates)
    assert out["Close_CAD"].iloc[-1] == pytest.approx(125)
    assert out["AdjClose_CAD"].iloc[-1] == pytest.approx(122.5)


def test_holiday_shows_as_zero_then_full_move():
    a = _frame(100.0, 5)
    b = _frame(100.0, 5).drop(a.index[2])            # B's market closed on day 3
    b.loc[a.index[3], ["Close", "Adj Close"]] = 110.0
    rates = pd.Series(1.0, index=a.index)
    u = Universe(frames={"A": to_cad(a, "CAD", rates), "B": to_cad(b, "CAD", rates)},
                 currency={"A": "CAD", "B": "CAD"}, info={"A": {}, "B": {}}, cadusd=rates)
    r = u.returns["B"]
    assert r.iloc[2] == 0                             # holiday: forward-filled, 0% day
    assert r.iloc[3] == pytest.approx(110 / 98 - 1)   # the move is booked the next day, not dropped


def _universe(n=12):
    rates = pd.Series(0.75, index=pd.bdate_range("2024-01-01", periods=300))
    frames, info = {}, {}
    for k in range(n):
        frames[f"S{k}"] = to_cad(_frame(10.0 + k), "USD", rates)
        info[f"S{k}"] = {"sector": f"Sec{k % 4}"}
    return Universe(frames=frames, currency={t: "USD" for t in frames}, info=info, cadusd=rates)


def test_build_and_validate_pass():
    u = _universe()
    w = pd.Series(1 / 12, index=u.tickers)
    port = build_portfolio(w, 100_000, u)
    assert (validate_portfolio(port, 100_000, u) == "PASS").all()


def test_validation_recomputes_instead_of_trusting_columns():
    u = _universe()
    w = pd.Series(1 / 12, index=u.tickers)
    port = build_portfolio(w, 100_000, u)
    port.loc[1, "Shares"] *= 3                       # overspend; Weight column left untouched
    result = validate_portfolio(port, 100_000, u)
    assert result["Purchases + fees <= budget"] == "FAIL"
    assert result["No stock over 15%"] == "FAIL"
