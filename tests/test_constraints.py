import pandas as pd
import pytest

from portfolio_maker.constraints import cap_sector_weights, cap_stock_weights


def test_stock_cap_redistributes_pro_rata():
    w = pd.Series([0.4, 0.2, 0.2, 0.1, 0.1], index=list("abcde"))
    out = cap_stock_weights(w, cap=0.3)
    assert out.max() <= 0.3 + 1e-12
    assert out.sum() == pytest.approx(1)
    assert out["b"] == pytest.approx(out["c"]) and out["b"] > out["d"]


def test_sector_cap_keeps_ranking_of_receivers():
    # sector X is 60%; the excess must not all land on the smallest stock
    w = pd.Series([0.2, 0.2, 0.2, 0.15, 0.1, 0.1, 0.05], index=list("abcdefg"))
    sectors = dict(a="X", b="X", c="X", d="Y", e="Z", f="Z", g="W")
    out = cap_sector_weights(w, sectors, sector_cap=0.4, stock_cap=0.25)
    assert out.sum() == pytest.approx(1)
    assert out.groupby(pd.Series(sectors)).sum().max() <= 0.4 + 1e-9
    assert out.max() <= 0.25 + 1e-12
    assert out["d"] > out["e"] > out["g"]          # order among receivers preserved


def test_sector_cap_infeasible_raises():
    w = pd.Series([0.5, 0.5], index=["a", "b"])
    with pytest.raises(ValueError):
        cap_sector_weights(w, {"a": "X", "b": "X"}, sector_cap=0.4, stock_cap=0.6)
