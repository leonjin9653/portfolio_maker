"""Stock- and sector-weight caps shared by both strategies.

The array versions (`cap_stock_array`, `cap_sector_array`) do the work; the pandas wrappers keep
the ticker index. The backtest calls the array versions tens of thousands of times.
"""
import numpy as np
import pandas as pd

from . import config


def sector_weights(portfolio):
    """`portfolio` is a DataFrame with Sector and Weight columns."""
    return portfolio.groupby("Sector")["Weight"].sum()


def check_sector_limit(portfolio, cap=config.MAX_SECTOR_WEIGHT):
    return bool((sector_weights(portfolio) <= cap + 1e-10).all())


def cap_stock_array(w, cap=config.MAX_STOCK_WEIGHT):
    """Clip weights at `cap` and hand the excess to the stocks below it, pro rata."""
    w = np.asarray(w, dtype=float).copy()
    while w.max() > cap + 1e-15:
        over = w > cap
        excess = (w[over] - cap).sum()
        w[over] = cap
        below = w < cap
        if not below.any():
            break
        w[below] += excess * w[below] / w[below].sum()
    return w


def cap_sector_array(w, codes, sector_cap=config.MAX_SECTOR_WEIGHT,
                     stock_cap=config.MAX_STOCK_WEIGHT, max_rounds=200):
    """Scale any sector above `sector_cap` down to the cap and spread the excess over the other
    stocks in proportion to their weights, so the ranking among them is preserved.

    `codes` are integer sector labels. Sectors that reach the cap and stocks that reach
    `stock_cap` stop receiving weight; the loop repeats until nothing is over either cap.
    """
    w = np.asarray(w, dtype=float).copy()
    codes = np.asarray(codes)
    full = np.zeros(codes.max() + 1, dtype=bool)          # sectors held at the cap

    for _ in range(max_rounds):
        totals = np.bincount(codes, weights=w)
        over = totals > sector_cap + 1e-12
        excess = float((totals[over] - sector_cap).sum())
        scale = np.where(over, sector_cap / np.where(totals > 0, totals, 1), 1.0)
        w *= scale[codes]
        full |= over
        over_stock = w > stock_cap
        excess += float((w[over_stock] - stock_cap).sum())
        w[over_stock] = stock_cap
        if excess <= 1e-12:
            return w

        open_ = ~full[codes] & (w < stock_cap - 1e-12)
        if not open_.any() or w[open_].sum() <= 0:
            raise ValueError("Not enough room to redistribute sector weights")
        w[open_] += excess * w[open_] / w[open_].sum()

    raise ValueError("Could not satisfy sector limits")


def cap_stock_weights(weights, cap=config.MAX_STOCK_WEIGHT):
    return pd.Series(cap_stock_array(weights.to_numpy(), cap), index=weights.index)


def cap_sector_weights(weights, sectors, sector_cap=config.MAX_SECTOR_WEIGHT,
                       stock_cap=config.MAX_STOCK_WEIGHT):
    codes, _ = pd.factorize(pd.Series([sectors[t] for t in weights.index]))
    return pd.Series(cap_sector_array(weights.to_numpy(), codes, sector_cap, stock_cap), index=weights.index)
