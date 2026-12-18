"""Turn target weights into share counts, validate the rules and export CSVs.

Validation recomputes everything from the share counts and the price data, never from the
columns `build_portfolio` produced, so a bug in sizing cannot hide behind a check that only
re-reads its own output.
"""
import numpy as np
import pandas as pd

from . import config


def fees_cad(shares, fx):
    """Fee per trade: the lesser of FEE_CAP and FEE_PER_SHARE x shares, in USD, converted to CAD."""
    return np.minimum(config.FEE_CAP, config.FEE_PER_SHARE * np.asarray(shares, dtype=float)) / fx


def build_portfolio(weights, budget, universe):
    """Shares bought at the latest unadjusted close, after reserving the maximum possible fee per stock.

    Weights are shares of the account. If they sum to less than 1 (volatility targeting with
    ALLOW_CASH), the rest stays in cash; otherwise they are normalised to be fully invested.
    """
    fx = universe.fx
    total = weights.sum()
    if not (config.ALLOW_CASH and total < 1 - 1e-9):
        weights = weights / total
    tickers = list(weights.index)

    price_cad = pd.Series({t: universe.last_close(t) for t in tickers})
    invest = budget - len(tickers) * config.FEE_CAP / fx
    shares = invest * weights / price_cad
    value = shares * price_cad

    return pd.DataFrame({
        "Ticker": tickers,
        "Sector": [universe.sectors[t] for t in tickers],
        "Price": [universe.last_close(t, cad=False) for t in tickers],
        "Currency": [universe.currency[t] for t in tickers],
        "Shares": shares.values,
        "Value": value.values,
        "Weight": (value / invest).values,          # share of the account after fees
    }, index=range(1, len(tickers) + 1))


def validate_portfolio(port, budget, universe, target_cash=0.0):
    """`target_cash` is the planned cash share of the budget (0 when fully invested)."""
    fx = universe.fx
    tickers = port["Ticker"]
    known = tickers.isin(universe.tickers)
    price_cad = tickers.map(lambda t: universe.last_close(t) if t in universe.frames else np.nan)
    value = port["Shares"] * price_cad
    sectors = tickers.map(universe.sectors)
    fees = fees_cad(port["Shares"], fx).sum()
    spent = value.sum() + fees
    weight = value / (budget - fees)              # share of the account (stocks + cash) after fees
    cash_left = budget - spent

    checks = {
        "Tickers eligible and unique": bool(known.all() and tickers.is_unique),
        f"{config.MIN_STOCKS}-{config.MAX_STOCKS} stocks": config.MIN_STOCKS <= len(port) <= config.MAX_STOCKS,
        "All share counts positive": bool((port["Shares"] > 0).all()),
        f"No stock over {config.MAX_STOCK_WEIGHT:.0%}": bool(weight.max() <= config.MAX_STOCK_WEIGHT + config.TOL),
        "Every stock has a sector": bool(sectors.notna().all() and (sectors != "").all()),
        f"No sector over {config.MAX_SECTOR_WEIGHT:.0%}":
            bool(weight.groupby(sectors).sum().max() <= config.MAX_SECTOR_WEIGHT + config.TOL),
        "Purchases + fees <= budget": bool(spent <= budget + config.TOL),
        f"Cash within {config.MAX_CASH_LEFT:.0%} of plan ({target_cash:.0%})":
            bool(abs(cash_left - target_cash * budget) <= config.MAX_CASH_LEFT * budget),
    }
    return pd.Series({k: "PASS" if ok else "FAIL" for k, ok in checks.items()}, name="Result")


def reconciliation(port, budget, universe):
    purchases = port["Value"].sum()
    fees = fees_cad(port["Shares"], universe.fx).sum()
    return pd.Series({
        "Initial budget": budget,
        "Stock purchases": purchases,
        "Transaction fees": fees,
        "Total spent": purchases + fees,
        "Remaining cash": budget - purchases - fees,
    }, name="Amount (CAD)")


def export_csv(port, client, out_dir=config.OUTPUT_DIR, group=config.GROUP):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"Stocks_Group_{group}_{client}.csv"
    port[["Ticker", "Shares"]].to_csv(path, index=False)
    return path
