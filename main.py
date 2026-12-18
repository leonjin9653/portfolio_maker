"""Build both client portfolios end to end.

    python main.py                # full run (uses cached data when available)
    python main.py --refresh      # re-download prices and ticker info
    python main.py --quiet        # hide per-trial tuning and greedy-selection logs
    python main.py --trials 20    # growth tuning trials per walk-forward fold
    python main.py --tickers extended   # S&P 100 + TSX 60 universe instead of the competition list
    python main.py --holdout      # also report the locked 2025+ hold-out (do this once, at the end)
"""
import argparse

import pandas as pd

from portfolio_maker import config
from portfolio_maker.constraints import sector_weights
from portfolio_maker.data import load_universe
from portfolio_maker.growth import GrowthModel
from portfolio_maker.indicators import build_indicators
from portfolio_maker.low_vol import LowVolModel
from portfolio_maker.portfolio import build_portfolio, export_csv, reconciliation, validate_portfolio
from portfolio_maker.tuning import _fmt, metric_column, walk_forward

PCT = "{:.2%}".format
METRIC_FORMATS = {"Annual return": PCT, "Annual volatility": PCT, "Sharpe": "{:.2f}".format,
                  "Max drawdown": PCT, "Avg 6-month return": PCT, "Worst 6-month return": PCT}


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def _metric_table(table):
    table = table.copy()
    for col, fmt in METRIC_FORMATS.items():
        table[col] = table[col].map(fmt)
    return table.to_string()


def show_walk_forward(model, wf):
    print(f"\nDevelopment period (out of sample), {wf.dev_start.date()} -> {wf.dev_end.date()} "
          f"({config.HOLD_DAYS}-day holds, {config.TRANCHES} staggered tranches):")
    print(_metric_table(wf.table))
    if wf.holdout_table is not None:
        print(f"\nHOLD-OUT, {config.HOLDOUT_START} -> {model.latest_date().date()} (never used for decisions):")
        print(_metric_table(wf.holdout_table))
    col = metric_column(model)
    if wf.use_tuned:
        print(f"\nTuning beat the defaults on {col} in the development period -> final parameters tuned on "
              f"all data (score {wf.in_sample_score:.3f}):\n  {_fmt(wf.final_params)}")
    else:
        print(f"\nTuning did NOT beat the defaults on {col} in the development period -> using defaults:"
              f"\n  {_fmt(wf.final_params)}")


def run_growth(universe, indicators, args):
    section("Client A - Growth (maximise Sharpe over ~6-month holds)")
    model = GrowthModel(universe, indicators)
    print("Walk-forward tuning:")
    wf = walk_forward(model, args.trials, holdout=args.holdout)
    show_walk_forward(model, wf)

    date = model.latest_date()
    weights = model.weights(date, wf.final_params)
    print(f"\nSignals on {date.date()} for the picks:")
    scores = model.scores(date, wf.final_params).loc[weights.index]
    print(scores.assign(Weight=weights).to_string(float_format="{:.3f}".format))
    print(f"Portfolio beta vs universe: {model.portfolio_beta(weights, date):.2f}")
    print(f"Stock exposure: {weights.sum():.1%}" + (f" (cash {1 - weights.sum():.1%}, volatility target "
          f"{wf.final_params.vol_target:.0%})" if weights.sum() < 1 - 1e-9 else ""))
    return weights


def run_low_vol(universe, args):
    section("Client B - Low volatility (minimise realised volatility over ~6-month holds)")
    model = LowVolModel(universe)
    print("Walk-forward tuning (grid search):")
    wf = walk_forward(model, None, holdout=args.holdout)
    show_walk_forward(model, wf)

    date = model.latest_date()
    print(f"\nGreedy selection on {date.date()}:")
    model._selection.pop((date, wf.final_params.cov_window), None)   # re-run so the log prints
    model._cache.pop((date, wf.final_params), None)
    weights = model.weights(date, wf.final_params, verbose=args.verbose)
    problems = model.check(weights)
    print("Model checks:", "; ".join(problems) if problems else f"passed ({len(weights)} stocks)")
    return weights


def report(client, weights, budget, universe):
    section(f"Client {client} - final portfolio")
    port = build_portfolio(weights, budget, universe)
    print(port.to_string(formatters={"Price": "{:,.2f}".format, "Shares": "{:,.6f}".format,
                                     "Value": "${:,.2f}".format, "Weight": PCT}))
    print("\nSector weights:\n" + sector_weights(port).map(PCT).to_string())
    print("\nBudget reconciliation:\n" + reconciliation(port, budget, universe).map("${:,.2f}".format).to_string())
    target_cash = max(0.0, 1 - weights.sum())
    print("\nValidation:\n" + validate_portfolio(port, budget, universe, target_cash).to_string())
    print("\nSaved", export_csv(port, client))
    return port


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="re-download data instead of using the cache")
    parser.add_argument("--trials", type=int, default=config.GROWTH_TRIALS)
    parser.add_argument("--tickers", default="competition",
                        help="'competition' (data/tickers.csv), 'extended' (data/tickers_extended.csv) or a CSV path")
    parser.add_argument("--holdout", action="store_true", help="also report the locked hold-out period")
    args = parser.parse_args()
    args.verbose = not args.quiet
    pd.set_option("display.width", 160)

    section("Data")
    path = {"competition": config.TICKER_FILE, "extended": config.TICKER_FILE_EXTENDED}.get(args.tickers, args.tickers)
    universe = load_universe(path, refresh=args.refresh)
    print(f"Eligible ({len(universe.tickers)}):", universe.tickers)
    indicators = build_indicators(universe)

    weights_a = run_growth(universe, indicators, args)
    weights_b = run_low_vol(universe, args)
    report("A", weights_a, config.BUDGET_A, universe)
    report("B", weights_b, config.BUDGET_B, universe)


if __name__ == "__main__":
    main()
