"""Which client A ideas help? Walk-forward results on the DEVELOPMENT period only (2019-2024).

Each variant tunes a different set of parameters; parameters outside the set stay at their
defaults (the previous strategy). The hold-out (2025+) is never touched here.

    .venv\\Scripts\\python scripts\\ablation.py                      # competition tickers
    .venv\\Scripts\\python scripts\\ablation.py --tickers extended
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from portfolio_maker import config  # noqa: E402
from portfolio_maker.data import load_universe  # noqa: E402
from portfolio_maker.growth import GrowthModel  # noqa: E402
from portfolio_maker.indicators import build_indicators  # noqa: E402
from portfolio_maker.tuning import walk_forward  # noqa: E402

BASE = ["mom_lookback", "trend_period", "trend_weight", "n_holdings", "score_blend", "vol_tilt"]
VARIANTS = {
    "Previous strategy, plain tuning": (BASE, "plain"),
    "+ robust tuning (#9: yearly score + top-5 consensus)": (BASE, "robust"),
    "+ robust + mean-variance weights (#1)": (BASE + ["weighting", "alpha_strength"], "robust"),
    "+ robust + low-vol signal (#2)": (BASE + ["lowvol_weight"], "robust"),
    "+ robust + volatility target (#7)": (BASE + ["vol_target"], "robust"),
    "All ideas, plain tuning": (list(config.GROWTH_SPACE_ALL), "plain"),
    "All ideas, robust tuning": (list(config.GROWTH_SPACE_ALL), "robust"),
}
COLS = ["Annual return", "Annual volatility", "Sharpe", "Max drawdown", "Worst 6-month return"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="competition")
    parser.add_argument("--trials", type=int, default=config.GROWTH_TRIALS)
    args = parser.parse_args()
    path = {"competition": config.TICKER_FILE, "extended": config.TICKER_FILE_EXTENDED}.get(args.tickers, args.tickers)

    universe = load_universe(path)
    print(f"{len(universe.tickers)} eligible tickers")
    model = GrowthModel(universe, build_indicators(universe))

    rows, last = {}, None
    for name, (keys, objective) in VARIANTS.items():
        t0 = time.time()
        model.space = {k: config.GROWTH_SPACE_ALL[k] for k in keys}
        top_k = 1 if objective == "plain" else config.TOP_K_AVERAGE   # plain = previous procedure: single best trial
        wf = walk_forward(model, args.trials, objective=objective, top_k=top_k, final=False, log=lambda *a: None)
        rows[name] = wf.table.loc["Tuned (walk-forward)", COLS]
        last = wf
        last_year = max(wf.fold_params)
        print(f"{name}: Sharpe {rows[name]['Sharpe']:.3f} ({time.time() - t0:.0f}s); "
              f"{last_year} params: {wf.fold_params[last_year].as_dict()}", flush=True)
    rows["Defaults (no tuning)"] = last.table.loc["Default parameters", COLS]
    rows["Equal-weight universe"] = last.table.loc["Equal-weight universe", COLS]

    table = pd.DataFrame(rows).T
    print(f"\nDevelopment period {last.dev_start.date()} -> {last.dev_end.date()}, {args.tickers} tickers:")
    print(table.to_string(float_format="{:.4f}".format))
    out = config.OUTPUT_DIR / f"ablation_{Path(path).stem}.csv"
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(out)
    print("Saved", out)


if __name__ == "__main__":
    main()
