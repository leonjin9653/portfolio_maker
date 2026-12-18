"""Generate the charts and results tables used in the README (written to reports/).

Runs the same pipeline as main.py: walk-forward tuning for both clients (including the
2025+ hold-out), then the final portfolios, and saves:

    reports/growth_equity.png       Client A: growth of $1, tuned vs defaults vs equal weight
    reports/lowvol_volatility.png   Client B: rolling 6-month volatility vs the universe
    reports/risk_return.png         where each strategy lands on risk vs return
    reports/allocations.png         the final holdings of both clients
    reports/results.md              every table the README quotes
    reports/returns_*.csv           daily returns behind the charts
    reports/portfolio_*.csv         final holdings

    python scripts/make_report.py                 # full run (cached data, 40 trials per fold)
    python scripts/make_report.py --trials 10     # quicker, less thorough tuning
    python scripts/make_report.py --refresh       # re-download prices first
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from portfolio_maker import config  # noqa: E402
from portfolio_maker.constraints import sector_weights  # noqa: E402
from portfolio_maker.data import load_universe  # noqa: E402
from portfolio_maker.growth import GrowthModel  # noqa: E402
from portfolio_maker.indicators import build_indicators  # noqa: E402
from portfolio_maker.low_vol import LowVolModel  # noqa: E402
from portfolio_maker.portfolio import build_portfolio, validate_portfolio  # noqa: E402
from portfolio_maker.tuning import _fmt, walk_forward  # noqa: E402

REPORTS = config.ROOT / "reports"

# ---- chart style: light surface, recessive axes, text in text inks ----
SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
TUNED, DEFAULT, BENCH = "#257de0", "#f47230", "#8c8c8c"     # categorical slots 1-2 + neutral benchmark
HOLDOUT_FILL = "#f2f2f2"
LABELS = {"Tuned (walk-forward)": "Tuned (walk-forward)",
          "Default parameters": "Default parameters",
          "Equal-weight universe": "Equal-weight universe"}
STYLE = {"Tuned (walk-forward)": dict(color=TUNED, lw=2.0),
         "Default parameters": dict(color=DEFAULT, lw=2.0),
         "Equal-weight universe": dict(color=BENCH, lw=2.0, ls=(0, (4, 2)))}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.frameon": False,
})

PCT = "{:.1%}".format
FMT = {"Annual return": PCT, "Annual volatility": PCT, "Sharpe": "{:.2f}".format, "Max drawdown": PCT,
       "Avg 6-month return": PCT, "Worst 6-month return": PCT}


# ---------------------------------------------------------------- helpers

def full_returns(wf):
    """Development + hold-out daily returns per label, as one continuous series."""
    out = {}
    for label, dev in wf.returns.items():
        parts = [dev]
        if wf.holdout_returns:
            parts.append(wf.holdout_returns[label])
        r = pd.concat(parts)
        out[label] = r[~r.index.duplicated()].sort_index()
    return out


def shade_holdout(ax, wf, end):
    if not wf.holdout_returns:
        return
    start = pd.Timestamp(config.HOLDOUT_START)
    ax.axvspan(start, end, color=HOLDOUT_FILL, zorder=0, lw=0)
    ax.text(start + (end - start) / 2, 1.0, "hold-out\n(never tuned on)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=INK_2, fontsize=9)


def end_labels(ax, series, fmt, min_gap):
    """Label each line at its right end with its final value, nudging labels apart."""
    ends = sorted(((s.iloc[-1], name) for name, s in series.items()), key=lambda x: x[0])
    placed = []
    for value, name in ends:
        y = value if not placed else max(value, placed[-1] + min_gap)
        placed.append(y)
        x = series[name].index[-1] + pd.Timedelta(days=25)
        ax.text(x, y, fmt(value), va="center", fontsize=9.5, color=INK)
    return placed


def md_table(df, formats=None):
    df = df.copy()
    for col, f in (formats or {}).items():
        if col in df:
            df[col] = df[col].map(f)
    head = "| | " + " | ".join(df.columns) + " |"
    sep = "|---|" + "---|" * len(df.columns)
    rows = [f"| {idx} | " + " | ".join(str(v) for v in row) + " |" for idx, row in zip(df.index, df.values)]
    return "\n".join([head, sep] + rows)


# ---------------------------------------------------------------- charts

def chart_growth(wf, path):
    rets = full_returns(wf)
    wealth = {k: (1 + r).cumprod() for k, r in rets.items()}
    end = max(w.index[-1] for w in wealth.values())

    fig, ax = plt.subplots(figsize=(10, 5.2))
    shade_holdout(ax, wf, end)
    for label in ["Equal-weight universe", "Default parameters", "Tuned (walk-forward)"]:
        w = wealth[label]
        ax.plot(w.index, w.values, label=LABELS[label], **STYLE[label])
    lo, hi = ax.get_ylim()
    end_labels(ax, wealth, lambda v: f"${v:.2f}", min_gap=0.045 * (hi - lo))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.2f}"))
    ax.set_title("Client A (growth): growth of $1, out of sample")
    ax.set_xlim(right=end + pd.Timedelta(days=150))
    ax.legend(loc="upper left")
    ax.set_ylabel("Portfolio value")
    fig.text(0.01, 0.01, "Every point is out of sample: each year is traded with parameters tuned only on earlier "
             "years. 6-month holds, 6 staggered tranches, CAD.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_lowvol(wf, path):
    rets = full_returns(wf)
    window = config.HOLD_DAYS
    vol = {k: r.rolling(window).std().dropna() * (config.TRADING_DAYS ** 0.5) for k, r in rets.items()}
    end = max(v.index[-1] for v in vol.values())

    fig, ax = plt.subplots(figsize=(10, 5.2))
    shade_holdout(ax, wf, end)
    for label in ["Equal-weight universe", "Default parameters", "Tuned (walk-forward)"]:
        v = vol[label]
        ax.plot(v.index, v.values, label=LABELS[label], **STYLE[label])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0)
    ax.set_title("Client B (low volatility): rolling 6-month volatility, out of sample")
    ax.set_ylabel("Annualised volatility")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.0))
    fig.text(0.01, 0.01, f"Volatility of daily returns over a trailing {window}-day window. Lower is better "
             "for this client.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_risk_return(wf_g, wf_l, path):
    """Annual volatility vs annual return: development period filled, hold-out hollow."""
    # (label offset in points, horizontal alignment): A and B above-right, benchmark below
    points = [("Client A: growth", wf_g, "Tuned (walk-forward)", TUNED, (9, 8), "left"),
              ("Client B: low volatility", wf_l, "Tuned (walk-forward)", TUNED, (9, 8), "left"),
              ("Equal-weight universe", wf_g, "Equal-weight universe", BENCH, (0, -18), "center")]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for name, wf, label, color, offset, ha in points:
        dev = wf.table.loc[label]
        x0, y0 = dev["Annual volatility"], dev["Annual return"]
        ax.scatter(x0, y0, s=90, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        if wf.holdout_table is not None:
            ho = wf.holdout_table.loc[label]
            x1, y1 = ho["Annual volatility"], ho["Annual return"]
            ax.plot([x0, x1], [y0, y1], color=color, lw=1, alpha=0.5, zorder=2)
            ax.scatter(x1, y1, s=90, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=3)
        ax.annotate(name, xy=(x0, y0), xytext=offset, textcoords="offset points", fontsize=10, color=INK, ha=ha)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annual volatility (risk)")
    ax.set_ylabel("Annual return")
    ax.set_title("Risk vs return of each strategy, out of sample")
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK_2, markersize=9, label="Development (2019-2024)")]
    if wf_g.holdout_table is not None:
        handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=INK_2,
                                  markeredgewidth=2, markersize=9, label=f"Hold-out ({config.HOLDOUT_START[:4]}+)"))
    ax.legend(handles=handles, loc="lower right")
    ax.margins(0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_allocations(port_a, port_b, budget_a, budget_b, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    for ax, port, budget, title in [(axes[0], port_a, budget_a, "Client A: growth"),
                                    (axes[1], port_b, budget_b, "Client B: low volatility")]:
        p = port.sort_values("Weight")
        labels = [f"{t}  ·  {s}" for t, s in zip(p["Ticker"], p["Sector"])]
        ax.barh(labels, p["Weight"], color=TUNED, height=0.62, zorder=2)
        ax.axvline(config.MAX_STOCK_WEIGHT, color=INK_2, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.text(config.MAX_STOCK_WEIGHT, 1.0, " 15% cap", color=INK_2, fontsize=8.5, va="bottom",
                transform=ax.get_xaxis_transform())
        ax.set_xlim(0, config.MAX_STOCK_WEIGHT * 1.12)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
        invested = p["Value"].sum() / budget
        sub = f"{len(p)} stocks, ${budget:,.0f} budget"
        if invested < 0.99:
            sub += f", {invested:.0%} in stocks / {1 - invested:.0%} cash"
        ax.set_title(f"{title}\n", loc="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK_2, fontsize=9.5)
    fig.suptitle(f"Final portfolios on {config.END_DATE}", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- tables

def results_markdown(wf_g, wf_l, port_a, port_b, val_a, val_b, universe, seconds):
    lines = [f"# Results (generated by scripts/make_report.py in {seconds / 60:.0f} min)", "",
             f"Universe: {len(universe.tickers)} eligible stocks. Portfolio date {config.END_DATE}.", ""]
    for name, wf in [("Client A: growth", wf_g), ("Client B: low volatility", wf_l)]:
        lines += [f"## {name}", "", f"Development period {wf.dev_start.date()} to {wf.dev_end.date()}:", "",
                  md_table(wf.table, FMT), ""]
        if wf.holdout_table is not None:
            lines += [f"Hold-out {config.HOLDOUT_START} onward:", "", md_table(wf.holdout_table, FMT), ""]
        verdict = "beat" if wf.use_tuned else "did NOT beat"
        lines += [f"Tuning {verdict} the defaults in the development period. Final parameters: "
                  f"`{_fmt(wf.final_params)}`", "", "Parameters chosen per walk-forward year:", ""]
        lines += [f"- {y}: `{_fmt(p)}`" for y, p in wf.fold_params.items()] + [""]
    for name, port, val in [("A", port_a, val_a), ("B", port_b, val_b)]:
        show = port[["Ticker", "Sector", "Currency", "Weight"]].set_index("Ticker")
        lines += [f"## Client {name} final portfolio", "", md_table(show, {"Weight": PCT}), "",
                  "Sector weights:", "", md_table(sector_weights(port).to_frame("Weight"), {"Weight": PCT}), "",
                  "Validation:", "", md_table(val.to_frame()), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", default="competition")
    parser.add_argument("--trials", type=int, default=config.GROWTH_TRIALS)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--no-holdout", action="store_true", help="skip the 2025+ hold-out")
    args = parser.parse_args()
    holdout = not args.no_holdout
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)

    path = {"competition": config.TICKER_FILE, "extended": config.TICKER_FILE_EXTENDED}.get(args.tickers, args.tickers)
    universe = load_universe(path, refresh=args.refresh)
    indicators = build_indicators(universe)

    print("Client A walk-forward...")
    growth = GrowthModel(universe, indicators)
    wf_g = walk_forward(growth, args.trials, holdout=holdout)
    print("Client B walk-forward...")
    low_vol = LowVolModel(universe)
    wf_l = walk_forward(low_vol, None, holdout=holdout)

    date = growth.latest_date()
    weights_a = growth.weights(date, wf_g.final_params)
    weights_b = low_vol.weights(date, wf_l.final_params)
    port_a = build_portfolio(weights_a, config.BUDGET_A, universe)
    port_b = build_portfolio(weights_b, config.BUDGET_B, universe)
    val_a = validate_portfolio(port_a, config.BUDGET_A, universe, max(0.0, 1 - weights_a.sum()))
    val_b = validate_portfolio(port_b, config.BUDGET_B, universe, max(0.0, 1 - weights_b.sum()))

    for tag, wf in [("growth", wf_g), ("lowvol", wf_l)]:
        pd.DataFrame(full_returns(wf)).to_csv(REPORTS / f"returns_{tag}.csv")
    port_a.to_csv(REPORTS / "portfolio_A.csv", index=False)
    port_b.to_csv(REPORTS / "portfolio_B.csv", index=False)

    chart_growth(wf_g, REPORTS / "growth_equity.png")
    chart_lowvol(wf_l, REPORTS / "lowvol_volatility.png")
    chart_risk_return(wf_g, wf_l, REPORTS / "risk_return.png")
    chart_allocations(port_a, port_b, config.BUDGET_A, config.BUDGET_B, REPORTS / "allocations.png")

    md = results_markdown(wf_g, wf_l, port_a, port_b, val_a, val_b, universe, time.time() - t0)
    (REPORTS / "results.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved charts and tables to {REPORTS}")


if __name__ == "__main__":
    main()
