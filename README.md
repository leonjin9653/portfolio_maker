# Portfolio Maker: Constrained Portfolio Optimization for Two Clients

A Python robo-advisor that builds two rule-compliant stock portfolios for clients with opposite goals: one wants the best risk-adjusted growth, the other wants the lowest possible volatility. It screens a universe of US and Canadian stocks, constructs each portfolio with constrained optimization, tunes every choice with Bayesian optimization under walk-forward validation, then sizes real share counts in CAD after fees and checks every rule from scratch before exporting.

Built for the CFM 101 term project at the University of Waterloo.

![Final portfolios of both clients](reports/allocations.png)

## The problem

Each client gets a portfolio bought at one date's close and held for about six months. Both portfolios have to follow the same rules:

| Rule | Limit |
|---|---|
| Number of stocks | 10 to 20 |
| Weight of any one stock | at most 15% |
| Weight of any one sector | at most 40% |
| Eligible stocks | US- or Canadian-listed equities, average daily volume of 5,000 or more |
| Trading fees | min($2.15, $0.001 × shares) USD per trade |
| Budget | $1,000,000 CAD (Client A), $750,000 CAD (Client B) |

| | Client A: growth | Client B: low volatility |
|---|---|---|
| Objective | maximise the Sharpe ratio | minimise realised volatility |
| Selection | ranks the universe on a trend-confirmed momentum score | greedily adds whichever stock lowers portfolio volatility most |
| Weighting | rank-blended weights (optionally mean-variance), then stock and sector caps | constrained minimum variance (SLSQP) |
| Tuning | Bayesian optimization (Optuna TPE), 7 parameters | grid search, 2 parameters |

## How it works

```mermaid
flowchart LR
    A[Ticker list] --> B[Download & cache<br/>prices + metadata]
    B --> C[Eligibility screen<br/>market, currency, volume,<br/>sector, history]
    C --> D[Convert to CAD<br/>dividend-adjusted]
    D --> E[Client A<br/>growth model]
    D --> F[Client B<br/>low-vol model]
    E --> G[Walk-forward tuning<br/>+ overfitting gate]
    F --> G
    G --> H[Size shares<br/>after fees]
    H --> I[Validate every rule<br/>from share counts]
    I --> J[Export CSV]
```

### 1. Data and eligibility (`data.py`)
Prices come from Yahoo Finance via `yfinance` and are cached on disk. Each ticker is screened on quote type, market, currency, sector, average volume (counting only full trading months) and price history, with retries and a fallback to price metadata when Yahoo's `.info` lookup is incomplete. USD prices are converted to CAD with the daily exchange rate, so currency moves are part of every return and volatility number. Unadjusted closes size purchases; dividend-adjusted closes drive all returns.

### 2. Client A: growth (`growth.py`)
Every stock gets a score from two point-in-time signals: risk-adjusted momentum (return over a lookback, skipping the last month, divided by volatility) and signed trend strength (ADX × DI spread). The best-scoring stocks are picked with a sector limit that keeps the 40% cap feasible. Weights come from one of two methods:

- **Rank weighting:** a blend of equal weight and score-rank weight, optionally tilted toward lower-volatility names, then passed through iterative stock and sector caps (`constraints.py`).
- **Mean-variance:** maximise `alpha·w − ½ wᵀΣw` with SLSQP on a Ledoit-Wolf shrunk covariance matrix, so correlated picks share risk instead of stacking it.

An optional **volatility target** scales stock exposure down to `min(1, target / recent volatility)` and holds the rest in cash. Rank weighting and the volatility target are in the tuned configuration; mean-variance weighting was tested in the ablation and left switched off. In practice the tuner turned the volatility target on only in 2019, so the final portfolio is fully invested.

### 3. Client B: low volatility (`low_vol.py`)
1. Estimate the covariance matrix of all eligible stocks from recent daily returns, shrunk with **Ledoit-Wolf** so a short window still gives a stable estimate.
2. **Greedy selection:** start empty and keep adding the stock that lowers the equal-weight portfolio's volatility the most. Stop once another addition would raise it, the 10-stock minimum is met and no sector is over its cap. Each candidate's effect on portfolio variance is updated incrementally rather than recomputed from scratch.
3. **Constrained minimum variance:** minimise `wᵀΣw` with SLSQP subject to full investment, a weight floor, the 15% stock cap and a linear constraint for each sector.

### 4. Backtesting (`backtest.py`)
The strategy is re-run every month. Each portfolio is held for six months, so six staggered tranches overlap and results don't depend on which calendar day the strategy happens to start. Indicators such as ADX and beta are computed point in time, so no backtest date sees future data.

### 5. Guarding against overfitting (`tuning.py`)
With 7 tunable parameters it is easy to find settings that look great in hindsight. Five guards keep the results honest:

| Guard | What it does |
|---|---|
| **Walk-forward tuning** | For each year from 2019, parameters are tuned only on earlier data and then traded for that year. The stitched-together years are a true out-of-sample record of the *tuning procedure*. |
| **Locked hold-out** | 2025 onward was never used for any design decision. It was reported only after the configuration was locked. |
| **Tuning gate** | Tuned parameters are used only if they beat the fixed defaults out of sample. Otherwise the defaults stay. |
| **Robust objective** | Each trial is scored on the mean of its yearly metric minus a penalty for how much it varies, so one lucky year can't win the search. |
| **Top-5 consensus** | Client A's final parameters average the best five trials (majority vote for categorical choices) instead of trusting the single best. |

`scripts/ablation.py` runs the same walk-forward on each idea separately (mean-variance weights, low-volatility signal, volatility target, robust vs plain tuning) to check which ones actually help.

### 6. Sizing, validation and export (`portfolio.py`)
Share counts are sized at the latest close after reserving the maximum possible fee for every trade. Validation then recomputes everything from the share counts and raw prices, never from the columns the sizing step produced, so a sizing bug can't hide behind a check that only re-reads its own output.

## Results

Every number below is out of sample: each year is traded with parameters tuned only on earlier years. The development period is 2019–2024; the hold-out is 2025 to the portfolio date (Nov 2026). Full tables, the parameters chosen each year and the final holdings are in **[reports/results.md](reports/results.md)**.

### Client B: low volatility, the clear win

| | Low-vol strategy | Equal-weight universe |
|---|---|---|
| Annual volatility, development | **16.3%** | 19.4% |
| Annual volatility, hold-out | **10.9%** | 15.4% |
| Max drawdown, development | −28.1% | −28.4% |
| Max drawdown, hold-out | **−10.7%** | −17.0% |

![Client B: rolling volatility](reports/lowvol_volatility.png)

- Volatility was about 16% lower than equal weight in development and 29% lower in the hold-out, the client's actual objective.
- **It barely helped in the 2020 crash.** Rolling volatility peaked near 43% against 46% for the universe, and the max drawdown was almost the same. In a crash, stocks fall together and diversification stops working, so a covariance estimated from calm months underestimates the risk.
- **Tuning didn't help, and the gate caught it.** Tuned and default settings tied on development volatility (16.3% each), so the tuning gate kept the defaults.

### Client A: growth, no reliable edge

| Sharpe ratio | Tuned | Defaults | Equal-weight universe |
|---|---|---|---|
| Development (2019–2024) | **0.92** | 0.88 | 0.87 |
| Hold-out (2025+) | 0.97 | 1.02 | **1.04** |

![Client A: growth of $1](reports/growth_equity.png)

- In development, tuning raised the Sharpe ratio slightly, mostly by lowering volatility (18.2% vs 19.8% for the defaults) and the max drawdown (−24.8% vs −27.0%).
- **In the hold-out it trailed both the defaults and plain equal weight.** The development gain was small enough to be noise, and the strategy shows no dependable edge over holding every stock equally.
- The tuned parameters also jumped around from year to year (12 to 20 holdings, trend weight from 0.11 to 0.50), a sign that many settings score about the same.

That's the reason for the hold-out: the tuned growth strategy looked better on 2019–2024, and the untouched data says it wasn't.

![Risk vs return of each strategy](reports/risk_return.png)

## Limitations

- **Survivorship bias.** The universe is a list of companies that exist today, so the backtest never holds a stock that later went bankrupt or was delisted. Historical returns are likely overstated, and the momentum strategy benefits most.
- **Same-close execution.** Signals and trades both use a rebalance day's close. Trading at the next open would be more realistic.
- **Risk-free rate of 0%.** Sharpe ratios are measured against 0%, which flatters them when T-bills paid 4–5% (2023–24) and undervalues the cash held under the volatility target.
- **Market holidays.** US and Canadian prices sit on one shared calendar and are forward-filled, so a holiday in one market shows as a 0% day. This slightly lowers measured volatility and cross-market correlation.
- **Free data.** Yahoo Finance data is unofficial and occasionally incomplete. The pipeline retries and screens bad data, but can't fully verify it.

## Running it

```bash
pip install -r requirements.txt

python main.py                      # build both portfolios (uses cached data when available)
python main.py --refresh            # re-download prices and ticker info
python main.py --tickers extended   # S&P 100 + TSX 60 universe instead of the competition list
python main.py --holdout            # also report the locked 2025+ hold-out

python scripts/make_report.py       # regenerate the charts and tables in reports/
python scripts/ablation.py          # test each growth-model idea separately

pytest                              # unit tests
```

The final portfolios are written to `output/` as `Stocks_Group_04_A.csv` and `Stocks_Group_04_B.csv`. Every tunable constant lives in `portfolio_maker/config.py`.

## Repository layout

```
main.py                     command-line entry point: builds and reports both portfolios
portfolio_maker/
  config.py                 every rule, window and tunable constant in one place
  data.py                   ticker loading, eligibility screen, cached download, CAD conversion
  indicators.py             point-in-time ADX / DI and rolling beta
  growth.py                 Client A: scoring, sector-aware selection, rank / mean-variance weights
  low_vol.py                Client B: greedy selection, constrained minimum variance
  constraints.py            stock and sector cap algorithms
  backtest.py               staggered-tranche backtester and performance metrics
  tuning.py                 Optuna tuning, walk-forward, hold-out and tuning gate
  portfolio.py              share sizing, fees, independent validation, CSV export
scripts/
  make_report.py            charts and tables for this README
  ablation.py               which growth ideas help, tested one at a time
tests/                      unit tests: constraints, indicators, backtester, data and sizing
data/                       ticker lists (competition, extended)
reports/                    generated charts and results tables
```

## Built with

Python · pandas · NumPy · SciPy (SLSQP) · scikit-learn (Ledoit-Wolf) · Optuna · matplotlib · yfinance · pytest
