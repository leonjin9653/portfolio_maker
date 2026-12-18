"""All tunable constants in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TICKER_FILE = ROOT / "data" / "tickers.csv"                     # the competition list
TICKER_FILE_EXTENDED = ROOT / "data" / "tickers_extended.csv"   # S&P 100 + TSX 60 + the competition list
CACHE_DIR = ROOT / "data" / "cache"
OUTPUT_DIR = ROOT / "output"
GROUP = "04"

# ---- Data windows ----
# yfinance treats `end` as exclusive, so prices are downloaded through END_DATE + 1 day.
HISTORY_START = "2014-01-01"       # price history used for indicators and backtests
ELIGIBILITY_START = "2023-01-01"   # window used by the volume eligibility screen
END_DATE = "2026-11-25"            # portfolio date (purchase at this close)

# ---- Eligibility rules ----
ALLOWED_MARKETS = ("us_market", "ca_market")
ALLOWED_CURRENCIES = ("USD", "CAD")
MIN_AVG_VOLUME = 5000
MIN_MONTH_DAYS = 18        # months with fewer trading days are ignored in the volume average
MIN_HISTORY_DAYS = 252
MAX_STALE_DAYS = 7
TICKER_ALIASES = {"BK": "BNY"}   # renamed listings: symbol in tickers.csv -> current Yahoo symbol
INFO_RETRIES = 3          # Yahoo's .info lookup fails intermittently; retry before rejecting
RETRY_WAIT = 2.0           # seconds, multiplied by the attempt number

# ---- Portfolio rules (shared by both clients) ----
MIN_STOCKS = 10
MAX_STOCKS = 20
MAX_STOCK_WEIGHT = 0.15
MAX_SECTOR_WEIGHT = 0.40
TOL = 1e-6
MAX_CASH_LEFT = 0.01       # validation: at most 1% of the budget may stay uninvested

BUDGET_A = 1_000_000
BUDGET_B = 750_000
FEE_CAP = 2.15             # flat fee cap per trade (USD)
FEE_PER_SHARE = 0.001

# ---- Backtest ----
# Each portfolio is held HOLD_DAYS. The backtest runs TRANCHES staggered copies, one started every
# REBALANCE_STEP days, so results do not depend on the calendar day the strategy happens to start.
HOLD_DAYS = 126            # ~6 months
TRANCHES = 6
REBALANCE_STEP = HOLD_DAYS // TRANCHES   # 21 trading days (~monthly)
TRADING_DAYS = 252
RISK_FREE_RATE = 0.0       # annual, used in the Sharpe ratio
GATE_MARGIN = {"Sharpe": 0.0, "Volatility": 0.0}   # how much tuning must beat the defaults out of sample
MIN_UNIVERSE = 15          # first backtest date needs this many stocks with complete signals
WF_START_YEAR = 2019       # first out-of-sample year of the walk-forward test
TUNE_SEED = 0

# ---- Overfitting guard ----
# Development period: WF_START_YEAR up to HOLDOUT_START. Every comparison and the tuning gate use
# only this period. The hold-out is reported only with --holdout, once a configuration is chosen.
HOLDOUT_START = "2025-01-01"
TUNE_OBJECTIVE = "robust"  # "plain": one metric over the whole training period
                           # "robust": mean of the yearly metric, penalised by its spread across years
ROBUST_PENALTY = 0.5       # robust score = mean(yearly) -/+ ROBUST_PENALTY * std(yearly)
TOP_K_AVERAGE = 5          # tuned params = consensus of the best K trials (1 = single best trial)

# ---- Cash and volatility targeting ----
ALLOW_CASH = True          # lets client A hold cash when its volatility target is switched on
CASH_RATE = 0.0            # annual return on cash; kept equal to RISK_FREE_RATE
VOL_TARGET_WINDOW = 63     # days of returns used to estimate the portfolio's current volatility

# ---- Indicators ----
ADX_PERIODS = {"1M": 21, "3M": 63, "6M": 126}
BETA_WINDOW = 252
MOM_SKIP = 21              # momentum skips the most recent month (short-term reversal)
VOL_WINDOW = 126

# ---- Client A: growth (maximise Sharpe) ----
GROWTH_DEFAULTS = {
    "mom_lookback": 126,   # momentum formation period, trading days
    "trend_period": "3M",  # which ADX / DI spread to use
    "trend_weight": 0.5,   # score = (1 - w) * risk-adjusted momentum + w * signed trend strength
    "n_holdings": 15,
    "score_blend": 0.5,    # share of weight set by score rank (rest is equal weight)
    "vol_tilt": 0.0,       # weights scaled by volatility^-vol_tilt (0 = off, 1 = inverse-vol)
    "lowvol_weight": 0.0,  # weight of z(-volatility) added to the score (0 = off)
    "weighting": "rank",   # "rank": rank blend above; "mean_var": covariance-aware mean-variance
    "alpha_strength": 0.5, # mean_var only: 0 = minimum variance among picks, 1 = strong tilt to score
    "vol_target": 0.0,     # annual volatility target; exposure = min(1, target / recent vol); 0 = off
}
GROWTH_SPACE_ALL = {       # every idea; scripts/ablation.py tests subsets of this
    "mom_lookback": ("cat", [63, 126, 252]),
    "trend_period": ("cat", ["1M", "3M", "6M"]),
    "trend_weight": ("float", 0.0, 1.0),
    "n_holdings": ("int", MIN_STOCKS, MAX_STOCKS),
    "score_blend": ("float", 0.0, 1.0),
    "vol_tilt": ("float", 0.0, 1.0),
    "lowvol_weight": ("float", 0.0, 1.0),
    "weighting": ("cat", ["rank", "mean_var"]),
    "alpha_strength": ("float", 0.0, 1.0),
    "vol_target": ("cat", [0.0, 0.12, 0.15, 0.18]),
}
# Locked-in configuration (chosen on the 2019-2024 development period, before the hold-out was
# looked at): robust tuning + volatility target. lowvol_weight, weighting and alpha_strength are
# not tuned, so they stay at their defaults (off / rank weighting).
GROWTH_TUNED = ["mom_lookback", "trend_period", "trend_weight", "n_holdings", "score_blend", "vol_tilt", "vol_target"]
GROWTH_SPACE = {k: GROWTH_SPACE_ALL[k] for k in GROWTH_TUNED}
GROWTH_TRIALS = 40
GROWTH_COV_WINDOW = 252    # covariance lookback for mean_var weighting (Ledoit-Wolf shrunk)
GROWTH_MIN_WEIGHT = 0.01   # mean_var floor so every pick is actually held
ALPHA_SCALE = 0.10         # mean_var expected excess return = alpha_strength * ALPHA_SCALE * vol * score

# ---- Client B: low volatility (minimise realised volatility) ----
LV_MIN_COVERAGE = 0.9
LV_MAX_PER_SECTOR = 8
LV_DEFAULTS = {
    "cov_window": 63,      # covariance lookback, trading days
    "min_weight": 0.05,    # weight floor per stock (a strategy choice, not a rule)
}
LV_SPACE = {
    "cov_window": ("cat", [63, 126, 252]),
    "min_weight": ("cat", [0.0, 0.02, 0.05]),
}
