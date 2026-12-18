"""Client A: trend-confirmed momentum, tuned walk-forward to maximise the Sharpe ratio.

At each rebalance date every stock gets a score from two point-in-time signals:

* risk-adjusted momentum: return over `mom_lookback` days ending one month ago, divided by
  annualised volatility (z-scored across stocks);
* signed trend strength: ADX x DI spread / 100 for `trend_period` (z-scored). ADX alone says how
  strong a trend is; multiplying by the DI spread gives it a direction, so down-trends score low.

score = (1 - trend_weight) * z(momentum / vol) + trend_weight * z(trend)

Stocks with positive momentum AND a positive DI spread are preferred. The top `n_holdings`
preferred stocks are bought (at most 40% of the names from one sector); only if fewer than
MIN_STOCKS qualify is the portfolio topped up with the best-scoring remaining stocks.
Optional extras, each switched on by a tuned parameter:

* `lowvol_weight` adds z(-volatility) to the score (momentum and low volatility diversify each other).
* `weighting`: "rank" blends equal weight with score-rank weight, scaled by volatility^-vol_tilt,
  then caps. "mean_var" solves a mean-variance problem on a Ledoit-Wolf covariance matrix, so
  correlated picks (e.g. four healthcare names) share risk instead of stacking it.
* `vol_target` scales the stock exposure down to min(1, target / recent portfolio volatility);
  the rest is held as cash.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from . import config
from .constraints import cap_sector_array, cap_stock_array


@dataclass(frozen=True)
class GrowthParams:
    mom_lookback: int = config.GROWTH_DEFAULTS["mom_lookback"]
    trend_period: str = config.GROWTH_DEFAULTS["trend_period"]
    trend_weight: float = config.GROWTH_DEFAULTS["trend_weight"]
    n_holdings: int = config.GROWTH_DEFAULTS["n_holdings"]
    score_blend: float = config.GROWTH_DEFAULTS["score_blend"]
    vol_tilt: float = config.GROWTH_DEFAULTS["vol_tilt"]
    lowvol_weight: float = config.GROWTH_DEFAULTS["lowvol_weight"]
    weighting: str = config.GROWTH_DEFAULTS["weighting"]
    alpha_strength: float = config.GROWTH_DEFAULTS["alpha_strength"]
    vol_target: float = config.GROWTH_DEFAULTS["vol_target"]

    def as_dict(self):
        return asdict(self)


def _zscore(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


class GrowthModel:
    Params = GrowthParams
    space = config.GROWTH_SPACE
    direction = "maximize"
    metric = "Sharpe"

    def __init__(self, universe, indicators):
        self.prices = universe.adj_close
        self.prices_for_backtest = self.prices
        self.dates = self.prices.index
        self.tickers = list(self.prices.columns)
        self.sectors = np.array([universe.sectors[t] for t in self.tickers], dtype=object)
        self.sector_codes, _ = pd.factorize(pd.Series(self.sectors))
        self.pos = {d: i for i, d in enumerate(self.dates)}

        vol = universe.returns.rolling(config.VOL_WINDOW, min_periods=int(config.VOL_WINDOW * 0.8)).std()
        self.vol = (vol * np.sqrt(config.TRADING_DAYS)).to_numpy()

        lookbacks = set(config.GROWTH_SPACE["mom_lookback"][1]) | {config.GROWTH_DEFAULTS["mom_lookback"]}
        skipped = self.prices.shift(config.MOM_SKIP)
        self.mom = {lb: (skipped / self.prices.shift(config.MOM_SKIP + lb) - 1).to_numpy() for lb in lookbacks}

        self.trend, self.di = {}, {}
        for label in config.ADX_PERIODS:
            di = indicators[f"DI spread {label}"].reindex(columns=self.tickers)
            adx = indicators[f"adx {label}"].reindex(columns=self.tickers)
            self.di[label] = di.to_numpy()
            self.trend[label] = (adx * di / 100).to_numpy()
        self.beta = indicators["Beta"].reindex(columns=self.tickers)
        self.returns = universe.returns.reindex(columns=self.tickers).to_numpy()
        self._cache = {}
        self._cov_cache = {}

    # ---- dates ----
    def first_date(self):
        """First date with complete signals (longest lookbacks) for at least MIN_UNIVERSE stocks."""
        ok = ~np.isnan(self.vol)
        ok &= ~np.isnan(self.mom[max(self.mom)])
        for label in self.trend:
            ok &= ~np.isnan(self.trend[label])
        enough = np.flatnonzero(ok.sum(axis=1) >= config.MIN_UNIVERSE)
        if len(enough) == 0:
            raise ValueError("Not enough history for the growth signals")
        return self.dates[enough[0]]

    def latest_date(self):
        return self.dates[-1]

    # ---- scoring ----
    def _signals(self, date, params):
        """Column numbers of stocks with complete data at `date`, and their signal arrays."""
        i = self.pos[date]
        mom = self.mom[params.mom_lookback][i]
        vol, trend = self.vol[i], self.trend[params.trend_period][i]
        di = self.di[params.trend_period][i]
        idx = np.flatnonzero(~(np.isnan(mom) | np.isnan(vol) | np.isnan(trend) | np.isnan(di)) & (vol > 0))
        mom, vol, trend, di = mom[idx], vol[idx], trend[idx], di[idx]
        score = (1 - params.trend_weight) * _zscore(mom / vol) + params.trend_weight * _zscore(trend)
        if params.lowvol_weight > 0:
            score = score + params.lowvol_weight * _zscore(-vol)
        return idx, mom, vol, trend, di, score

    def scores(self, date, params):
        """Signal table for all stocks with complete data at `date`, best score first."""
        idx, mom, vol, trend, di, score = self._signals(date, params)
        table = pd.DataFrame({
            "Sector": self.sectors[idx],
            "Momentum": mom,
            "Volatility": vol,
            "DI spread": di,
            "Trend": trend,
            "Score": score,
            "Preferred": (mom > 0) & (di > 0),
        }, index=[self.tickers[k] for k in idx])
        return table.sort_values("Score", ascending=False)

    @staticmethod
    def _take(order, codes, target, limit, picks=None):
        """Walk `order` (best first), adding names until `target`, at most `limit` per sector."""
        picks = list(picks or [])
        counts = {}
        for k in picks:
            counts[codes[k]] = counts.get(codes[k], 0) + 1
        for k in order:
            if len(picks) >= target:
                break
            if k not in picks and counts.get(codes[k], 0) < limit:
                picks.append(k)
                counts[codes[k]] = counts.get(codes[k], 0) + 1
        return picks

    def select(self, order, preferred, codes, n):
        """Best preferred stocks (positions into `order`'s arrays), sector-limited so the 40% cap
        is always feasible; topped up with the best other stocks only to reach MIN_STOCKS."""
        pref = [k for k in order if preferred[k]]
        rest = [k for k in order if not preferred[k]]
        target = n
        while True:
            limit = max(1, int(config.MAX_SECTOR_WEIGHT * target + 1e-9))
            picks = self._take(pref, codes, target, limit)
            if len(picks) < config.MIN_STOCKS:
                fill_limit = max(1, int(config.MAX_SECTOR_WEIGHT * config.MIN_STOCKS + 1e-9))
                picks = self._take(rest, codes, config.MIN_STOCKS, fill_limit, picks)
            k = max(len(picks), config.MIN_STOCKS)
            if len(picks) >= target or k >= target:
                return picks
            target = k   # fewer qualified than planned: redo with the sector limit for the smaller size

    def weights(self, date, params):
        key = (date, params)
        if key not in self._cache:
            self._cache[key] = self._weights(date, params)
        return self._cache[key]

    def _weights(self, date, params):
        idx, mom, vol, trend, di, score = self._signals(date, params)
        order = np.argsort(-score, kind="stable")
        codes = self.sector_codes[idx]
        picks = self.select(order, (mom > 0) & (di > 0), codes, params.n_holdings)
        if len(picks) < config.MIN_STOCKS:
            raise ValueError(f"{date.date()}: only {len(picks)} stocks available")
        picks = np.array(picks)
        cols = idx[picks]
        if params.weighting == "mean_var":
            w = self._mean_var(date, cols, vol[picks], score[picks], codes[picks], params.alpha_strength)
        else:
            w = self._rank_weights(vol[picks], codes[picks], params)
        if params.vol_target > 0:
            w = w * self._exposure(date, cols, w, params.vol_target)
        return pd.Series(w, index=[self.tickers[j] for j in cols])

    @staticmethod
    def _rank_weights(vol, codes, params):
        k = len(vol)
        rank_w = np.arange(k, 0, -1) / (k * (k + 1) / 2)       # best pick gets the largest share
        w = (1 - params.score_blend) / k + params.score_blend * rank_w
        if params.vol_tilt > 0:
            w = w * (vol / np.median(vol)) ** -params.vol_tilt
            w = w / w.sum()
        return cap_sector_array(cap_stock_array(w), codes)

    # ---- covariance-aware weighting (idea 1) ----
    def _covariance(self, date):
        """Ledoit-Wolf covariance (annualised) of all stocks with enough data, cached per date."""
        if date not in self._cov_cache:
            i = self.pos[date]
            window = self.returns[max(0, i - config.GROWTH_COV_WINDOW + 1):i + 1]
            ok = np.flatnonzero(np.mean(~np.isnan(window), axis=0) >= 0.8)
            X = np.nan_to_num(window[:, ok])
            cov = LedoitWolf().fit(X).covariance_ * config.TRADING_DAYS
            self._cov_cache[date] = ({c: k for k, c in enumerate(ok)}, cov)
        return self._cov_cache[date]

    def _mean_var(self, date, cols, vol, score, codes, strength):
        """max  alpha.w - 1/2 w'Cw  with floor <= w <= 15%, sectors <= 40%, sum(w) = 1.

        alpha = strength * ALPHA_SCALE * vol * score: a stock's expected excess return grows with its
        score and its own volatility (a standard IC x vol x score forecast). strength 0 gives the
        minimum-variance mix of the picks.
        """
        where, cov = self._covariance(date)
        n = len(cols)
        if all(c in where for c in cols):
            k = [where[c] for c in cols]
            C = cov[np.ix_(k, k)]
        else:
            C = np.diag(vol ** 2)
        alpha = strength * config.ALPHA_SCALE * vol * score

        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
        for s in np.unique(codes):
            m = (codes == s).astype(float)
            cons.append({"type": "ineq", "fun": lambda w, m=m: config.MAX_SECTOR_WEIGHT - m @ w,
                         "jac": lambda w, m=m: -m})
        res = minimize(lambda w: 0.5 * w @ C @ w - alpha @ w, np.ones(n) / n,
                       jac=lambda w: C @ w - alpha, method="SLSQP", constraints=cons,
                       bounds=[(config.GROWTH_MIN_WEIGHT, config.MAX_STOCK_WEIGHT)] * n,
                       options={"ftol": 1e-10, "maxiter": 200})
        if not res.success:
            raise ValueError(f"{date.date()}: mean-variance weighting failed: {res.message}")
        w = np.clip(res.x, config.GROWTH_MIN_WEIGHT, config.MAX_STOCK_WEIGHT)
        return w / w.sum()

    # ---- volatility targeting (idea 7) ----
    def _exposure(self, date, cols, w, target):
        """Share of capital in stocks: min(1, target / volatility of these weights over recent days)."""
        if not config.ALLOW_CASH:
            return 1.0
        i = self.pos[date]
        window = np.nan_to_num(self.returns[max(0, i - config.VOL_TARGET_WINDOW + 1):i + 1][:, cols])
        realised = (window @ w).std() * np.sqrt(config.TRADING_DAYS)
        return float(min(1.0, target / realised)) if realised > 0 else 1.0

    def portfolio_beta(self, weights, date):
        return float((self.beta.loc[date, weights.index] * weights).sum())
