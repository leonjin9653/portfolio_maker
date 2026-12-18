"""Client B: greedy low-volatility selection, then constrained minimum-variance weights.

The covariance matrix is estimated from the last `cov_window` days of dividend-adjusted CAD
returns and shrunk with Ledoit-Wolf, which keeps a 10-20 stock covariance matrix stable when the
window is short. Selection greedily adds the stock that lowers equal-weight portfolio volatility
the most, until adding more would raise it (and the 10-stock minimum and sector limits are met).
Weights then minimise variance subject to `min_weight` <= w <= 15% and sectors <= 40%.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from . import config
from .constraints import check_sector_limit, sector_weights


@dataclass(frozen=True)
class LowVolParams:
    cov_window: int = config.LV_DEFAULTS["cov_window"]
    min_weight: float = config.LV_DEFAULTS["min_weight"]

    def as_dict(self):
        return asdict(self)


class LowVolModel:
    Params = LowVolParams
    space = config.LV_SPACE
    direction = "minimize"
    metric = "Volatility"

    def __init__(self, universe):
        self.returns = universe.returns
        self.prices_for_backtest = universe.adj_close
        self.dates = self.returns.index
        self.pos = {d: i for i, d in enumerate(self.dates)}
        self.sectors = universe.sectors
        self._selection = {}
        self._cache = {}

    def first_date(self):
        windows = config.LV_SPACE["cov_window"][1]
        start = max(windows) + 1
        coverage = self.returns.notna().rolling(max(windows)).mean() >= config.LV_MIN_COVERAGE
        enough = np.flatnonzero(coverage.sum(axis=1).to_numpy() >= config.MIN_UNIVERSE)
        return self.dates[max(start, enough[0])]

    def latest_date(self):
        return self.dates[-1]

    # ---- covariance & selection (cached per date and window; the weight floor does not affect it) ----
    def covariance(self, date, window):
        i = self.pos[date]
        rets = self.returns.iloc[max(0, i - window + 1):i + 1]
        usable = rets.columns[rets.notna().mean() >= config.LV_MIN_COVERAGE]
        usable = [t for t in usable if self.sectors.get(t)]
        X = rets[usable].dropna()
        cov = LedoitWolf().fit(X.to_numpy()).covariance_
        return pd.DataFrame(cov, index=usable, columns=usable)

    def _over_cap(self, counts, n):
        return {s for s, c in counts.items() if c / n > config.MAX_SECTOR_WEIGHT + 1e-9}

    def select(self, date, window, verbose=False):
        key = (date, window)
        if key in self._selection:
            return self._selection[key]

        cov = self.covariance(date, window)
        C = cov.to_numpy()
        names = list(cov.index)
        sector = [self.sectors[t] for t in names]

        selected, counts = [], {}
        total, current_vol = 0.0, np.inf      # total = 1' C_SS 1 for the selected set
        col_sum = np.zeros(len(names))         # sum over selected of C[s, :]
        while len(selected) < config.MAX_STOCKS:
            over = self._over_cap(counts, len(selected)) if selected else set()
            base = [k for k in range(len(names)) if k not in selected
                    and counts.get(sector[k], 0) < config.LV_MAX_PER_SECTOR]
            cands = [k for k in base if sector[k] not in over] or base
            if not cands:
                break
            cands = np.array(cands)
            vols = np.sqrt(total + 2 * col_sum[cands] + C[cands, cands]) / (len(selected) + 1)
            best = int(cands[np.argmin(vols)])
            best_vol = float(vols.min())

            raises_vol = best_vol >= current_vol
            sectors_ok = bool(selected) and not over
            if raises_vol and sectors_ok and len(selected) >= config.MIN_STOCKS:
                if verbose:
                    print(f"  stop: adding {names[best]} would raise vol to {best_vol:.5f}")
                break
            total += 2 * col_sum[best] + C[best, best]
            col_sum += C[best]
            selected.append(best)
            counts[sector[best]] = counts.get(sector[best], 0) + 1
            current_vol = best_vol
            if verbose:
                print(f"  N={len(selected):2d}  added {names[best]:8s} ({sector[best]})  "
                      f"daily vol={current_vol:.5f}")

        picks = [names[k] for k in selected]
        self._selection[key] = (picks, cov.loc[picks, picks])
        return self._selection[key]

    # ---- weighting ----
    def min_var_weights(self, cov, min_weight, hi=config.MAX_STOCK_WEIGHT, sector_max=config.MAX_SECTOR_WEIGHT):
        tickers = list(cov.index)
        n = len(tickers)
        lo = min(min_weight, 1 / n)
        C = cov.to_numpy() * config.TRADING_DAYS * 100   # annualised and rescaled for SLSQP

        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
        for s in {self.sectors[t] for t in tickers}:
            mask = np.array([self.sectors[t] == s for t in tickers], dtype=float)
            cons.append({"type": "ineq", "fun": lambda w, m=mask: sector_max - m @ w, "jac": lambda w, m=mask: -m})

        res = minimize(lambda w: w @ C @ w, np.ones(n) / n, jac=lambda w: 2 * C @ w,
                       bounds=[(lo, hi)] * n, constraints=cons, method="SLSQP",
                       options={"ftol": 1e-12, "maxiter": 500})
        if not res.success:
            raise ValueError("Min-variance optimization failed: " + res.message)
        w = np.clip(res.x, lo, hi)
        return pd.Series(w / w.sum(), index=tickers)

    def weights(self, date, params, verbose=False):
        key = (date, params)
        if key not in self._cache:
            picks, cov = self.select(date, params.cov_window, verbose=verbose)
            if len(picks) < config.MIN_STOCKS:
                raise ValueError(f"{date.date()}: only {len(picks)} low-vol stocks selected")
            self._cache[key] = self.min_var_weights(cov, params.min_weight)
        return self._cache[key]

    def check(self, weights):
        port = pd.DataFrame({"Sector": [self.sectors[t] for t in weights.index], "Weight": weights.values})
        problems = []
        if not (config.MIN_STOCKS <= len(weights) <= config.MAX_STOCKS):
            problems.append(f"N={len(weights)} outside [{config.MIN_STOCKS}, {config.MAX_STOCKS}]")
        if weights.max() > config.MAX_STOCK_WEIGHT + 1e-9:
            problems.append("a weight is above the stock cap")
        if not check_sector_limit(port):
            problems.append(f"sector over cap: {sector_weights(port).to_dict()}")
        return problems
