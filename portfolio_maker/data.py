"""Ticker loading, eligibility screening, cached price download and CAD conversion.

Price conventions
-----------------
* ``close``      unadjusted close in CAD: what a share costs, used to size purchases.
* ``adj_close``  dividend- and split-adjusted close in CAD: used for every return, volatility and
                 backtest number, so ex-dividend drops are not mistaken for losses.
* Wide tables sit on the union of US and Canadian trading days and are forward-filled, so a
  holiday in one market shows as a 0% day and the move is booked on the next trading day.
"""
import json
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

from . import config

PRICE_COLS = ["High", "Low", "Close", "Adj Close"]
INFO_KEYS = ("quoteType", "market", "currency")
CA_EXCHANGES = {"TOR", "TSX", "VAN", "CNQ", "NEO", "TSXV"}
US_EXCHANGES = {"NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS", "NYSE", "NASDAQ"}


@dataclass
class Universe:
    frames: dict          # ticker -> own-calendar DataFrame (native and CAD prices)
    currency: dict        # ticker -> "USD" / "CAD"
    info: dict            # ticker -> yfinance .info dict
    cadusd: pd.Series     # USD per CAD
    _tables: dict = field(default_factory=dict, repr=False)

    @property
    def tickers(self):
        return list(self.frames)

    @property
    def sectors(self):
        return {t: self.info[t].get("sector") for t in self.frames}

    def table(self, col):
        """Wide DataFrame (union calendar x tickers) of one column, forward-filled."""
        if col not in self._tables:
            wide = pd.DataFrame({t: f[col] for t, f in self.frames.items()}).sort_index()
            self._tables[col] = wide.ffill()
        return self._tables[col]

    @property
    def adj_close(self):
        return self.table("AdjClose_CAD")

    @property
    def close(self):
        return self.table("Close_CAD")

    @property
    def returns(self):
        if "_returns" not in self._tables:
            self._tables["_returns"] = self.adj_close.pct_change(fill_method=None)
        return self._tables["_returns"]

    def last_close(self, ticker, cad=True):
        return self.frames[ticker]["Close_CAD" if cad else "Close"].iloc[-1]

    @property
    def fx(self):
        """Latest USD per CAD."""
        return float(self.cadusd.iloc[-1])


# ---------------------------------------------------------------- tickers & cache

def read_tickers(path=config.TICKER_FILE, aliases=config.TICKER_ALIASES):
    """Read the ticker file, uppercase/strip symbols, apply renames, drop blanks and duplicates."""
    try:
        raw = pd.read_csv(path, header=None).dropna()
    except Exception as e:
        raise ValueError(f"Could not read ticker file: {path}") from e

    tickers = []
    for value in raw.iloc[:, 0]:
        symbol = str(value).strip().upper()
        if symbol in aliases:
            print(f"  {symbol} is now listed as {aliases[symbol]}")
            symbol = aliases[symbol]
        if symbol and symbol not in tickers:
            tickers.append(symbol)
    return tickers


def end_download_date():
    return (pd.Timestamp(config.END_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


class Cache:
    """Raw downloads stored under data/cache, reused while tickers and dates are unchanged."""

    def __init__(self, tickers, refresh=False, directory=config.CACHE_DIR):
        self.dir = directory
        self.key = {"tickers": sorted(tickers), "start": config.HISTORY_START, "end": config.END_DATE}
        meta = self.dir / "meta.json"
        self.valid = (not refresh and meta.exists()
                      and json.loads(meta.read_text()) == self.key)

    def load(self, name):
        path = self.dir / name
        if not self.valid or not path.exists():
            return None
        return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_pickle(path)

    def save(self, name, obj):
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / name
        if path.suffix == ".json":
            path.write_text(json.dumps(obj, default=str))
        else:
            pd.to_pickle(obj, path)

    def commit(self):
        self.save("meta.json", self.key)


# ---------------------------------------------------------------- downloads

def _ticker_table(raw, ticker):
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker not in raw.columns.get_level_values(0):
            return None
        table = raw[ticker].copy()
    else:
        table = raw.copy()
    table = table.dropna(how="all")
    return table if len(table) else None


def download_history(tickers):
    """One batch download of daily OHLCV (unadjusted, with Adj Close). Retries tickers that came back empty."""
    kwargs = dict(start=config.HISTORY_START, end=end_download_date(),
                  auto_adjust=False, progress=False)
    raw = yf.download(tickers, group_by="ticker", **kwargs)
    tables = {t: _ticker_table(raw, t) for t in tickers}

    for t in [t for t, tab in tables.items() if tab is None]:
        for attempt in range(config.INFO_RETRIES):
            time.sleep(config.RETRY_WAIT * attempt)
            try:
                single = yf.download(t, **kwargs)
                if isinstance(single.columns, pd.MultiIndex):
                    single.columns = single.columns.get_level_values(0)
                tables[t] = _ticker_table(single, t)
            except Exception:
                tables[t] = None
            if tables[t] is not None:
                break
    for t, tab in tables.items():
        if tab is not None:
            tab.index = pd.DatetimeIndex(tab.index).tz_localize(None).normalize()
    return tables


def _metadata_fallback(ticker):
    """Fill quoteType / currency / market from the price-history metadata when .info lacks them."""
    try:
        t = yf.Ticker(ticker)
        t.history(period="5d")
        meta = t.history_metadata or {}
    except Exception:
        return {}
    out = {}
    if meta.get("currency"):
        out["currency"] = meta["currency"]
    if meta.get("instrumentType"):
        out["quoteType"] = meta["instrumentType"]
    exchange = meta.get("exchangeName")
    if exchange in CA_EXCHANGES:
        out["market"] = "ca_market"
    elif exchange in US_EXCHANGES:
        out["market"] = "us_market"
    return out


def fetch_info(ticker):
    """yfinance .info with retries, then a metadata fallback for the keys the eligibility rules need."""
    info = {}
    for attempt in range(config.INFO_RETRIES):
        try:
            info = dict(yf.Ticker(ticker).info or {})
        except Exception:
            info = {}
        if all(info.get(k) for k in INFO_KEYS) and info.get("sector"):
            return info
        time.sleep(config.RETRY_WAIT * (attempt + 1))

    missing = [k for k in INFO_KEYS if not info.get(k)]
    if missing:
        filled = {k: v for k, v in _metadata_fallback(ticker).items() if k in missing}
        info.update(filled)
        if filled:
            info["_filled_from_metadata"] = sorted(filled)
    return info


def download_cadusd():
    rates = yf.Ticker("CADUSD=X").history(start=config.HISTORY_START, end=end_download_date())["Close"]
    rates.index = pd.DatetimeIndex(rates.index).tz_localize(None).normalize()
    rates = rates.replace([np.inf, -np.inf, 0], np.nan).dropna()
    if rates.empty:
        raise RuntimeError("CADUSD exchange rates could not be downloaded")
    return rates


# ---------------------------------------------------------------- eligibility

def average_daily_volume(volume, min_month_days=config.MIN_MONTH_DAYS):
    """Average daily volume, counting only months with at least `min_month_days` trading days."""
    dates = pd.to_datetime(volume.index)
    volume = volume.replace([np.inf, -np.inf], np.nan)
    volume = volume.where(volume >= 0)

    grouped = volume.groupby([dates.year, dates.month])
    days, totals = grouped.count(), grouped.sum()
    full = days >= min_month_days
    if days[full].sum() == 0:
        return None
    return totals[full].sum() / days[full].sum()


def clean_prices(table, cols=PRICE_COLS):
    table = table.copy()
    table[cols] = table[cols].replace([np.inf, -np.inf], np.nan)
    table = table.dropna(subset=cols)
    return table[(table[cols] > 0).all(axis=1)]


def check_eligibility(info, table, check_date=None):
    """Return (eligible, reason) for one ticker's info dict and raw price table."""
    check_date = check_date or pd.Timestamp(config.END_DATE)
    if table is None or table.empty:
        return False, "no price data (renamed or delisted?)"
    if info.get("quoteType") != "EQUITY":
        return False, f"quoteType is {info.get('quoteType')}"
    if info.get("market") not in config.ALLOWED_MARKETS:
        return False, f"market is {info.get('market')}"
    if info.get("currency") not in config.ALLOWED_CURRENCIES:
        return False, f"currency is {info.get('currency')}"
    if not info.get("sector"):
        return False, "no sector (the 40% sector rule cannot be checked)"
    if not all(c in table.columns for c in PRICE_COLS + ["Volume"]):
        return False, "missing price columns"

    window = table.loc[config.ELIGIBILITY_START:config.END_DATE]
    avg = average_daily_volume(window["Volume"])
    if avg is None:
        return False, "no full trading months"
    if avg < config.MIN_AVG_VOLUME:
        return False, f"average volume {avg:.0f} < {config.MIN_AVG_VOLUME}"

    prices = clean_prices(table)
    if len(prices) < config.MIN_HISTORY_DAYS:
        return False, "not enough price history"
    if (check_date - prices.index[-1]).days > config.MAX_STALE_DAYS:
        return False, "outdated price data"
    return True, ""


# ---------------------------------------------------------------- CAD conversion

def to_cad(table, currency, cadusd):
    """Add CAD columns. Adjusted High/Low use the same dividend factor as Adj Close."""
    table = clean_prices(table)
    if currency == "USD":
        rate = cadusd.reindex(cadusd.index.union(table.index)).sort_index().ffill().reindex(table.index)
    else:
        rate = pd.Series(1.0, index=table.index)
    factor = table["Adj Close"] / table["Close"]

    table["CADUSD"] = rate
    table["Close_CAD"] = table["Close"] / rate
    table["AdjClose_CAD"] = table["Adj Close"] / rate
    table["AdjHigh_CAD"] = table["High"] * factor / rate
    table["AdjLow_CAD"] = table["Low"] * factor / rate
    return table.dropna(subset=["Close_CAD", "AdjClose_CAD", "AdjHigh_CAD", "AdjLow_CAD"])


# ---------------------------------------------------------------- pipeline

def load_universe(path=config.TICKER_FILE, refresh=False):
    """Full data pipeline: read -> download (cached) -> screen -> convert to CAD."""
    tickers = read_tickers(path)
    cache = Cache(tickers, refresh=refresh, directory=config.CACHE_DIR / Path(path).stem)

    tables = cache.load("prices.pkl")
    infos = cache.load("info.json")
    cadusd = cache.load("cadusd.pkl")
    if tables is None or infos is None or cadusd is None:
        print(f"Downloading {len(tickers)} tickers from {config.HISTORY_START} (cached afterwards)...")
        tables = download_history(tickers)
        infos = {t: fetch_info(t) for t in tickers}
        cadusd = download_cadusd()
        cache.save("prices.pkl", tables)
        cache.save("info.json", infos)
        cache.save("cadusd.pkl", cadusd)
        cache.commit()
    else:
        print(f"Using cached data for {len(tickers)} tickers (--refresh to re-download)")

    frames, currency, info = {}, {}, {}
    for t in tickers:
        ok, reason = check_eligibility(infos.get(t, {}), tables.get(t))
        if not ok:
            print(f"  rejected {t}: {reason}")
            continue
        if infos[t].get("_filled_from_metadata"):
            print(f"  {t}: {infos[t]['_filled_from_metadata']} taken from price metadata (.info incomplete)")
        frame = to_cad(tables[t], infos[t]["currency"], cadusd)
        if len(frame) < config.MIN_HISTORY_DAYS:
            print(f"  rejected {t}: not enough valid CAD prices")
            continue
        frames[t], currency[t], info[t] = frame, infos[t]["currency"], infos[t]

    return Universe(frames=frames, currency=currency, info=info, cadusd=cadusd)
