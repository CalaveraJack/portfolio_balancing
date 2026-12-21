from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Sequence

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

#: Yahoo gives no share count for most ETFs. A ticker found without one is
#: asked again only after this many days, so loading an ETF set does not
#: query Yahoo for every fund on every load.
NO_CAPS_RETRY_DAYS = 30
#: A cached series ending this recently is current; a refresh skips it.
CURRENT_DAYS = 4
#: Parallel Yahoo requests; each ticker is two calls (info, history).
MAX_WORKERS = 6


def _normalize_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index)

    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)

    return out.sort_index()


def _empty_caps_frame(tickers: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(index=pd.DatetimeIndex([]), columns=list(tickers))


def read_market_caps_cache(
    *,
    data_dir: str = "data",
    tickers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Read cached market capitalization data.
    """
    caps_path = Path(data_dir) / "market_caps.parquet"

    if not caps_path.exists():
        return _empty_caps_frame(tickers or [])

    caps = pd.read_parquet(caps_path)
    caps = _normalize_datetime_index(caps)

    if tickers is not None:
        tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
        caps = caps.reindex(columns=tickers)

    return caps


def write_market_caps_cache(
    caps: pd.DataFrame,
    *,
    data_dir: str = "data",
) -> Path:
    """
    Persist market capitalization data.
    """
    caps_path = Path(data_dir) / "market_caps.parquet"
    caps_path.parent.mkdir(parents=True, exist_ok=True)

    out = _normalize_datetime_index(caps)
    out.to_parquet(caps_path)

    return caps_path


def _meta_path(data_dir: str) -> Path:
    return Path(data_dir) / "market_caps_meta.json"


def _read_no_caps(data_dir: str) -> Dict[str, str]:
    """Ticker -> the date Yahoo last had no share count for it."""
    path = _meta_path(data_dir)
    if not path.exists():
        return {}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")).get("no_caps", {}))
    except (ValueError, OSError):
        return {}


def _write_no_caps(data_dir: str, no_caps: Dict[str, str]) -> None:
    path = _meta_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"no_caps": dict(sorted(no_caps.items()))}, indent=2), encoding="utf-8")


def _fetch_one(ticker: str, sleep_s: float) -> Optional[pd.Series]:
    """One ticker's approximate cap history; an empty series when Yahoo has
    no share count for it; None when the request failed."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        shares = (
            info.get("sharesOutstanding")
            or info.get("totalShares")
            or info.get("floatShares")
        )
        if not shares:
            logger.info("No shares data for %s", ticker)
            return pd.Series(dtype=float, name=ticker)

        hist = stock.history(period="max")
        if hist.empty:
            logger.warning("No price history for %s", ticker)
            return pd.Series(dtype=float, name=ticker)

        hist.index = pd.to_datetime(hist.index)
        if getattr(hist.index, "tz", None) is not None:
            hist.index = hist.index.tz_localize(None)
        return (hist["Close"] * float(shares) / 1e9).rename(ticker)
    except Exception as exc:
        logger.warning("Failed to fetch market cap for %s: %s", ticker, exc)
        return None
    finally:
        if sleep_s > 0:
            time.sleep(sleep_s)


def fetch_market_caps_yahoo(
    tickers: Sequence[str],
    *,
    sleep_s: float = 0.2,
    max_workers: int = MAX_WORKERS,
) -> pd.DataFrame:
    """
    Fetch approximate historical market capitalization series from Yahoo.

    Approximation:
        historical close * current shares outstanding

    This is acceptable for prototype index weighting, but it is not a full historical
    shares-outstanding model. Tickers are fetched in parallel.
    """
    tickers = list(tickers)
    if not tickers:
        return _empty_caps_frame([])

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        series = list(pool.map(lambda t: _fetch_one(t, sleep_s), tickers))
    failed = [t for t, s in zip(tickers, series) if s is None]
    caps_dict = {t: s for t, s in zip(tickers, series) if s is not None}

    caps = pd.DataFrame(caps_dict) if caps_dict else _empty_caps_frame([])
    caps = caps.dropna(axis=1, how="all").sort_index()
    if caps.empty:
        caps = _empty_caps_frame([])
    # Requests that failed are not evidence of "no caps": asked again next time.
    caps.attrs["failed"] = failed
    return caps


def load_market_caps(
    tickers: Sequence[str],
    *,
    data_dir: str = "data",
    use_cache_only: bool = False,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Load market capitalization data.

    Modes:
    - use_cache_only=True: read cache only
    - refresh=True: fetch all requested tickers and merge into cache
    - default: use cache, but fetch missing requested tickers
    """
    tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        return _empty_caps_frame([])

    cached_all = read_market_caps_cache(data_dir=data_dir, tickers=None)

    cached_requested = pd.DataFrame()

    if not cached_all.empty:
        cached_requested = cached_all.reindex(columns=tickers)

    if use_cache_only:
        if cached_requested.empty:
            return _empty_caps_frame(tickers)
        return cached_requested

    today = pd.Timestamp.today().normalize()
    no_caps = _read_no_caps(data_dir)

    def known_without(t: str) -> bool:
        checked = no_caps.get(t)
        return bool(checked) and (today - pd.Timestamp(checked)).days < NO_CAPS_RETRY_DAYS

    def cached_series(t: str) -> pd.Series:
        if cached_requested.empty or t not in cached_requested.columns:
            return pd.Series(dtype=float)
        return cached_requested[t].where(cached_requested[t] > 0).dropna()

    def current(t: str) -> bool:
        series = cached_series(t)
        return not series.empty and (today - series.index[-1]).days <= CURRENT_DAYS

    if refresh:
        missing_tickers = [t for t in tickers if not current(t) and not known_without(t)]
    else:
        missing_tickers = [
            t for t in tickers if cached_series(t).empty and not known_without(t)
        ]

    if missing_tickers:
        logger.warning(
            "Fetching missing market caps for %s",
            ", ".join(missing_tickers),
        )

        fetched = fetch_market_caps_yahoo(missing_tickers)

        stamp = str(today.date())
        failed = set(fetched.attrs.get("failed", ()))
        for t in missing_tickers:
            if t in failed:
                continue
            if t in fetched.columns and not fetched[t].dropna().empty:
                no_caps.pop(t, None)
            else:
                no_caps[t] = stamp
        _write_no_caps(data_dir, no_caps)

        if not fetched.empty:
            if cached_all.empty:
                merged = fetched
            else:
                merged = cached_all.combine_first(fetched)
                merged.update(fetched)

            write_market_caps_cache(merged, data_dir=data_dir)

            cached_all = read_market_caps_cache(data_dir=data_dir, tickers=None)
            cached_requested = cached_all.reindex(columns=tickers)

    if cached_requested.empty:
        return _empty_caps_frame(tickers)

    return cached_requested


def align_market_caps_to_prices(
    market_caps: pd.DataFrame,
    price_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Align market caps to the price calendar using forward fill.
    """
    if market_caps.empty:
        return market_caps

    caps = _normalize_datetime_index(market_caps)

    idx = pd.to_datetime(price_index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)

    caps = caps.reindex(idx).ffill().fillna(0.0)
    return caps
