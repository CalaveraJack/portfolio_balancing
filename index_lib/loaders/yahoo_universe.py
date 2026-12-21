from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, List, Optional

from index_lib.loaders.yahoo_cache import YahooOHLCV, load_close_volume_cached


def _chunks(xs: List[str], size: int) -> List[List[str]]:
    if size <= 0:
        raise ValueError("chunk_size must be >= 1")
    return [xs[i : i + size] for i in range(0, len(xs), size)]


def _write_universe_manifest(
    *,
    data_dir: str,
    tickers_requested: List[str],
    result: YahooOHLCV,
    start: Optional[str],
    end: Optional[str],
    period: Optional[str],
    interval: str,
    auto_adjust: bool,
    chunk_size: int,
    sleep_s: float,
    errors: dict,
) -> Path:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "yahoo_universe_manifest.json"

    close = result.close

    coverage = {}
    if not close.empty:
        nn = close.notna().mean().sort_values(ascending=False)
        coverage = {k: float(v) for k, v in nn.items()}

    failed = [
        t for t in tickers_requested
        if t not in close.columns or close[t].dropna().empty
    ]
    if not failed:
        status = "ok"
    elif len(failed) < len(tickers_requested):
        status = "partial"
    else:
        status = "failed"

    payload = {
        # A log of the last refresh request, not a description of the cache:
        # the cache keeps every ticker ever downloaded (see yahoo_meta.json).
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "tickers_without_prices": failed,
        "request": {
            "tickers_requested": tickers_requested,
            "start": start,
            "end": end,
            "period": period,
            "interval": interval,
            "auto_adjust": auto_adjust,
            "chunk_size": chunk_size,
            "sleep_s": sleep_s,
        },
        "outputs": {
            "close_shape": list(result.close.shape),
            "volume_shape": list(result.volume.shape),
            "min_date": str(result.close.index.min().date())
            if not result.close.empty
            else None,
            "max_date": str(result.close.index.max().date())
            if not result.close.empty
            else None,
        },
        "coverage_close_nonnull_frac": coverage,
        "errors": errors,
    }

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_universe_close_volume_cached(
    *,
    tickers: Iterable[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    period: Optional[str] = "5y",
    interval: str = "1d",
    auto_adjust: bool = True,
    data_dir: str = "data",
    chunk_size: int = 50,
    sleep_s: float = 0.4,
    use_cache_only: bool = False,
    cache_mode: str = "refresh",
) -> YahooOHLCV:
    """
    Chunked universe loader with explicit cache policy.

    cache_mode:
        refresh -> fetch fresh data and update cache; raise on download failure.
        cache   -> read local cache only.
        auto    -> fetch fresh data; fall back to cache only if fresh loading fails.
    """
    if use_cache_only:
        cache_mode = "cache"
    if cache_mode not in {"refresh", "cache", "auto"}:
        raise ValueError("cache_mode must be one of: refresh, cache, auto")

    tickers_list = [str(t).strip().upper() for t in tickers if str(t).strip()]
    tickers_list = sorted(dict.fromkeys(tickers_list))

    if cache_mode == "cache":
        return load_close_volume_cached(
            tickers=tickers_list,
            start=start,
            end=end,
            period=period,
            interval=interval,
            auto_adjust=auto_adjust,
            data_dir=data_dir,
            cache_mode="cache",
        )

    # Each batch is downloaded once. Only symbols without valid price observations
    # are retried, and existing cached history is never discarded on network errors.
    errors: dict[str, str] = {}
    for i, batch in enumerate(_chunks(tickers_list, chunk_size), start=1):
        try:
            load_close_volume_cached(
                tickers=batch, start=start, end=end, period=period,
                interval=interval, auto_adjust=auto_adjust,
                data_dir=data_dir, cache_mode="refresh", fetch_metadata=False,
            )
        except Exception as exc:
            errors[f"chunk_{i}"] = repr(exc)
        if sleep_s > 0 and i * chunk_size < len(tickers_list):
            time.sleep(sleep_s)

    def cached_result() -> YahooOHLCV:
        return load_close_volume_cached(
            tickers=tickers_list, start=start, end=end, period=period,
            interval=interval, auto_adjust=auto_adjust,
            data_dir=data_dir, cache_mode="cache",
        )

    try:
        out = cached_result()
    except RuntimeError:
        if cache_mode == "refresh":
            raise RuntimeError("Yahoo returned no data; cache is empty")
        raise

    missing = [t for t in tickers_list if t not in out.close.columns
               or out.close[t].dropna().empty]
    # Retry only missing symbols, in smaller batches. Do not retry a whole
    # 25-symbol batch because one member was unavailable.
    for batch in _chunks(missing, min(5, chunk_size)):
        try:
            load_close_volume_cached(
                tickers=batch, start=start, end=end, period=period,
                interval=interval, auto_adjust=auto_adjust,
                data_dir=data_dir, cache_mode="refresh", fetch_metadata=False,
            )
        except Exception as exc:
            errors["retry_" + ",".join(batch)] = repr(exc)
        if sleep_s > 0:
            time.sleep(sleep_s)
    out = cached_result()
    failed = [t for t in tickers_list if t not in out.close.columns
              or out.close[t].dropna().empty]
    for t in failed:
        errors.setdefault(t, "No valid close observations; network failure or unavailable symbol")

    _write_universe_manifest(
        data_dir=data_dir, tickers_requested=tickers_list, result=out,
        start=start, end=end, period=period, interval=interval,
        auto_adjust=auto_adjust, chunk_size=chunk_size,
        sleep_s=sleep_s, errors=errors,
    )
    if failed and cache_mode == "refresh" and len(failed) == len(tickers_list):
        raise RuntimeError(f"No usable prices for any requested ticker ({len(failed)} failures)")
    return out
