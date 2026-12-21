"""
Streamlit caching in front of the runner.

Streamlit re-runs the whole script on every interaction, so the loaded panels are
held as cached resources and the backtest is cached on its configuration. This is
the only place where running a strategy meets the UI framework; everything it
calls lives in index_lib/runner.py and knows nothing about Streamlit.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from index_lib import runner
from index_lib.datasets import (
    RatesInspectorData,
    UniverseData,
    load_curve_data,
    load_data,
    load_macro_data,
    load_rates_data,
)
from index_lib.loaders.curve_cache import CurveData
from index_lib.loaders.fx_cache import FXData, load_fx_cached
from index_lib.loaders.macro_cache import MacroData
from index_lib.strategy import OverlayConfig, StrategyConfig, UniverseSelection


@st.cache_resource(show_spinner="Loading universe data...")
def get_universe_data(
    tickers: Tuple[str, ...],
    *,
    start: str,
    data_dir: str,
    cache_mode: str,
    _curves: Optional[CurveData] = None,
) -> UniverseData:
    """
    Prices for a stock set. ``_curves`` prices any synthetic bonds in it; the
    leading underscore keeps it out of the cache key, and Reload clears both.
    """
    return load_data(
        tickers, start=start, data_dir=data_dir, cache_mode=cache_mode, curves=_curves
    )


@st.cache_resource(show_spinner="Loading rates data...")
def get_rates_data(
    *,
    start: str,
    data_dir: str,
    cache_mode: str,
) -> RatesInspectorData:
    return load_rates_data(start=start, data_dir=data_dir, cache_mode=cache_mode)


@st.cache_resource(show_spinner="Loading macro indicators...")
def get_macro_data(*, data_dir: str, cache_mode: str) -> MacroData:
    return load_macro_data(data_dir=data_dir, cache_mode=cache_mode)


@st.cache_resource(show_spinner="Loading yield curves...")
def get_curve_data(*, data_dir: str, cache_mode: str) -> CurveData:
    return load_curve_data(data_dir=data_dir, cache_mode=cache_mode)


def data_token(data: UniverseData) -> str:
    """
    Cache-key stand-in for the loaded panels.

    They are passed to the cached backtest under leading-underscore names, which
    Streamlit leaves out of the key, so their vintage stands in for them.
    """
    return data.vintage


# No spinner: the Forge covers its results with its own loading cover, and a
# spinner would push the page down while it shows.
@st.cache_data(show_spinner=False)
def run_backtest(
    _data: UniverseData,
    _rates: RatesInspectorData,
    cfg: StrategyConfig,
    selection: UniverseSelection,
    overlay_cfg: OverlayConfig,
    token: str,
    _fx: Optional[FXData] = None,
) -> runner.BacktestResult:
    return runner.run_backtest(_data, _rates, cfg, selection, overlay_cfg, fx=_fx)


@st.cache_resource(show_spinner="Loading FX rates...")
def get_fx_data(*, data_dir: str, cache_mode: str) -> FXData:
    return load_fx_cached(data_dir=data_dir, cache_mode=cache_mode)


@st.cache_resource(show_spinner="Loading benchmarks...")
def get_benchmark_data(
    tickers: Tuple[str, ...],
    *,
    start: str,
    data_dir: str,
    cache_mode: str,
) -> UniverseData:
    """
    Benchmarks load exactly like a stock set, because that is all they are.

    Kept separate so choosing a benchmark never disturbs the panel the strategy
    is built on.
    """
    return load_data(tickers, start=start, data_dir=data_dir, cache_mode=cache_mode)


#: Regime detectors read their market and gauges from as far back as the
#: cache reaches, whatever history the working set is loaded with.
REGIME_HISTORY_START = "1990-01-01"


@st.cache_resource(show_spinner=False)
def get_regime_prices(
    tickers: Tuple[str, ...], *, data_dir: str, cache_mode: str
) -> UniverseData:
    """Prices a regime detector reads: its market, VIX, MOVE, yields, factor funds."""
    return load_data(
        tickers, start=REGIME_HISTORY_START, data_dir=data_dir, cache_mode=cache_mode
    )


@st.cache_data(show_spinner=False, max_entries=32)
def detect_regimes(_prices: UniverseData, _macro: MacroData, spec, token: str):
    """
    A detector's result. Only the model part of the spec is in the key, so
    renaming regimes does not refit; the names are put back afterwards.
    """
    from index_lib.regimes import detect

    return detect(spec, _prices.close, _macro)


# The price screen and the universe overview run on every rerun otherwise:
# on a 500-name set they cost seconds per click.
@st.cache_data(show_spinner=False, max_entries=8)
def screened(_data: UniverseData, policy_fields: tuple, token: str):
    """The quality screen of these prices under this policy (see quality.screen)."""
    from index_lib.quality import QualityPolicy, screen

    return screen(_data, QualityPolicy(*policy_fields))


@st.cache_data(show_spinner=False, max_entries=8)
def universe_overview(close: pd.DataFrame) -> pd.DataFrame:
    """tables.universe_overview_frame, kept until the prices change."""
    from index_lib.ui import tables

    return tables.universe_overview_frame(close)
