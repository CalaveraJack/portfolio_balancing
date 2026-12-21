"""
Data Inspection tab: one view at a time over a shared window.

The views are picked from underlined second-level tabs; parameters a view only
needs now and then sit behind the menu button next to the window, so the
screen opens on data rather than on controls.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from index_lib.config import group_by_class
from index_lib.datasets import RatesInspectorData, UniverseData
from index_lib.loaders.curve_cache import CurveData
from index_lib.loaders.fx_cache import FXData
from index_lib.loaders.macro_cache import MacroData
from index_lib.ui import fx as fx_view
from index_lib.ui import macro, rates, universe
from index_lib.ui.theme import kpis, loading_zone, screen, subnav
from index_lib.ui.window import DEFAULT_WINDOW, WINDOWS, cut

SUMMARY = "Summary & Data"
VIEWS = (SUMMARY, "Rates", "FX", "Macro")


def _summary(data: UniverseData, window: str, params) -> None:
    """The loaded set at a glance, then the names themselves."""
    close = data.close[[c for c in data.close.columns if isinstance(c, str)]]
    if close.empty:
        st.warning("No price data loaded.")
        return

    first, last = close.index.min(), close.index.max()
    years = (last - first).days / 365.25
    in_window = cut(close, window).dropna(axis=1, how="all").shape[1]

    kpis(
        [
            (
                "Instruments",
                f"{close.shape[1]}",
                None,
                f"{in_window} have prices in the {window} window.",
            ),
            ("Asset classes", f"{len(group_by_class(list(close.columns)))}"),
            (
                "History",
                f"{years:.1f} yrs",
                None,
                f"{first.date()} to {last.date()}. Set the start under Settings → History from.",
            ),
            ("Latest prices", f"{pd.Timestamp(last).date()}"),
        ],
        key="summary",
    )
    universe.render(data, window, params)


def render(
    data: UniverseData,
    curves: CurveData,
    macro_data: MacroData,
    cache_mode: str,
    fx: FXData,
    rates_data: RatesInspectorData,
) -> None:
    screen("inspection")

    with st.container(key="inspect-bar"):
        nav_col, window_col = st.columns([3, 2], vertical_alignment="bottom")
        with nav_col:
            view = subnav("View", VIEWS, key="inspect_view")
        with window_col.container(
            horizontal=True, horizontal_alignment="right", vertical_alignment="bottom"
        ):
            window = (
                st.segmented_control(
                    "Window",
                    options=list(WINDOWS),
                    default=DEFAULT_WINDOW,
                    key="inspect_window",
                    help="How far back every view looks, counted from its latest data.",
                )
                or DEFAULT_WINDOW
            )
            # Filled only by views that have parameters beyond the window.
            more = st.empty()

    def params():
        return more.popover(
            "", icon=":material/tune:", help="More parameters for this view"
        )

    # Everything below the bar is covered while a switch redraws it.
    with loading_zone(1, "inspect"):
        if view == SUMMARY:
            _summary(data, window, params)
        elif view == "Rates":
            rates.render(curves, window, params)
        elif view == "FX":
            fx_view.render(fx, rates_data, curves, window, params)
        else:
            macro.render(macro_data, cache_mode, window, params)
