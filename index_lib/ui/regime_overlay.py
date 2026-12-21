"""
Regimes everywhere else: the sidebar choice of a detector, its bands on the
charts, and how each line did in each regime.

The Regimes tab builds and saves detectors; this module applies a saved one
to the Strategy Forge and Compare charts. The choice is global, like the
working set, because a detector describes the market a whole session looks
at, not one chart.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from index_lib.loaders.macro_cache import MacroData
from index_lib.regimes import DetectionError, DetectorSpec, RegimeResult
from index_lib.regimes import overlay as regime_overlay
from index_lib.regimes import spec as regime_spec
from index_lib.regimes.model import needed_tickers
from index_lib.ui import cache
from index_lib.ui.formatting import fmt_pct
from index_lib.ui.theme import SERIES_COLORS, note

OVERLAY_KEY = "regime_overlay"
MODE_KEY = "regime_mode"
NONE = "none"

MODES = {"hindsight": "Hindsight", "realtime": "Real-time"}
MODE_HELP = (
    "**Hindsight** uses one model fitted on the whole history: the clearest "
    "picture of the past. **Real-time** refits the model every year on what "
    "was known then: what a strategy could actually have acted on."
)

#: Calm to stress, in the app's palette: verdigris, steel, gold, terracotta.
_VERDIGRIS, _STEEL, _GOLD, _TERRACOTTA = (
    SERIES_COLORS[3],
    SERIES_COLORS[1],
    SERIES_COLORS[0],
    SERIES_COLORS[2],
)
REGIME_COLORS = {
    2: (_VERDIGRIS, _TERRACOTTA),
    3: (_VERDIGRIS, _GOLD, _TERRACOTTA),
    4: (_VERDIGRIS, _STEEL, _GOLD, _TERRACOTTA),
}

BAND_OPACITY = 0.13


def colors(k: int) -> Sequence[str]:
    return REGIME_COLORS.get(k, SERIES_COLORS[:k])


def run(
    spec: DetectorSpec, macro: MacroData, data_dir: str, cache_mode: str
) -> RegimeResult:
    """
    Detect, through the caches. The model is keyed on the parts that change
    the detection, so renaming a regime never refits.
    """
    spec = spec.validated()
    prices = cache.get_regime_prices(
        needed_tickers(spec), data_dir=data_dir, cache_mode=cache_mode
    )
    token = f"{prices.vintage}|{macro.last_refresh}"
    result = cache.detect_regimes(prices, macro, spec.model_key(), token)
    result.spec = spec
    result.names = [
        spec.regime_names[i]
        if i < len(spec.regime_names) and spec.regime_names[i]
        else auto
        for i, auto in enumerate(result.auto_names)
    ]
    return result


@dataclass
class ActiveRegimes:
    """The detector chosen in the sidebar, run, with the reading to show."""

    result: RegimeResult
    mode: str

    @property
    def labels(self) -> pd.Series:
        return self.result.labels(self.mode)

    @property
    def names(self) -> List[str]:
        return self.result.names

    @property
    def colors(self) -> Sequence[str]:
        return colors(self.result.k)

    @property
    def title(self) -> str:
        return f"{self.result.spec.name} · {MODES[self.mode].lower()}"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def sidebar_picker() -> None:
    """
    The global choice of detector, under its own heading in the sidebar, so
    *Detector* and *Reading* read as part of the regime bands, not of the
    working set above.
    """
    st.markdown("### Regime bands")
    saved = regime_spec.list_saved()
    options = [NONE] + list(saved)
    if st.session_state.get(OVERLAY_KEY) not in options:
        st.session_state.pop(OVERLAY_KEY, None)
    st.selectbox(
        "Detector",
        key=OVERLAY_KEY,
        options=options,
        format_func=lambda slug: "Off" if slug == NONE else saved[slug].name,
        help=(
            "Colours the Strategy Forge and Compare charts by market regime, "
            "and adds performance by regime. Build detectors on the Regimes tab."
            if saved
            else "No detectors yet: build and save one on the Regimes tab."
        ),
    )
    if st.session_state.get(OVERLAY_KEY, NONE) != NONE:
        st.segmented_control(
            "Reading",
            key=MODE_KEY,
            options=list(MODES),
            format_func=MODES.get,
            default="hindsight",
            width="stretch",
            help=MODE_HELP,
        )


def resolve(
    macro: MacroData, data_dir: str, cache_mode: str, slot=None
) -> Optional[ActiveRegimes]:
    """The chosen detector, run; None when no detector is chosen or it fails."""
    slug = st.session_state.get(OVERLAY_KEY, NONE)
    if slug == NONE:
        return None
    mode = st.session_state.get(MODE_KEY) or "hindsight"
    try:
        result = run(regime_spec.load(slug), macro, data_dir, cache_mode)
    except (DetectionError, regime_spec.RegimeStoreError) as exc:
        (slot or st.sidebar).warning(f"Regime bands off: {exc}", icon="⚠️")
        return None
    if result.labels(mode).empty:
        (slot or st.sidebar).caption(
            "No real-time reading for this detector (too little history); "
            "showing hindsight."
        )
        mode = "hindsight"
    return ActiveRegimes(result, mode)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def add_bands(
    fig: go.Figure,
    labels: pd.Series,
    k: int,
    start=None,
    end=None,
    *,
    opacity: float = BAND_OPACITY,
) -> go.Figure:
    """
    Shade the chart by regime, behind the lines. Defaults to the span of the
    figure's own data, so bands never stretch the axis.
    """
    if labels is None or labels.empty:
        return fig
    if start is None or end is None:
        xs = [
            pd.Timestamp(x)
            for trace in fig.data
            if getattr(trace, "x", None) is not None and len(trace.x)
            for x in (trace.x[0], trace.x[-1])
        ]
        if not xs:
            return fig
        start, end = start or min(xs), end or max(xs)
    palette = colors(k)
    spans = list(regime_overlay.bands(labels, start, end))
    if not spans:
        return fig
    # add_vrect works out the subplots on every call, which on a few hundred
    # bands costs seconds. Let it draw the first band, then copy that shape
    # (one per subplot) for the rest and set them all at once.
    before = len(fig.layout.shapes)
    first = spans[0]
    fig.add_vrect(
        x0=first.x0,
        x1=first.x1,
        fillcolor=palette[first.regime],
        opacity=opacity,
        layer="below",
        line_width=0,
    )
    template = [shape.to_plotly_json() for shape in fig.layout.shapes[before:]]
    copies = [
        {**shape, "x0": band.x0, "x1": band.x1, "fillcolor": palette[band.regime]}
        for band in spans[1:]
        for shape in template
    ]
    if copies:
        fig.layout.shapes = tuple(fig.layout.shapes) + tuple(copies)
    return fig


def legend(names: Sequence[str], k: int, extra: str = "") -> None:
    """The regime colours and names, as a quiet row under a chart."""
    palette = colors(k)
    chips = "".join(
        f'<span class="regime-chip"><i style="background:{palette[i]}"></i>{name}</span>'
        for i, name in enumerate(names)
    )
    st.markdown(
        f'<div class="regime-legend">{chips}<span class="regime-legend-note">{extra}</span></div>',
        unsafe_allow_html=True,
    )


def bands_on(fig: go.Figure, active: Optional[ActiveRegimes]) -> go.Figure:
    if active is None:
        return fig
    return add_bands(fig, active.labels, active.result.k)


def fit_notes(
    active: ActiveRegimes,
    index: pd.DatetimeIndex,
    level: Optional[pd.Series] = None,
) -> regime_overlay.Fit:
    """
    The legend, and where the detector and the chart do not line up: the
    months it does not cover, and whether this line moves with its market.
    """
    fit = regime_overlay.fit_to_chart(
        active.labels,
        index,
        level=level,
        market_monthly=active.result.market_monthly,
        market_name=active.result.spec.market_name,
    )
    legend(
        active.names,
        active.result.k,
        f"{active.title} · {fit.covered_share:.0%} of the period classified",
    )
    for text in fit.notes:
        note(text)
    return fit


# ---------------------------------------------------------------------------
# Performance by regime
# ---------------------------------------------------------------------------


def performance_table(active: ActiveRegimes, levels: pd.DataFrame) -> pd.DataFrame:
    frame = regime_overlay.performance_by_regime(levels, active.labels, active.names)
    if frame.empty:
        return frame
    shown = frame.drop(columns=["regime"]).copy()
    for column in ("Return (ann.)", "Volatility (ann.)", "Worst fall", "Up days"):
        shown[column] = shown[column].map(fmt_pct)
    shown["Sharpe"] = frame["Sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "-")
    return shown


PERFORMANCE_HELP = {
    "Regime": "The market regime the days fell in, from the detector chosen in the sidebar.",
    "Days": "Trading days spent in the regime within the period shown.",
    "Return (ann.)": "Growth over the regime's days laid end to end, scaled to a year.",
    "Volatility (ann.)": "How much daily returns swung in the regime, scaled to a year.",
    "Sharpe": "Return per unit of volatility in the regime, no risk-free rate taken off.",
    "Worst fall": "The deepest fall on the regime's days laid end to end.",
    "Up days": "Share of the regime's days that closed up.",
}


def show_performance(
    active: ActiveRegimes, levels: pd.DataFrame, *, by_line: bool = True
) -> None:
    table = performance_table(active, levels)
    if table.empty:
        note("Too few classified days in this period to read performance by regime.")
        return
    if not by_line:
        table = table.drop(columns=["Line"])
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.TextColumn(column, help=text)
            for column, text in PERFORMANCE_HELP.items()
            if column in table.columns
        },
    )


def same_spec(a: DetectorSpec, b: DetectorSpec) -> bool:
    return replace(a, created_at="") == replace(b, created_at="")
