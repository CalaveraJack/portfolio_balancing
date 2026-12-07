"""
Rates view: pick a curve, then one of five views of it.

Snapshot compares two dates; Surface shows the whole curve over time; History
shows tenors, spreads and the funding rate; Factors asks what moves the curve;
Moves names each move as a bull or bear steepener, flattener, twist or shift.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import pandas as pd
import streamlit as st

from index_lib.config.curves import CURVES, FUNDING, CurveSpec
from index_lib.core.rates import (
    HORIZONS,
    MOVE_DESCRIPTIONS,
    SPREADS,
    curve_at,
    curve_moves,
    move_summary,
    pair_options,
    pca_factors,
    simple_factors,
)
from index_lib.loaders.curve_cache import CurveData
from index_lib.ui import figures, tables
from index_lib.ui.theme import kpis, loading_zone, note, plot
from index_lib.ui.window import cut

VIEWS = ("Snapshot", "Over time", "Factors", "Moves")

DEFAULT_TENORS = ("3M", "2Y", "10Y", "30Y")
HEADLINE_TENORS = ("2Y", "10Y", "30Y")
HEATMAP_CHANGE_DAYS = 21

#: The 1-month bill moves on bill supply and debt-ceiling news more than on
#: anything curve-wide, and would otherwise take over the second component.
PCA_EXCLUDED_BY_DEFAULT = ("1M",)

HELP = {
    "curve": (
        "USD Treasury from FRED, EUR AAA government from the ECB, Bunds from the "
        "Bundesbank. Each comes with its overnight rate: SOFR for USD, €STR for EUR."
    ),
    "surface": (
        "3D surface: height and colour are the yield; the tenors picked are drawn "
        "on it as slices and the white line is the Snapshot curve. Drag to "
        "rotate, scroll to "
        "zoom. Heatmap: the same as a flat map, of yields or of changes over 21 "
        "trading days, the colour clipped at the 99th percentile so one outlier "
        "cannot grey out the rest; hover shows the true value."
    ),
    "method": (
        "**Principal components**: the statistical answer. Level moves every "
        "maturity the same way; slope lifts the long end against the short end "
        "(positive = steepening); curvature lifts the belly (2y to 10y) against "
        "the wings.\n\n**Spreads**: the same three read straight off the curve: "
        "the average of 2y, 5y and 10y; 10y minus 2y; and the 2s5s10s butterfly."
    ),
    "horizon": (
        "The change each observation measures. Windows do not overlap, so a "
        "weekly sample does not count the same move five times."
    ),
    "pca_tenors": (
        "The 1-month bill is left out by default: it moves on bill supply and "
        "debt-ceiling news, and would otherwise take over the second factor."
    ),
    "pair": "The short and long end whose moves are classified.",
    "slices": (
        "Each line is a slice of the surface at one maturity, through time. The "
        "dashed line is the overnight funding rate, the curve's zero-maturity "
        "point. Tenors are coloured pale (short) to deep (long)."
    ),
    "spread": (
        "Shaded between its two legs above; below, in bp, gold where the curve "
        "slopes up and blue where it is inverted."
    ),
    "band": (
        "Moves where the spread changed by less than this count as parallel "
        "shifts rather than steepeners or flatteners."
    ),
    "moves": (
        "**Bull**: yields fell. **Bear**: yields rose. A **steepener** widens the "
        "spread, a **flattener** narrows it. A **twist** has the two ends moving "
        "in opposite directions."
    ),
}


def _pair_label(pair) -> str:
    return f"{pair[0]} / {pair[1]}"


def _bp(value: Optional[float]) -> Optional[str]:
    return None if value is None or pd.isna(value) else f"{value * 100:+.0f} bp"


def _headline(
    current: pd.Series,
    previous: pd.Series,
    funding: Optional[pd.Series],
    funding_label: str,
    snapshot: pd.Timestamp,
    compare: pd.Timestamp,
) -> None:
    """The handful of numbers worth reading first, with the change between dates."""
    items = []

    if funding is not None and not funding.empty:
        now = funding.loc[:snapshot]
        then = funding.loc[:compare]
        if not now.empty:
            change = now.iloc[-1] - then.iloc[-1] if not then.empty else None
            items.append((funding_label, f"{now.iloc[-1]:.2f}%", _bp(change)))

    for tenor in HEADLINE_TENORS:
        if tenor in current.index and pd.notna(current[tenor]):
            change = current[tenor] - previous.get(tenor, float("nan"))
            items.append((tenor, f"{current[tenor]:.2f}%", _bp(change)))

    if {"2Y", "10Y"}.issubset(current.index):
        spread = current["10Y"] - current["2Y"]
        before = previous.get("10Y", float("nan")) - previous.get("2Y", float("nan"))
        items.append(("2s10s", f"{spread * 100:+.0f} bp", _bp(spread - before)))

    kpis(items, key="rates")


def _snapshot(
    spec: CurveSpec,
    full: pd.DataFrame,
    funding: Optional[pd.Series],
    params: Callable,
) -> None:
    populated = full.dropna(how="all")
    first, last = populated.index.min().date(), populated.index.max().date()
    year_before = max(first, (populated.index.max() - pd.DateOffset(years=1)).date())

    menu = params()
    snapshot = menu.date_input(
        "Snapshot date",
        key=f"rates_snapshot_{spec.key}",
        value=last,
        min_value=first,
        max_value=last,
    )
    compare = menu.date_input(
        "Compare with",
        key=f"rates_compare_{spec.key}",
        value=year_before,
        min_value=first,
        max_value=last,
    )

    current = curve_at(full, pd.Timestamp(snapshot))
    previous = curve_at(full, pd.Timestamp(compare))

    _headline(
        current,
        previous,
        funding,
        FUNDING[spec.funding].label,
        pd.Timestamp(snapshot),
        pd.Timestamp(compare),
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        plot(
            figures.make_curve_compare_figure(
                current,
                previous,
                current_label=str(snapshot),
                previous_label=str(compare),
                title=spec.label,
            ),
            width="stretch",
        )
    with right:
        plot(
            figures.make_curve_change_figure(
                current, previous, title="Change between the dates", height=420
            ),
            width="stretch",
        )


def _slice_tenors(spec: CurveSpec, columns: List[str]) -> List[str]:
    """The tenors drawn as slices: on the surface and in the chart below it."""
    stored = st.session_state.get(f"rates_tenors_{spec.key}")
    if stored is not None:
        return [c for c in stored if c in columns]
    return [c for c in DEFAULT_TENORS if c in columns] or columns[:3]


def _over_time(
    spec: CurveSpec,
    panel: pd.DataFrame,
    funding: Optional[pd.Series],
    params: Callable,
) -> None:
    """
    The whole curve through time, and slices of it, in one view.

    One set of controls drives both charts: the tenors picked are the lines on
    the surface and the lines in the slices chart, so nothing has to be chosen
    twice and the two always agree.
    """
    columns = list(panel.columns)
    spreads = {
        name: legs for name, legs in SPREADS.items() if set(legs) <= set(columns)
    }

    menu = params()
    shape_col, colour_col, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
    selected = menu.multiselect(
        "Tenors",
        key=f"rates_tenors_{spec.key}",
        options=columns,
        default=_slice_tenors(spec, columns),
        help=HELP["slices"],
    )
    spread_name = None
    if spreads:
        spread_name = menu.segmented_control(
            "Spread",
            options=list(spreads),
            default=next(iter(spreads)),
            key=f"rates_spread_{spec.key}",
            help=HELP["spread"],
        )
    shape = (
        shape_col.segmented_control(
            "Show as",
            options=["3D surface", "Heatmap"],
            default="3D surface",
            key="rates_shape_view",
            help=HELP["surface"],
        )
        or "3D surface"
    )
    colour = "Yield"
    if shape == "Heatmap":
        colour = (
            colour_col.segmented_control(
                "Colour shows",
                options=["Yield", "Change"],
                default="Yield",
                key="rates_heatmap_value",
                help=(
                    f"Change is over {HEATMAP_CHANGE_DAYS} trading days, gold up "
                    "and blue down."
                ),
            )
            or "Yield"
        )

    with loading_zone(3, "rates-over-time"):
        if shape == "3D surface":
            snapshot = st.session_state.get(f"rates_snapshot_{spec.key}")
            plot(
                figures.make_curve_surface_figure(
                    panel,
                    columns,
                    title=f"{spec.label} over time",
                    slices=selected,
                    snapshot=pd.Timestamp(snapshot) if snapshot else panel.index.max(),
                    height=580,
                ),
                width="stretch",
            )
        elif colour == "Yield":
            plot(
                figures.make_curve_heatmap_figure(
                    panel, columns, title=f"{spec.label} by maturity", height=380
                ),
                width="stretch",
            )
        else:
            plot(
                figures.make_curve_heatmap_figure(
                    panel.diff(HEATMAP_CHANGE_DAYS) * 100.0,
                    columns,
                    diverging=True,
                    value_label="bp",
                    title=(
                        f"Yield changes over {HEATMAP_CHANGE_DAYS} trading days "
                        "(gold up, blue down)"
                    ),
                    height=380,
                ),
                width="stretch",
            )

        plot(
            figures.make_curve_slices_figure(
                panel,
                selected,
                funding=funding,
                funding_label=FUNDING[spec.funding].label,
                spread=spreads.get(spread_name) if spread_name else None,
                title=f"{spec.label}: maturity slices",
                height=540,
            ),
            width="stretch",
        )


def _factors(panel: pd.DataFrame, params: Callable) -> None:
    method = st.segmented_control(
        "Method",
        options=["Principal components", "Spreads"],
        default="Principal components",
        key="rates_factor_method",
        help=HELP["method"],
    ) or "Principal components"

    with loading_zone(3, "rates-factors"):
        if method == "Spreads":
            simple = simple_factors(panel)
            left, right = st.columns(2, gap="large")
            with left:
                plot(
                    figures.make_factor_paths_figure(
                        simple[["Level"]],
                        title="Level: average of 2y, 5y, 10y",
                        y_title="%",
                    ),
                    width="stretch",
                )
            with right:
                plot(
                    figures.make_factor_paths_figure(
                        simple[["Slope", "Curvature"]],
                        title="Slope (10y − 2y) and curvature (2s5s10s)",
                        y_title="pp",
                    ),
                    width="stretch",
                )
            return

        menu = params()
        horizon = menu.selectbox(
            "Change horizon",
            options=list(HORIZONS),
            format_func=lambda k: HORIZONS[k][0],
            key="rates_factor_horizon",
            help=HELP["horizon"],
        )

        columns = list(panel.columns)
        chosen: List[str] = menu.multiselect(
            "Tenors in the decomposition",
            key=f"rates_pca_tenors_{'-'.join(columns)}",
            options=columns,
            default=[c for c in columns if c not in PCA_EXCLUDED_BY_DEFAULT],
            help=HELP["pca_tenors"],
        )

        decomposition = pca_factors(
            panel[chosen] if chosen else panel.iloc[:, :0],
            horizon_days=HORIZONS[horizon][1],
        )
        if decomposition is None:
            st.info("Not enough complete curve observations in this window.")
            return

        left, right = st.columns([3, 2], gap="large")
        with left:
            plot(
                figures.make_loadings_figure(decomposition.loadings), width="stretch"
            )
        with right:
            plot(
                figures.make_explained_figure(decomposition.explained), width="stretch"
            )

        plot(
            figures.make_factor_paths_figure(
                decomposition.scores,
                title=f"Cumulative factor moves ({decomposition.observations} obs.)",
                y_title="bp (factor units)",
            ),
            width="stretch",
        )


def _moves(panel: pd.DataFrame, params: Callable) -> None:
    pairs = pair_options(panel)
    if not pairs:
        st.info("This curve lacks the tenors needed to classify moves.")
        return

    menu = params()
    pair_col, _ = st.columns([1, 3])
    pair = pair_col.selectbox(
        "Short / long end",
        options=pairs,
        format_func=_pair_label,
        key=f"rates_move_pair_{'-'.join(panel.columns)}",
        help=HELP["pair"],
    )
    horizon = menu.selectbox(
        "Change window",
        options=list(HORIZONS),
        index=1,
        format_func=lambda k: HORIZONS[k][0],
        key="rates_move_horizon",
        help=HELP["horizon"],
    )
    band = menu.number_input(
        "Parallel band (bp)",
        key="rates_move_band",
        min_value=0.0,
        max_value=20.0,
        value=1.0,
        step=0.5,
        help=HELP["band"],
    )

    with loading_zone(3, "rates-moves"):
        moves = curve_moves(
            panel,
            short=pair[0],
            long=pair[1],
            horizon_days=HORIZONS[horizon][1],
            band_bp=float(band),
        )
        if moves.empty:
            st.info("No complete observations for this pair in this window.")
            return

        latest = moves.iloc[-1]
        note(
            f"Latest {HORIZONS[horizon][0].lower()} move to {moves.index[-1].date()}: "
            f"**{latest['move']}**, {pair[0]} {latest['d_short']:+.1f} bp, "
            f"{pair[1]} {latest['d_long']:+.1f} bp. {MOVE_DESCRIPTIONS[latest['move']]}"
        )

        left, right = st.columns([3, 2], gap="large")
        with left:
            plot(
                figures.make_move_scatter_figure(
                    moves, title=f"{_pair_label(pair)}: level vs slope"
                ),
                width="stretch",
            )
        with right:
            st.dataframe(
                tables.move_summary_frame(move_summary(moves)),
                hide_index=True,
                width="stretch",
            )
            st.caption("Bull / bear, steepener / flattener, twist", help=HELP["moves"])

        plot(
            figures.make_move_timeline_figure(
                moves, title=f"{_pair_label(pair)} slope changes by kind of move"
            ),
            width="stretch",
        )


def render(curves: CurveData, window: str, params: Callable) -> None:
    available = [k for k in CURVES if not curves.curve(k).empty]
    if not available:
        st.warning(
            "No curves in the local cache. Open Settings in the sidebar and "
            "reload with a refreshing data mode."
        )
        return

    curve_col, view_col = st.columns([1, 3], vertical_alignment="bottom")
    key = curve_col.selectbox(
        "Curve",
        options=available,
        format_func=lambda k: CURVES[k].label,
        key="rates_curve",
        help=HELP["curve"],
    )
    view = (
        view_col.segmented_control(
            "Rates view",
            options=VIEWS,
            default=VIEWS[0],
            key="rates_view",
            label_visibility="collapsed",
        )
        or VIEWS[0]
    )

    spec = CURVES[key]
    full = curves.curve(key)
    funding = curves.funding.get(spec.funding)

    failed = curves.failures(key)
    if failed:
        st.warning(
            f"{len(failed)} tenor(s) of this curve did not refresh: "
            + ", ".join(k.split(":", 1)[1] for k in failed)
            + ". See Settings → Data status."
        )

    with loading_zone(2, "rates"):
        panel = cut(full, window)
        funding_window = cut(funding, window) if funding is not None else None

        if view == "Snapshot":
            _snapshot(spec, full, funding, params)
        elif view == "Over time":
            _over_time(spec, panel, funding_window, params)
        elif view == "Factors":
            _factors(panel, params)
        else:
            _moves(panel, params)
