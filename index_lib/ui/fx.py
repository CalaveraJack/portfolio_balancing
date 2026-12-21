"""
FX view: a currency pair, the carry a hedge earns or pays, and what hedging
does to a foreign asset.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from index_lib.config.curves import SYNTHETIC_BONDS
from index_lib.config.fx import BASE_CURRENCIES, CURRENCIES
from index_lib.core.fx import convert_prices
from index_lib.datasets import RatesInspectorData
from index_lib.loaders.curve_cache import CurveData
from index_lib.loaders.fx_cache import FXData
from index_lib.loaders.synthetic_bonds import synthetic_bond_prices
from index_lib.runner import short_rate
from index_lib.ui import figures
from index_lib.ui.theme import kpis, loading_zone, plot
from index_lib.ui.window import cut

HELP = {
    "pair": "Units of the base currency per 1 unit of the foreign currency (ECB).",
    "carry": (
        "What a fully hedged foreign holding earns (above zero) or pays (below) "
        "for the hedge: the base minus the foreign overnight rate, a year."
    ),
    "asset": (
        "A foreign-currency asset three ways: in its own currency, converted "
        "unhedged, and converted with a 100% rolling forward hedge."
    ),
}


def _last(series):
    series = series.dropna() if series is not None else None
    return None if series is None or series.empty else series.iloc[-1]


def _headline(spot, base, foreign, base_rate, foreign_rate, window) -> None:
    """Spot and the two overnight rates, with what changed over the window."""
    items = []
    spot = spot.dropna()
    if not spot.empty:
        move = spot.iloc[-1] / spot.iloc[0] - 1.0
        items.append(
            (f"{base} per {foreign}", f"{spot.iloc[-1]:.4f}", f"{move:+.1%} over {window}")
        )
    now_base, now_foreign = _last(base_rate), _last(foreign_rate)
    if now_base is not None:
        items.append((f"{base} overnight", f"{now_base:.2f}%"))
    if now_foreign is not None:
        items.append((f"{foreign} overnight", f"{now_foreign:.2f}%"))
    if now_base is not None and now_foreign is not None:
        items.append(
            ("Hedge carry", f"{(now_base - now_foreign) * 100:+.0f} bp", None, HELP["carry"])
        )
    if items:
        kpis(items, key="fx")


def render(
    fx: FXData,
    rates: RatesInspectorData,
    curves: CurveData,
    window: str,
    params,
):
    if fx.is_empty:
        st.warning(
            "No FX rates in the local cache. Open Settings and reload with a "
            "refreshing data mode."
        )
        return

    menu = params()
    base = (
        menu.segmented_control(
            "Base", options=list(BASE_CURRENCIES), default="USD", key="fx_base"
        )
        or "USD"
    )
    foreign_col, _ = st.columns([1, 3])
    foreigns = [c for c in CURRENCIES if c != base and c in fx.per_eur.columns]
    foreign = foreign_col.selectbox(
        "Foreign", options=foreigns, key=f"fx_foreign_{base}", help=HELP["pair"]
    )

    with loading_zone(2, "fx"):
        spot = cut(fx.rate(base, foreign), window)
        base_rate = short_rate(base, rates, fx)
        foreign_rate = short_rate(foreign, rates, fx)
        _headline(spot, base, foreign, base_rate, foreign_rate, window)

        candidates = [b.id for b in SYNTHETIC_BONDS.values() if b.currency == foreign]
        asset = None
        if candidates:
            asset = menu.selectbox(
                "Asset", options=candidates, key=f"fx_asset_{foreign}", help=HELP["asset"]
            )

        left, right = st.columns(2, gap="large")
        with left:
            plot(
                figures.make_line_fig(
                    f"{base} per {foreign}", spot, f"{base} per {foreign}", height=340
                ),
                width="stretch",
            )

        with right:
            if base_rate is None or foreign_rate is None:
                st.info(f"No overnight rate loaded for {foreign}, so no carry to show.")
            else:
                both = pd.concat([base_rate, foreign_rate], axis=1, sort=True).ffill().dropna()
                carry = cut(both.iloc[:, 0] - both.iloc[:, 1], window)
                plot(
                    figures.make_indicator_figure(
                        carry,
                        title=f"Hedge carry: {base} minus {foreign} overnight rate",
                        y_title="% a year",
                        source="SOFR / fed funds, €STR / Euribor",
                    ),
                    width="stretch",
                )
                st.caption("How to read this", help=HELP["carry"])

        if asset is None or base_rate is None or foreign_rate is None:
            return

        local = synthetic_bond_prices([asset], curves).get(asset)
        if local is None or local.empty:
            return
        local = cut(local, window)

        pair = fx.rate(base, foreign)
        views = {
            f"In {foreign}": local / local.iloc[0] * 100.0,
            f"In {base}, unhedged": convert_prices(local, pair, base_rate, foreign_rate),
            f"In {base}, hedged": convert_prices(
                local, pair, base_rate, foreign_rate, hedge_ratio=1.0
            ),
        }
        frame = pd.DataFrame(
            {k: v / v.dropna().iloc[0] * 100.0 for k, v in views.items() if not v.empty}
        )
        plot(
            figures.make_multi_line_fig(
                f"{asset}: local, unhedged and hedged (start = 100)",
                frame,
                list(frame.columns),
                "Index",
                height=380,
            ),
            width="stretch",
        )
