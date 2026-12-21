"""
Building the book: one row for the whole portfolio, then a line per sleeve.

A sleeve is a semi-portfolio: its own names, its own construction method and
settings, and a share of the book. One sleeve is a plain strategy; Add makes it
a portfolio of them. Each sleeve is one line; its names and its rarer settings
open from that line, and everything rarer about the portfolio (the period,
hedging, the volatility target) sits behind its settings button, so the page
opens on the few choices that matter.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from index_lib.config import (
    asset_class_label,
    asset_class_of,
    classes_present,
    currency_of,
    describe,
    group_by_class,
    is_synthetic,
    universe_tickers,
)
from index_lib.config.fx import BASE_CURRENCIES
from index_lib.datasets import UniverseData
from index_lib.strategy import (
    COV_ESTIMATORS,
    MAX_OPTIMIZER_NAMES,
    METHODS,
    OPTIMIZER_FORMS,
    REBALANCE_FREQUENCIES,
    OverlayConfig,
    Sleeve,
    StrategyConfig,
    UniverseSelection,
    is_optimizer_method,
    method_label,
    method_name,
    method_uses_lookback,
    unavailable_methods,
)
from index_lib.ui import filters, grid, session
from index_lib.ui.help_text import HELP

DEFAULT_CONSTITUENT_COUNT = 6

#: The portfolio row on the grid: saved work, base, rebalance, period, settings
#: (two columns, so it ends on the page edge like the sleeve lines' delete).
PORTFOLIO = (1, 1, 1, 1, 2)


# ---------------------------------------------------------------------------
# The sleeves in session state
# ---------------------------------------------------------------------------


#: A set spanning several asset classes opens with all its names up to this
#: many; a larger one with the first few of each class, so every class is
#: there without a 500-name sleeve that makes every click slow.
DEFAULT_ALL_NAMES_UP_TO = 30
DEFAULT_PER_CLASS = 3


def _default_names(available: Sequence[str], universe_key: str) -> List[str]:
    """
    The first few names in the set's own order; for a set spanning several
    asset classes, a few of each class, since the first few would cover only
    one or two.
    """
    ordered = [t for t in universe_tickers(universe_key) if t in available]
    if len(classes_present(ordered)) > 1:
        if len(ordered) <= DEFAULT_ALL_NAMES_UP_TO:
            return ordered
        picked: List[str] = []
        per_class: Dict[str, int] = {}
        for ticker in ordered:
            klass = asset_class_of(ticker)
            if per_class.get(klass, 0) < DEFAULT_PER_CLASS:
                picked.append(ticker)
                per_class[klass] = per_class.get(klass, 0) + 1
        return picked
    return (ordered or list(available))[:DEFAULT_CONSTITUENT_COUNT]


def _sleeves(available: List[str], universe_key: str) -> List[Dict[str, object]]:
    """The sleeves, opening as one; names the data no longer has are dropped."""
    sleeves = st.session_state.get(session.SLEEVES_KEY)
    if not sleeves:
        sleeves = [
            session.sleeve_state("Core", _default_names(available, universe_key), 100.0)
        ]

    missing = sorted({t for s in sleeves for t in s["names"] if t not in available})
    if missing:
        st.warning(
            f"Not in the loaded asset set, so left out: {', '.join(missing)}.",
            icon="⚠️",
        )
        for s in sleeves:
            s["names"] = [t for t in s["names"] if t in available]

    st.session_state[session.SLEEVES_KEY] = sleeves
    return sleeves


def _version() -> int:
    return int(st.session_state.get(session.VERSION_KEY, 0))


def _key(sleeve: Dict[str, object], field: str) -> str:
    return f"forge_s{sleeve['id']}_{field}"


def _add_sleeve(sleeves: List[Dict[str, object]]) -> None:
    """A new empty sleeve with an equal share; the others keep their ratios."""
    n = len(sleeves)
    share = 100.0 / (n + 1)
    total = sum(float(s["budget"]) for s in sleeves) or 1.0
    for s in sleeves:
        s["budget"] = float(s["budget"]) / total * (100.0 - share)
    taken = {s["name"] for s in sleeves}
    name = next(
        f"Sleeve {i}" for i in range(n + 1, n + 100) if f"Sleeve {i}" not in taken
    )
    sleeves.append(session.sleeve_state(name, [], share))
    # Budget boxes keep what the browser last sent; new keys take the new shares.
    session.bump_version()


def _add_cash(sleeves: List[Dict[str, object]]) -> None:
    """A cash sleeve at 10%; the others make room in proportion."""
    total = sum(float(s["budget"]) for s in sleeves) or 1.0
    for s in sleeves:
        s["budget"] = float(s["budget"]) / total * 90.0
    sleeves.append(session.sleeve_state("Cash", [], 10.0, cash=True))
    # Budget boxes keep what the browser last sent; new keys take the new shares.
    session.bump_version()


def _split_by_class(sleeve: Dict[str, object]) -> List[Dict[str, object]]:
    """One sleeve per asset class of this sleeve's names, equal shares."""
    groups = group_by_class(sleeve["names"])
    share = 100.0 / len(groups)
    out = []
    for k, names in groups.items():
        part = session.sleeve_state(asset_class_label(k), names, share)
        part.update({f: sleeve[f] for f in session.SLEEVE_DEFAULTS})
        out.append(part)
    return out


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------


def _first_priced(data: UniverseData, names: Sequence[str]) -> Dict[str, pd.Timestamp]:
    out = {}
    for name in names:
        if name in data.close.columns:
            first = data.close[name].first_valid_index()
            if first is not None:
                out[name] = pd.Timestamp(first)
    return out


def _overlay_settings() -> OverlayConfig:
    enabled = st.toggle("Volatility target", key="forge_vol_on", help=HELP["vol"])
    if not enabled:
        return OverlayConfig.from_ui(
            enabled=False,
            target_vol_pct=None,
            vol_lookback=None,
            max_leverage=None,
            min_leverage=None,
            borrow_spread_pct=None,
        )
    target_col, lb_col = st.columns(2)
    max_col, min_col, spread_col = st.columns(3)
    return OverlayConfig.from_ui(
        enabled=True,
        target_vol_pct=target_col.number_input(
            "Target vol (%)",
            key="forge_target_vol",
            min_value=1.0,
            step=0.5,
            value=10.0,
            help=HELP["target_vol"],
        ),
        vol_lookback=lb_col.number_input(
            "Vol lookback (days)",
            key="forge_vol_lb",
            min_value=10,
            step=1,
            value=63,
            help=HELP["vol_lookback"],
        ),
        max_leverage=max_col.number_input(
            "Max leverage",
            key="forge_max_lev",
            min_value=0.0,
            step=0.1,
            value=2.0,
            help=HELP["max_lev"],
        ),
        min_leverage=min_col.number_input(
            "Min leverage",
            key="forge_min_lev",
            min_value=0.0,
            step=0.1,
            value=0.0,
            help=HELP["min_lev"],
        ),
        borrow_spread_pct=spread_col.number_input(
            "Borrow spread (%)",
            key="forge_borrow_spread",
            min_value=0.0,
            step=0.1,
            value=1.0,
            help=HELP["lev_spread"],
        ),
    )


def _currency_hedges(held: List[str], base: str) -> Dict[str, float]:
    """One hedge ratio per foreign currency held."""
    foreign = sorted({currency_of(t) for t in held} - {base})
    return {
        ccy: st.number_input(
            f"{ccy} hedged (%)",
            key=f"forge_hedge_{ccy}",
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            value=0.0,
            help=HELP["currency_hedge"],
        )
        for ccy in foreign
    }


def _portfolio(data: UniverseData, held: List[str], several: bool, foreign: bool):
    """
    One row: saved work, rebalance, the period and a settings button for the
    rest (base currency, hedging, drift band, volatility target). Returns the portfolio settings, the overlay, and the
    row's first column, which the Forge fills with its saved-work menu.
    """
    open_col, save_col, rebalance_col, period_col, more_col = grid.row(PORTFOLIO)
    rebalance = rebalance_col.selectbox(
        "Rebalance",
        key="forge_rebalance",
        options=list(REBALANCE_FREQUENCIES),
        format_func=lambda key: REBALANCE_FREQUENCIES[key],
        help=HELP["rebalance"],
    )
    first_day = data.close.index.min().date()
    last_day = data.close.index.max().date()
    # The browser sends a date field's last value back on every rerun, so
    # clearing it does not reset it; a new key per data range does.
    window_key = f"{first_day}_{last_day}_{session.held_names_key()}"
    first_priced = _first_priced(data, held)
    common_start = max(first_priced.values()).date() if first_priced else first_day
    start_key, end_key = f"forge_start_{window_key}", f"forge_end_{window_key}"

    # The period reads as what it is; clicking it opens the two dates.
    shown_start = st.session_state.get(start_key, common_start)
    shown_end = st.session_state.get(end_key, last_day)
    with period_col.popover(
        f"{shown_start} → {shown_end}",
        icon=":material/date_range:",
        help=HELP["start"],
        width="stretch",
    ):
        start = st.date_input(
            "Start",
            key=start_key,
            value=common_start,
            min_value=first_day,
            max_value=last_day,
        )
        end = st.date_input(
            "End",
            key=end_key,
            value=last_day,
            min_value=first_day,
            max_value=last_day,
        )

    band = cost = 0.0
    hedges: Dict[str, float] = {}
    with more_col.popover(
        "", icon=":material/tune:", help=HELP["portfolio_more"], width="stretch"
    ):
        base = (
            st.segmented_control(
                "Base currency",
                options=list(BASE_CURRENCIES),
                default=BASE_CURRENCIES[0],
                key="forge_base_ccy",
                help=HELP["base_ccy"],
            )
            or BASE_CURRENCIES[0]
        )
        if foreign:
            hedges = _currency_hedges(held, base)
            cost = st.number_input(
                "Hedge cost (bp a year)",
                key="forge_hedge_cost",
                min_value=0.0,
                step=5.0,
                value=0.0,
                help=HELP["hedge_cost"],
            )
        if several:
            band = st.number_input(
                "Drift band (%)",
                key="forge_band",
                min_value=0.0,
                max_value=50.0,
                step=0.5,
                value=0.0,
                help=HELP["band"],
            )
        overlay = _overlay_settings()

    # What the settings button hides, said in one line when it is not default.
    notes = []
    if base != BASE_CURRENCIES[0]:
        notes.append(f"in {base}")
    if overlay.enabled:
        notes.append(f"vol target {overlay.target_vol * 100:.0f}%")
    hedged = {c: h for c, h in hedges.items() if h}
    if hedged:
        notes.append(
            "hedged " + ", ".join(f"{c} {h:.0f}%" for c, h in sorted(hedged.items()))
        )
    if cost:
        notes.append(f"hedge cost {cost:.0f} bp")
    if band:
        notes.append(f"drift band {band:.1f}%")
    late = sorted((d, name) for name, d in first_priced.items() if d.date() > start)
    if late:
        listed = ", ".join(f"{name} from {d.date()}" for d, name in late[:4])
        more = f" and {len(late) - 4} more" if len(late) > 4 else ""
        notes.append(f"{listed}{more}")
    if notes:
        st.caption(f":orange[{' · '.join(notes)}]")

    return (
        dict(
            rebalance=rebalance,
            start=str(start),
            end=str(end),
            base_currency=base,
            currency_hedges_pct=hedges or None,
            hedge_cost_bp=cost,
            rebalance_band_pct=band or None,
        ),
        overlay,
        (open_col, save_col),
    )


# ---------------------------------------------------------------------------
# One sleeve
# ---------------------------------------------------------------------------


def _names_picker(sleeve: Dict[str, object], available: List[str]) -> None:
    """Every name in the set, filtered by class and text; ticked ones are held."""
    classes = classes_present(available)
    keep = (
        filters.pills(
            "Asset class",
            classes,
            _key(sleeve, "classes"),
            format_func=asset_class_label,
        )
        if len(classes) > 1
        else classes
    )
    needle = filters.search(_key(sleeve, "q"), "Ticker or description")
    shown = [
        t
        for t in available
        if asset_class_of(t) in keep and needle in f"{t} {describe(t)}".lower()
    ]

    held = list(sleeve["names"])
    all_col, none_col = st.columns(2)
    if all_col.button("All", key=_key(sleeve, "all"), width="stretch"):
        held = list(dict.fromkeys([*held, *shown]))
        session.bump_version()
    if none_col.button("None", key=_key(sleeve, "none"), width="stretch"):
        held = [t for t in held if t not in shown]
        session.bump_version()

    if shown:
        frame = pd.DataFrame({"Hold": [t in held for t in shown], "Ticker": shown})
        descriptions = [describe(t) for t in shown]
        if any(d != "Single stock" for d in descriptions):
            frame["What it is"] = descriptions
        if any(is_synthetic(t) for t in shown):
            frame["Data"] = ["beta" if is_synthetic(t) else "" for t in shown]
        version = st.session_state.get(session.VERSION_KEY, 0)
        edited = st.data_editor(
            frame,
            key=f"{_key(sleeve, 'names')}_{needle}_{'-'.join(keep)}_{version}",
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(shown), 360),
            disabled=[c for c in frame.columns if c != "Hold"],
            column_config={"Hold": st.column_config.CheckboxColumn(width="small")},
        )
        ticked = set(edited.loc[edited["Hold"], "Ticker"])
        held = [t for t in available if (t in held and t not in shown) or t in ticked]
    else:
        st.caption("No names match.")
    if any(is_synthetic(t) for t in shown):
        st.caption(":gray[BETA · synthetic bonds]", help=HELP["beta"])

    before = set(sleeve["names"])
    sleeve["names"] = [t for t in available if t in held]
    # Only a change of names: the list is also put in the set's order here,
    # which changes nothing that is drawn.
    if set(sleeve["names"]) != before:
        # The button that opens this list was drawn with the old count, and
        # the sleeve notes with the old names: draw them again.
        _redraw()


def _redraw() -> None:
    """Rerun the Strategy Forge alone when possible, else the whole page."""
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


def _sleeve_settings(sleeve: Dict[str, object], base: str) -> None:
    """The sleeve's rarer settings; only what applies to its method is shown."""
    method = str(sleeve["method"])
    optimizer = is_optimizer_method(method)

    def number(field, label, help_key, **kw):
        sleeve[field] = st.number_input(
            label,
            key=_key(sleeve, field),
            value=sleeve[field],
            help=HELP[help_key],
            **kw,
        )

    def choice(field, label, options, help_key):
        sleeve[field] = st.selectbox(
            label,
            options=list(options),
            index=list(options).index(sleeve[field]),
            format_func=lambda k: options[k],
            key=_key(sleeve, field),
            help=HELP[help_key],
        )

    if method_uses_lookback(method) and not optimizer:
        number("lookback", "Lookback (days)", "lookback", min_value=20, step=1)
    if method == "target_duration":
        number(
            "target_duration",
            "Target duration (years)",
            "target_duration",
            min_value=0.5,
            max_value=30.0,
            step=0.5,
        )
    number("cap", "Weight cap (%)", "cap", min_value=0.0, step=0.5)
    if any(currency_of(t) != base for t in sleeve["names"]):
        sleeve["hedge_own"] = st.toggle(
            "Own hedge ratio",
            key=_key(sleeve, "hedge_own"),
            value=bool(sleeve["hedge_own"]),
            help=HELP["hedge_own"],
        )
        if sleeve["hedge_own"]:
            number(
                "hedge", "Hedged (%)", "hedge", min_value=0.0, max_value=100.0, step=5.0
            )

    if not optimizer:
        return
    st.caption("Optimizer")
    choice("optimizer_form", "Form", OPTIMIZER_FORMS, "form")
    number("cov_lookback", "Covariance lookback (days)", "cov_lookback", min_value=20)
    choice("cov_estimator", "Covariance estimator", COV_ESTIMATORS, "estimator")
    number("min_weight", "Min weight (%)", "min_weight", min_value=-100.0, step=0.5)
    if method == "max_sharpe":
        number("rf", "Risk-free rate (%)", "rf", step=0.25)
    if sleeve["optimizer_form"] == "long_short":
        number("net", "Net exposure (%)", "net", min_value=0.0, max_value=300.0)
        number("max_gross", "Max gross exposure (%)", "gross", min_value=0.0, step=5.0)
        number("short_borrow", "Short spread (%)", "short_spread", min_value=0.0)


def _changed(sleeve: Dict[str, object]) -> List[str]:
    """The sleeve's settings that differ from the defaults, in short."""
    labels = {
        "cap": "cap {:.0f}%",
        "lookback": "lookback {:.0f}d",
    }
    out = [
        fmt.format(float(sleeve[f]))
        for f, fmt in labels.items()
        if float(sleeve[f]) != float(session.SLEEVE_DEFAULTS[f])
    ]
    if sleeve["method"] == "target_duration":
        out.append(f"duration {float(sleeve['target_duration']):.1f}y")
    if sleeve["hedge_own"]:
        out.append(f"own hedge {float(sleeve['hedge']):.0f}%")
    if sleeve["optimizer_form"] != "long_only":
        out.append("long/short")
    return out


def _sleeve_row(
    sleeve: Dict[str, object],
    available: List[str],
    base: str,
    capped: set,
    durations: set,
    *,
    several: bool,
) -> bool:
    """
    One line: name, budget, method, names, settings, delete; a single sleeve is
    method, names, settings and the Add menu. True if deleted.
    """
    columns = iter(
        # Bottom-aligned: a labelled box beside unlabelled buttons must share
        # the box's baseline, not its centre.
        grid.row((1, 1, 1, 1, 1, 1) if several else (3, 1, 1, 1))
    )

    if several:
        sleeve["name"] = (
            next(columns)
            .text_input(
                "Sleeve",
                key=_key(sleeve, "name"),
                value=sleeve["name"],
                label_visibility="collapsed",
            )
            .strip()
            or sleeve["name"]
        )
        sleeve["budget"] = next(columns).number_input(
            "Budget (%)",
            key=f"{_key(sleeve, 'budget')}_{_version()}",
            value=float(sleeve["budget"]),
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            format="%.1f",
            label_visibility="collapsed",
        )

    if sleeve["cash"]:
        next(columns).text_input(
            "Method",
            value=f"Cash at the {base} overnight rate",
            key=f"{_key(sleeve, 'cash')}_{base}",
            disabled=True,
            label_visibility="collapsed",
            help=HELP["cash_sleeve"],
        )
        next(columns)
        next(columns)
        return next(columns).button(
            ":material/delete:",
            key=_key(sleeve, "delete"),
            help=HELP["delete_sleeve"],
            width="stretch",
        )

    # Only what applies to these names: no cap weight without caps, no price
    # weight for funds or synthetic bonds, bond rules only for bonds.
    excluded = unavailable_methods(
        sleeve["names"], lambda t: t in capped, lambda t: t in durations
    )
    options = [m for m in METHODS if m not in excluded]
    if sleeve["method"] not in options:
        if len(sleeve["names"]) > MAX_OPTIMIZER_NAMES and is_optimizer_method(
            sleeve["method"]
        ):
            st.toast(
                f"{method_name(sleeve['method'])} takes at most "
                f"{MAX_OPTIMIZER_NAMES} names; {sleeve['name']} now uses "
                f"{method_name(options[0])}.",
                icon=":material/speed:",
            )
        sleeve["method"] = options[0]
        st.session_state.pop(_key(sleeve, "method"), None)
    reasons = "; ".join(
        f"{method_label(m).split(' · ')[0]} {why}" for m, why in excluded.items()
    )
    sleeve["method"] = next(columns).selectbox(
        "Method",
        options=options,
        index=options.index(sleeve["method"]),
        format_func=method_label,
        key=_key(sleeve, "method"),
        label_visibility="collapsed" if several else "visible",
        help=HELP["method"] + (f" Not offered here: {reasons}." if reasons else ""),
    )

    count = len(sleeve["names"])
    tags = sorted({currency_of(t) for t in sleeve["names"]} - {base})
    if any(is_synthetic(t) for t in sleeve["names"]):
        tags.append(":gray[beta]")
    with next(columns).popover(
        f"{count} name{'s' if count != 1 else ''}"
        + "".join(f" · {tag}" for tag in tags),
        icon=":material/list:",
        width="stretch",
    ):
        _names_picker(sleeve, available)

    with next(columns).popover(
        ":material/tune:", help=HELP["sleeve_more"], width="stretch"
    ):
        _sleeve_settings(sleeve, base)

    if not several:
        _add_menu(next(columns), st.session_state[session.SLEEVES_KEY], several)
    if several:
        return next(columns).button(
            ":material/delete:",
            key=_key(sleeve, "delete"),
            help=HELP["delete_sleeve"],
            width="stretch",
        )
    return False


def _add_menu(container, sleeves: List[Dict[str, object]], several: bool) -> None:
    """Add a sleeve, a cash sleeve, or split one sleeve by class: one menu."""
    with container.popover(
        "Add" if several else "",
        icon=":material/add:",
        help=HELP["sleeves"],
        width="stretch",
    ):
        if st.button(
            "Add sleeve",
            key="forge_add",
            icon=":material/add:",
            width="stretch",
            help=HELP["add_sleeve"],
        ):
            _add_sleeve(sleeves)
            st.rerun()
        if not any(s["cash"] for s in sleeves) and st.button(
            "Add cash",
            key="forge_add_cash",
            icon=":material/savings:",
            width="stretch",
            help=HELP["cash_sleeve"],
        ):
            _add_cash(sleeves)
            st.rerun()
        if (
            not several
            and len(classes_present(sleeves[0]["names"])) > 1
            and st.button(
                "One sleeve per asset class",
                key="forge_split",
                icon=":material/call_split:",
                width="stretch",
                help=HELP["split"],
            )
        ):
            st.session_state[session.SLEEVES_KEY] = _split_by_class(sleeves[0])
            st.rerun()


def _sleeve_notes(sleeves: List[Dict[str, object]], several: bool) -> None:
    """One line of what needs attention: total, empty sleeves, changed settings."""
    notes = []
    if several:
        total = sum(float(s["budget"]) for s in sleeves)
        if abs(total - 100.0) > 0.5:
            notes.append(f"budgets total {total:.1f}%, scaled to 100%")
    empty = [str(s["name"]) for s in sleeves if not s["names"] and not s["cash"]]
    if empty:
        notes.append(f"no names yet in {', '.join(empty)}")
    for s in sleeves:
        if s["cash"]:
            continue
        changed = _changed(s)
        if changed:
            prefix = f"{s['name']}: " if several else ""
            notes.append(prefix + ", ".join(changed))
    if notes:
        st.caption(f":orange[{' · '.join(notes)}]")


# ---------------------------------------------------------------------------
# The whole book
# ---------------------------------------------------------------------------


def _strategy(sleeve: Dict[str, object], **portfolio) -> StrategyConfig:
    return StrategyConfig.from_ui(
        method=str(sleeve["method"]),
        lookback=sleeve["lookback"],
        cov_lookback=sleeve["cov_lookback"],
        cap_pct=sleeve["cap"],
        optimizer_form=str(sleeve["optimizer_form"]),
        min_weight_pct=sleeve["min_weight"],
        # One cap: the optimizer works to it, the simple rules trim to it.
        max_weight_pct=sleeve["cap"],
        net_exposure_pct=(
            sleeve["net"] if sleeve["optimizer_form"] == "long_short" else 100.0
        ),
        max_gross_exposure_pct=sleeve["max_gross"],
        short_borrow_cost_pct=sleeve["short_borrow"],
        rf_rate_pct=sleeve["rf"],
        cov_estimator=str(sleeve["cov_estimator"]),
        hedge_override_pct=sleeve["hedge"] if sleeve["hedge_own"] else None,
        target_duration=sleeve["target_duration"],
        **portfolio,
    )


def render(
    data: UniverseData, universe_key: str, available: List[str]
):
    """
    Draw the portfolio and its sleeves; return the holdings, the strategy, the
    overlay, and the place on the portfolio row kept for saved work. The
    strategy is None when there is nothing to run.
    """
    sleeves = _sleeves(available, universe_key)
    several = len(sleeves) > 1
    caps = data.market_caps
    capped = (
        {c for c in caps.columns if caps[c].notna().any()}
        if caps is not None and not caps.empty
        else set()
    )
    durations = set(data.bond_durations.columns)
    held = session.held_names()
    foreign_any = any(currency_of(t) != "USD" for t in held) or (
        st.session_state.get("forge_base_ccy", "USD") != "USD"
    )

    portfolio, overlay, saved_slot = _portfolio(data, held, several, foreign_any)
    base = portfolio["base_currency"]

    if several:
        for column, label in zip(
            grid.row((1, 1, 1, 1, 1, 1)), ("Sleeve", "Budget (%)", "Method", "Names")
        ):
            column.caption(label)

    deleted = [
        s["id"]
        for s in sleeves
        if _sleeve_row(s, available, base, capped, durations, several=several)
    ]
    if deleted:
        st.session_state[session.SLEEVES_KEY] = [
            s for s in sleeves if s["id"] not in deleted
        ]
        st.rerun()

    if several:
        add_col, _ = grid.row((1, 5))
        _add_menu(add_col, sleeves, several)
    _sleeve_notes(sleeves, several)

    funded = [
        s for s in sleeves if (s["names"] or s["cash"]) and float(s["budget"]) > 0
    ]
    if all(s["cash"] for s in funded):
        funded = []
    selection = UniverseSelection.from_ui(
        universe=universe_key, constituents=session.held_names()
    )
    if not funded:
        return selection, None, overlay, saved_slot
    if len(funded) == 1:
        selection = UniverseSelection.from_ui(
            universe=universe_key, constituents=funded[0]["names"]
        )
        return selection, _strategy(funded[0], **portfolio), overlay, saved_slot

    # Sleeve names key the budgets, so they must differ.
    seen: Dict[str, int] = {}
    for s in funded:
        seen[s["name"]] = seen.get(s["name"], 0) + 1
        if seen[s["name"]] > 1:
            s["name"] = f"{s['name']} {seen[s['name']]}"

    parts = [
        Sleeve(
            name=str(s["name"]),
            constituents=tuple(s["names"]),
            budget=float(s["budget"]) / 100.0,
            config=_strategy(s, rebalance=portfolio["rebalance"], start=None, end=None),
            cash=bool(s["cash"]),
        )
        for s in funded
    ]
    return (
        selection,
        _strategy(funded[0], sleeves=parts, **portfolio),
        overlay,
        saved_slot,
    )
