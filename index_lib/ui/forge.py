"""
Strategy Forge tab: build a strategy, read its results, keep it.

Top: the build, one row for the portfolio (with saved work on its left) and a
line per sleeve. Below: the results, one view at a time behind underlined
sub-tabs (performance, holdings, risk, simulation), with recording the run and
the view's rarer settings on the right of that bar, as on Data Inspection.
While a change is being computed the results are covered by the loading
triangle rather than redrawn in view.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from index_lib import allocation, diagnostics, library, runner, runs
from index_lib.core.backtest import BOND_METHODS
from index_lib.datasets import RatesInspectorData, UniverseData
from index_lib.loaders.fx_cache import FXData
from index_lib.strategy import (
    MonteCarloConfig,
    OverlayConfig,
    StrategyConfig,
    UniverseSelection,
    method_name,
)
from index_lib.ui import cache, figures, grid, regime_overlay, session, sleeves, tables
from index_lib.ui.formatting import fmt_pct
from index_lib.ui.help_text import HELP, MC_METHOD_HELP
from index_lib.ui.theme import (
    SERIES_COLORS,
    empty_state,
    kpis,
    loading_zone,
    note,
    plot,
    screen,
    section,
    subnav,
)

MC_SESSION_KEY = "mc_result"
OPEN_RUN_KEY = "_open_run"
#: The last backtest the user ran: what it was run on, and what it gave.
BACKTEST_KEY = "_forge_backtest"
#: The button that runs it.
RUN_KEY = "forge_run"

VIEWS = ("Performance", "Holdings", "Risk", "Simulation")

# ---------------------------------------------------------------------------
# Saved work: strategies (the settings) and saved results
# ---------------------------------------------------------------------------


def _mc_engines(cfg: StrategyConfig) -> Dict[str, str]:
    if (
        cfg.uses_optimizer
        or cfg.has_sleeves
        or cfg.method in BOND_METHODS
        or cfg.base_currency != "USD"
    ):
        return {"strategy_bootstrap": "Strategy Return Bootstrap"}
    if cfg.method == "cap_weight":
        return {"bootstrap": "Constituent Bootstrap with Historical Caps"}
    return {
        "bootstrap": "Constituent Bootstrap (blocks)",
        "gbm": "Constituent GBM (correlated)",
    }


def _mc_kind(cfg: StrategyConfig) -> str:
    if cfg.has_sleeves:
        return "sleeves"
    if cfg.uses_optimizer:
        return "optimizer"
    if cfg.method == "cap_weight":
        return "cap_weight"
    return "passive"


def _construction_name(cfg: StrategyConfig) -> str:
    """The method, or for a book of sleeves its budgets in short."""
    if not cfg.has_sleeves:
        return method_name(cfg.method)
    shares = "/".join(f"{v * 100:.0f}" for v in cfg.budgets.values())
    return f"{len(cfg.budgets)} sleeves {shares}"


def _describe(saved: library.SavedStrategy) -> str:
    """One line for the dropdown: a portfolio says how many names it carries."""
    label = f"{saved.name} — {_construction_name(saved.config)}"
    if saved.stocks is not None:
        label += f" · {len(saved.stocks)} names"
    return label


def _describe_run(record: runs.RunRecord) -> str:
    taken = record.created_at[:16].replace("T", " ")
    # Default names already carry the period; say it only once.
    label = record.name
    if record.period not in label:
        label += f" · {record.period}"
    return f"{label} · saved {taken}"


def _open_popover() -> None:
    """
    Load a saved strategy. Once one is loaded the button says which, so there
    is no separate line for it.
    """
    loaded = session.loaded_name()
    with st.popover(
        f"Strategy: {loaded}" if loaded else "Load strategy",
        icon=":material/folder_open:",
        help=HELP["open"],
        width="stretch",
    ):
        saved = library.list_templates()
        if not saved:
            st.caption(
                "No saved strategies yet. **Save strategy** keeps the settings above."
            )
            return
        st.selectbox(
            "Saved strategies",
            key="lib_selected",
            options=[s.name for s in saved],
            format_func=lambda n: next((_describe(s) for s in saved if s.name == n), n),
        )
        load_btn, delete_btn = st.columns(2)
        load_btn.button("Load", key="lib_load", width="stretch", type="primary")
        delete_btn.button("Delete", key="lib_delete", width="stretch")


def _save_popover(selection: UniverseSelection) -> None:
    """Keep the settings above: alone as a strategy, with the names as a portfolio."""
    # Keyed so the stylesheet gives it the save colour (see "Save" in styles.css).
    with st.container(key="save-pop-strategy"), st.popover(
        "Save strategy", icon=":material/save:", help=HELP["save"], width="stretch"
    ):
        st.text_input("Name", key="lib_name", placeholder="e.g. Sixty-forty")
        st.text_input(
            "Description (optional)",
            key="lib_description",
            placeholder="What is this for?",
        )
        keep_stocks = st.toggle(
            f"Also save the {len(selection)} selected names",
            key="lib_save_stocks",
            help=(
                "Off: a strategy, the settings alone, which runs on any stock "
                "set. On: a portfolio, the settings plus these names; opening "
                "it restores both. Neither keeps the dates."
            ),
        )
        st.button(
            "Save portfolio" if keep_stocks else "Save strategy",
            key="lib_save",
            width="stretch",
            type="primary",
            icon=":material/save:",
        )


def _handle_library_actions(
    config: StrategyConfig,
    overlay: OverlayConfig,
    selection: UniverseSelection,
) -> None:
    """Act on the library buttons, now that the current settings are known."""
    if st.session_state.get("lib_save"):
        name = (st.session_state.get("lib_name") or "").strip()
        keep_stocks = bool(st.session_state.get("lib_save_stocks"))

        if not name:
            session.flash("warning", "Give it a name before saving.")
        elif keep_stocks and selection.is_empty:
            session.flash("warning", "Pick at least one name to save a portfolio.")
        else:
            try:
                library.save_template(
                    name,
                    config,
                    overlay,
                    stocks=(
                        library.stocks_from_selection(selection)
                        if keep_stocks
                        else None
                    ),
                    description=st.session_state.get("lib_description", ""),
                )
                st.session_state[session.LOADED_NAME_KEY] = name
                kind = "portfolio" if keep_stocks else "strategy"
                session.flash("success", f"Saved **{name}** as a {kind}.")
            except library.TemplateError as exc:
                session.flash("error", str(exc))

        st.rerun()

    if st.session_state.get("lib_load"):
        try:
            session.queue_load(
                library.load_template(st.session_state.get("lib_selected"))
            )
        except library.TemplateError as exc:
            session.flash("error", str(exc))

        st.rerun()

    if st.session_state.get("lib_delete"):
        name = st.session_state.get("lib_selected")

        if library.delete_template(name):
            session.flash("success", f"Deleted **{name}**.")
            if session.loaded_name() == name:
                st.session_state.pop(session.LOADED_NAME_KEY, None)

        # The dropdown options just changed; a stale pick would be invalid.
        st.session_state.pop("lib_selected", None)
        st.rerun()


def _positional(cfg: StrategyConfig) -> Tuple[StrategyConfig, Dict[str, str]]:
    """
    The config with sleeves named by position, for the backtest cache.

    Renaming a sleeve changes nothing that is computed, so it must not cost a
    recalculation; the real names go back on afterwards.
    """
    if not cfg.sleeves:
        return cfg, {}
    keyed = tuple(replace(s, name=f"#{i}") for i, s in enumerate(cfg.sleeves))
    return replace(cfg, sleeves=keyed), {
        f"#{i}": s.name for i, s in enumerate(cfg.sleeves)
    }


def _renamed(result: runner.BacktestResult, names: Dict[str, str]):
    if not names:
        return result
    holdings = result.sleeve_holdings
    if holdings is not None and not holdings.empty:
        holdings = holdings.rename(columns=names, level=0)
    optimizer = result.optimizer
    if "sleeve" in optimizer.columns:
        optimizer = optimizer.assign(sleeve=optimizer["sleeve"].map(names))
    return replace(
        result,
        sleeve_weights=(
            result.sleeve_weights.rename(columns=names)
            if result.sleeve_weights is not None
            else None
        ),
        sleeve_holdings=holdings,
        optimizer=optimizer,
    )


def _default_run_name(cfg: StrategyConfig) -> str:
    base = session.loaded_name() or _construction_name(cfg)
    return f"{base} · {cfg.start} to {cfg.end}"


def _handle_run_actions(ran, data_mode: str, data_vintage: str) -> None:
    """Act on the run buttons. Recording keeps the last backtest, as shown."""
    if st.session_state.get("run_save") and ran is not None:
        config = ran["cfg"]
        # No name is no reason to refuse: the run gets one from what it is.
        name = (st.session_state.get("run_name") or "").strip() or _default_run_name(
            config
        )
        try:
            runs.save_run(
                name,
                ran["result"],
                config,
                ran["overlay"],
                ran["selection"],
                data_mode=data_mode,
                data_vintage=data_vintage,
            )
            session.flash("success", f"Results saved as **{name}**.")
        except (runs.RunError, library.TemplateError) as exc:
            session.flash("error", str(exc))

        st.rerun()

    if st.session_state.get("run_open"):
        st.session_state[OPEN_RUN_KEY] = st.session_state.get("run_selected")
        st.rerun()

    if st.session_state.get("run_delete"):
        run_id = st.session_state.get("run_selected")

        if runs.delete_run(run_id):
            session.flash("success", "Deleted those saved results.")
            if st.session_state.get(OPEN_RUN_KEY) == run_id:
                st.session_state.pop(OPEN_RUN_KEY, None)

        st.session_state.pop("run_selected", None)
        st.rerun()


def _resolve_open_run(
    live: Optional[runner.BacktestResult], data_vintage: str
) -> Tuple[Optional[runner.BacktestResult], Optional[runs.RunRecord]]:
    """
    Decide what the page shows: the live backtest, or a recorded one.

    When the prices have moved since a run was taken, the two differ and the
    choice is the user's, so both options are offered with their consequences.
    """
    run_id = st.session_state.get(OPEN_RUN_KEY)
    if not run_id:
        return live, None

    try:
        record, stored = runs.load_run(run_id)
    except runs.RunError as exc:
        st.session_state.pop(OPEN_RUN_KEY, None)
        st.error(str(exc))
        return live, None

    header, close_col = grid.row((4, 2))
    header.info(f"Showing saved results **{record.name}** ({record.period}).")
    if close_col.button("Back to live", key="run_close", width="stretch"):
        st.session_state.pop(OPEN_RUN_KEY, None)
        st.rerun()

    if not record.is_stale(data_vintage):
        return stored, record

    st.warning(
        "The price data has been refreshed since this run was recorded, "
        "or it was recorded on another asset set.",
        icon="⚠️",
    )
    keep_col, rerun_col = st.columns(2)

    keep_col.caption(
        "**Keeping it** leaves the numbers exactly as recorded, so it stays "
        "comparable with other runs of the same vintage. They may rest on data "
        "that has since been corrected, and they stop at the older end date."
    )
    rerun_col.caption(
        "**Re-running** picks up corrections and any history added since. The "
        "figures will move, so anything you concluded from this run may change."
    )

    if rerun_col.button("Re-run on current data", key="run_rerun", width="stretch"):
        st.session_state.pop(OPEN_RUN_KEY, None)
        st.rerun()

    return stored, record


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _snapshots_popover(ran, can_take: bool) -> None:
    """
    Saved results: a backtest's numbers kept exactly as they are, to reopen
    here or set side by side in Compare. Save the backtest on screen, or open
    one saved earlier.
    """
    with st.container(key="save-pop-results"), st.popover(
        "Save results", icon=":material/bookmark_add:", help=HELP["save_results"]
    ):
        if can_take:
            st.caption(
                "Keeps these results exactly as they are now, to reopen later "
                "or compare in the Compare tab."
            )
            st.text_input(
                "Name",
                key="run_name",
                placeholder=_default_run_name(ran["cfg"]),
            )
            st.button(
                "Save these results",
                key="run_save",
                width="stretch",
                type="primary",
                icon=":material/bookmark_add:",
            )
        else:
            st.caption("Run the backtest first; then its results can be saved.")

        saved = runs.list_runs()
        if not saved:
            return
        st.divider()
        labels = runs.unique_labels(saved, _describe_run)
        st.selectbox(
            "Saved results",
            key="run_selected",
            options=[r.run_id for r in saved],
            format_func=lambda rid: labels.get(rid, rid),
        )
        open_btn, drop_btn = st.columns(2)
        open_btn.button("Open", key="run_open", width="stretch")
        drop_btn.button("Delete", key="run_delete", width="stretch")


def _results_bar():
    """
    The results' sub-tabs, with Save results and the run button on the right.
    Returns the view and the two places the tools go, which are filled once
    it is known whether a backtest is being run.
    """
    with st.container(key="forge-bar"):
        nav_col, tools_col = st.columns([3, 2], vertical_alignment="bottom")
        with nav_col:
            view = subnav("Results", VIEWS, key="forge_view")
        with tools_col.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="bottom",
            key="forge-tools",
        ):
            record_slot = st.empty()
            run_slot = st.empty()
    return view, record_slot, run_slot


#: The run button in each state: label, icon, whether it can be pressed, help.
RUN_BUTTON = {
    "none": ("Run backtest", ":material/play_arrow:", True, HELP["run_backtest"]),
    "stale": ("Run backtest", ":material/play_arrow:", True, HELP["run_stale"]),
    "running": ("Backtesting", ":material/hourglass_top:", False, None),
    "fresh": ("Up to date", ":material/check:", False, HELP["run_fresh"]),
}


def _runtime_note(data, cfg, selection) -> None:
    """Say so before a run that will take more than a minute: optimizers
    solve once per rebalance, and many names or a long history add up."""
    seconds = runner.estimated_seconds(data, cfg, selection)
    if seconds < 60:
        return
    minutes = seconds / 60.0
    took = "about a minute" if minutes < 1.5 else f"about {minutes:.0f} minutes"
    st.caption(
        f":material/schedule: This backtest will take {took}: the optimizers "
        "solve once per rebalance. Fewer names, a later start or a less "
        "frequent rebalance is faster."
    )


def _run_button(slot, state: str) -> None:
    """
    The one button that runs the backtest. It asks to be pressed while the
    results are missing or out of date, and stands down once they match the
    settings; the state is in its container's key, for the stylesheet.
    """
    label, icon, live, help_text = RUN_BUTTON[state]
    with slot.container(
        key=f"forge-run-{state}", horizontal=True, horizontal_alignment="right"
    ):
        st.button(
            label,
            key=RUN_KEY if live else f"{RUN_KEY}_{state}",
            icon=icon,
            disabled=not live,
            help=help_text,
        )


def _leverage(result: runner.BacktestResult) -> Optional[pd.Series]:
    if result.overlay is not None and "leverage" in result.overlay:
        return result.overlay["leverage"]
    return None


def _render_performance(
    result: runner.BacktestResult,
    regimes: Optional[regime_overlay.ActiveRegimes] = None,
) -> None:
    """
    The five numbers worth a glance, the index and how far it fell; with a
    regime detector chosen in the sidebar, both charts are coloured by
    regime and the numbers are split by regime below them.
    """
    stats = result.stats
    sharpe = stats.get("sharpe_0rf")
    kpis(
        [
            ("Total return", fmt_pct(stats.get("total_return")), None, HELP["backtest"]),
            ("CAGR", fmt_pct(stats.get("cagr"))),
            ("Ann. vol", fmt_pct(stats.get("vol_ann"))),
            (
                "Sharpe",
                "-" if sharpe is None or pd.isna(sharpe) else f"{float(sharpe):.2f}",
                None,
                "Against a zero risk-free rate.",
            ),
            ("Max drawdown", fmt_pct(stats.get("max_drawdown"))),
        ],
        key="forge-performance",
    )
    plot(
        regime_overlay.bands_on(
            figures.make_line_fig(
                "Index level", result.index_level, "Index level", height=360
            ),
            regimes,
        ),
        width="stretch",
    )
    plot(
        regime_overlay.bands_on(
            figures.make_line_fig(
                "Drawdown",
                diagnostics.drawdown_series(result.index_level),
                "Drawdown",
                height=240,
            ),
            regimes,
        ),
        width="stretch",
    )
    if regimes is None:
        return
    level = result.index_level.dropna()
    fit = regime_overlay.fit_notes(regimes, level.index, level=level)
    if fit.usable:
        section(
            "By regime",
            help="How the strategy did on the days of each market regime, from "
            "the detector chosen in the sidebar.",
        )
        regime_overlay.show_performance(
            regimes, level.to_frame("Strategy"), by_line=False
        )


#: Colour follows the part, never its rank, so it keeps its colour whichever
#: others are in the book.
def _part_colors(labels) -> Dict[str, str]:
    return {
        label: SERIES_COLORS[i % len(SERIES_COLORS)] for i, label in enumerate(labels)
    }


#: More bars than this and they turn into a texture.
MAX_BARS = 60
#: Names shown by name in a bar chart; the rest are summed as Other.
TOP_NAMES = 10


def _bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Weights at rebalances, coarsened to months, quarters, years as needed."""
    sampled = frame
    for rule in ("ME", "QE", "YE"):
        if len(sampled) <= MAX_BARS:
            break
        sampled = frame.resample(rule).last().dropna(how="all")
    return sampled


def _top(frame: pd.DataFrame) -> pd.DataFrame:
    """The largest names by average weight; the rest as Other."""
    if frame.shape[1] <= TOP_NAMES + 1:
        return frame
    top = frame.mean().sort_values(ascending=False).index[:TOP_NAMES]
    return frame[top].assign(Other=frame.drop(columns=top).sum(axis=1))


def _latest(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    last = frame.iloc[-1]
    last = last[last.abs() > 1e-9].sort_values(ascending=False)
    return pd.DataFrame({label: last.index, "Weight (%)": (last.values * 100).round(2)})


def _render_currency(contrib: pd.DataFrame, base: str, by_sleeve: bool) -> None:
    """Exposure per currency, hedged and not, and which sleeve it sits in."""
    exposure = diagnostics.currency_exposure(contrib)
    table = pd.DataFrame(
        {
            "Currency": exposure.index,
            "Held %": (exposure["exposure"] * 100).round(1).values,
            "Hedged %": [
                "base" if c == base else f"{h * 100:.0f}"
                for c, h in zip(exposure.index, exposure["hedged"])
            ],
            "Open %": [
                0.0 if c == base else round(n * 100, 1)
                for c, n in zip(exposure.index, exposure["net"])
            ],
        }
    )
    table_col, chart_col = grid.row((2, 4), vertical_alignment="top")
    with table_col:
        st.dataframe(table, hide_index=True, width="stretch")
        if by_sleeve:
            last = diagnostics.latest(contrib)
            where = (
                last[last["currency"] != base]
                .pivot_table(
                    index="sleeve", columns="currency", values="weight", aggfunc="sum"
                )
                .mul(100)
                .round(1)
                .rename_axis(index="Sleeve", columns=None)
            )
            if not where.empty:
                st.caption("Where it sits (% of book)")
                st.dataframe(where, width="stretch")
    with chart_col:
        bars = _bars(diagnostics.unhedged_history(contrib, base))
        if bars.empty or bars.abs().to_numpy().max() < 1e-9:
            st.caption(f"Every holding outside {base} is fully hedged.")
            return
        plot(
            figures.make_stacked_bar_figure(
                bars,
                title=f"Unhedged exposure to currencies other than {base}",
                colors=_part_colors(bars.columns),
            ),
            width="stretch",
        )


def _render_holdings(result: runner.BacktestResult, cfg: StrategyConfig) -> None:
    """
    What the book holds: now, and at every rebalance. The book as sleeves, or
    one sleeve as its names; a single strategy shows its names.
    """
    has_sleeves = result.sleeve_weights is not None and not result.sleeve_weights.empty

    contrib = diagnostics.contributions(result, cfg)
    foreign = not contrib.empty and (contrib["currency"] != cfg.base_currency).any()
    # Only sleeves that hold names have holdings to show: a cash sleeve has a
    # budget, but nothing inside it.
    held = (
        set(result.sleeve_holdings.columns.get_level_values(0))
        if has_sleeves and result.sleeve_holdings is not None
        else set()
    )
    sleeves = result.sleeve_weights.columns if has_sleeves else []
    options = ["Book", *(name for name in sleeves if name in held)]
    if foreign:
        options.append("Currency")
    # A pick from another backtest may name a sleeve this one does not have.
    if st.session_state.get("forge_holdings_view") not in options:
        st.session_state.pop("forge_holdings_view", None)

    view = "Book"
    if len(options) > 1:
        view = (
            st.segmented_control(
                "Holdings of",
                options=options,
                default="Book",
                key="forge_holdings_view",
                label_visibility="collapsed",
                help=HELP["holdings"],
            )
            or "Book"
        )

    with loading_zone(2, "forge-holdings"):
        _holdings_view(result, cfg, contrib, view, has_sleeves)


def _holdings_view(
    result: runner.BacktestResult,
    cfg: StrategyConfig,
    contrib: pd.DataFrame,
    view: str,
    has_sleeves: bool,
) -> None:
    if view == "Currency":
        _render_currency(contrib, cfg.base_currency, has_sleeves)
        return

    if view == "Book" and has_sleeves:
        # At a rebalance every sleeve is back on budget, so the day before
        # shows what there is to see: how far they had drifted.
        shares = result.sleeve_weights
        before = shares.index.get_indexer(
            shares.index.intersection(result.weights_history.index)
        )
        history = shares.iloc[[i - 1 for i in before if i > 0]]
        latest = _latest(shares, "Sleeve")
        title = "Sleeves just before each rebalance"
    elif view == "Book":
        history = result.weights_history
        latest = _latest(history, "Ticker")
        title = "Weights at each rebalance"
    else:
        history = result.sleeve_holdings[view].dropna(how="all").fillna(0.0)
        latest = _latest(history, "Ticker")
        title = f"{view}: weights inside the sleeve"

    table_col, chart_col = grid.row((2, 4), vertical_alignment="top")
    with table_col:
        st.dataframe(
            latest,
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(latest), 360),
        )
    with chart_col:
        bars = _top(_bars(history))
        plot(
            figures.make_stacked_bar_figure(
                bars, title=title, colors=_part_colors(bars.columns)
            ),
            width="stretch",
        )


def _render_overlay(result: runner.BacktestResult, currency: str) -> None:
    st.dataframe(
        tables.overlay_stats_frame(result.overlay, currency),
        hide_index=True,
        width="stretch",
    )
    left, right = st.columns(2, gap="large")
    with left:
        plot(
            figures.make_multi_line_fig(
                "Overlay exposure",
                result.overlay,
                ["leverage", "borrowed_weight", "cash_weight"],
                "Weight / x",
                labels={
                    "leverage": "Leverage",
                    "borrowed_weight": "Borrowed",
                    "cash_weight": "Held in cash",
                },
            ),
            width="stretch",
        )
    with right:
        annualized = result.overlay.assign(
            cash_rate_ann=result.overlay["cash_rate"] * runner.DAY_COUNT,
            borrow_rate_ann=result.overlay["borrow_rate"] * runner.DAY_COUNT,
        )
        plot(
            figures.make_multi_line_fig(
                "Volatility and funding",
                annualized,
                ["vol_est_ann", "cash_rate_ann", "borrow_rate_ann"],
                "% a year",
                scale=100.0,
                labels={
                    "vol_est_ann": "Volatility seen",
                    "cash_rate_ann": f"Cash rate ({currency})",
                    "borrow_rate_ann": f"Borrow rate ({currency})",
                },
            ),
            width="stretch",
        )


def _optimizer_summary(diagnostics_frame: pd.DataFrame) -> str:
    solved = int(
        diagnostics_frame.get("success", pd.Series(dtype=bool)).fillna(False).sum()
    )
    total = len(diagnostics_frame)
    return f"What the optimizer did · {solved} of {total} rebalances solved"


@st.cache_data(show_spinner=False, max_entries=24)
def _risk_numbers(
    daily_weights: pd.DataFrame,
    index_level: pd.Series,
    leverage: Optional[pd.Series],
) -> Dict[str, object]:
    """
    Everything the Risk view shows, worked out once per backtest: the first
    visit pays for all of its charts, and every switch after that is free.
    """
    return {
        "summary": diagnostics.summary(daily_weights, index_level, leverage),
        "Exposure": diagnostics.exposure_history(daily_weights, leverage),
        "Asset classes": allocation.class_weights(daily_weights),
        "Concentration": diagnostics.concentration_history(daily_weights),
        "Turnover": diagnostics.turnover_history(daily_weights),
        "Drawdowns": diagnostics.drawdown_periods(index_level),
    }


def _render_risk(result: runner.BacktestResult, cfg: StrategyConfig) -> None:
    """Is it concentrated, is it shorting, is exposure stable, what hurt it."""
    numbers = _risk_numbers(result.daily_weights, result.index_level, _leverage(result))
    summary = numbers["summary"]
    if not summary:
        note("No weights to inspect.")
        return

    items = [
        ("Avg net exposure", fmt_pct(summary.get("avg_net_exposure"))),
        ("Effective names", f"{summary.get('avg_effective_names', 0):.1f}"),
        ("Top 5 share", fmt_pct(summary.get("avg_top_5")), None, HELP["concentration"]),
        ("Turnover p.a.", fmt_pct(summary.get("annual_turnover"))),
    ]
    if summary.get("is_shorting"):
        items += [
            ("Avg gross exposure", fmt_pct(summary.get("avg_gross_exposure"))),
            ("Avg short", fmt_pct(summary.get("avg_short_notional"))),
        ]
    kpis(items, key="forge-risk")

    names = ["Exposure", "Asset classes", "Concentration", "Turnover", "Drawdowns"]
    if result.overlay is not None:
        names.append("Overlay")
    if st.session_state.get("forge_risk_view") not in names:
        st.session_state.pop("forge_risk_view", None)
    view = (
        st.segmented_control(
            "Risk view",
            options=names,
            default=names[0],
            key="forge_risk_view",
            label_visibility="collapsed",
        )
        or names[0]
    )

    with loading_zone(2, "forge-risk"):
        if view == "Exposure":
            plot(
                figures.make_multi_line_fig(
                    "Exposure",
                    numbers["Exposure"],
                    ["net", "gross", "long", "short"],
                    "Weight",
                    labels={"net": "Net", "gross": "Gross", "long": "Long", "short": "Short"},
                ),
                width="stretch",
            )
        elif view == "Asset classes":
            mix = numbers["Asset classes"]
            plot(
                figures.make_stacked_area_figure(
                    mix, title="Weight by asset class", colors=_part_colors(mix.columns)
                ),
                width="stretch",
            )
        elif view == "Concentration":
            plot(
                figures.make_multi_line_fig(
                    "Concentration",
                    numbers["Concentration"],
                    ["top_5", "hhi"],
                    "Share of book",
                    labels={"top_5": "Top 5 share", "hhi": "Herfindahl index"},
                ),
                width="stretch",
            )
        elif view == "Turnover":
            plot(
                figures.make_line_fig(
                    "One-way turnover",
                    numbers["Turnover"],
                    "Fraction traded",
                ),
                width="stretch",
            )
        elif view == "Drawdowns":
            st.dataframe(
                tables.drawdown_periods_frame(numbers["Drawdowns"]),
                hide_index=True,
                width="stretch",
            )
        else:
            _render_overlay(result, cfg.base_currency)

        if not result.optimizer.empty:
            with st.expander(_optimizer_summary(result.optimizer)):
                st.caption("Reported by the solver", help=HELP["optimizer"])
                st.dataframe(
                    tables.optimizer_frame(result.optimizer),
                    hide_index=True,
                    width="stretch",
                    height=320,
                )


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def _mc_controls(cfg: StrategyConfig) -> Tuple[MonteCarloConfig, bool]:
    """
    The horizon and Run on the page; how many paths, how they are drawn, the
    funding model and the tail in the menu next to them.
    """
    engines = _mc_engines(cfg)

    with st.container(
        horizontal=True, vertical_alignment="bottom", key="forge-mc-controls"
    ):
        horizon = st.number_input(
            "Horizon (days)",
            key="mc_horizon",
            min_value=20,
            step=10,
            value=252,
            width=220,
        )
        run = st.button(
            "Run", key="mc_run", type="primary", icon=":material/play_arrow:", width=160
        )
        settings = st.popover(
            "", icon=":material/tune:", help="Paths, method, funding and tail"
        )

    with settings:
        num_sim = st.number_input(
            "Simulations", key="mc_num_sim", min_value=100, step=100, value=1000
        )
        mc_engine = st.selectbox(
            "Method",
            key="mc_engine",
            options=list(engines),
            format_func=lambda key: engines[key],
            help=MC_METHOD_HELP[_mc_kind(cfg)],
        )
        funding_model = st.selectbox(
            "Funding",
            key="mc_funding_model",
            options=["fixed_last", "mc"],
            format_func=lambda key: (
                "Fixed to last" if key == "fixed_last" else "Monte Carlo"
            ),
            help=HELP["mc_funding"],
        )
        funding_method = "ou"
        if funding_model == "mc":
            funding_method = st.selectbox(
                "Funding paths",
                key="mc_funding_method",
                options=["ou", "bootstrap"],
                format_func=lambda key: "OU" if key == "ou" else "Bootstrap",
            )
        alpha = st.number_input(
            "Tail (%)",
            key="mc_alpha",
            min_value=0.1,
            max_value=49.0,
            step=0.5,
            value=5.0,
            help=HELP["mc_alpha"],
        )

    return (
        MonteCarloConfig.from_ui(
            engine=mc_engine,
            funding_model=funding_model,
            funding_method=funding_method,
            num_simulations=num_sim,
            horizon_days=horizon,
            alpha=alpha,
        ),
        run,
    )


def _render_mc_results(mc_cfg: MonteCarloConfig) -> None:
    stored = st.session_state.get(MC_SESSION_KEY)
    if stored is None:
        note("Pick a horizon and press **Run**.")
        return

    result: runner.MonteCarloResult = stored["result"]
    ran_with: MonteCarloConfig = stored["config"]
    final_values = result.final_values

    kpis(
        [
            ("Median", f"{np.percentile(final_values, 50):.2f}x"),
            (
                f"{ran_with.lower_q:.1f}th pct",
                f"{np.percentile(final_values, ran_with.lower_q):.2f}x",
            ),
            (
                f"{ran_with.upper_q:.1f}th pct",
                f"{np.percentile(final_values, ran_with.upper_q):.2f}x",
            ),
        ],
        key="forge-mc",
    )
    funding = {
        "fixed_last": "funding fixed at the last rate",
        "mc / ou": "funding simulated (OU)",
        "mc / bootstrap": "funding simulated (bootstrap)",
    }.get(result.funding_label, f"funding {result.funding_label}")
    caption = f"{result.engine_label} · {funding}"
    if mc_cfg != ran_with:
        caption += " · settings changed since this run; run again to refresh"
    st.caption(caption)

    plot(
        figures.make_mc_fan_fig(
            result.results,
            lower_q=ran_with.lower_q,
            upper_q=ran_with.upper_q,
        ),
        width="stretch",
    )

    if result.rate_paths is None:
        return

    if st.toggle("Show funding paths", key="mc_show_paths"):
        selected = st.number_input(
            "Funding path id",
            key="mc_path_id",
            min_value=0,
            max_value=max(result.rate_paths.shape[0] - 1, 0),
            step=1,
            value=0,
        )
        plot(
            figures.make_mc_funding_fig(result.rate_paths, selected_path=int(selected)),
            width="stretch",
        )


def _render_simulation(
    data: UniverseData,
    rates: RatesInspectorData,
    cfg: StrategyConfig,
    selection: UniverseSelection,
    overlay_cfg: OverlayConfig,
    showing_recorded: bool,
    fx: Optional[FXData],
) -> None:
    if showing_recorded:
        note("Simulation runs on your own backtest. Go back to live to simulate.")
        return

    mc_cfg, run = _mc_controls(cfg)

    # The run happens inside the zone, so its old results stay covered while
    # the new ones are computed.
    with loading_zone(2, "forge-simulation"):
        if run:
            try:
                st.session_state[MC_SESSION_KEY] = {
                    "result": runner.run_monte_carlo(
                        data, rates, cfg, selection, overlay_cfg, mc_cfg, fx=fx
                    ),
                    "config": mc_cfg,
                }
            except ValueError as exc:
                st.session_state.pop(MC_SESSION_KEY, None)
                st.error(str(exc))
        _render_mc_results(mc_cfg)


# ---------------------------------------------------------------------------
# The tab
# ---------------------------------------------------------------------------


#: What decides what the results area shows, besides the backtest itself.
RESULTS_SIGNATURE_KEY = "_forge_results_signature"


def _results_unchanged() -> bool:
    """
    Whether this run will draw the results area as it was: the view and its
    pills are the same, and nothing is being run or opened. A change to the
    build alone only dims the results, so they need no loading cover.
    """
    state = st.session_state
    pressed = bool(state.get(RUN_KEY)) or bool(state.get("mc_run"))
    return not pressed and state.get(RESULTS_SIGNATURE_KEY) == _results_signature()


def _results_signature() -> tuple:
    state = st.session_state
    return (
        state.get("forge_view"),
        state.get("forge_risk_view"),
        state.get("forge_holdings_view"),
        state.get(OPEN_RUN_KEY),
        state.get(regime_overlay.OVERLAY_KEY),
        state.get(regime_overlay.MODE_KEY),
    )


# A fragment: a click in the Forge reruns the Forge alone, not the sidebar and
# the other two tabs. Loading, saving and recording still rerun the whole app
# (st.rerun's default), so everything else sees what they changed.
@st.fragment
def render(
    data: UniverseData,
    rates: RatesInspectorData,
    universe_key: str = "",
    data_mode: str = "",
    fx: Optional[FXData] = None,
    regimes: Optional[regime_overlay.ActiveRegimes] = None,
) -> None:
    screen("forge", mode="quiet" if _results_unchanged() else None)
    try:
        _render(data, rates, universe_key, data_mode, fx, regimes)
    finally:
        # Taken once the view's own pills are drawn, so the next run compares
        # against what was actually on screen.
        st.session_state[RESULTS_SIGNATURE_KEY] = _results_signature()


def _render(
    data: UniverseData,
    rates: RatesInspectorData,
    universe_key: str,
    data_mode: str,
    fx: Optional[FXData],
    regimes: Optional[regime_overlay.ActiveRegimes] = None,
) -> None:
    session.show_flash()

    available = [t for t in data.close.columns if isinstance(t, str)]
    if not available:
        st.error("No tickers loaded. Check the Yahoo download or the local cache.")
        return

    # The build is drawn in one container, so adding or removing a sleeve
    # does not move the results bar and the results to new places in the
    # page: they stay where they are, covered, while the backtest reruns.
    with st.container(key="forge-build"):
        selection, cfg, overlay_cfg, saved_slot = sleeves.render(
            data, universe_key, available
        )
        open_slot, save_slot = saved_slot
        with open_slot:
            _open_popover()
        with save_slot:
            _save_popover(selection)

    if cfg is None:
        empty_state(
            "Nothing to invest in yet",
            "Open the **names** list on a sleeve and pick at least one name, "
            "or give a sleeve with names a budget above zero.",
        )
        return
    _handle_library_actions(cfg, overlay_cfg, selection)

    if selection.is_empty:
        empty_state("Nothing to invest in yet", "Pick at least one name.")
        return

    # Nothing is computed until the run button is pressed. The last backtest
    # stays on screen, dimmed once the settings no longer match it.
    try:
        keyed, names = _positional(cfg)
    except ValueError as exc:
        st.error(str(exc))
        return
    inputs = (keyed, selection, overlay_cfg, cache.data_token(data))
    ran = st.session_state.get(BACKTEST_KEY)
    running = bool(st.session_state.get(RUN_KEY))
    if running:
        # Running is going back to live: saved results left open would hide
        # the new backtest behind "Up to date".
        st.session_state.pop(OPEN_RUN_KEY, None)
    if ran is None:
        state = "none"
    else:
        state = "fresh" if ran["inputs"] == inputs else "stale"

    result, opened = _resolve_open_run(ran["result"] if ran else None, data.vintage)
    if not running and state != "fresh":
        _runtime_note(data, cfg, selection)
    view, record_slot, run_slot = _results_bar()
    _handle_run_actions(ran, data_mode, data.vintage)

    def tools(state: str, ran) -> None:
        with record_slot:
            if state == "running":
                # Drawn again once the run is done; no widgets until then.
                st.button(
                    "Save results",
                    key="run_busy",
                    icon=":material/bookmark_add:",
                    disabled=True,
                )
            else:
                _snapshots_popover(
                    ran, can_take=ran is not None and state == "fresh" and opened is None
                )
        _run_button(run_slot, state)

    if running:
        tools("running", ran)
    else:
        tools(state, ran)

    dimmed = state == "stale" and not running and opened is None
    with st.container(key="forge-results-stale" if dimmed else "forge-results"):
        # Everything under the results bar is covered while a backtest runs
        # or a view is being drawn.
        with loading_zone(1, "forge"):
            if running:
                try:
                    ran = {
                        "inputs": inputs,
                        "result": _renamed(
                            cache.run_backtest(
                                data, rates, keyed, selection, overlay_cfg,
                                inputs[-1], _fx=fx,
                            ),
                            names,
                        ),
                        "cfg": cfg,
                        "overlay": overlay_cfg,
                        "selection": selection,
                    }
                    st.session_state[BACKTEST_KEY] = ran
                    # A simulation of the previous build no longer applies.
                    st.session_state.pop(MC_SESSION_KEY, None)
                    state = "fresh"
                    if opened is None:
                        result = ran["result"]
                except ValueError as exc:
                    st.error(str(exc))
                tools(state, ran)

            if result is None:
                empty_state(
                    "No backtest yet",
                    "Set up the book above, then press **Run backtest**.",
                )
                return

            shown_cfg = opened.config if opened is not None else ran["cfg"]
            if result.is_empty:
                st.warning("No index data. Check the names and the date range.")
            elif view == "Performance":
                _render_performance(result, regimes)
            elif view == "Holdings":
                _render_holdings(result, shown_cfg)
            elif view == "Risk":
                _render_risk(result, shown_cfg)
            else:
                _render_simulation(
                    data,
                    rates,
                    ran["cfg"],
                    ran["selection"],
                    ran["overlay"],
                    showing_recorded=opened is not None,
                    fx=fx,
                )
