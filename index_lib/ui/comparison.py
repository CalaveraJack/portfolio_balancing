"""
Compare tab: saved results, single stocks and benchmarks, side by side.

One row picks what to compare, with the period rule behind a settings
button. Below it, sub-tabs: an overview (who leads, the growth chart and the
numbers), drawdowns, performance relative to one pick, correlation, and
performance by market regime. With a regime detector chosen in the sidebar,
the time charts are coloured by regime.

The tab reruns on its own (a fragment), so picking something here does not
redraw the other two tabs, and the results are covered while they redraw.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from index_lib import compare, runs
from index_lib.config import BENCHMARK_TICKERS, benchmark_group
from index_lib.datasets import UniverseData
from index_lib.quality import QualityPolicy, screen as screen_prices
from index_lib.regimes.overlay import fit_to_chart
from index_lib.ui import cache, figures, regime_overlay, tables
from index_lib.ui.formatting import fmt_pct
from index_lib.ui.theme import empty_state, kpis, loading_zone, note, plot, screen, subnav

#: Past this many series the charts get hard to read.
MAX_SENSIBLE = 8

VIEWS = ("Overview", "Drawdowns", "Relative", "Correlation", "By regime")

#: What the columns of the numbers table mean, for their tooltips.
COLUMN_HELP = {
    "Kind": "A saved backtest result, a stock from the loaded set, or a benchmark.",
    "From": "First day compared.",
    "To": "Last day compared.",
    "Total return": "Growth over the whole period compared.",
    "CAGR": "The yearly growth rate that gives the same total return.",
    "Ann. vol": "How much daily returns swing, scaled to a year.",
    "Sharpe": "Return per unit of volatility, with no risk-free rate taken off.",
    "Max drawdown": "The deepest fall from a previous high.",
    "Hit rate": "The share of days that closed up.",
}

PERIOD_HELP = (
    "**Shared period** compares everything over the days they all cover, like "
    "with like. **Since each start** shows every full track record, over "
    "different market conditions."
)


# ---------------------------------------------------------------------------
# What is picked
# ---------------------------------------------------------------------------


def _keep_valid(key: str, options: Sequence[str]) -> None:
    """
    Drop picks that no longer exist: saved results deleted in the Forge, or
    stocks of another asset set. A stale pick would otherwise break the menu.
    """
    picked = st.session_state.get(key)
    if picked:
        valid = [item for item in picked if item in options]
        if valid != picked:
            st.session_state[key] = valid


@st.cache_data(show_spinner=False, max_entries=64)
def _saved_level(run_id: str, saved_at: str) -> pd.Series:
    """
    A saved result's index level, read from disk once. Saved results never
    change; ``saved_at`` keys the cache, so one saved again under the same id
    is read anew.
    """
    _, result = runs.load_run(run_id)
    return result.index_level


def _saved_comparables(
    chosen: List[str], records: Dict[str, runs.RunRecord], labels: Dict[str, str]
) -> Tuple[List[compare.Comparable], List[str]]:
    picked, problems = [], []
    for run_id in chosen:
        record = records[run_id]
        try:
            level = _saved_level(run_id, record.created_at)
        except runs.RunError as exc:
            problems.append(str(exc))
            continue
        picked.append(compare.from_run(run_id, labels.get(run_id, record.name), level))
    return picked, problems


def _benchmark_comparables(
    tickers: List[str],
    cache_mode: str,
    history_start: str,
    data_dir: str,
    policy: QualityPolicy,
) -> Tuple[List[compare.Comparable], List[str]]:
    """The chosen benchmarks, and a note for any the local data cannot supply."""
    if not tickers:
        return [], []

    try:
        panel = cache.get_benchmark_data(
            tuple(sorted(tickers)),
            start=history_start,
            data_dir=data_dir,
            cache_mode=cache_mode,
        )
    except Exception as exc:  # a download or a cache file can fail many ways
        return [], [f"Could not load the benchmarks: {exc}"]

    panel, _ = screen_prices(panel, policy)
    picked, missing = [], []
    for ticker in tickers:
        comparable = compare.from_price(
            ticker, ticker, panel.close, ticker, kind="benchmark"
        )
        if comparable is None:
            missing.append(ticker)
        else:
            picked.append(comparable)

    problems = []
    if missing:
        problems.append(
            f"No local data for {', '.join(missing)}. Set the data mode in "
            "Settings to 'refresh' or 'auto' to download them."
        )
    return picked, problems


def _unique_labels(comparables: List[compare.Comparable]) -> List[compare.Comparable]:
    """
    Every series needs its own name: the charts and the table are keyed by
    it. Two saved results of the same name, or one named like a ticker, get
    a number.
    """
    seen: Dict[str, int] = {}
    out = []
    for item in comparables:
        count = seen.get(item.label, 0) + 1
        seen[item.label] = count
        out.append(item if count == 1 else replace(item, label=f"{item.label} ({count})"))
    return out


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _leaders(stats: pd.DataFrame) -> None:
    """Who leads on each measure; a single pick shows its own numbers."""
    if len(stats) == 1:
        row = stats.iloc[0]
        kpis(
            [
                ("Total return", fmt_pct(row["Total return"])),
                ("CAGR", fmt_pct(row["CAGR"])),
                ("Ann. vol", fmt_pct(row["Ann. vol"])),
                ("Sharpe", f"{row['Sharpe']:.2f}" if pd.notna(row["Sharpe"]) else "-"),
                ("Max drawdown", fmt_pct(row["Max drawdown"])),
            ],
            key="cmp-single",
        )
        return

    def best(column: str, largest: bool = True):
        values = stats[column].dropna()
        if values.empty:
            return "-", None
        name = values.idxmax() if largest else values.idxmin()
        return values[name], stats.loc[name, "Name"]

    ret, ret_name = best("Total return")
    sharpe, sharpe_name = best("Sharpe")
    vol, vol_name = best("Ann. vol", largest=False)
    # Drawdowns are negative: the smallest fall is the largest number.
    drawdown, drawdown_name = best("Max drawdown")
    kpis(
        [
            ("Highest return", fmt_pct(ret), ret_name, COLUMN_HELP["Total return"]),
            (
                "Best Sharpe",
                f"{sharpe:.2f}" if sharpe_name else "-",
                sharpe_name,
                COLUMN_HELP["Sharpe"],
            ),
            ("Lowest volatility", fmt_pct(vol), vol_name, COLUMN_HELP["Ann. vol"]),
            (
                "Smallest drawdown",
                fmt_pct(drawdown),
                drawdown_name,
                COLUMN_HELP["Max drawdown"],
            ),
        ],
        key="cmp-leaders",
        arrows=False,
    )


def _regime_notes(regimes, levels: pd.DataFrame) -> None:
    """The regime legend and where the detector does not cover the chart."""
    if regimes is not None:
        regime_overlay.fit_notes(regimes, levels.index)


def _overview(comparables, levels: pd.DataFrame, alignment: str, regimes=None) -> None:
    stats = compare.comparison_stats(comparables, alignment=alignment)
    if not stats.empty:
        _leaders(stats)

    plot(
        regime_overlay.bands_on(
            figures.make_multi_line_fig(
                "Growth of 100", levels, list(levels.columns), "Rebased level", height=400
            ),
            regimes,
        ),
        width="stretch",
    )
    _regime_notes(regimes, levels)

    if not stats.empty:
        table = tables.comparison_stats_frame(stats)
        table["Sharpe"] = stats["Sharpe"].map(
            lambda x: f"{x:.2f}" if pd.notna(x) else "-"
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.TextColumn(column, help=text)
                for column, text in COLUMN_HELP.items()
                if column in table.columns
            },
        )


def _drawdowns(levels: pd.DataFrame, regimes=None) -> None:
    plot(
        regime_overlay.bands_on(
            figures.make_multi_line_fig(
                "Drawdown from the previous high",
                compare.drawdowns(levels),
                list(levels.columns),
                "Drawdown",
                height=420,
            ),
            regimes,
        ),
        width="stretch",
    )
    _regime_notes(regimes, levels)


def _relative(levels: pd.DataFrame, regimes=None) -> None:
    labels = list(levels.columns)
    if len(labels) < 2:
        note("Pick a second thing to compare to see one relative to the other.")
        return

    if st.session_state.get("cmp_baseline") not in labels:
        st.session_state.pop("cmp_baseline", None)
    baseline = st.selectbox(
        "Measure against",
        key="cmp_baseline",
        options=labels,
        help="Each line is the others divided by this one: above 100 means ahead of it.",
        width=360,
    )

    with loading_zone(2, "compare-relative"):
        relative = compare.relative_to(levels, baseline)
        if relative.empty:
            note("Nothing overlaps with this one to measure against.")
            return
        plot(
            regime_overlay.bands_on(
                figures.make_multi_line_fig(
                    f"Relative to {baseline}",
                    relative,
                    list(relative.columns),
                    "Rebased ratio",
                    height=420,
                ),
                regimes,
            ),
            width="stretch",
        )
        _regime_notes(regimes, relative)


def _correlation(comparables, alignment: str) -> None:
    correlation = compare.correlation_matrix(comparables, alignment=alignment)
    if correlation.empty or len(correlation) < 2:
        note("Pick a second thing to compare to see how they move together.")
        return
    plot(
        figures.make_correlation_heatmap(
            correlation,
            title="Correlation of daily returns",
            height=max(340, 46 * len(correlation) + 150),
        ),
        width="stretch",
    )


def _by_regime(levels: pd.DataFrame, regimes) -> None:
    if regimes is None:
        empty_state(
            "No regime detector chosen",
            "Choose one under **Regime bands** in the sidebar, or build one on "
            "the **Regimes** tab.",
        )
        return
    fit = regime_overlay.fit_notes(regimes, levels.index)
    if not fit.usable:
        return
    regime_overlay.show_performance(regimes, levels)
    market = regimes.result.spec.market_name
    loose = []
    for column in levels.columns:
        line = fit_to_chart(
            regimes.labels, levels.index, level=levels[column],
            market_monthly=regimes.result.market_monthly,
        )
        if line.correlation is not None and line.correlation < 0.3:
            loose.append(f"{column} ({line.correlation:.2f})")
    if loose:
        note(
            f"These move little with {market}, so its regimes may not describe "
            f"them: {', '.join(loose)}."
        )


# ---------------------------------------------------------------------------
# The tab
# ---------------------------------------------------------------------------


@st.fragment
def render(
    data: UniverseData,
    universe_key: str = "",
    cache_mode: str = "cache",
    history_start: str = "2022-01-01",
    data_dir: str = "data",
    quality_policy: QualityPolicy = QualityPolicy(),
    regimes: Optional[regime_overlay.ActiveRegimes] = None,
) -> None:
    screen("compare")

    saved = runs.list_runs()
    records = {r.run_id: r for r in saved}
    run_labels = runs.unique_labels(saved, lambda r: r.name)
    tickers = [t for t in data.close.columns if isinstance(t, str)]
    benchmarks = list(BENCHMARK_TICKERS)

    _keep_valid("cmp_runs", list(records))
    _keep_valid("cmp_stocks", tickers)
    _keep_valid("cmp_benchmarks", benchmarks)

    with st.container(key="compare-picks"):
        runs_col, stocks_col, bench_col, more_col = st.columns(
            [5, 3, 3, 1], vertical_alignment="bottom"
        )
        chosen_runs = runs_col.multiselect(
            "Saved results",
            key="cmp_runs",
            options=list(records),
            format_func=lambda rid: run_labels.get(rid, rid),
            # The newest only, on a first visit: the one just saved is the
            # usual subject. Afterwards the picks are the user's.
            default=None if "cmp_runs" in st.session_state else list(records)[:1],
            placeholder="Choose saved results" if saved else "No saved results yet",
            disabled=not saved,
            help="Backtests kept with **Save results** in the Strategy Forge tab.",
        )
        chosen_stocks = stocks_col.multiselect(
            "Stocks",
            key="cmp_stocks",
            options=tickers,
            placeholder="From the loaded set",
        )
        chosen_benchmarks = bench_col.multiselect(
            "Benchmarks",
            key="cmp_benchmarks",
            options=benchmarks,
            format_func=lambda t: f"{t} · {benchmark_group(t)}",
            placeholder="Indices and funds",
        )
        with more_col.popover(
            "", icon=":material/tune:", help="How the period is chosen", width="stretch"
        ):
            alignment = (
                st.segmented_control(
                    "Period",
                    key="cmp_alignment",
                    options=list(compare.ALIGNMENTS),
                    format_func=lambda key: compare.ALIGNMENTS[key],
                    default="overlap",
                    help=PERIOD_HELP,
                )
                or "overlap"
            )
        if alignment != "overlap":
            st.caption(":orange[each from its own start]")

    with st.container(key="compare-bar"):
        view = subnav("Compare views", VIEWS, key="cmp_view")

    with loading_zone(1, "compare"):
        picked = chosen_runs or chosen_stocks or chosen_benchmarks
        if not picked:
            empty_state(
                "Nothing to compare yet",
                "Pick saved results, stocks or benchmarks above."
                if saved
                else "Pick stocks or benchmarks above, or run a backtest in the "
                "Strategy Forge tab and press **Save results**.",
            )
            return

        from_runs, run_problems = _saved_comparables(chosen_runs, records, run_labels)
        stocks = [
            c
            for c in (
                compare.from_price(t, t, data.close, t, kind="stock")
                for t in chosen_stocks
            )
            if c is not None
        ]
        from_benchmarks, bench_problems = _benchmark_comparables(
            chosen_benchmarks, cache_mode, history_start, data_dir, quality_policy
        )
        for problem in run_problems + bench_problems:
            st.warning(problem, icon="⚠️")

        comparables = _unique_labels(
            [c for c in from_runs + stocks + from_benchmarks if not c.is_empty]
        )
        if not comparables:
            empty_state("No data", "None of the picks has prices to compare.")
            return
        if len(comparables) > MAX_SENSIBLE:
            st.caption(
                f"{len(comparables)} series; charts get hard to read past "
                f"{MAX_SENSIBLE}."
            )

        levels = compare.aligned_levels(comparables, alignment=alignment)
        if levels.empty:
            st.warning(
                "These do not share a period. Choose **Since each start** under "
                "the settings button to see them anyway, over different markets.",
                icon="⚠️",
            )
            return

        if view == "Overview":
            _overview(comparables, levels, alignment, regimes)
        elif view == "Drawdowns":
            _drawdowns(levels, regimes)
        elif view == "Relative":
            _relative(levels, regimes)
        elif view == "By regime":
            _by_regime(levels, regimes)
        else:
            _correlation(comparables, alignment)
