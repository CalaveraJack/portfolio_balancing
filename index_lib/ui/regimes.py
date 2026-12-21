"""
Regimes tab: build a regime detector, see what it finds, keep it.

Top, on the Strategy Forge's grid: the detector row (load and save on the
left, as the Forge's strategy, then the market index, the user's own name for
it and the economy whose data describe it) and the model row (how many
regimes, the inputs, the method's settings). Below, the bar: sub-tabs on the
left, the hindsight / real-time reading on the right. The sub-tabs are:
an overview (the market coloured by regime, how sure the model is), the
regimes themselves (what each looks like, how long it lasts, their names),
the inputs, and the robustness checks.

A saved detector can be chosen in the sidebar to colour the Strategy Forge
and Compare charts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from index_lib.config.catalogue import INDICES
from index_lib.loaders.macro_cache import MacroData
from index_lib.regimes import DetectionError, DetectorSpec, RegimeResult
from index_lib.regimes import inputs as rin
from index_lib.regimes import model as rmodel
from index_lib.regimes import spec as rspec
from index_lib.ui import cache, figures, grid, regime_overlay
from index_lib.ui.regime_overlay import MODE_HELP, MODES, add_bands, colors, legend
from index_lib.ui.theme import (
    empty_state,
    kpis,
    loading_zone,
    note,
    plot,
    screen,
    section,
    subnav,
)

VIEWS = ("Overview", "Regimes", "Inputs", "Robustness")

#: The saved detector open in the tab (its slug), if any.
OPEN_KEY = "_rg_open"
#: What the open detector was when it was opened or saved, to tell whether
#: the settings have been changed since.
LOADED_KEY = "_rg_loaded"
#: Regime names typed by the user. Held apart from their text boxes, which
#: only exist on the Regimes view and lose their state when it is left.
NAMES_KEY = "_rg_names"
#: Set by save and delete: the sidebar's list of detectors has changed, and
#: this tab runs as a fragment, so the whole page is redrawn once.
FULL_RERUN_KEY = "_rg_full_rerun"

#: The two build rows on the Forge's grid, so both tabs line up the same way:
#: load, save, market index, market name, macro data; then regimes, inputs
#: and the method settings.
DETECTOR_ROW = (1, 1, 1, 1, 2)
MODEL_ROW = (1, 3, 2)

#: The recipe's widgets and the spec field each one sets.
FIELDS = {
    "rg_name": "name",
    "rg_market": "market",
    "rg_market_name": "market_name",
    "rg_economy": "economy",
    "rg_method": "method",
    "rg_k": "n_regimes",
    "rg_inputs": "inputs",
    "rg_cov": "covariance",
    "rg_window": "window_months",
    "rg_smooth": "smoothing_months",
    "rg_start": "start_year",
    "rg_train": "min_train_years",
    "rg_refit": "refit_months",
}

#: A suggested name for each market, replaced only while the user has not
#: written their own.
MARKET_NAMES = {
    "^GSPC": "US equities",
    "^NDX": "US tech",
    "^DJI": "US blue chips",
    "^RUT": "US small caps",
    "^GDAXI": "German equities",
    "^STOXX50E": "Euro area equities",
}

ANY_YEAR = 0
START_YEARS = [ANY_YEAR] + list(range(1995, 2016, 5))

STATUS_MARK = {rmodel.STATUS_OK: "✓", rmodel.STATUS_WARN: "!", rmodel.STATUS_BAD: "✕"}


def _pct(x, digits: int = 1) -> str:
    return "-" if x is None or pd.isna(x) else f"{float(x) * 100:.{digits}f}%"


def _index_label(ticker: str) -> str:
    name = INDICES.get(ticker, ticker)
    return f"{name} · {ticker}"


# ---------------------------------------------------------------------------
# The recipe in session state
# ---------------------------------------------------------------------------


def _write_spec(spec: DetectorSpec) -> None:
    """Put a detector's recipe into the widgets (before they are drawn)."""
    for key, attr in FIELDS.items():
        value = getattr(spec, attr)
        if attr == "inputs":
            value = list(value)
        if attr == "start_year":
            value = value or ANY_YEAR
        st.session_state[key] = value
    names = list(spec.regime_names) + [""] * 4
    st.session_state[NAMES_KEY] = names[:4]
    for i in range(4):
        st.session_state.pop(f"rg_rename_{i}", None)
    _renew_input_boxes()
    st.session_state["_rg_prev_market"] = spec.market


def _read_spec() -> DetectorSpec:
    values = {}
    for key, attr in FIELDS.items():
        if key in st.session_state:
            values[attr] = st.session_state[key]
    values["inputs"] = tuple(values.get("inputs") or ())
    values["start_year"] = values.get("start_year") or None
    spec = DetectorSpec(**values).validated()
    names = (st.session_state.get(NAMES_KEY) or [""] * 4)[: spec.n_regimes]
    return spec.with_names(names) if any(n.strip() for n in names) else spec


def _init_state() -> None:
    if "rg_market" not in st.session_state:
        _write_spec(DetectorSpec())
        st.session_state[LOADED_KEY] = None
        st.session_state[OPEN_KEY] = None


def _on_load() -> None:
    slug = st.session_state.get("rg_selected")
    try:
        spec = rspec.load(slug)
    except rspec.RegimeStoreError as exc:
        st.session_state["_rg_flash"] = ("error", str(exc))
        return
    _write_spec(spec)
    st.session_state[OPEN_KEY] = slug
    st.session_state[LOADED_KEY] = rspec.to_dict(spec)


def _on_new() -> None:
    _write_spec(DetectorSpec())
    st.session_state[OPEN_KEY] = None
    st.session_state[LOADED_KEY] = None


def _on_market() -> None:
    """A new market brings its usual economy, and its name unless the user
    has written their own."""
    market = st.session_state.get("rg_market")
    previous = st.session_state.get("_rg_prev_market", "^GSPC")
    if st.session_state.get("rg_market_name") in ("", MARKET_NAMES.get(previous)):
        st.session_state["rg_market_name"] = MARKET_NAMES.get(market, market)
    st.session_state["rg_economy"] = rin.MARKET_CHOICES.get(market, "US")
    st.session_state["_rg_prev_market"] = market


def _on_save() -> None:
    spec = _read_spec()
    try:
        path = rspec.save(spec)
    except (rspec.RegimeStoreError, OSError) as exc:
        st.session_state["_rg_flash"] = ("error", f"Not saved: {exc}")
        return
    saved = rspec.load(path.stem)
    st.session_state[OPEN_KEY] = path.stem
    st.session_state[LOADED_KEY] = rspec.to_dict(saved)
    st.session_state["_rg_flash"] = ("success", f"Saved detector “{spec.name}”.")
    st.session_state[FULL_RERUN_KEY] = True


def _on_delete() -> None:
    slug = st.session_state.get("rg_selected")
    if slug and rspec.delete(slug):
        st.session_state["_rg_flash"] = ("success", "Detector deleted.")
    if slug == st.session_state.get(OPEN_KEY):
        # The settings stay on screen, now as an unsaved detector.
        st.session_state[OPEN_KEY] = None
        st.session_state[LOADED_KEY] = None
    st.session_state[FULL_RERUN_KEY] = True


def _on_rename(i: int) -> None:
    names = list(st.session_state.get(NAMES_KEY) or [""] * 4)
    names[i] = st.session_state.get(f"rg_rename_{i}", "")
    st.session_state[NAMES_KEY] = names


def _changed(spec: DetectorSpec) -> bool:
    loaded = st.session_state.get(LOADED_KEY)
    if loaded is None:
        return True
    return {k: v for k, v in rspec.to_dict(spec).items() if k != "created_at"} != {
        k: v for k, v in loaded.items() if k != "created_at"
    }


def _show_flash() -> None:
    queued = st.session_state.pop("_rg_flash", None)
    if queued is None:
        return
    level, message = queued
    if level == "success":
        st.toast(message, icon=":material/check:")
    else:
        st.error(message)


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------


def _load_popover(saved) -> None:
    """Open a saved detector, start a new one, or delete one. Once one is
    open the button says which, as the Forge's strategy button does."""
    open_slug = st.session_state.get(OPEN_KEY)
    if open_slug not in saved:
        open_slug = st.session_state[OPEN_KEY] = None
    label = f"Detector: {saved[open_slug].name}" if open_slug else "Load detector"
    with st.popover(
        label,
        icon=":material/folder_open:",
        help="Open a saved detector to change it, or start a new one.",
        width="stretch",
    ):
        if saved:
            if st.session_state.get("rg_selected") not in saved:
                st.session_state["rg_selected"] = open_slug or next(iter(saved))
            st.selectbox(
                "Saved detectors",
                key="rg_selected",
                options=list(saved),
                format_func=lambda s: (
                    f"{saved[s].name} — {saved[s].market_name}, "
                    f"{saved[s].n_regimes} regimes"
                ),
            )
            load_btn, delete_btn = st.columns(2)
            load_btn.button(
                "Load", key="rg_load", on_click=_on_load, width="stretch", type="primary"
            )
            delete_btn.button(
                "Delete", key="rg_delete", on_click=_on_delete, width="stretch"
            )
            st.divider()
        else:
            st.caption("No saved detectors yet. **Save detector** keeps this one.")
        st.button(
            "New detector",
            key="rg_new",
            icon=":material/add:",
            on_click=_on_new,
            width="stretch",
            help="Back to the default recipe, as a detector not saved yet.",
        )


def _save_popover(spec: DetectorSpec) -> None:
    """Keep the detector: it can be opened here again and chosen in the
    sidebar to colour the other tabs' charts."""
    open_slug = st.session_state.get(OPEN_KEY)
    changed = _changed(spec)
    label = (
        "Save detector" if open_slug is None
        else "Save changes" if changed
        else "Saved"
    )
    # The save colour only while there is something to save.
    with st.container(key="saved-pop-detector" if label == "Saved" else "save-pop-detector"):
        with st.popover(
            label,
            icon=":material/save:",
            width="stretch",
            help="Keeps the settings and regime names. Saved detectors can be "
            "chosen under **Regime bands** in the sidebar.",
        ):
            st.text_input("Name", key="rg_name", placeholder="e.g. US equities")
            name = st.session_state.get("rg_name", "").strip()
            if name and rspec.exists(name) and rspec.slugify(name) != open_slug:
                st.caption(
                    ":orange[A detector with this name exists; saving replaces it.]"
                )
            st.button(
                "Save detector",
                key="rg_save",
                on_click=_on_save,
                disabled=not name,
                width="stretch",
                type="primary",
                icon=":material/save:",
            )


#: Bumped whenever the inputs are set from outside the checkboxes (a loaded
#: recipe, the defaults). The boxes then get new keys and are drawn fresh from
#: the recipe; with the old keys the browser kept showing, and on the next
#: click sent back, the boxes as they were before.
INPUT_BOXES_KEY = "_rg_input_boxes"


def _input_box(key: str) -> str:
    return f"rg_in_{st.session_state.get(INPUT_BOXES_KEY, 0)}_{key}"


def _renew_input_boxes() -> None:
    for key in rin.INPUTS:
        st.session_state.pop(_input_box(key), None)
    st.session_state[INPUT_BOXES_KEY] = st.session_state.get(INPUT_BOXES_KEY, 0) + 1


def _on_input_toggle() -> None:
    st.session_state["rg_inputs"] = [
        key for key in rin.INPUTS if st.session_state.get(_input_box(key))
    ]


def _on_default_inputs() -> None:
    st.session_state["rg_inputs"] = list(rin.DEFAULT_INPUTS)
    _renew_input_boxes()


#: How much of the chosen inputs' names fits on the button before "+N".
INPUTS_LABEL_CHARS = 58


def _inputs_label(chosen) -> str:
    if not chosen:
        return "No inputs"
    shown, length = [], 0
    for key in chosen:
        name = rin.INPUTS[key].label
        if shown and length + len(name) > INPUTS_LABEL_CHARS:
            break
        shown.append(name)
        length += len(name) + 2
    rest = len(chosen) - len(shown)
    return f"{len(chosen)} inputs · " + ", ".join(shown) + (f" +{rest}" if rest else "")


def _inputs_popover() -> None:
    """
    The inputs, as the Forge shows a sleeve's names: a button naming what is
    picked, opening the full list by kind. A long row of chips would not fit.
    """
    chosen = [k for k in (st.session_state.get("rg_inputs") or []) if k in rin.INPUTS]
    with st.popover(
        _inputs_label(chosen),
        icon=":material/list:",
        width="stretch",
        help=(
            "What the detector looks at, each as one value a month. Macro "
            "values are used from the month they were published. An input "
            "that starts late shortens the whole history; the Inputs view "
            "shows which one limits it."
        ),
    ):
        left, right = st.columns(2)
        groups = rin.group_order()
        half = (len(groups) + 1) // 2
        for column, part in ((left, groups[:half]), (right, groups[half:])):
            with column:
                for group in part:
                    st.markdown(f"**{group}**")
                    for key, d in rin.INPUTS.items():
                        if d.group != group:
                            continue
                        st.checkbox(
                            d.label,
                            key=_input_box(key),
                            value=key in chosen,
                            help=d.help,
                            on_change=_on_input_toggle,
                        )
        st.button(
            "Default inputs",
            key="rg_default_inputs",
            icon=":material/restart_alt:",
            on_click=_on_default_inputs,
            help="The market, VIX and the five macro views.",
        )


def _build() -> DetectorSpec:
    saved = rspec.list_saved()
    with st.container(key="regimes-build"):
        load_col, save_col, market_col, name_col, econ_col = grid.row(DETECTOR_ROW)
        with load_col:
            _load_popover(saved)
        market_col.selectbox(
            "Market index",
            key="rg_market",
            options=list(rin.MARKET_CHOICES),
            format_func=_index_label,
            on_change=_on_market,
            help="The index whose ups and downs the regimes describe.",
        )
        name_col.text_input(
            "Market name",
            key="rg_market_name",
            help=(
                "Your name for the market this detector describes. The app does "
                "not assume which economy an index stands for."
            ),
        )
        econ_col.selectbox(
            "Macro data",
            key="rg_economy",
            options=list(rin.ECONOMIES),
            help="Whose inflation, growth, unemployment, curve and credit stress to use.",
        )

        k_col, inputs_col, gear_col = grid.row(MODEL_ROW)
        with k_col:
            st.segmented_control(
                "Regimes",
                key="rg_k",
                options=list(rspec.REGIME_COUNTS),
                width="stretch",
                help="How many kinds of market to sort the history into. Three "
                "(calm, unsettled, stress) is the usual choice.",
            )
        with inputs_col:
            _inputs_popover()
        with gear_col.popover(
            "Method", icon=":material/tune:", help="Method settings", width="stretch"
        ):
            _method_settings()

    spec = _read_spec()
    # Drawn last: its label says whether the settings above have changed.
    with save_col:
        _save_popover(spec)
    return spec


def _method_settings() -> None:
    st.selectbox(
        "Method",
        options=list(rspec.METHODS),
        format_func=rspec.METHODS.get,
        key="rg_method",
        help="A Gaussian mixture: each regime is a typical combination of the "
        "inputs, and every month gets a probability of each. Markov switching, "
        "which also learns how long regimes last, comes later.",
    )
    st.segmented_control(
        "Inputs move",
        key="rg_cov",
        options=list(rspec.COVARIANCES),
        format_func=rspec.COVARIANCES.get,
        help="**Independent** is steadier and needs less history. **Correlated** "
        "lets a regime be defined by inputs moving together, at the cost of "
        "stability.",
    )
    st.slider(
        "Window (months)",
        1,
        12,
        key="rg_window",
        help="Over how many months the market's return and volatility are measured.",
    )
    st.slider(
        "Smoothing (months)",
        1,
        6,
        key="rg_smooth",
        help="Average the regime probabilities over this many past months: "
        "fewer, longer regimes. 1 means none. Never looks ahead.",
    )
    st.selectbox(
        "Start",
        key="rg_start",
        options=START_YEARS,
        format_func=lambda y: (
            "As early as the inputs allow" if y == ANY_YEAR else f"From {y}"
        ),
        help="Leave out the years before this, for example to see the regimes "
        "of the last two decades only.",
    )
    st.slider(
        "Real-time: learn from (years)",
        3,
        20,
        key="rg_train",
        help="How many years the real-time reading learns from before it "
        "classifies its first month.",
    )
    st.slider(
        "Real-time: refit every (months)",
        1,
        36,
        key="rg_refit",
        help="How often the real-time model is refitted on the data known then.",
    )


def _tools() -> None:
    """The reading, on the right of the sub-tabs, where the Forge has its run
    button: it decides what every view below shows."""
    st.segmented_control(
        "Reading",
        key="rg_mode",
        options=list(MODES),
        format_func=MODES.get,
        default="hindsight",
        label_visibility="collapsed",
        help=MODE_HELP,
    )


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _market_figure(
    result: RegimeResult, prices: pd.DataFrame, labels: pd.Series
) -> go.Figure:
    spec = result.spec
    level = (
        prices[spec.market].dropna()
        if spec.market in prices.columns
        else pd.Series(dtype=float)
    )
    if not labels.empty:
        level = level[level.index >= labels.index[0].to_period("M").to_timestamp()]
    fig = figures.make_line_fig(
        f"{spec.market_name} · {INDICES.get(spec.market, spec.market)}",
        level,
        "Index level (log scale)",
        height=400,
    )
    fig.update_yaxes(type="log")
    fig.update_traces(
        line=dict(color="#efe5cf", width=1.4), selector=dict(type="scatter")
    )
    return add_bands(fig, labels, result.k, opacity=0.22)


def _probability_figure(result: RegimeResult, probs: pd.DataFrame) -> go.Figure:
    palette = colors(result.k)
    fig = go.Figure()
    for i, name in enumerate(result.names):
        fig.add_trace(
            go.Scatter(
                x=probs.index,
                y=probs[i] * 100,
                name=name,
                mode="lines",
                stackgroup="p",
                line=dict(width=0.6, color=palette[i]),
                fillcolor=palette[i],
                hovertemplate="%{x|%b %Y}: %{y:.0f}%<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        title="How sure the model is: probability of each regime",
        height=240,
        yaxis=dict(range=[0, 100], title="%"),
        hovermode="x unified",
        showlegend=False,
    )
    return fig


def _overview(result: RegimeResult, prices: pd.DataFrame, mode: str) -> None:
    labels, probs = result.labels(mode), result.probs(mode)
    current = result.current(mode)
    passed = sum(c.status == rmodel.STATUS_OK for c in result.checks)
    start, end = result.features.index[0], result.features.index[-1]
    kpis(
        [
            (
                "Latest regime",
                result.names[current[1]] if current else "-",
                f"{current[0]:%b %Y}" if current else None,
                "The regime of the last complete month with every input published.",
            ),
            (
                "Confidence",
                _pct(current[2], 0) if current else "-",
                None,
                "The model's probability for the latest regime.",
            ),
            (
                "History",
                f"{start:%Y} – {end:%Y}",
                f"{len(result.features)} months",
                "The months where every input has data.",
            ),
            (
                "Robustness",
                f"{passed} of {len(result.checks)} checks pass",
                None,
                "See the Robustness view.",
            ),
        ],
        key="regimes-overview",
        arrows=False,
    )
    if labels.empty:
        note(
            "No real-time reading: too little history before the first refit. "
            "Lower **Real-time: learn from** in the method settings."
        )
        return
    plot(_market_figure(result, prices, labels))
    legend(result.names, result.k, f"{MODES[mode].lower()} reading")
    plot(_probability_figure(result, probs))
    for text in result.warnings:
        note(text)


def _regimes(result: RegimeResult, mode: str) -> None:
    stats = result.stats
    table = pd.DataFrame(
        {
            "Regime": result.names,
            "Share of months": [_pct(x, 0) for x in stats["share"]],
            "Months": stats["months"].astype(int).to_numpy(),
            "Spells": stats["spells"].astype(int).to_numpy(),
            "Typical spell": [
                f"{x:.0f} months" if pd.notna(x) else "-" for x in stats["avg_spell"]
            ],
            "Market return (ann.)": [_pct(x) for x in stats["market_return"]],
            "Market vol (ann.)": [_pct(x) for x in stats["market_vol"]],
            "Worst month": [_pct(x) for x in stats["worst_month"]],
            "Up months": [_pct(x, 0) for x in stats["hit_rate"]],
        }
    )
    section(
        "What each regime looks like",
        help=(
            "From the hindsight reading. The market columns are the index's own "
            "monthly returns in the regime's months."
        ),
    )
    st.dataframe(table, hide_index=True, width="stretch")

    profile = result.profile.copy()
    profile.index = result.names
    profile = profile.rename(
        columns={
            k: f"{rin.INPUTS[k].label} ({rin.INPUTS[k].unit})" for k in profile.columns
        }
    )
    section(
        "The inputs in each regime",
        help="Average of each input over the regime's months.",
    )
    st.dataframe(profile.round(2).T, width="stretch")

    section(
        "Names",
        help="Named automatically from what sets each regime apart. "
        "Write your own to replace a name; it is kept when you save.",
    )
    typed = st.session_state.get(NAMES_KEY) or [""] * 4
    cols = st.columns(result.k)
    for i, col in enumerate(cols):
        key = f"rg_rename_{i}"
        if key not in st.session_state:
            st.session_state[key] = typed[i]
        col.text_input(
            f"Regime {i + 1}",
            key=key,
            placeholder=result.auto_names[i],
            on_change=_on_rename,
            args=(i,),
        )

    section(
        "What comes next",
        help=(
            "Of the months in the regime on the left, the share followed by a month "
            "in each regime. The diagonal is how sticky a regime is; expected "
            "length is 1 / (1 − that share)."
        ),
    )
    trans = result.transitions.copy()
    trans.index = result.names
    trans.columns = result.names
    shown = trans.map(lambda x: _pct(x, 0))
    shown["Expected length"] = [
        f"{x:.0f} months" if np.isfinite(x) else "never leaves"
        for x in result.stats["expected_duration"]
    ]
    st.dataframe(shown, width="stretch")

    worst = result.k - 1
    episodes = rmodel.spells(result.labels(mode))
    episodes = episodes[episodes["regime"] == worst]
    if len(episodes):
        market = result.market_monthly
        rows = []
        for _, run in episodes.iterrows():
            window = market[
                (market.index >= run["start"]) & (market.index <= run["end"])
            ]
            rows.append(
                {
                    "From": f"{run['start']:%b %Y}",
                    "To": f"{run['end']:%b %Y}",
                    "Months": int(run["months"]),
                    "Market over the spell": _pct((1 + window).prod() - 1)
                    if len(window)
                    else "-",
                }
            )
        section(
            f"{result.names[worst]} episodes",
            help=f"Every spell of the most stressed regime, {MODES[mode].lower()} reading.",
        )
        st.dataframe(pd.DataFrame(rows[::-1]), hide_index=True, width="stretch")


def _inputs(result: RegimeResult, mode: str) -> None:
    coverage = result.coverage
    table = coverage.table.drop(columns=["key"]).copy()
    for column in ("From", "To"):
        table[column] = table[column].map(lambda d: "-" if pd.isna(d) else f"{d:%b %Y}")
    section(
        "Coverage",
        help=(
            "Each input's months after its transform and publication lag. The "
            "detector uses the months every input covers."
        ),
    )
    st.dataframe(table, hide_index=True, width="stretch")
    if coverage.limiting:
        limiting = rin.INPUTS[coverage.limiting].label
        text = f"History starts {coverage.start:%b %Y}, set by **{limiting}**."
        if coverage.start_without_limiting is not None:
            text += f" Without it the detector could start in {coverage.start_without_limiting:%b %Y}."
        note(text)

    labels = result.labels(mode)
    section("Inputs over time", help="Each input with the regimes behind it.")
    keys = list(result.features.columns)
    for row in range(0, len(keys), 2):
        cols = st.columns(2)
        for col, key in zip(cols, keys[row : row + 2]):
            d = rin.INPUTS[key]
            fig = figures.make_line_fig(
                d.label, result.features[key], d.unit, height=240
            )
            fig.update_traces(line=dict(color="#efe5cf", width=1.2))
            add_bands(fig, labels, result.k, opacity=0.22)
            fig.update_layout(xaxis_title=None)
            with col:
                plot(fig, key=f"rg-input-{key}")
                st.caption(d.help)


def _robustness(result: RegimeResult) -> None:
    spec = result.spec
    note(
        f"{rspec.METHODS[spec.method]} · {rspec.COVARIANCES[spec.covariance].lower()} · "
        f"{spec.window_months}-month window · smoothing {spec.smoothing_months} "
        f"month{'s' if spec.smoothing_months != 1 else ''} · real-time refit every "
        f"{spec.refit_months} months after {spec.min_train_years} years."
    )
    rows = "".join(
        f'<div class="regime-check regime-check-{c.status}">'
        f'<span class="regime-check-mark">{STATUS_MARK[c.status]}</span>'
        f'<span class="regime-check-name">{c.name}</span>'
        f'<span class="regime-check-value">{c.value}</span>'
        f'<span class="regime-check-text">{c.text}</span></div>'
        for c in result.checks
    )
    st.markdown(f'<div class="regime-checks">{rows}</div>', unsafe_allow_html=True)
    if result.bic:
        section(
            "Information criterion by number of regimes",
            help=(
                "BIC: lower is a better trade-off between fit and the number of "
                "parameters."
            ),
        )
        best = min(result.bic, key=result.bic.get)
        st.dataframe(
            pd.DataFrame(
                {
                    "Regimes": list(result.bic),
                    "BIC": [f"{v:,.0f}" for v in result.bic.values()],
                    "": ["lowest" if k == best else "" for k in result.bic],
                }
            ),
            hide_index=True,
            width=420,
        )


# ---------------------------------------------------------------------------
# The tab
# ---------------------------------------------------------------------------


@st.fragment
def render(macro: MacroData, data_dir: str = "data", cache_mode: str = "cache") -> None:
    screen("regimes")
    _init_state()
    if st.session_state.pop(FULL_RERUN_KEY, False):
        st.rerun()
    _show_flash()

    spec = _build()

    with st.container(key="regimes-bar"):
        nav_col, tools_col = st.columns([3, 2], vertical_alignment="bottom")
        with nav_col:
            view = subnav("Regime views", VIEWS, key="rg_view")
        with tools_col.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="bottom",
            key="regimes-tools",
        ):
            _tools()
    mode = st.session_state.get("rg_mode") or "hindsight"

    with loading_zone(1, "regimes"):
        if not st.session_state.get("rg_inputs"):
            empty_state("No inputs", "Pick at least one input above.")
            return
        try:
            result = regime_overlay.run(spec, macro, data_dir, cache_mode)
        except DetectionError as exc:
            empty_state("Cannot detect regimes", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - a draft should explain, not crash
            empty_state("Cannot detect regimes", f"Could not load the data: {exc}")
            return
        prices = cache.get_regime_prices(
            rmodel.needed_tickers(spec), data_dir=data_dir, cache_mode=cache_mode
        ).close

        if view == "Overview":
            _overview(result, prices, mode)
        elif view == "Regimes":
            _regimes(result, mode)
        elif view == "Inputs":
            _inputs(result, mode)
        else:
            _robustness(result)
