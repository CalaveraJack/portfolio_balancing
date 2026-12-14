"""
End-to-end smoke test of the Streamlit script.

Runs against the local cache only, so it needs no network access.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

INSPECTION_VIEWS = {
    "Rates": ("rates_view", ("Snapshot", "Over time", "Factors", "Moves")),
    "Summary & Data": (
        "univ_view",
        ("Overview", "Performance", "Correlation", "Single name"),
    ),
    "FX": (None, ()),
    "Macro": (None, ()),
}


@pytest.fixture(scope="module")
def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    return at


def _clean(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def test_app_runs_without_exception(app: AppTest):
    _clean(app)


def test_main_tabs_are_the_three_modes(app: AppTest):
    labels = [tab.label for tab in app.tabs]

    for expected in ("Data Inspection", "Strategy Forge", "Compare"):
        assert expected in labels


def test_every_inspection_view_renders(app: AppTest):
    """Each pill, and each view inside it, draws without an error."""
    for view, (key, sub_views) in INSPECTION_VIEWS.items():
        app.session_state["inspect_view"] = view
        app.run()
        _clean(app)

        for sub_view in sub_views:
            app.session_state[key] = sub_view
            app.run()
            _clean(app)


def test_every_curve_renders(app: AppTest):
    from index_lib.config.curves import CURVES

    app.session_state["inspect_view"] = "Rates"
    for curve in CURVES:
        app.session_state["rates_curve"] = curve
        for sub_view in INSPECTION_VIEWS["Rates"][1]:
            app.session_state["rates_view"] = sub_view
            app.run()
            _clean(app)


def test_settings_show_the_data_status(app: AppTest):
    sidebar_frames = [d.value for d in app.sidebar.dataframe]

    assert sidebar_frames, "no data status table in the sidebar"
    assert "Source" in sidebar_frames[0].columns


def test_app_renders_charts_and_tables(app: AppTest):
    _clean(app)
    assert len(app.dataframe) >= 3


def test_a_set_opens_as_one_sleeve(app: AppTest):
    sleeves = app.session_state["forge_sleeves"]
    assert len(sleeves) == 1
    assert sleeves[0]["names"]


def test_sleeves_split_add_and_run_in_another_currency():
    """Split the long multi-asset set by class, add a sleeve, switch to EUR."""
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["universe_key"] = "multi_asset_long"
    at.run()
    _clean(at)

    at.button(key="forge_split").click().run()
    _clean(at)
    assert len(at.session_state["forge_sleeves"]) == 5

    at.button(key="forge_add").click().run()
    _clean(at)
    sleeves = at.session_state["forge_sleeves"]
    assert len(sleeves) == 6
    assert sum(s["budget"] for s in sleeves) == pytest.approx(100.0)

    at.session_state["forge_base_ccy"] = "EUR"
    at.run()
    _clean(at)


def _backtest(app: AppTest) -> None:
    """Press Run backtest, if the results do not already match the settings."""
    if any(button.key == "forge_run" for button in app.button):
        app.button(key="forge_run").click().run()


def test_the_backtest_runs_only_when_asked(app: AppTest):
    """Changing a setting dims the old results; only the button recomputes."""
    assert "_forge_backtest" not in app.session_state
    assert any(button.key == "forge_run" for button in app.button)

    app.button(key="forge_run").click().run()
    _clean(app)
    first = app.session_state["_forge_backtest"]
    assert any(button.key == "forge_run_fresh" for button in app.button)

    app.session_state["forge_rebalance"] = "weekly"
    app.run()
    _clean(app)
    assert app.session_state["_forge_backtest"] is first
    assert any(button.key == "forge_run" for button in app.button)

    app.button(key="forge_run").click().run()
    _clean(app)
    assert app.session_state["_forge_backtest"] is not first
    assert any(button.key == "forge_run_fresh" for button in app.button)


def test_holdings_skip_a_cash_sleeve(app: AppTest):
    """A cash sleeve has a budget but no names, so it gets no holdings view."""
    app.button(key="forge_add").click().run()
    app.button(key="forge_add_cash").click().run()
    _backtest(app)
    _clean(app)

    app.session_state["forge_view"] = "Holdings"
    app.run()
    _clean(app)
    (pills,) = [c for c in app.get("button_group") if c.key == "forge_holdings_view"]
    assert "Cash" not in pills.options
    for option in pills.options:
        app.session_state["forge_holdings_view"] = option
        app.run()
        _clean(app)


def test_monte_carlo_button_runs(app: AppTest):
    _backtest(app)
    app.session_state["forge_view"] = "Simulation"
    app.run()
    app.button(key="mc_run").click().run()
    _clean(app)
    assert app.session_state["mc_result"] is not None


def test_every_forge_view_renders(app: AppTest):
    """Each results sub-tab, and each view inside it, draws without an error."""
    _backtest(app)
    for view in ("Performance", "Holdings", "Risk", "Simulation"):
        app.session_state["forge_view"] = view
        app.run()
        _clean(app)

    app.session_state["forge_view"] = "Risk"
    for risk_view in ("Exposure", "Asset classes", "Concentration", "Turnover", "Drawdowns"):
        app.session_state["forge_risk_view"] = risk_view
        app.run()
        _clean(app)


def test_notes_render_emphasis_rather_than_asterisks(app: AppTest):
    """
    Markdown is not parsed inside a raw HTML block.

    The notes are wrapped in a styled div, so bold markers have to be converted
    or they show up as literal asterisks on the page.
    """
    app.session_state["inspect_view"] = "Rates"
    app.session_state["rates_view"] = "Moves"
    app.run()

    notes = [m.value for m in app.markdown if 'class="note"' in m.value]

    assert notes, "no notes rendered"
    for block in notes:
        assert "**" not in block, f"unconverted bold markers: {block[:120]}"
