"""
Switching stock sets must not leave stale widget selections behind.

A selection made against one stock set is invalid against another, so the app
clears the dependent widgets. Runs on the local cache only.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from index_lib.config import UNIVERSES, universe_tickers

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    return at


def test_the_picker_shows_labels_but_yields_keys(app: AppTest):
    """Labels are for reading; the value is the stable key saved portfolios use."""
    picker = app.selectbox(key="universe_key")

    assert picker.options == [u.label for u in UNIVERSES.values()]
    assert picker.value in UNIVERSES


#: What the app says when a set has nothing it can show: no prices in the local
#: cache that pass the quality screen, or a set that needs the network.
NO_DATA = ("No instruments pass the price-quality screen", "Could not load data")


def test_switching_universe_keeps_a_valid_selection(app: AppTest):
    usable = 0
    for key in UNIVERSES:
        app.session_state["universe_key"] = key
        app.run()

        assert not app.exception, (key, [e.value for e in app.exception])

        # A set the local cache cannot serve must say so, not break; there is
        # then no book to check.
        if any(e.value.startswith(NO_DATA) for e in app.error):
            continue
        usable += 1

        picked = [n for s in app.session_state["forge_sleeves"] for n in s["names"]]
        assert picked, f"{key} opened with no constituents selected"
        # universe_tickers, not .tickers: the S&P 500 list loads on demand.
        assert set(picked) <= set(universe_tickers(key)), (
            f"{key} kept names from another stock set: {picked}"
        )

    # Offline gaps are tolerated, a cache that serves nothing is not.
    assert usable >= len(UNIVERSES) - 3, f"only {usable} sets could be opened"


def test_stale_selection_is_dropped(app: AppTest):
    app.session_state["universe_key"] = "megacap"
    app.run()
    sleeves = [dict(s) for s in app.session_state["forge_sleeves"]]
    sleeves[0]["names"] = ["AAPL", "MSFT"]
    app.session_state["forge_sleeves"] = sleeves
    app.run()

    app.session_state["universe_key"] = "pharma"
    app.run()

    assert not app.exception, [e.value for e in app.exception]
    held = [n for s in app.session_state["forge_sleeves"] for n in s["names"]]
    assert "AAPL" not in held
