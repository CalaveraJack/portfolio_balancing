"""
The Regimes tab and the regime bands it feeds, through the app.

Detectors are saved to a temporary directory, never to saved_strategies.
"""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from index_lib.regimes import spec as rspec

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def app(tmp_path_factory) -> AppTest:
    directory = tmp_path_factory.mktemp("regimes")
    original = rspec.REGIMES_DIR
    rspec.REGIMES_DIR = directory
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["universe_key"] = "pharma"
    at.run()
    yield at
    rspec.REGIMES_DIR = original


def _clean(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def test_regimes_tab_sits_after_inspection(app: AppTest):
    _clean(app)
    assert [t.label for t in app.tabs][:2] == ["Data Inspection", "Regimes"]


@pytest.mark.parametrize("view", ["Overview", "Regimes", "Inputs", "Robustness"])
def test_every_regime_view_renders(app: AppTest, view: str):
    app.session_state["rg_view"] = view
    app.run()
    _clean(app)


def test_choosing_dax_brings_german_macro(app: AppTest):
    app.selectbox(key="rg_market").set_value("^GDAXI").run()
    _clean(app)
    assert app.session_state["rg_economy"] == "Germany"
    assert app.session_state["rg_market_name"] == "German equities"
    app.selectbox(key="rg_market").set_value("^GSPC").run()


def test_saved_detector_colours_the_forge(app: AppTest):
    app.session_state["rg_view"] = "Regimes"
    app.run()
    app.text_input(key="rg_rename_0").set_value("Quiet").run()
    app.text_input(key="rg_name").set_value("Test US").run()
    app.button(key="rg_save").click().run()
    _clean(app)
    assert rspec.load("test-us").regime_names[0] == "Quiet"
    assert "Test US" in app.sidebar.selectbox(key="regime_overlay").options

    app.sidebar.selectbox(key="regime_overlay").set_value("test-us").run()
    app.button(key="forge_run").click().run()
    _clean(app)
    legends = [m.value for m in app.markdown if 'class="regime-legend"' in m.value]
    assert any("Quiet" in html for html in legends)
    assert any("Days" in d.value.columns for d in app.dataframe)


def test_a_saved_detector_loads_back(app: AppTest):
    app.session_state["rg_k"] = 2
    app.run()
    assert app.session_state["rg_k"] == 2
    app.button(key="rg_new").click().run()
    _clean(app)
    assert app.session_state["rg_k"] == 3
    app.selectbox(key="rg_selected").set_value("test-us").run()
    app.button(key="rg_load").click().run()
    _clean(app)
    assert app.session_state["rg_name"] == "Test US"
    assert app.session_state["_rg_names"][0] == "Quiet"


def test_save_buttons_carry_the_save_colour(app: AppTest):
    css = next(m.value for m in app.markdown if "<style>" in m.value)
    assert "st-key-save-pop-" in css
    for key in ("lib_save", "rg_save"):
        assert f".st-key-{key}" in css


def test_deleting_the_detector_turns_the_bands_off(app: AppTest):
    app.selectbox(key="rg_selected").set_value("test-us").run()
    app.button(key="rg_delete").click().run()
    _clean(app)
    assert rspec.list_saved() == {}
    assert app.session_state["regime_overlay"] == "none"


def _input_box(app: AppTest, key: str):
    """The checkbox of one input (its key changes with each recipe written)."""
    return next(
        box for box in app.checkbox if re.fullmatch(rf"rg_in_\d+_{key}", box.key or "")
    )


def test_inputs_are_picked_from_a_grouped_list(app: AppTest):
    _input_box(app, "factor_minvol").check().run()
    _clean(app)
    assert "factor_minvol" in app.session_state["rg_inputs"]
    app.button(key="rg_default_inputs").click().run()
    _clean(app)
    assert "factor_minvol" not in app.session_state["rg_inputs"]
    assert not _input_box(app, "factor_minvol").value


def test_loaded_inputs_show_ticked(app: AppTest):
    """A loaded detector's inputs show ticked, so the next click keeps them."""
    app.button(key="rg_new").click().run()
    _clean(app)
    chosen = set(app.session_state["rg_inputs"])
    assert chosen
    for key in chosen:
        assert _input_box(app, key).value
