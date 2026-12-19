"""
Regime detection: the inputs, the model, saving detectors, and the overlay.

Most tests use a made-up market with known calm and stress stretches, so the
right answer is known; one runs the default detector on the local cache.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from index_lib.loaders.macro_cache import MacroData
from index_lib.regimes import DetectionError, DetectorSpec, detect, overlay
from index_lib.regimes import inputs as rin
from index_lib.regimes import spec as rspec
from index_lib.regimes.model import auto_names, spells, transition_matrix

MARKET_ONLY = ("market_return", "market_vol", "vix")


def _synthetic(years: int = 30, seed: int = 0):
    """
    A market that is calm except for stress blocks of 18 months every 7
    years: daily volatility triples, it drifts down, and VIX is high.
    Returns the prices and the month-ends that are in stress.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1990-01-01", periods=years * 252)
    months = days.to_period("M")
    month_no = (months - months[0]).map(lambda d: d.n)
    stressed = (month_no % 84) >= 66
    vol = np.where(stressed, 0.03, 0.008)
    drift = np.where(stressed, -0.001, 0.0005)
    returns = rng.normal(drift, vol)
    market = pd.Series(100 * np.exp(np.cumsum(returns)), index=days)
    vix = pd.Series(
        np.where(stressed, 40.0, 14.0) + rng.normal(0, 2, len(days)), index=days
    )
    prices = pd.DataFrame({"^GSPC": market, "^VIX": vix})
    stress_months = pd.Series(stressed, index=days).resample("ME").mean() > 0.5
    return prices, stress_months


def _empty_macro() -> MacroData:
    return MacroData(series={})


@pytest.fixture(scope="module")
def synthetic_result():
    prices, stress = _synthetic()
    spec = DetectorSpec(
        inputs=MARKET_ONLY, n_regimes=2, smoothing_months=1, window_months=1
    )
    return detect(spec, prices, _empty_macro()), stress


def test_detector_finds_the_stress_blocks(synthetic_result):
    result, stress = synthetic_result
    labels = result.hindsight
    truth = stress.reindex(labels.index)
    # Regime 1 is the stressed one; the first month of each block is still
    # partly calm, so a few misses are allowed.
    assert ((labels == 1) == truth).mean() > 0.9


def test_regimes_are_ordered_calm_to_stress(synthetic_result):
    result, _ = synthetic_result
    vol = result.profile["market_vol"]
    assert vol.iloc[0] < vol.iloc[1]
    assert result.names[0].startswith("Calm")
    assert result.names[1].startswith("Stress")


def test_real_time_reading_starts_after_training(synthetic_result):
    result, _ = synthetic_result
    first = result.features.index[result.spec.min_train_years * 12]
    assert result.realtime.index[0] == first
    assert result.realtime.index[-1] == result.hindsight.index[-1]


def test_result_reports_checks_and_stats(synthetic_result):
    result, _ = synthetic_result
    names = {c.name for c in result.checks}
    assert {
        "History",
        "Data per regime",
        "Confidence",
        "Persistence",
        "Separation",
    } <= names
    assert result.stats["share"].sum() == pytest.approx(1.0)
    assert result.transitions.sum(axis=1).round(6).eq(1).all()


def test_too_little_history_is_explained():
    prices, _ = _synthetic(years=3)
    with pytest.raises(DetectionError, match="months"):
        detect(DetectorSpec(inputs=MARKET_ONLY), prices, _empty_macro())


def test_names_can_be_overridden_by_position():
    prices, _ = _synthetic()
    spec = DetectorSpec(inputs=MARKET_ONLY, n_regimes=2, regime_names=("", "Crash"))
    result = detect(spec, prices, _empty_macro())
    assert result.names[1] == "Crash"
    assert result.names[0] == result.auto_names[0]


def test_auto_names_use_the_macro_trait_that_stands_out():
    profile = pd.DataFrame(
        {
            "market_vol": [-1.0, 0.1, 1.5],
            "growth": [0.2, 0.1, -1.2],
            "inflation": [0.0, 0.9, 0.1],
        },
        index=[0, 1, 2],
    )
    assert auto_names(profile, 3) == [
        "Calm",
        "Unsettled · high inflation",
        "Stress · contraction",
    ]


def test_spells_and_transitions():
    labels = pd.Series(
        [0, 0, 1, 1, 1, 0], index=pd.date_range("2020-01-31", periods=6, freq="ME")
    )
    runs = spells(labels)
    assert list(runs["months"]) == [2, 3, 1]
    trans = transition_matrix(labels, 2)
    assert trans.loc[1, 1] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def test_macro_values_are_used_from_their_publication_month():
    """September's value is dated 1 September by the source; with a one-month
    lag it is first used at the end of October."""
    raw = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.to_datetime(["2026-07-01", "2026-08-01", "2026-09-01"]),
    )
    lagged = rin._macro_monthly(raw, 1)
    assert lagged.loc["2026-10-31"] == 3.0
    assert pd.Timestamp("2026-07-31") not in lagged.index


def test_unfinished_last_month_is_dropped():
    index = pd.date_range("2026-08-31", periods=4, freq="ME")
    kept = rin.complete_months(index, pd.Timestamp("2026-11-06"))
    assert kept[-1] == pd.Timestamp("2026-10-31")
    kept = rin.complete_months(index, pd.Timestamp("2026-11-30"))
    assert kept[-1] == pd.Timestamp("2026-11-30")


def test_missing_input_is_left_out_with_a_warning():
    prices, _ = _synthetic()
    spec = DetectorSpec(inputs=MARKET_ONLY + ("move",), n_regimes=2)
    result = detect(spec, prices, _empty_macro())
    assert "move" not in result.features.columns
    assert any("MOVE" in w for w in result.warnings)


def test_tickers_needed_follow_the_inputs():
    needed = rin.tickers_needed(
        "^GDAXI", ("market_vol", "vix", "curve_slope", "factor_minvol"), "Germany"
    )
    assert needed == ("SPY", "USMV", "^GDAXI", "^VIX")
    assert "^TNX" in rin.tickers_needed("^GSPC", ("curve_slope",), "US")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def test_detector_round_trips_through_its_file(tmp_path: Path):
    spec = DetectorSpec(
        name="German stress",
        market="^GDAXI",
        economy="Germany",
        n_regimes=4,
        regime_names=("a", "", "c", "d"),
    )
    rspec.save(spec, directory=tmp_path)
    loaded = rspec.load("german-stress", directory=tmp_path)
    assert loaded.model_key() == spec.model_key()
    assert loaded.regime_names == ("a", "", "c", "d")
    assert list(rspec.list_saved(directory=tmp_path)) == ["german-stress"]
    assert rspec.delete("german-stress", directory=tmp_path)
    assert rspec.list_saved(directory=tmp_path) == {}


def test_spec_validation_repairs_bad_values():
    spec = DetectorSpec(
        n_regimes=7, covariance="weird", inputs=("nope",), window_months=99
    ).validated()
    assert spec.n_regimes == 3
    assert spec.covariance == "diag"
    assert spec.inputs == rin.DEFAULT_INPUTS
    assert spec.window_months == 12


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


def _labels():
    return pd.Series(
        [0, 0, 1, 1, 0], index=pd.date_range("2020-01-31", periods=5, freq="ME")
    )


def test_bands_cover_whole_months_and_clip_to_the_chart():
    found = overlay.bands(
        _labels(), pd.Timestamp("2020-01-15"), pd.Timestamp("2020-05-10")
    )
    assert [
        (b.regime, b.x0.date().isoformat(), b.x1.date().isoformat()) for b in found
    ] == [
        (0, "2020-01-15", "2020-03-01"),
        (1, "2020-03-01", "2020-05-01"),
        (0, "2020-05-01", "2020-05-10"),
    ]


def test_fit_reports_uncovered_ends():
    days = pd.bdate_range("2019-11-01", "2020-08-31")
    fit = overlay.fit_to_chart(_labels(), days)
    assert 0 < fit.covered_share < 1
    assert fit.before is not None and fit.after is not None
    assert any("before Jan 2020" in n for n in fit.notes)
    assert any("after May 2020" in n for n in fit.notes)


def test_fit_warns_when_the_line_does_not_follow_the_market():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-01", "2016-12-31")
    labels = pd.Series(0, index=pd.date_range("2010-01-31", "2016-12-31", freq="ME"))
    unrelated = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days
    )
    market = pd.Series(rng.normal(0, 0.04, len(labels)), index=labels.index)
    fit = overlay.fit_to_chart(
        labels, days, level=unrelated, market_monthly=market, market_name="X"
    )
    assert fit.correlation is not None and abs(fit.correlation) < 0.3
    assert any("moves little with X" in n for n in fit.notes)


def test_performance_by_regime_splits_days():
    days = pd.bdate_range("2020-01-01", "2020-05-29")
    level = pd.Series(np.linspace(100, 120, len(days)), index=days)
    table = overlay.performance_by_regime(
        level.to_frame("A"), _labels(), ["Calm", "Stress"]
    )
    assert set(table["Regime"]) == {"Calm", "Stress"}
    assert table["Days"].sum() == len(days) - 1


# ---------------------------------------------------------------------------
# On the local cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market, economy", [("^GSPC", "US"), ("^GDAXI", "Germany")])
def test_default_detector_on_cached_data(market, economy):
    from index_lib.datasets import load_data, load_macro_data

    spec = DetectorSpec(market=market, economy=economy)
    tickers = rin.tickers_needed(spec.market, spec.inputs, spec.economy)
    prices = load_data(
        tickers, start="1990-01-01", data_dir="data", cache_mode="cache"
    ).close
    if market not in prices.columns or prices[market].dropna().empty:
        pytest.skip("market not in the local cache")
    result = detect(spec, prices, load_macro_data(data_dir="data", cache_mode="cache"))
    assert len(result.features) > 240
    # The autumn of 2008 is stress in any sensible reading.
    assert result.hindsight.loc["2008-10-31"] == result.k - 1
    assert not result.realtime.empty
