"""Saved runs: a record of one execution, kept exactly as it was taken."""

import json

import pandas as pd
import pytest

from index_lib import runs
from index_lib.config import universe_tickers
from index_lib.datasets import load_data, load_rates_data
from index_lib.runner import run_backtest
from index_lib.strategy import OverlayConfig, StrategyConfig, UniverseSelection


@pytest.fixture(scope="module")
def data():
    return load_data(
        universe_tickers("pharma"),
        start="2022-01-01",
        data_dir="data",
        cache_mode="cache",
    )


@pytest.fixture(scope="module")
def rates():
    return load_rates_data(start="2022-01-01", data_dir="data", cache_mode="cache")


@pytest.fixture(scope="module")
def parts(data, rates):
    config = StrategyConfig.from_ui(
        method="min_var",
        rebalance="monthly",
        lookback=126,
        cov_lookback=126,
        cap_pct=100.0,
        start="2022-01-01",
        end="2025-06-30",
        optimizer_form="long_only",
        min_weight_pct=0.0,
        max_weight_pct=100.0,
        net_exposure_pct=100.0,
        max_gross_exposure_pct=150.0,
        short_borrow_cost_pct=0.0,
        rf_rate_pct=0.0,
        cov_estimator="sample",
    )
    overlay = OverlayConfig.from_ui(
        enabled=True,
        target_vol_pct=10.0,
        vol_lookback=63,
        max_leverage=2.0,
        min_leverage=0.0,
        borrow_spread_pct=1.0,
    )
    selection = UniverseSelection.from_ui(
        universe="pharma",
        constituents=[t for t in data.close.columns][:5],
    )
    result = run_backtest(data, rates, config, selection, overlay)
    return config, overlay, selection, result


def _save(parts, data, tmp_path, name="Nightly min-var"):
    config, overlay, selection, result = parts
    return runs.save_run(
        name,
        result,
        config,
        overlay,
        selection,
        data_mode="cache",
        data_vintage=data.vintage,
        directory=tmp_path,
    )


def test_results_survive_the_round_trip(parts, data, tmp_path):
    _, _, _, result = parts
    record = _save(parts, data, tmp_path)

    restored = runs.load_result(record.run_id, directory=tmp_path)

    pd.testing.assert_series_equal(restored.index_level, result.index_level)
    pd.testing.assert_series_equal(restored.base_returns, result.base_returns)
    pd.testing.assert_frame_equal(restored.weights_history, result.weights_history)
    pd.testing.assert_frame_equal(restored.daily_weights, result.daily_weights)
    pd.testing.assert_frame_equal(restored.overlay, result.overlay)


def test_the_record_keeps_stocks_dates_and_data_provenance(parts, data, tmp_path):
    config, overlay, selection, _ = parts
    saved = _save(parts, data, tmp_path)

    record = runs.load_record(saved.run_id, directory=tmp_path)

    assert record.selection == selection
    assert record.config == config
    assert record.overlay == overlay
    assert record.config.start == "2022-01-01"
    assert record.config.end == "2025-06-30"
    assert record.data_mode == "cache"
    assert record.data_vintage == data.vintage
    assert record.stats["sharpe_0rf"] == pytest.approx(parts[3].stats["sharpe_0rf"])


def test_a_run_is_readable_on_disk(parts, data, tmp_path):
    record = _save(parts, data, tmp_path)
    folder = tmp_path / record.run_id

    payload = json.loads((folder / "config.json").read_text("utf-8"))
    assert payload["stocks"]["universe"] == "pharma"
    assert payload["window"]["end"] == "2025-06-30"

    for expected in (
        "config.json",
        "stats.json",
        "index_level.parquet",
        "weights_history.parquet",
        "daily_weights.parquet",
        "overlay.parquet",
    ):
        assert (folder / expected).exists(), expected


def test_staleness_is_detected_from_the_data_vintage(parts, data, tmp_path):
    record = _save(parts, data, tmp_path)

    assert record.is_stale(data.vintage) is False
    assert record.is_stale("(9999, 9)|2099-01-01 00:00:00") is True


def test_listing_and_deleting(parts, data, tmp_path):
    first = _save(parts, data, tmp_path, name="One")
    second = _save(parts, data, tmp_path, name="Two")

    listed = runs.list_runs(directory=tmp_path)
    assert {r.run_id for r in listed} == {first.run_id, second.run_id}

    assert runs.delete_run(first.run_id, directory=tmp_path) is True
    assert runs.delete_run(first.run_id, directory=tmp_path) is False
    assert [r.run_id for r in runs.list_runs(directory=tmp_path)] == [second.run_id]


def test_listing_survives_a_broken_run(parts, data, tmp_path):
    good = _save(parts, data, tmp_path, name="Good")

    broken = tmp_path / "20990101-000000-broken"
    broken.mkdir(parents=True)
    (broken / "config.json").write_text("{not json", encoding="utf-8")

    assert [r.run_id for r in runs.list_runs(directory=tmp_path)] == [good.run_id]


def test_an_empty_backtest_is_not_recorded(parts, data, tmp_path):
    config, overlay, selection, _ = parts
    from index_lib.runner import BacktestResult

    empty = BacktestResult(
        index_level=pd.Series(dtype=float),
        weights_history=pd.DataFrame(),
        daily_weights=pd.DataFrame(),
        base_returns=pd.Series(dtype=float),
        overlay=None,
        stats={},
    )

    with pytest.raises(runs.RunError, match="nothing to record"):
        runs.save_run(
            "Empty",
            empty,
            config,
            overlay,
            selection,
            data_mode="cache",
            data_vintage=data.vintage,
            directory=tmp_path,
        )


def test_a_missing_run_is_reported(tmp_path):
    with pytest.raises(runs.RunError, match="No saved run"):
        runs.load_record("nope", directory=tmp_path)


def test_two_runs_of_one_name_saved_together_are_both_kept(parts, data, tmp_path):
    # Saved within the same second, they would share an id and the second
    # would overwrite the first.
    first = _save(parts, data, tmp_path, name="Same")
    second = _save(parts, data, tmp_path, name="Same")

    assert first.run_id != second.run_id
    assert len(runs.list_runs(directory=tmp_path)) == 2


def test_runs_of_one_name_get_labels_a_picker_can_tell_apart(parts, data, tmp_path):
    first = _save(parts, data, tmp_path, name="Same")
    second = _save(parts, data, tmp_path, name="Same")

    labels = runs.unique_labels(runs.list_runs(directory=tmp_path), lambda r: r.name)

    # The older keeps the plain name, so saving more never relabels it.
    assert labels == {first.run_id: "Same", second.run_id: "Same (2)"}


def test_optimizers_are_not_offered_on_too_many_names():
    from index_lib.strategy import MAX_OPTIMIZER_NAMES, unavailable_methods

    many = [f"N{i}" for i in range(MAX_OPTIMIZER_NAMES + 1)]
    out = unavailable_methods(many, lambda t: True, lambda t: False)
    assert {"min_var", "max_sharpe", "risk_parity", "max_diversification"} <= set(out)
    few = many[:MAX_OPTIMIZER_NAMES]
    assert "min_var" not in unavailable_methods(few, lambda t: True, lambda t: False)


def test_the_runtime_estimate_grows_with_names_and_rebalances():
    import numpy as np
    import pandas as pd

    from index_lib.datasets import UniverseData
    from index_lib.runner import estimated_seconds
    from index_lib.strategy import StrategyConfig, UniverseSelection

    days = pd.bdate_range("1990-01-01", "2026-12-01")
    names = [f"N{i}" for i in range(150)]
    close = pd.DataFrame(1.0, index=days, columns=names)
    data = UniverseData(close=close, volume=close, market_caps=pd.DataFrame(index=days))

    def secs(method, n, rebalance="monthly", start="1990-01-01"):
        cfg = StrategyConfig.from_ui(
            method=method, rebalance=rebalance, lookback=126, cov_lookback=126,
            cap_pct=None, start=start, end=None, optimizer_form="long_only",
            min_weight_pct=0.0, max_weight_pct=100.0, net_exposure_pct=100.0,
            max_gross_exposure_pct=100.0, short_borrow_cost_pct=0.0,
            rf_rate_pct=0.0, cov_estimator="sample",
        )
        return estimated_seconds(data, cfg, UniverseSelection.from_ui(universe="x", constituents=names[:n]))

    assert secs("equal", 150) == 0
    assert secs("max_sharpe", 150) > secs("max_sharpe", 50) > 0
    assert secs("max_sharpe", 150) > 60  # 1990, monthly, 150 names: worth a warning
    assert secs("max_sharpe", 150, rebalance="quarterly") < secs("max_sharpe", 150)
    assert secs("min_var", 20, start="2022-01-01") < 60
    assert np.isfinite(secs("risk_parity", 100))


def test_the_engine_refuses_an_optimizer_on_too_many_names():
    import pandas as pd
    import pytest

    from index_lib.datasets import RatesInspectorData, UniverseData
    from index_lib.runner import run_backtest
    from index_lib.strategy import MAX_OPTIMIZER_NAMES, OverlayConfig, StrategyConfig, UniverseSelection

    days = pd.bdate_range("2024-01-01", periods=300)
    names = [f"N{i}" for i in range(MAX_OPTIMIZER_NAMES + 1)]
    close = pd.DataFrame(100.0, index=days, columns=names)
    data = UniverseData(close=close, volume=close, market_caps=pd.DataFrame(index=days))
    rates = RatesInspectorData(funding=pd.DataFrame(index=days), curve=pd.DataFrame(index=days), cache_info={})
    cfg = StrategyConfig.from_ui(
        method="min_var", rebalance="monthly", lookback=126, cov_lookback=126, cap_pct=None,
        start="2024-06-01", end=None, optimizer_form="long_only", min_weight_pct=0.0,
        max_weight_pct=100.0, net_exposure_pct=100.0, max_gross_exposure_pct=100.0,
        short_borrow_cost_pct=0.0, rf_rate_pct=0.0, cov_estimator="sample",
    )
    overlay = OverlayConfig.from_ui(enabled=False, target_vol_pct=10.0, vol_lookback=63,
                                    max_leverage=2.0, min_leverage=0.0, borrow_spread_pct=1.0)
    with pytest.raises(ValueError, match="at most"):
        run_backtest(data, rates, cfg, UniverseSelection.from_ui(universe="x", constituents=names), overlay)
