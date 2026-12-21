"""The price-quality screen's bad-tick repair."""

import numpy as np
import pandas as pd

from index_lib.datasets import UniverseData
from index_lib.quality import QualityPolicy, remove_spikes, screen

DAYS = pd.bdate_range("2020-01-01", periods=200)


def _walk(seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(DAYS))), index=DAYS)


def test_a_one_day_spike_is_removed():
    prices = _walk()
    prices.iloc[50] *= 1.6  # back the next day
    prices.iloc[120] *= 0.5
    out, n = remove_spikes(prices)
    assert n == 2
    assert np.isnan(out.iloc[50]) and np.isnan(out.iloc[120])
    assert out.drop(out.index[[50, 120]]).equals(prices.drop(prices.index[[50, 120]]))


def test_a_lasting_jump_is_kept():
    # A spin-off that is not adjusted, or a real crash: the price stays.
    prices = _walk()
    prices.iloc[100:] *= 1.6
    out, n = remove_spikes(prices)
    assert n == 0
    assert out.equals(prices)


def test_a_large_move_that_only_half_reverses_is_kept():
    prices = _walk()
    prices.iloc[80] *= 2.0
    prices.iloc[81:] *= 1.4  # the next day keeps about half the jump
    out, n = remove_spikes(prices)
    assert n == 0


def test_the_screen_reports_removed_ticks():
    prices = _walk()
    prices.iloc[30] *= 3.0
    close = pd.DataFrame({"AAA": prices, "BBB": _walk(1)})
    data = UniverseData(close=close, volume=close * 0, market_caps=pd.DataFrame(index=DAYS))
    cleaned, report = screen(data, QualityPolicy())
    counts = dict(zip(report["Ticker"], report["Bad ticks removed"]))
    assert counts == {"AAA": 1, "BBB": 0}
    assert np.isnan(cleaned.close["AAA"].iloc[30])


def test_levels_keep_their_jumps():
    vix = _walk()
    vix.iloc[40] *= 1.8  # a volatility spike that is gone the next day
    close = pd.DataFrame({"^VIX": vix})
    data = UniverseData(close=close, volume=close * 0, market_caps=pd.DataFrame(index=DAYS))
    cleaned, report = screen(data, QualityPolicy())
    assert int(report["Bad ticks removed"].iloc[0]) == 0
    assert cleaned.close["^VIX"].iloc[40] == vix.iloc[40]
