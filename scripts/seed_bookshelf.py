"""
Seed "The Bookshelf": a by-the-book global multi-asset portfolio for testing.

A balanced strategic allocation for a euro investor, as a textbook would draw
it: 44% equity, 33% bonds, 10% real assets, 8% diversifiers, 5% cash. Every
sleeve is a chapter that uses a different part of the engine:

    US equity              22%  S&P 500, equal weight (one fund)     CM.0.0
    International equity   12%  cap weight, no region above 40%      CM.0.1
    Equity factors         10%  maximum diversification, Ledoit-Wolf CM.1.3
    Bunds                   8%  target duration (7 years)            CM.2.1
    Euro AAA                5%  equal duration risk                  CM.2.0
    Treasuries             10%  carry tilt, fully hedged to EUR      CM.2.2
    Credit                 10%  minimum variance, OAS shrinkage      CM.1.0
    Real assets            10%  risk parity, EWMA covariance         CM.1.1
    Diversifiers            8%  inverse volatility, not hedged       CM.0.3
    Cash                    5%  the euro overnight rate

The book rebalances quarterly and whenever a sleeve drifts 5 points from its
budget, hedges half of its dollars at 10 bp a year, and uses the volatility
target as a brake, not as leverage: aiming at 9%, it cuts exposure to as
little as half in rough markets and never borrows. History is loaded from
2015 (the Settings option), so the factor funds pass the price screen.

Measured on the cache (2015-01 to 2026-11, in EUR): about 5% a year at 7%
volatility, worst fall about −14% (2022).

Writes, under saved_strategies/:
  * the portfolio (settings and names) "The Bookshelf";
  * its backtest as saved results, from the local cache;
  * the regime detector "US equities · macro" (the default recipe), so the
    results can be read by regime.

Run from the repository root:  uv run python scripts/seed_bookshelf.py
Runs against the local cache only; re-running replaces the portfolio and the
detector and adds another saved result.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from index_lib import library, runner, runs  # noqa: E402
from index_lib.config import universe_tickers  # noqa: E402
from index_lib.datasets import (  # noqa: E402
    load_curve_data,
    load_data,
    load_rates_data,
)
from index_lib.loaders.fx_cache import load_fx_cached  # noqa: E402
from index_lib.quality import QualityPolicy, screen  # noqa: E402
from index_lib.regimes import DetectorSpec  # noqa: E402
from index_lib.regimes import spec as regime_spec  # noqa: E402
from index_lib.strategy import (  # noqa: E402
    OverlayConfig,
    Sleeve,
    StrategyConfig,
    UniverseSelection,
)

NAME = "The Bookshelf"
DESCRIPTION = (
    "Balanced global multi-asset for a euro investor, by the book: 44% "
    "equity, 33% bonds, 10% real assets, 8% diversifiers, 5% cash. Nine "
    "methods, half the dollars hedged, a drift band and a volatility brake. "
    "Load with History from 2015."
)
UNIVERSE = "multi_asset_giant_synthetic"
HISTORY_START = "2015-01-01"
DATA_DIR = "data"
CACHE_MODE = "cache"

#: The book's shared settings: dates, rebalancing, currency.
BOOK = dict(
    rebalance="quarterly",
    base_currency="EUR",
    currency_hedges_pct={"USD": 50.0},
    hedge_cost_bp=10.0,
    rebalance_band_pct=5.0,
)

#: name, budget (%), method, names, and the method's own settings.
CHAPTERS = [
    # Equity 44%: roughly world market weights (US about two thirds), plus a
    # factor sleeve; small caps are left to the market's own weight.
    ("US equity", 22, "equal", ["SPY"], {}),
    # Fund size stands in for market size between regions: about a third each.
    ("International equity", 12, "cap_weight", ["VGK", "EWJ", "EEM"],
     dict(cap_pct=40.0, max_weight_pct=40.0)),
    ("Equity factors", 10, "max_diversification", ["USMV", "QUAL", "MTUM", "VLUE"],
     dict(lookback=252, cov_lookback=252, cov_estimator="ledoit_wolf",
          max_weight_pct=40.0, cap_pct=40.0)),
    # Government bonds 23%: euro first for a euro investor, dollars hedged.
    ("Bunds", 8, "target_duration", ["DE2Y", "DE5Y", "DE10Y", "DE30Y"],
     dict(target_duration=7.0)),
    ("Euro AAA", 5, "duration_parity", ["EUAAA2Y", "EUAAA5Y", "EUAAA10Y", "EUAAA30Y"],
     {}),
    ("Treasuries", 10, "carry_tilt", ["UST2Y", "UST5Y", "UST10Y", "UST30Y"],
     dict(hedge_override_pct=100.0)),
    # Credit 10%: defensive, investment grade first.
    ("Credit", 10, "min_var", ["LQD", "HYG", "EMB"],
     dict(lookback=252, cov_lookback=252, cov_estimator="oas",
          max_weight_pct=50.0, cap_pct=50.0)),
    # Real assets 10%: each of inflation bonds, property and commodities
    # carries the same risk.
    ("Real assets", 10, "risk_parity", ["TIP", "VNQ", "DBC"],
     dict(lookback=252, cov_lookback=252, cov_estimator="ewma")),
    # Diversifiers 8%: what tends to rise when equities fall. Not hedged:
    # gold is held as a currency of its own.
    ("Diversifiers", 8, "inv_vol", ["GLD", "BTAL"],
     dict(lookback=126, hedge_override_pct=0.0)),
]
CASH_BUDGET = 5

#: A brake, not leverage: a target above the book's own volatility only bites
#: in rough markets, and the ceiling of 1x never borrows.
OVERLAY = OverlayConfig.from_ui(
    enabled=True,
    target_vol_pct=9.0,
    vol_lookback=63,
    max_leverage=1.0,
    min_leverage=0.5,
    borrow_spread_pct=1.0,
)


def _config(method: str, *, start=None, end=None, sleeves=None, **own) -> StrategyConfig:
    defaults = dict(
        lookback=126,
        cov_lookback=126,
        cap_pct=100.0,
        optimizer_form="long_only",
        min_weight_pct=0.0,
        max_weight_pct=100.0,
        net_exposure_pct=100.0,
        max_gross_exposure_pct=100.0,
        short_borrow_cost_pct=0.0,
        rf_rate_pct=2.0,
        cov_estimator="ledoit_wolf",
    )
    defaults.update(own)
    return StrategyConfig.from_ui(
        method=method, start=start, end=end, sleeves=sleeves, **BOOK, **defaults
    )


def build(start: str, end: str) -> tuple:
    parts = [
        Sleeve(name=name, constituents=tuple(names), budget=budget / 100.0,
               config=_config(method, **own))
        for name, budget, method, names, own in CHAPTERS
    ]
    parts.append(
        Sleeve(name="Cash", constituents=(), budget=CASH_BUDGET / 100.0,
               config=_config("equal"), cash=True)
    )
    held = tuple(t for _, _, _, names, _ in CHAPTERS for t in names)
    first_method, first_own = CHAPTERS[0][2], CHAPTERS[0][4]
    book = _config(first_method, start=start, end=end, sleeves=parts, **first_own)
    return book, UniverseSelection(universe=UNIVERSE, constituents=held)


def main() -> None:
    assert sum(c[1] for c in CHAPTERS) + CASH_BUDGET == 100
    curves = load_curve_data(data_dir=DATA_DIR, cache_mode=CACHE_MODE)
    data = load_data(
        universe_tickers(UNIVERSE), start=HISTORY_START, data_dir=DATA_DIR,
        cache_mode=CACHE_MODE, curves=curves,
    )
    data, _ = screen(data, QualityPolicy())
    rates = load_rates_data(start=HISTORY_START, data_dir=DATA_DIR, cache_mode=CACHE_MODE)
    fx = load_fx_cached(data_dir=DATA_DIR, cache_mode=CACHE_MODE)

    held = [t for _, _, _, names, _ in CHAPTERS for t in names]
    missing = [t for t in held if t not in data.close.columns]
    if missing:
        raise SystemExit(f"Not in the cache or screened out: {missing}")
    # The period the Forge opens on: from the day every name has a price.
    start = max(data.close[t].first_valid_index() for t in held)
    end = data.close.index.max()
    book, selection = build(str(start.date()), str(end.date()))

    path = library.save_template(
        NAME, book, OVERLAY,
        stocks=library.stocks_from_selection(selection),
        description=DESCRIPTION,
    )
    print(f"portfolio  {path}")

    result = runner.run_backtest(data, rates, book, selection, OVERLAY, fx=fx)
    record = runs.save_run(
        f"{NAME} · {start:%Y}–{end:%Y}", result, book, OVERLAY, selection,
        data_mode=CACHE_MODE, data_vintage=data.vintage,
    )
    stats = result.stats
    print(f"results    {record.run_id}")
    print(
        f"           {start.date()} → {end.date()} · CAGR {stats.get('cagr', 0):.2%} · "
        f"vol {stats.get('vol_ann', 0):.2%} · Sharpe {stats.get('sharpe_0rf', 0):.2f} · "
        f"max drawdown {stats.get('max_drawdown', 0):.2%}"
    )

    detector = DetectorSpec(name="US equities · macro", market_name="US equities")
    print(f"detector   {regime_spec.save(detector)}")


if __name__ == "__main__":
    main()
