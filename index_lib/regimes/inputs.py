"""
What a regime detector can look at, and how each input becomes one number a month.

Every input is turned into a monthly series dated at the month's end, holding
what could have been known by then:

* market prices are taken as they are (they are public at once);
* macro releases are shifted by their publication lag, so September's CPI,
  dated 1 September by the source, is first used at the end of October;
* VIX, MOVE and yields are levels, not prices, so they are averaged over the
  month instead of turned into returns.

Inputs are grouped the way a reader thinks of them: the market itself, fear
gauges, rates, credit and stress, the economy, and factor tilts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from index_lib.loaders.macro_cache import MacroData

#: The macro sets a detector can use. The market is named by the user; the
#: economy says whose data describe it.
ECONOMIES: Tuple[str, ...] = ("US", "Euro area", "Germany")

#: Indices a detector can be built on, with the economy that usually fits.
MARKET_CHOICES: Dict[str, str] = {
    "^GSPC": "US",
    "^NDX": "US",
    "^DJI": "US",
    "^RUT": "US",
    "^GDAXI": "Germany",
    "^STOXX50E": "Euro area",
}

#: The US factor funds, each measured against the S&P 500 fund.
FACTOR_BASE = "SPY"


@dataclass(frozen=True)
class InputDef:
    """
    One input. ``stress`` says which way it points: +1 if a high value means
    a rougher market (volatility, credit stress), -1 if a high value means a
    calmer one (returns, growth), 0 if it has no direction (inflation).
    """

    key: str
    label: str
    group: str
    unit: str
    stress: int
    help: str


#: The catalogue, in display order.
INPUTS: Dict[str, InputDef] = {
    d.key: d
    for d in (
        InputDef(
            "market_return",
            "Market return",
            "Market",
            "% over the window",
            -1,
            "Return of the market index over the last few months (the window).",
        ),
        InputDef(
            "market_vol",
            "Market volatility",
            "Market",
            "% a year",
            +1,
            "Realised volatility of the market's daily returns over the window.",
        ),
        InputDef(
            "market_drawdown",
            "Market drawdown",
            "Market",
            "% below the high",
            -1,
            "How far the market stands below its previous high.",
        ),
        InputDef(
            "vix",
            "VIX",
            "Fear gauges",
            "points",
            +1,
            "Implied volatility of the S&P 500, monthly average. A US gauge, "
            "but it moves with stress in every large market.",
        ),
        InputDef(
            "move",
            "MOVE",
            "Fear gauges",
            "points",
            +1,
            "Implied volatility of US Treasuries, monthly average. From 2002.",
        ),
        InputDef(
            "curve_slope",
            "Curve slope",
            "Rates",
            "pp",
            -1,
            "Long minus short government yield: US 10y − 3m, euro area and "
            "Germany 10y − 2y. Flat or inverted curves tend to come before "
            "slowdowns.",
        ),
        InputDef(
            "stress",
            "Credit stress",
            "Credit and stress",
            "index",
            +1,
            "US: Chicago Fed financial conditions (NFCI). Euro area and "
            "Germany: ECB systemic stress (CISS). Monthly average.",
        ),
        InputDef(
            "inflation",
            "Inflation",
            "Economy",
            "% a year",
            0,
            "Consumer prices against a year earlier (US CPI, HICP), lagged "
            "for publication.",
        ),
        InputDef(
            "growth",
            "Growth",
            "Economy",
            "% a year",
            -1,
            "Industrial production against a year earlier, lagged for publication.",
        ),
        InputDef(
            "unemployment",
            "Unemployment change",
            "Economy",
            "pp over 12 months",
            +1,
            "Change in the unemployment rate over the last 12 months, lagged "
            "for publication. Rising unemployment marks a turning cycle.",
        ),
        InputDef(
            "factor_minvol",
            "Min-vol vs market",
            "Factor tilts",
            "% over the window",
            +1,
            "USMV against SPY over the window: defensive stocks lead when "
            "markets get nervous. From 2011.",
        ),
        InputDef(
            "factor_momentum",
            "Momentum vs market",
            "Factor tilts",
            "% over the window",
            0,
            "MTUM against SPY over the window. From 2013.",
        ),
        InputDef(
            "factor_quality",
            "Quality vs market",
            "Factor tilts",
            "% over the window",
            +1,
            "QUAL against SPY over the window. From 2013.",
        ),
        InputDef(
            "factor_value",
            "Value vs market",
            "Factor tilts",
            "% over the window",
            0,
            "VLUE against SPY over the window. From 2013.",
        ),
        InputDef(
            "factor_size",
            "Small caps vs market",
            "Factor tilts",
            "% over the window",
            -1,
            "IWM (Russell 2000) against SPY over the window: small caps "
            "lag in risk-off phases. From 2000.",
        ),
    )
}

#: The default set: the market, its fear gauge, and the five macro views.
DEFAULT_INPUTS: Tuple[str, ...] = (
    "market_return",
    "market_vol",
    "vix",
    "stress",
    "curve_slope",
    "inflation",
    "growth",
    "unemployment",
)

_FACTOR_FUNDS = {
    "factor_minvol": "USMV",
    "factor_momentum": "MTUM",
    "factor_quality": "QUAL",
    "factor_value": "VLUE",
    "factor_size": "IWM",
}

#: Macro series per economy, with the months between the period a value
#: describes and the month-end by which it was published.
_MACRO = {
    "US": {
        "stress": ("us_nfci", 0),
        "inflation": ("us_cpi", 1),
        "growth": ("us_indpro", 1),
        "unemployment": ("us_unrate", 1),
    },
    "Euro area": {
        "stress": ("ea_ciss", 0),
        "inflation": ("ea_hicp", 1),
        "growth": ("ea_indpro", 2),
        "unemployment": ("ea_unrate", 2),
    },
    "Germany": {
        "stress": ("ea_ciss", 0),
        "inflation": ("de_hicp", 1),
        "growth": ("de_indpro", 2),
        "unemployment": ("de_unrate", 2),
    },
}

#: Long and short yields for the slope: Yahoo tickers for the US, macro
#: series for Europe.
_SLOPE = {
    "US": ("price", "^TNX", "^IRX"),
    "Euro area": ("macro", "ea_aaa_10y", "ea_aaa_2y"),
    "Germany": ("macro", "de_bund_10y", "de_bund_2y"),
}


def tickers_needed(market: str, inputs: Sequence[str], economy: str) -> Tuple[str, ...]:
    """The Yahoo tickers a detector reads: its market and any priced inputs."""
    needed = {market}
    if "vix" in inputs:
        needed.add("^VIX")
    if "move" in inputs:
        needed.add("^MOVE")
    if "curve_slope" in inputs and _SLOPE[economy][0] == "price":
        needed.update(_SLOPE[economy][1:])
    for key in inputs:
        if key in _FACTOR_FUNDS:
            needed.update({_FACTOR_FUNDS[key], FACTOR_BASE})
    return tuple(sorted(needed))


def source_of(key: str, market: str, economy: str) -> str:
    """Where an input comes from, in words, for the preview."""
    if key.startswith("market_"):
        return market
    if key == "vix":
        return "^VIX"
    if key == "move":
        return "^MOVE"
    if key == "curve_slope":
        kind, long_id, short_id = _SLOPE[economy]
        return f"{long_id} − {short_id}"
    if key in _FACTOR_FUNDS:
        return f"{_FACTOR_FUNDS[key]} − {FACTOR_BASE}"
    series_id, lag = _MACRO[economy][key]
    return (
        f"{series_id} (published {lag} month{'s' if lag != 1 else ''} later)"
        if lag
        else series_id
    )


# ---------------------------------------------------------------------------
# Monthly transforms
# ---------------------------------------------------------------------------


def _month_end(series: pd.Series, how: str = "last") -> pd.Series:
    series = series.dropna()
    if series.empty:
        return series
    grouped = series.resample("ME")
    return (grouped.mean() if how == "mean" else grouped.last()).dropna()


def _window_return(prices: pd.Series, months: int) -> pd.Series:
    monthly = _month_end(prices)
    return (monthly / monthly.shift(months) - 1.0) * 100.0


def _window_vol(prices: pd.Series, months: int) -> pd.Series:
    daily = np.log(prices.dropna()).diff().dropna()
    days = 21 * months
    vol = daily.rolling(days, min_periods=int(days * 0.8)).std() * np.sqrt(252) * 100.0
    return _month_end(vol)


def _drawdown(prices: pd.Series) -> pd.Series:
    monthly = _month_end(prices)
    daily = prices.dropna()
    high = daily.cummax().resample("ME").last().reindex(monthly.index)
    return (monthly / high - 1.0) * 100.0


def _macro_monthly(series: pd.Series, lag: int, how: str = "last") -> pd.Series:
    """
    A macro series on the month-end grid, as known at each month's end.

    The source dates a monthly value at its period's start; it is moved to
    that month's end and then ``lag`` months later. Short source gaps (the
    2025 US shutdown left a month out) are bridged by carrying the last
    value forward for up to two months.
    """
    monthly = _month_end(series, how)
    if monthly.empty:
        return monthly
    full = pd.date_range(monthly.index.min(), monthly.index.max(), freq="ME")
    monthly = monthly.reindex(full).ffill(limit=2)
    return monthly.shift(lag, freq="ME") if lag else monthly


def _yoy(monthly: pd.Series) -> pd.Series:
    return (monthly / monthly.shift(12) - 1.0) * 100.0


def build_inputs(
    prices: pd.DataFrame,
    macro: MacroData,
    *,
    market: str,
    economy: str,
    inputs: Sequence[str],
    window_months: int,
) -> Dict[str, pd.Series]:
    """
    Every requested input as a monthly series. An input whose data are
    missing comes back empty, so the caller can say which one is missing
    rather than fail.
    """

    def price(ticker: str) -> pd.Series:
        if ticker in prices.columns:
            return prices[ticker].dropna()
        return pd.Series(dtype=float)

    def macro_series(key: str) -> pd.Series:
        series_id, lag = _MACRO[economy][key]
        raw = macro.get(series_id)
        how = "mean" if key == "stress" else "last"
        return _macro_monthly(raw, lag, how)

    builders: Dict[str, Callable[[], pd.Series]] = {
        "market_return": lambda: _window_return(price(market), window_months),
        "market_vol": lambda: _window_vol(price(market), window_months),
        "market_drawdown": lambda: _drawdown(price(market)),
        "vix": lambda: _month_end(price("^VIX"), "mean"),
        "move": lambda: _month_end(price("^MOVE"), "mean"),
        "stress": lambda: macro_series("stress"),
        "inflation": lambda: _yoy(macro_series("inflation")),
        "growth": lambda: _yoy(macro_series("growth")),
        "unemployment": lambda: macro_series("unemployment").diff(12),
    }

    def slope() -> pd.Series:
        kind, long_id, short_id = _SLOPE[economy]
        if kind == "price":
            long_s, short_s = price(long_id), price(short_id)
            spread = (long_s - short_s.reindex(long_s.index)).dropna()
            return _month_end(spread, "mean")
        long_s, short_s = macro.get(long_id), macro.get(short_id)
        spread = (long_s - short_s.reindex(long_s.index)).dropna()
        return _month_end(spread, "mean")

    builders["curve_slope"] = slope

    for key, fund in _FACTOR_FUNDS.items():
        builders[key] = lambda fund=fund: (
            _window_return(price(fund), window_months)
            - _window_return(price(FACTOR_BASE), window_months)
        )

    out: Dict[str, pd.Series] = {}
    for key in inputs:
        try:
            series = builders[key]()
        except KeyError:
            series = pd.Series(dtype=float)
        out[key] = series.replace([np.inf, -np.inf], np.nan).dropna().rename(key)
    return out


def market_monthly_returns(prices: pd.DataFrame, market: str) -> pd.Series:
    """The market's own monthly return, used to describe each regime."""
    if market not in prices.columns:
        return pd.Series(dtype=float)
    monthly = _month_end(prices[market])
    return monthly.pct_change().dropna()


def complete_months(
    index: pd.DatetimeIndex, last_price_day: Optional[pd.Timestamp]
) -> pd.DatetimeIndex:
    """
    Drop a final month the prices do not yet cover: a regime for a month
    that has six trading days behind it would be read as the month's.
    """
    if last_price_day is None or len(index) == 0:
        return index
    last_full = (pd.Timestamp(last_price_day) + pd.offsets.BDay(1)).to_period("M")
    cutoff = (last_full - 1).to_timestamp(how="end").normalize()
    return index[index <= cutoff]


def group_order() -> List[str]:
    seen: List[str] = []
    for d in INPUTS.values():
        if d.group not in seen:
            seen.append(d.group)
    return seen
