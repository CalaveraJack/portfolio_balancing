"""
Laying regimes over other charts, and reading performance by regime.

A detector classifies whole months; a chart shows days. A month's regime is
drawn over every day of that month. The detector's history and a chart's
period rarely match exactly, so every overlay comes with a report of where
they do not: months before the detector starts, months after its last
classified month, and whether the chart has anything to do with the
detector's market at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from index_lib.regimes.model import spells


@dataclass(frozen=True)
class Band:
    regime: int
    x0: pd.Timestamp
    x1: pd.Timestamp


def bands(labels: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> List[Band]:
    """
    Spans of one regime inside [start, end], each running from the first day
    of its first month to the first day after its last month, clipped to the
    window.
    """
    if labels.empty:
        return []
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    out: List[Band] = []
    for _, run in spells(labels).iterrows():
        x0 = pd.Timestamp(run["start"]).to_period("M").to_timestamp()
        x1 = (pd.Timestamp(run["end"]).to_period("M") + 1).to_timestamp()
        if x1 <= start or x0 > end:
            continue
        out.append(Band(int(run["regime"]), max(x0, start), min(x1, end)))
    return out


def daily_labels(labels: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Each day gets its month's regime; days outside the detector get NaN."""
    if labels.empty or len(index) == 0:
        return pd.Series(np.nan, index=index)
    by_month = pd.Series(labels.to_numpy(), index=labels.index.to_period("M"))
    return pd.Series(index.to_period("M").map(by_month), index=index, dtype=float)


@dataclass
class Fit:
    """How well a detector's history covers a chart, in words and numbers."""

    covered_share: float
    first_covered: Optional[pd.Timestamp]
    last_covered: Optional[pd.Timestamp]
    before: Optional[Tuple[pd.Timestamp, pd.Timestamp]]
    after: Optional[Tuple[pd.Timestamp, pd.Timestamp]]
    correlation: Optional[float]
    notes: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.covered_share > 0


def fit_to_chart(
    labels: pd.Series,
    index: pd.DatetimeIndex,
    *,
    level: Optional[pd.Series] = None,
    market_monthly: Optional[pd.Series] = None,
    market_name: str = "the market",
) -> Fit:
    """
    Compare a chart's days with the detector's months.

    ``level`` (a portfolio or price line) and ``market_monthly`` (the
    detector's market) give the correlation of their monthly returns: a
    detector built on one market says little about a portfolio that moves
    with another, and the note says so.
    """
    if len(index) == 0:
        return Fit(0.0, None, None, None, None, None, ["The chart has no dates."])
    per_day = daily_labels(labels, index)
    covered = per_day.notna()
    share = float(covered.mean())
    first = per_day[covered].index.min() if covered.any() else None
    last = per_day[covered].index.max() if covered.any() else None
    before = after = None
    notes: List[str] = []

    if not covered.any():
        notes.append(
            f"The detector covers {labels.index.min():%b %Y} to "
            f"{labels.index.max():%b %Y}; nothing on this chart falls inside it."
            if len(labels)
            else "The detector has no classified months."
        )
    else:
        if index[0] < first:
            before = (index[0], first)
            notes.append(
                f"No regimes before {first:%b %Y}: the detector's inputs start there."
            )
        if index[-1] > last:
            after = (last, index[-1])
            notes.append(
                f"No regimes after {last:%b %Y}: the latest complete month with "
                "every input published."
            )

    correlation = None
    if level is not None and market_monthly is not None and len(market_monthly):
        own = level.dropna().resample("ME").last().pct_change().dropna()
        both = pd.concat([own, market_monthly], axis=1, join="inner").dropna()
        if len(both) >= 24:
            correlation = float(both.iloc[:, 0].corr(both.iloc[:, 1]))
            if correlation < 0.3:
                notes.append(
                    f"This moves little with {market_name} (correlation "
                    f"{correlation:.2f}); its regimes may not describe it."
                )
    return Fit(share, first, last, before, after, correlation, notes)


def performance_by_regime(
    levels: pd.DataFrame,
    labels: pd.Series,
    names: Sequence[str],
) -> pd.DataFrame:
    """
    How each line did in each regime, from its daily returns on the days
    the detector classifies.

    Returns are annualised from the days spent in the regime, as if those
    days were laid end to end; the drawdown is the worst fall on that
    end-to-end path. Rows are (line, regime); a regime the line never met
    is left out.
    """
    rows = []
    for column in levels.columns:
        returns = levels[column].dropna().pct_change().dropna()
        if returns.empty:
            continue
        regime_of_day = daily_labels(labels, returns.index)
        for regime, name in enumerate(names):
            r = returns[regime_of_day == regime]
            if len(r) < 5:
                continue
            path = (1 + r).cumprod()
            rows.append(
                {
                    "Line": column,
                    "regime": regime,
                    "Regime": name,
                    "Days": len(r),
                    "Return (ann.)": float(path.iloc[-1] ** (252 / len(r)) - 1),
                    "Volatility (ann.)": float(r.std() * np.sqrt(252)),
                    "Sharpe": float(r.mean() / r.std() * np.sqrt(252))
                    if r.std() > 0
                    else np.nan,
                    "Worst fall": float((path / path.cummax() - 1).min()),
                    "Up days": float((r > 0).mean()),
                }
            )
    return pd.DataFrame(rows)
