"""Shared price eligibility policy. Applied before any UI view or optimizer.

This is an ex-post data-quality screen, NOT a point-in-time historical membership model.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from index_lib.config.catalogue import LEVEL_INDICES
from index_lib.datasets import UniverseData

@dataclass(frozen=True)
class QualityPolicy:
    enabled: bool = True
    min_observations: int = 60
    min_coverage: float = 0.70


#: A one-day move this large (log return) that the next day undoes is a bad
#: tick, not a price: Yahoo serves a few (CPER in 2014-15, BTAL in 2015).
SPIKE_MOVE = 0.20
#: Share of the move the next day must undo.
SPIKE_UNDONE = 0.8


def spike_mask(prices: pd.DataFrame) -> pd.DataFrame:
    """
    True where a price is a single-day spike: it moved by more than
    SPIKE_MOVE from the previous price and the next price undoes at least
    SPIKE_UNDONE of that. Gaps are skipped: "previous" and "next" are the
    nearest prices either side. Real moves that large rarely reverse that
    fully overnight; a split or a spin-off does not reverse at all, so it is
    left alone.
    """
    logp = np.log(prices.where(prices > 0))
    before = logp.ffill().shift(1)
    after = logp.bfill().shift(-1)
    up = logp - before
    down = logp - after
    return (
        logp.notna()
        & before.notna()
        & after.notna()
        & (up.abs() > SPIKE_MOVE)
        & (np.sign(up) == np.sign(down))
        & ((up - down).abs() <= (1 - SPIKE_UNDONE) * up.abs())
    )


def remove_spikes(prices: pd.Series) -> tuple[pd.Series, int]:
    """One series with its spikes blanked, and how many there were."""
    mask = spike_mask(prices.to_frame())[prices.name if prices.name is not None else 0]
    return prices.mask(mask), int(mask.sum())


def screen(data: UniverseData, policy: QualityPolicy) -> tuple[UniverseData, pd.DataFrame]:
    raw = data.close
    columns = list(raw.columns)
    if not columns:
        return data, pd.DataFrame(columns=['Ticker', 'Valid prices', 'Coverage', 'Bad ticks removed', 'Status'])
    numeric = raw.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    numeric = numeric.where(numeric > 0)
    # Denominator is the observed calendar across the entire requested dataset.
    numeric = numeric.loc[numeric.notna().any(axis=1)]
    spiky = spike_mask(numeric)
    # Yields and volatility indices are levels: a reversing jump can be real.
    levels = [c for c in spiky.columns if c in LEVEL_INDICES]
    spiky[levels] = False
    numeric = numeric.mask(spiky)
    spikes = spiky.sum().astype(int).to_dict()
    denominator = len(numeric)
    keep, rows = [], []
    for ticker in columns:
        n = int(numeric[ticker].notna().sum())
        coverage = n / denominator if denominator else 0.0
        reason = 'Eligible'
        if n < policy.min_observations:
            reason = 'Insufficient observations'
        elif coverage < policy.min_coverage:
            reason = 'Insufficient coverage'
        if not policy.enabled:
            reason = 'Screen disabled'
        if reason in ('Eligible', 'Screen disabled'):
            keep.append(ticker)
        rows.append({'Ticker': ticker, 'Valid prices': n, 'Coverage': round(coverage, 4),
                     'Bad ticks removed': spikes[ticker], 'Status': reason})
    def subset(frame):
        return frame.reindex(columns=keep).copy() if not frame.empty else frame.reindex(columns=keep).copy()
    cleaned = UniverseData(
        close=numeric.reindex(columns=keep),
        volume=subset(data.volume),
        market_caps=subset(data.market_caps),
        bond_durations=subset(data.bond_durations),
        bond_carry=subset(data.bond_carry),
    )
    return cleaned, pd.DataFrame(rows)
