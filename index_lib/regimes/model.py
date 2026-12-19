"""
Regime detection: which kind of market each month looked like.

The draft method is a Gaussian mixture on standardised monthly inputs. Each
regime is a typical combination of the inputs (calm: low volatility, low
stress, positive returns; stress: the opposite), and every month gets a
probability of belonging to each. It is the simplest model that works; a
Markov-switching model, which also learns how long regimes last, can replace
it later behind the same result.

Two readings are produced:

* hindsight: one model fitted on the whole history. Best for describing the
  past, but it uses information nobody had at the time;
* real-time: the model refitted every ``refit_months`` on the data available
  then, and each month classified with the latest model. This is what a
  strategy could actually have acted on.

Macro data are always lagged for publication (see inputs.py), in both.

Regimes are ordered from calmest to most stressed by a stress score built
from the inputs' directions, so "regime 0" means the same thing in every fit,
and get automatic names that the user can override.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from index_lib.loaders.macro_cache import MacroData
from index_lib.regimes import inputs as regime_inputs
from index_lib.regimes.inputs import INPUTS
from index_lib.regimes.spec import DetectorSpec

#: Plain words for the regimes by rank, calmest first.
BASE_NAMES: Dict[int, Tuple[str, ...]] = {
    2: ("Calm", "Stress"),
    3: ("Calm", "Unsettled", "Stress"),
    4: ("Calm", "Steady", "Unsettled", "Stress"),
}

#: Words for an input that stands out in a regime: (high, low). Stress and
#: volatility are left out: they are what calm and stress already say.
_QUALIFIERS: Dict[str, Tuple[str, str]] = {
    "inflation": ("high inflation", "low inflation"),
    "growth": ("strong growth", "contraction"),
    "unemployment": ("rising unemployment", "falling unemployment"),
    "curve_slope": ("steep curve", "flat curve"),
    "market_return": ("rising market", "falling market"),
}

STATUS_OK, STATUS_WARN, STATUS_BAD = "ok", "warn", "bad"


@dataclass(frozen=True)
class Check:
    """One robustness check: what it measures, its value and a verdict."""

    name: str
    value: str
    status: str
    text: str


@dataclass
class Coverage:
    """Which months the detector can classify, and which input decides that."""

    table: pd.DataFrame
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    limiting: Optional[str] = None
    start_without_limiting: Optional[pd.Timestamp] = None
    missing: List[str] = field(default_factory=list)


@dataclass
class RegimeResult:
    spec: DetectorSpec
    features: pd.DataFrame
    zscores: pd.DataFrame
    hindsight_probs: pd.DataFrame
    hindsight: pd.Series
    realtime_probs: pd.DataFrame
    realtime: pd.Series
    auto_names: List[str]
    names: List[str]
    profile: pd.DataFrame
    profile_z: pd.DataFrame
    stats: pd.DataFrame
    transitions: pd.DataFrame
    checks: List[Check]
    bic: Dict[int, float]
    coverage: Coverage
    market_monthly: pd.Series
    warnings: List[str] = field(default_factory=list)

    @property
    def k(self) -> int:
        return self.spec.n_regimes

    @property
    def ok(self) -> bool:
        return not self.hindsight.empty

    def labels(self, mode: str = "hindsight") -> pd.Series:
        return self.realtime if mode == "realtime" else self.hindsight

    def probs(self, mode: str = "hindsight") -> pd.DataFrame:
        return self.realtime_probs if mode == "realtime" else self.hindsight_probs

    def current(
        self, mode: str = "hindsight"
    ) -> Optional[Tuple[pd.Timestamp, int, float]]:
        """The last classified month, its regime and how sure the model is."""
        labels, probs = self.labels(mode), self.probs(mode)
        if labels.empty:
            return None
        last = labels.index[-1]
        regime = int(labels.iloc[-1])
        return last, regime, float(probs.loc[last].iloc[regime])


class DetectionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


#: Standardised inputs are capped here (in standard deviations). Without the
#: cap a single extreme month pulls the model: the Covid rebound of 2021
#: (growth +3.6, unemployment change −5.7) was put in the stress regime only
#: because stress is the widest regime, though it pointed to recovery.
#: Tried on the S&P 500 detector (2026-12-19): 4 removes that and keeps the
#: same answer on refitting (93%); 3.5 drops that to 79% and 3 to 49%.
Z_CAP = 4.0


def _standardise(
    frame: pd.DataFrame, reference: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Standardise by ``reference`` (the data known at the time), capped at
    ±Z_CAP so outliers inform the model without dominating it."""
    ref = frame if reference is None else reference
    mean, std = ref.mean(), ref.std(ddof=0).replace(0.0, 1.0)
    return ((frame - mean) / std).clip(-Z_CAP, Z_CAP)


def _fit(
    z: pd.DataFrame, k: int, covariance: str, seed: int = 0, n_init: int = 5
) -> GaussianMixture:
    model = GaussianMixture(
        n_components=k,
        covariance_type=covariance,
        n_init=n_init,
        random_state=seed,
        reg_covar=1e-3,
        max_iter=500,
    )
    model.fit(z.to_numpy())
    return model


def _stress_score(z: pd.DataFrame) -> pd.Series:
    """
    One number per month for how rough it was: inputs that point to stress
    count up, those that point to calm count down, the rest are left out.
    """
    signs = {c: INPUTS[c].stress for c in z.columns if INPUTS[c].stress}
    if not signs:
        return z.mean(axis=1)
    return sum(z[c] * s for c, s in signs.items()) / len(signs)


def _order(model: GaussianMixture, z: pd.DataFrame) -> np.ndarray:
    """Components from calmest to most stressed: position i holds the
    component that becomes regime i."""
    resp = model.predict_proba(z.to_numpy())
    score = _stress_score(z).to_numpy()
    weight = resp.sum(axis=0)
    weight[weight == 0] = 1e-12
    mean_score = (resp * score[:, None]).sum(axis=0) / weight
    return np.argsort(mean_score)


def _probs(model: GaussianMixture, z: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    raw = model.predict_proba(z.to_numpy())[:, order]
    return pd.DataFrame(raw, index=z.index, columns=range(len(order)))


def _smooth(probs: pd.DataFrame, months: int) -> pd.DataFrame:
    """Average the probabilities over the last ``months`` months: only past
    months are used, so smoothing never looks ahead."""
    if months <= 1 or probs.empty:
        return probs
    smoothed = probs.rolling(months, min_periods=1).mean()
    return smoothed.div(smoothed.sum(axis=1), axis=0)


def _labels(probs: pd.DataFrame) -> pd.Series:
    if probs.empty:
        return pd.Series(dtype=int)
    return probs.idxmax(axis=1).astype(int)


def _realtime(
    features: pd.DataFrame, spec: DetectorSpec
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Refit every ``refit_months`` on the months known then, classify the
    months up to the next refit with that model.
    """
    first = spec.min_train_years * 12
    n = len(features)
    if n < first + 12:
        return (
            pd.DataFrame(columns=range(spec.n_regimes), dtype=float),
            [
                f"Real-time reading needs {spec.min_train_years} years to learn "
                f"from and at least one more to classify; only "
                f"{n // 12} years are available."
            ],
        )
    pieces = []
    for at in range(first, n, spec.refit_months):
        train = features.iloc[: at + 1]
        z_train = _standardise(train)
        model = _fit(z_train, spec.n_regimes, spec.covariance, n_init=3)
        order = _order(model, z_train)
        block = features.iloc[at : at + spec.refit_months]
        pieces.append(_probs(model, _standardise(block, train), order))
    return _smooth(pd.concat(pieces), spec.smoothing_months), []


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------


def auto_names(profile_z: pd.DataFrame, k: int) -> List[str]:
    """
    A calm-to-stress word for each regime, plus the one macro trait that
    sets it apart most, e.g. "Stress · contraction". Market traits are only
    used when no macro input stands out.
    """
    base = BASE_NAMES.get(k) or tuple(f"Regime {i + 1}" for i in range(k))
    names: List[str] = []
    for regime in range(k):
        row = (
            profile_z.loc[regime]
            if regime in profile_z.index
            else pd.Series(dtype=float)
        )
        best, best_size = None, 0.5
        for prefer_macro in (True, False):
            for key, (high, low) in _QUALIFIERS.items():
                if key not in row.index or pd.isna(row[key]):
                    continue
                if prefer_macro and key.startswith("market_"):
                    continue
                size = abs(float(row[key]))
                if size > best_size:
                    best, best_size = (high if row[key] > 0 else low), size
            if best is not None:
                break
        names.append(f"{base[regime]} · {best}" if best else base[regime])
    # Two regimes can earn the same name; numbering keeps them apart.
    seen: Dict[str, int] = {}
    for i, name in enumerate(names):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[i] = f"{name} ({seen[name]})"
    return names


def spells(labels: pd.Series) -> pd.DataFrame:
    """Consecutive runs of one regime: regime, first month, last month, length."""
    if labels.empty:
        return pd.DataFrame(columns=["regime", "start", "end", "months"])
    change = labels.ne(labels.shift()).cumsum()
    grouped = labels.groupby(change)
    return pd.DataFrame(
        {
            "regime": grouped.first().astype(int).to_numpy(),
            "start": grouped.apply(lambda s: s.index[0]).to_numpy(),
            "end": grouped.apply(lambda s: s.index[-1]).to_numpy(),
            "months": grouped.size().to_numpy(),
        }
    )


def transition_matrix(labels: pd.Series, k: int) -> pd.DataFrame:
    """How often a month in regime i is followed by one in regime j."""
    counts = np.zeros((k, k))
    values = labels.to_numpy()
    for a, b in zip(values[:-1], values[1:]):
        counts[int(a), int(b)] += 1
    rows = counts.sum(axis=1, keepdims=True)
    rows[rows == 0] = 1.0
    return pd.DataFrame(counts / rows, index=range(k), columns=range(k))


def regime_stats(labels: pd.Series, market_monthly: pd.Series, k: int) -> pd.DataFrame:
    """Per regime: how much of the history, how long it lasts, how the market did."""
    runs = spells(labels)
    trans = transition_matrix(labels, k)
    market = market_monthly.reindex(labels.index)
    rows = []
    for regime in range(k):
        in_regime = labels == regime
        months = int(in_regime.sum())
        own = runs[runs["regime"] == regime]
        stay = float(trans.loc[regime, regime])
        ret = market[in_regime].dropna()
        rows.append(
            {
                "regime": regime,
                "months": months,
                "share": months / len(labels) if len(labels) else np.nan,
                "spells": len(own),
                "avg_spell": float(own["months"].mean()) if len(own) else np.nan,
                "expected_duration": 1.0 / (1.0 - stay) if stay < 1 else np.inf,
                "market_return": float((1 + ret).prod() ** (12 / len(ret)) - 1)
                if len(ret)
                else np.nan,
                "market_vol": float(ret.std() * np.sqrt(12))
                if len(ret) > 1
                else np.nan,
                "worst_month": float(ret.min()) if len(ret) else np.nan,
                "hit_rate": float((ret > 0).mean()) if len(ret) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("regime")


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def _status(
    value: float, good: float, fair: float, higher_is_better: bool = True
) -> str:
    if pd.isna(value):
        return STATUS_WARN
    if not higher_is_better:
        value, good, fair = -value, -good, -fair
    return STATUS_OK if value >= good else STATUS_WARN if value >= fair else STATUS_BAD


def _agreement(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return np.nan
    return float((a.loc[common] == b.loc[common]).mean())


def _checks(
    spec: DetectorSpec,
    features: pd.DataFrame,
    z: pd.DataFrame,
    model: GaussianMixture,
    order: np.ndarray,
    hindsight: pd.Series,
    hindsight_probs: pd.DataFrame,
    realtime: pd.Series,
    stats: pd.DataFrame,
    bic: Dict[int, float],
) -> List[Check]:
    k = spec.n_regimes
    checks: List[Check] = []

    months = len(features)
    checks.append(
        Check(
            "History",
            f"{months // 12} years",
            _status(months, 180, 96),
            "Enough history to see several cycles."
            if months >= 180
            else "Short history: the regimes describe few cycles; drop the input that "
            "starts latest (see Inputs) to reach further back.",
        )
    )

    smallest = int(stats["months"].min()) if len(stats) else 0
    checks.append(
        Check(
            "Data per regime",
            f"{smallest} months in the rarest",
            _status(smallest, 24, 12),
            "Every regime has enough months to describe it."
            if smallest >= 24
            else "One regime is rare; its statistics rest on few months. Fewer "
            "regimes may describe the market better.",
        )
    )

    confidence = (
        float(hindsight_probs.max(axis=1).mean()) if len(hindsight_probs) else np.nan
    )
    checks.append(
        Check(
            "Confidence",
            f"{confidence:.0%} average",
            _status(confidence, 0.8, 0.65),
            "Months are clearly in one regime or another."
            if confidence >= 0.8
            else "Many months sit between regimes; read the bands as tendencies.",
        )
    )

    avg_spell = float(spells(hindsight)["months"].mean()) if len(hindsight) else np.nan
    checks.append(
        Check(
            "Persistence",
            f"{avg_spell:.1f} months per spell",
            _status(avg_spell, 4, 2),
            "Regimes last long enough to act on."
            if avg_spell >= 4
            else "Regimes switch often; raise smoothing or the window for steadier "
            "regimes.",
        )
    )

    means = pd.DataFrame(model.means_[order], columns=z.columns)
    gaps = [
        float(np.sqrt(((means.iloc[i] - means.iloc[j]) ** 2).mean()))
        for i in range(k)
        for j in range(i + 1, k)
    ]
    separation = min(gaps) if gaps else np.nan
    checks.append(
        Check(
            "Separation",
            f"{separation:.2f} sd between the closest pair",
            _status(separation, 0.6, 0.4),
            "Regimes are clearly different from each other."
            if separation >= 0.6
            else "Two regimes are close; they may be one regime split in two.",
        )
    )

    best_k = min(bic, key=bic.get) if bic else k
    if best_k < k:
        status, text = (
            STATUS_WARN,
            (
                f"The information criterion (BIC) prefers {best_k}: with {k}, a "
                "regime may be noise split off another one."
            ),
        )
    elif best_k > k:
        status, text = (
            STATUS_OK,
            (
                f"The information criterion (BIC) would split further, into "
                f"{best_k}. Extra regimes are rarely stable; take it as a hint."
            ),
        )
    else:
        status, text = (
            STATUS_OK,
            f"The information criterion (BIC) agrees with {k} regimes.",
        )
    checks.append(Check("Number of regimes", f"data prefer {best_k}", status, text))

    seeds = []
    for seed in (1, 2, 3):
        other = _fit(z, k, spec.covariance, seed=seed, n_init=1)
        seeds.append(
            _agreement(
                hindsight,
                _labels(
                    _smooth(_probs(other, z, _order(other, z)), spec.smoothing_months)
                ),
            )
        )
    seed_agree = float(np.nanmean(seeds)) if seeds else np.nan
    checks.append(
        Check(
            "Same answer on refitting",
            f"{seed_agree:.0%} of months",
            _status(seed_agree, 0.9, 0.75),
            "Fitting again from different starting points gives the same regimes."
            if seed_agree >= 0.9
            else "Refitting moves months between regimes; the split is not unique.",
        )
    )

    half = len(z) // 2
    if half >= 48:
        first = _fit(z.iloc[:half], k, spec.covariance, n_init=3)
        half_labels = _labels(
            _smooth(
                _probs(first, z, _order(first, z.iloc[:half])), spec.smoothing_months
            )
        )
        half_agree = _agreement(hindsight, half_labels)
        checks.append(
            Check(
                "Stable over time",
                f"{half_agree:.0%} of months",
                _status(half_agree, 0.7, 0.5),
                "A model that only saw the first half of the history classifies the "
                "months much the same way."
                if half_agree >= 0.7
                else "A model that only saw the first half classifies differently: the "
                "regimes have changed character over time.",
            )
        )

    if not realtime.empty:
        live_agree = _agreement(hindsight, realtime)
        checks.append(
            Check(
                "Real-time vs hindsight",
                f"{live_agree:.0%} of months",
                _status(live_agree, 0.75, 0.6),
                "Knowing only the past gives mostly the same regimes as hindsight."
                if live_agree >= 0.75
                else "In real time the detector often saw it differently than hindsight "
                "does; be careful acting on the latest regime.",
            )
        )
    return checks


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def _coverage(series: Dict[str, pd.Series], spec: DetectorSpec) -> Coverage:
    rows = []
    for key, s in series.items():
        rows.append(
            {
                "key": key,
                "Input": INPUTS[key].label,
                "Source": regime_inputs.source_of(key, spec.market, spec.economy),
                "From": s.index.min() if len(s) else pd.NaT,
                "To": s.index.max() if len(s) else pd.NaT,
                "Months": len(s),
            }
        )
    table = pd.DataFrame(rows)
    missing = [r["key"] for r in rows if r["Months"] == 0]
    present = table[table["Months"] > 0]
    if present.empty:
        return Coverage(table, None, None, missing=missing)
    start, end = present["From"].max(), present["To"].min()
    limiting = present.loc[present["From"].idxmax(), "key"]
    others = present[present["key"] != limiting]
    without = others["From"].max() if len(others) else None
    if without is not None and without >= start:
        without = None
    return Coverage(table, start, end, limiting, without, missing)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def detect(spec: DetectorSpec, prices: pd.DataFrame, macro: MacroData) -> RegimeResult:
    """
    Run a detector on the data in hand. Raises DetectionError, with a reason
    a reader can act on, when there is too little to work with.
    """
    spec = spec.validated()
    k = spec.n_regimes
    series = regime_inputs.build_inputs(
        prices,
        macro,
        market=spec.market,
        economy=spec.economy,
        inputs=spec.inputs,
        window_months=spec.window_months,
    )
    coverage = _coverage(series, spec)
    warnings: List[str] = []
    if coverage.missing:
        warnings.append(
            "No data for "
            + ", ".join(INPUTS[m].label for m in coverage.missing)
            + "; left out."
        )
    usable = {key: s for key, s in series.items() if len(s)}
    if not usable:
        raise DetectionError(
            "None of the inputs has data. Reload the data or pick other inputs."
        )

    features = pd.concat(usable.values(), axis=1, join="inner").dropna()
    last_price = (
        prices[spec.market].last_valid_index()
        if spec.market in prices.columns
        else None
    )
    features = features.loc[regime_inputs.complete_months(features.index, last_price)]
    if spec.start_year:
        features = features[features.index.year >= spec.start_year]
    if len(features) < 60:
        raise DetectionError(
            f"Only {len(features)} months where every input has data; at least "
            "60 are needed. Drop the input that starts latest or move the start "
            "earlier."
        )

    z = _standardise(features)
    model = _fit(z, k, spec.covariance)
    order = _order(model, z)
    hindsight_probs = _smooth(_probs(model, z, order), spec.smoothing_months)
    hindsight = _labels(hindsight_probs)

    realtime_probs, live_warnings = _realtime(features, spec)
    warnings += live_warnings
    realtime = _labels(realtime_probs)

    profile = features.groupby(hindsight).mean().reindex(range(k))
    profile_z = z.groupby(hindsight).mean().reindex(range(k))
    names_auto = auto_names(profile_z, k)
    names = [
        (
            spec.regime_names[i]
            if i < len(spec.regime_names) and spec.regime_names[i]
            else names_auto[i]
        )
        for i in range(k)
    ]

    market_monthly = regime_inputs.market_monthly_returns(prices, spec.market)
    stats = regime_stats(hindsight, market_monthly, k)
    transitions = transition_matrix(hindsight, k)

    bic: Dict[int, float] = {}
    for n in range(2, 5):
        if len(z) > n * (z.shape[1] + 2):
            bic[n] = float(_fit(z, n, spec.covariance, n_init=2).bic(z.to_numpy()))

    checks = _checks(
        spec,
        features,
        z,
        model,
        order,
        hindsight,
        hindsight_probs,
        realtime,
        stats,
        bic,
    )

    return RegimeResult(
        spec=spec,
        features=features,
        zscores=z,
        hindsight_probs=hindsight_probs,
        hindsight=hindsight,
        realtime_probs=realtime_probs,
        realtime=realtime,
        auto_names=names_auto,
        names=names,
        profile=profile,
        profile_z=profile_z,
        stats=stats,
        transitions=transitions,
        checks=checks,
        bic=bic,
        coverage=coverage,
        market_monthly=market_monthly,
        warnings=warnings,
    )


def needed_tickers(spec: DetectorSpec) -> Tuple[str, ...]:
    spec = spec.validated()
    return regime_inputs.tickers_needed(spec.market, spec.inputs, spec.economy)


def describe_inputs(keys: Sequence[str]) -> str:
    return ", ".join(INPUTS[k].label for k in keys if k in INPUTS)
