"""
A regime detector, as the user builds it: the recipe, not the result.

The recipe is small and saved as JSON, so a detector can be reopened, changed
and applied to any chart; the result (which month is in which regime) is
always recomputed from the data in hand, so it moves with every data refresh.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from index_lib.regimes.inputs import DEFAULT_INPUTS, ECONOMIES, INPUTS

REGIMES_DIR = Path("saved_strategies") / "regimes"

#: Detection methods. Only the Gaussian mixture exists yet; a Markov-switching
#: model slots in here later without changing what a detector looks like.
METHODS: Dict[str, str] = {"gaussian_mixture": "Gaussian mixture"}

COVARIANCES: Dict[str, str] = {
    "diag": "Independent inputs",
    "full": "Correlated inputs",
}

REGIME_COUNTS: Tuple[int, ...] = (2, 3, 4)


@dataclass(frozen=True)
class DetectorSpec:
    """
    ``market_name`` is the user's own word for the market (the app does not
    assume that the S&P 500 is "the US"); ``economy`` picks the macro data
    that describe it. ``regime_names`` overrides the automatic names by
    position, calmest first; an empty entry keeps the automatic one.
    """

    name: str = "US equities"
    market_name: str = "US equities"
    market: str = "^GSPC"
    economy: str = "US"
    inputs: Tuple[str, ...] = DEFAULT_INPUTS
    n_regimes: int = 3
    method: str = "gaussian_mixture"
    covariance: str = "diag"
    window_months: int = 3
    smoothing_months: int = 2
    start_year: Optional[int] = None
    min_train_years: int = 8
    refit_months: int = 12
    regime_names: Tuple[str, ...] = ()
    created_at: str = field(default="", compare=False)

    def validated(self) -> "DetectorSpec":
        inputs = tuple(k for k in self.inputs if k in INPUTS) or DEFAULT_INPUTS
        return replace(
            self,
            inputs=inputs,
            economy=self.economy if self.economy in ECONOMIES else "US",
            n_regimes=self.n_regimes if self.n_regimes in REGIME_COUNTS else 3,
            method=self.method if self.method in METHODS else "gaussian_mixture",
            covariance=self.covariance if self.covariance in COVARIANCES else "diag",
            window_months=min(max(int(self.window_months), 1), 12),
            smoothing_months=min(max(int(self.smoothing_months), 1), 6),
            min_train_years=min(max(int(self.min_train_years), 3), 20),
            refit_months=min(max(int(self.refit_months), 1), 36),
        )

    def model_key(self) -> "DetectorSpec":
        """The spec without what does not change the detection (names)."""
        return replace(self, name="", regime_names=(), created_at="")

    def with_names(self, names: List[str]) -> "DetectorSpec":
        return replace(self, regime_names=tuple(n.strip() for n in names))


class RegimeStoreError(RuntimeError):
    pass


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "detector"


def _resolve(directory: Optional[Path]) -> Path:
    path = Path(directory) if directory is not None else REGIMES_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_dict(spec: DetectorSpec) -> Dict[str, object]:
    payload = asdict(spec)
    payload["inputs"] = list(spec.inputs)
    payload["regime_names"] = list(spec.regime_names)
    payload["schema"] = 1
    return payload


def from_dict(payload: Dict[str, object]) -> DetectorSpec:
    known = {f for f in DetectorSpec.__dataclass_fields__}
    values = {k: v for k, v in payload.items() if k in known}
    values["inputs"] = tuple(values.get("inputs") or DEFAULT_INPUTS)
    values["regime_names"] = tuple(values.get("regime_names") or ())
    return DetectorSpec(**values).validated()


def save(spec: DetectorSpec, *, directory: Optional[Path] = None) -> Path:
    """
    Save under the detector's name. Saving the same name again replaces it,
    which is how a detector is edited.
    """
    if not spec.name.strip():
        raise RegimeStoreError("A detector needs a name.")
    spec = replace(
        spec, created_at=spec.created_at or datetime.now().isoformat(timespec="seconds")
    )
    path = _resolve(directory) / f"{slugify(spec.name)}.json"
    path.write_text(json.dumps(to_dict(spec), indent=2), encoding="utf-8")
    return path


def exists(name: str, *, directory: Optional[Path] = None) -> bool:
    return (_resolve(directory) / f"{slugify(name)}.json").exists()


def load(slug: str, *, directory: Optional[Path] = None) -> DetectorSpec:
    path = _resolve(directory) / f"{slug}.json"
    try:
        return from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:
        raise RegimeStoreError(f"Could not read detector {slug}: {exc}") from exc


def list_saved(*, directory: Optional[Path] = None) -> Dict[str, DetectorSpec]:
    """Saved detectors by slug, in name order; unreadable files are skipped."""
    found: Dict[str, DetectorSpec] = {}
    for path in sorted(_resolve(directory).glob("*.json")):
        try:
            found[path.stem] = from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            continue
    return dict(sorted(found.items(), key=lambda kv: kv[1].name.lower()))


def delete(slug: str, *, directory: Optional[Path] = None) -> bool:
    path = _resolve(directory) / f"{slug}.json"
    if path.exists():
        path.unlink()
        return True
    return False
