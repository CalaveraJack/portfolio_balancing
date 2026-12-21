"""
Regime detection: name a market, choose what describes it, and let the data
sort its history into a few regimes (calm, unsettled, stress, ...).

* inputs.py: what a detector can look at, as monthly series known at the time
* spec.py: the detector recipe the user saves
* model.py: the detection itself, its names, statistics and robustness checks
* overlay.py: regimes as bands over other charts, and performance by regime
"""

from index_lib.regimes.model import DetectionError, RegimeResult, detect
from index_lib.regimes.spec import DetectorSpec

__all__ = ["DetectionError", "DetectorSpec", "RegimeResult", "detect"]
