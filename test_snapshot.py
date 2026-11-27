"""Check that saving and loading a smile snapshot loses nothing, and that bad files are rejected.

Run with:  python3 -m pytest -q test_snapshot.py
"""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snapshot import snapshot_from_csv, snapshot_to_csv

EXAMPLE = Path(__file__).parent / "data" / "snapshot_SPY_2026-12-31.csv"


def sample():
    smile = pd.DataFrame({
        "strike": [90.0, 95.0, 100.0, 105.0],
        "type": ["put", "put", "call", "call"],
        "price": [0.8, 1.9, 3.1, 1.2],
        "implied_vol": [0.31, 0.26, 0.21, 0.19],
        "outlier": [False, True, False, False],
    })
    return {"symbol": "TEST", "expiry": "2027-01-15", "spot": 99.5, "forward": 100.4,
            "days": 30, "rate": 0.04, "basis": "Bid/ask midpoint",
            "downloaded": "2026-11-27 22:44", "smile": smile}


def test_round_trip_keeps_everything():
    original = sample()
    loaded = snapshot_from_csv(StringIO(snapshot_to_csv(original)))
    for key in ("symbol", "expiry", "spot", "forward", "days", "rate", "basis", "downloaded"):
        assert loaded[key] == original[key], key
    pd.testing.assert_frame_equal(loaded["smile"], original["smile"])


def test_outlier_flags_survive_as_true_false_values():
    loaded = snapshot_from_csv(StringIO(snapshot_to_csv(sample())))
    assert loaded["smile"]["outlier"].dtype == bool
    assert list(loaded["smile"]["outlier"]) == [False, True, False, False]


def test_old_smile_files_without_details_are_rejected_with_a_helpful_message():
    old = "strike,type,price,implied_vol\n90,put,0.8,0.31\n"
    with pytest.raises(ValueError, match="missing the column"):
        snapshot_from_csv(StringIO(old))


def test_mixed_snapshots_are_rejected():
    text = snapshot_to_csv(sample()).replace("TEST", "OTHER", 1)
    with pytest.raises(ValueError, match="more than one value"):
        snapshot_from_csv(StringIO(text))


def test_nonsense_values_are_rejected():
    bad = sample()
    bad["days"] = 0
    with pytest.raises(ValueError, match="positive"):
        snapshot_from_csv(StringIO(snapshot_to_csv(bad)))
    bad = sample()
    bad["smile"].loc[0, "implied_vol"] = 40.0
    with pytest.raises(ValueError, match="make no sense"):
        snapshot_from_csv(StringIO(snapshot_to_csv(bad)))


def test_empty_and_garbage_files_are_rejected():
    with pytest.raises(ValueError):
        snapshot_from_csv(StringIO(""))
    with pytest.raises(ValueError):
        snapshot_from_csv(StringIO("a,b\n"))


def test_bundled_example_is_a_sensible_snapshot():
    """Whatever SPY run the example was saved from, its numbers must hang together."""
    loaded = snapshot_from_csv(EXAMPLE)
    assert loaded["symbol"] == "SPY" and loaded["days"] > 0
    smile = loaded["smile"][~loaded["smile"]["outlier"]]
    atm = float(np.interp(loaded["forward"], smile["strike"], smile["implied_vol"]))
    assert 0.05 < atm < 0.60
    # the forward sits close to the spot (carry over a few weeks is a fraction of a percent)
    assert abs(loaded["forward"] / loaded["spot"] - 1) < 0.02
    # puts below the forward, calls at or above it (the forward falls between strikes)
    assert smile[smile["type"] == "put"]["strike"].max() < loaded["forward"]
    assert smile[smile["type"] == "call"]["strike"].min() >= loaded["forward"] - 5
    # skew: low strikes are priced with higher volatility than high strikes
    assert smile["implied_vol"].iloc[0] > smile["implied_vol"].iloc[-1]


def test_a_non_positive_forward_is_rejected():
    bad = sample()
    bad["forward"] = -1.0
    with pytest.raises(ValueError, match="positive"):
        snapshot_from_csv(StringIO(snapshot_to_csv(bad)))