import numpy as np
import pytest

from scripts.phase4f import ANGLES, compare, transform


def clip(times, values, direction="right"):
    return {"direction": direction, "values": [
        {"timestamp_sec": t, **dict.fromkeys(ANGLES, v)} for t,v in zip(times, values)
    ]}


def test_matched_visibility_and_clock():
    base = clip([0,1,2], [10, None, 30])
    run = clip([0,1,2], [8, 12, None])
    for row in compare(base,run):
        assert row["valid"] == row["clean_valid"] == 2
        assert row["paired"] == 1
        assert row["signed_change_deg"] == -2
    with pytest.raises(ValueError):
        list(compare(base,clip([0,1,3],[10,20,30])))
    run["direction"] = "left"
    assert next(compare(base,run))["paired"] == 0


def test_geometry_and_blur():
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    frame[:,48:] = 200
    original = frame.copy()
    assert transform(frame,"dark").max() == 70
    assert 0 < transform(frame,"blur")[48,47,0] < 200
    for c in ("dark_boost","blur_sharpen"):
        assert transform(frame,c).shape == frame.shape
    assert np.array_equal(frame,original)
