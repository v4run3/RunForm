"""In-memory fixtures only. No reviewer returns are created."""
import pytest

from scripts.phase4d import score_pilot


def test_pilot_scope_and_abstention():
    data = dict(protocol="4d-pilot-v1", reviewer="SOFTWARE_FIXTURE", rows={
        f"{clip}/{i}/{side}": {"event": "unobservable"}
        for clip in "AB" for i in range(180, 270) for side in ("left", "right")
    })
    result = score_pilot(data)["clips"]
    assert result["A"]["candidate_strides"] == 5
    assert result["B"]["candidate_strides"] == 0
    for clip in result.values():
        assert clip["reviewed_side_frames"] == 0
        assert clip["unclear_or_unobservable"] == 180
        assert clip["events"]["initial_contact"]["detection"] is None
    data["rows"]["A/180/left"]["event"] = ""
    with pytest.raises(ValueError):
        score_pilot(data)
    del data["rows"]["A/180/left"]
    with pytest.raises(ValueError):
        score_pilot(data)
