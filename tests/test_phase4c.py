import pytest

from runform.pose.phase4c import errors, match, reference, score


def test_errors_and_one_to_one_timing():
    assert errors([-3, 4]) == dict(n=2, mae=3.5, rmse=pytest.approx(12.5**.5), bias=.5)
    assert errors([])["bias"] is None
    assert match([.1, .19], [.01, .11]) == [(0, 0), (1, 1)]
    assert match([.05, .06, .3], [.05]) == [(0, 0)]


def test_independent_geometry():
    p = dict(hip=[1, 3], opposite_hip=[3, 3], shoulder=[1, 1], opposite_shoulder=[3, 1],
             knee=[1, 5], ankle=[3, 5], elbow=[2, 1], wrist=[3, 1], heel=[2, 5], toe=[4, 5])
    assert reference(p, -1) == dict(knee_flexion_deg=90, elbow_angle_deg=180, scale=2, offset=-1, trunk_lean_deg=0)
    assert reference(dict(p, ankle=p["knee"]), 1).get("knee_flexion_deg") is None


def test_event_coverage_abstention_and_pattern():
    rows = {("left", i): dict(event="none") for i in range(20)}
    for i in (1, 7, 12, 18):
        rows["left", i] = dict(event="initial_contact", pattern="behind" if i == 7 else "ahead",
                               points=dict(hip=[1, 1], knee=[1, 2], ankle=[3, 2]))
    events = [dict(frame=i, side="left", type="initial_contact", timestamp=i/30, flags=[]) for i in (2, 7, 12)]
    strides = [dict(side="left", contact_frame=i, flags=[], foot_offset_torso=x, knee_flexion_deg=95)
               for i, x in [(2, .1), (7, .3), (12, -.1)]]
    r = dict(direction="right", video=dict(fps=30, decoded_frames=20, width=10, height=10),
             events=events, strides=strides)
    a = score(r, rows)
    assert a["events"]["initial_contact"]["detection"] == .75
    assert a["events"]["initial_contact"]["timing_ms"]["bias"] == pytest.approx(1000/90)
    assert a["contact_errors"]["knee_flexion_deg"]["mae"] == 5
    assert a["ahead_at_matched_contact"] == dict(tp=1, fp=1, fn=1, tn=0, precision=.5, recall=.5)
    assert score(r, {})["events"]["initial_contact"]["detection"] is None
    rows["left", 2] = dict(event="unclear")
    strides[1]["flags"] = ["gap"]
    assert score(r, rows)["contact_errors"]["knee_flexion_deg"]["n"] == 1
    assert score(dict(r, events=[], strides=[]), rows)["events"]["initial_contact"]["missed"] == 4
