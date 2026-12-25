import csv
import json
from zipfile import ZipFile

import pytest

from runform.pose.phase4b import METRICS, export_review, paired, review


def sample():
    frames = [dict(frame=i, timestamp_sec=i / 30, width_px=640, height_px=480,
                   forward_lean=5, left_knee_flexion=30, left_elbow_angle="") for i in range(24)]
    report = dict(source="clip.mov", camera_view=dict(value="side", changed=False),
                  running_direction=dict(value="right"), video_metadata=dict(timestamp_fallback_frames=0),
                  warnings=[], limitations=[], temporal_metrics=dict(status="estimated", configuration={},
                  evidence=dict(torso_scale_px=100), unavailable_reason=None))
    events = [dict(frame=i, side="left", type=kind) for i, kind in
              [(2, "initial_contact"), (8, "toe_off"), (22, "initial_contact")]]
    cycle = dict(side="left", sequence=0, contact_frame=2, toe_off_frame=8, end_frame=22,
                 stride_sec=20 / 30, stance_sec=.2, swing_sec=14 / 30)
    points = {(i, k): x for i in range(24) for k, x in
              dict(left_hip=90, right_hip=110, left_heel=120, left_foot_index=140, left_ankle=121).items()}
    return report, dict(events=events, cycles=[cycle]), frames, points


def test_pelvis_midpoint_and_missing_metric():
    report, gait, frames, points = sample()
    result = review(report, gait, frames, points)
    assert result["strides"][0]["foot_offset_torso"] == pytest.approx(.3)
    assert result["session"]["cadence_spm"] == pytest.approx(180)
    assert result["session"]["measurements"]["elbow_angle_deg"]["count"] == 0
    report["running_direction"]["value"] = "left"
    mirrored = {key: 640 - x for key, x in points.items()}
    assert review(report, gait, frames, mirrored)["strides"][0]["foot_offset_torso"] == pytest.approx(.3)
    del points[2, "right_hip"]
    assert review(report, gait, frames, points)["strides"][0]["foot_offset_torso"] is None


@pytest.mark.parametrize("reason", ["clock", "foot", "view", "sampling"])
def test_withhold_uncertain_strides(reason):
    report, gait, frames, points = sample()
    if reason == "foot":
        del points[1, "left_heel"]
    elif reason == "clock":
        report["video_metadata"]["timestamp_fallback_frames"] = 1
    elif reason == "view":
        report["camera_view"]["value"] = "front"
    else:
        for frame in frames[12:]:
            frame["timestamp_sec"] += .1
    result = review(report, gait, frames, points)
    assert result["session"]["cadence_spm"] is None
    assert not result["strides"] or result["strides"][0]["flags"]


def test_metric_specific_disjoint_matching():
    strides = [dict(sequence=0, side="left" if i % 2 == 0 else "right", contact_frame=i * 10,
                    end_frame=i * 10 + 20, stride_sec=.7, flags=[], **dict.fromkeys(METRICS, 20 + i))
               for i in range(4)]
    strides[0]["elbow_angle_deg"] = None
    assert paired(strides)["elbow_angle_deg"]["left_minus_right"] is None
    assert paired(strides)["knee_flexion_deg"]["left_minus_right"]["mean"] == -1
    for change in [dict(sequence=1), dict(stride_sec=1), dict(flags=["gap"]), dict(side="right")]:
        assert paired([{**strides[0], **change}, *strides[1:]])["knee_flexion_deg"]["left_minus_right"] is None


def test_review_export_blind_even_on_abstention(tmp_path):
    report, _, frames, _ = sample()
    archive = tmp_path / "a.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("analysis.json", json.dumps(report))
        z.writestr("gait.json", '{"events":[],"cycles":[]}')
        z.writestr("landmarks.csv", "frame,landmark\n")
        z.writestr("frames.csv", "frame,timestamp_sec,width_px,height_px\n0,0,640,480\n1,.03,640,480\n")
    output = tmp_path / "review"
    export_review(archive, output, "clip.mov")
    with (output / "blind.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert all(row[k] == "" for row in rows for k in ("event", "reviewer", *METRICS))
    with pytest.raises(FileExistsError):
        export_review(archive, output, "clip.mov")
