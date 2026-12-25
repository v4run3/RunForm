"""Synthetic software fixtures, independent of study results."""
import json

import numpy as np
import pytest

from runform.ml.cloud_access import Graph, matches
from runform.ml.cloud_paired import saved, sha
from runform.ml.paired_reference import parse_c3d, project, validate_config
from runform.ml.reference import MarkerTrajectories
from runform.pose.acquisition import VideoClock


def test_matching():
    rows=[dict(name=n,size=10) for n in ["subject_1_run_1_A1.mp4","subject_1_run_1_A2.mp4","P01_RUN_01.c3d","P01_WALK_01.c3d"]]
    assert len(matches(rows))==2
    assert {p["participant_id"] for p in matches(rows)}=={"P01"}
    assert all(p["match_status"]=="ambiguous_or_missing" for p in matches(rows+[rows[2]]))


def test_multiblock_invalid():
    source=dict(parameters={"POINT":{"LABELS":{"value":["a"]},"LABELS2":{"value":["b"]},
                    "LABELS3":{"value":["c"]},"RATE":{"value":[200]},"UNITS":{"value":["mm"]}}},
                header={"points":{"first_frame":457,"last_frame":458}},
                data={"points":np.ones((4,3,2)),
                      "meta_points":{"residuals":np.array([[[0,-1],[0,0],[0,0]]])}})
    track,info=parse_c3d(source)
    assert len(track.markers)==3 and np.isnan(track.markers["a"][1]).all()
    assert track.times[0]==457/200 and info["frames"]==2


def test_calibration_projection_clock():
    c=dict(verified=True,participant_id="P01",trial_id="RUN_01",camera_id="A1",width=100,height=100,
           calibration_source="fixture",alignment_reference="fixture",marker_mapping_reference="fixture",
           coordinate_system="fixture",intrinsic=[[50,0,50],[0,50,50],[0,0,1]],
           world_to_camera=np.eye(4).tolist(),distortion=[0]*5,view="side",facing="right",
           reference_units="mm",reference_seconds_per_video_second=1,
           reference_time_at_video_zero_sec=0,reference_units_to_calibration_units=1,
           maximum_reference_alignment_sec=.001,
           joint_centers={"right_hip":["h"],"right_knee":["k"],"right_ankle":["a"]})
    traj=MarkerTrajectories(np.array([0.,.01]),{
        "h":np.array([[0,0,10],[0,0,10]]),"k":np.array([[0,2,10],[0,2,10]]),
        "a":np.array([[2,2,10],[2,2,10]])},"mm",100)
    r=project(traj,c,[0,.5],100,100,"P01","RUN_01","A1")
    assert r["right_knee_angle"][0]==pytest.approx(90)
    assert np.isnan(r["right_knee_angle"][1])
    with pytest.raises(ValueError):
        validate_config(c,200,100,"P01","RUN_01","A1")
    c["world_to_camera"][0][0]=2
    with pytest.raises(ValueError):
        validate_config(c,100,100,"P01","RUN_01","A1")
    clock=VideoClock(50)
    assert [clock.timestamp(x) for x in (100,120,140)]==[0,.02,.04]
    clock.timestamp(140)
    assert clock.fallback_frames==1


def test_resume_and_credentials(tmp_path, monkeypatch):
    f=tmp_path/"data.csv"
    f.write_text("fixture")
    (tmp_path/"complete.json").write_text(json.dumps(dict(signature="s",outputs={"data.csv":sha(f)})))
    assert saved(tmp_path,"s")
    f.write_text("changed")
    assert not saved(tmp_path,"s")
    monkeypatch.delenv("RUNFORM_GRAPH_TOKEN",raising=False)
    with pytest.raises(ValueError):
        Graph("drive","root")
    client=Graph("drive","root","fixture")
    with pytest.raises(ValueError):
        client.get("https://example.test/page")
    response=type("Response",(),{"status_code":403})()
    monkeypatch.setattr("runform.ml.cloud_access.requests.get",lambda *a,**k:response)
    with pytest.raises(RuntimeError,match="403"):
        client.get("https://graph.microsoft.com/v1.0/test")


def test_graph_pagination_and_retry(monkeypatch):
    client=Graph("drive","root","fixture")
    pages=iter([
        dict(value=[dict(id="sub",name="nested",folder={})],
             **{"@odata.nextLink":"https://graph.microsoft.com/next"}),
        dict(value=[dict(id="v",name="subject_1_run_1_A1.mp4",file={},size=5,eTag="v1")]),
        dict(value=[dict(id="c",name="P01_RUN_01.c3d",file={},size=6,eTag="v2")]),
    ])
    monkeypatch.setattr(client,"get",lambda url:next(pages))
    rows=client.inventory()
    assert len(matches(rows))==1
    assert rows[1]["name"]=="nested/P01_RUN_01.c3d"
    client=Graph("drive","root","fixture")
    failed=type("Response",(),{"status_code":429,"headers":{"Retry-After":"1"}})()
    ok=type("Response",(),{"status_code":200,"json":lambda self:{"value":[]}})()
    responses=iter([failed,ok])
    monkeypatch.setattr("runform.ml.cloud_access.requests.get",lambda *a,**k:next(responses))
    monkeypatch.setattr("runform.ml.cloud_access.time.sleep",lambda _:None)
    assert client.get("https://graph.microsoft.com/page")=={"value":[]}


def test_notebook_compiles_and_payload_matches():
    import base64
    from pathlib import Path

    notebook=json.loads(Path("notebooks/Phase4A_Cloud_Paired_Validation.ipynb").read_bytes())
    for cell in notebook["cells"]:
        if cell["cell_type"]=="code":
            compile("".join(cell["source"]),"<cloud notebook>","exec")
    code="".join(notebook["cells"][1]["source"])
    payload_line=next(line for line in code.splitlines() if line.startswith("PAYLOAD = "))
    import ast
    payload=ast.literal_eval(payload_line.split("=",1)[1])
    for name,content in payload.items():
        assert base64.b64decode(content)==Path("src/runform/ml",name).read_bytes()
