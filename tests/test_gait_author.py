import numpy as np
import pandas as pd
import pytest

from runform.ml.gait_author import HEADER, JOINTS, from_runform, load_series, metadata, spatial


def test_blank_lines_and_missing_cells(tmp_path):
    path = tmp_path/"series.csv"
    row = ["1"]*64
    row[2] = ""
    path.write_bytes((",".join(HEADER)+"\r\r\n"+",".join(row)+"\r\r\n"+",".join(row)).encode())
    a, blank = load_series(path)
    assert a.shape == (2,16,4) and blank == 2 and np.isnan(a[:,0,2]).all()
    with path.open("a") as f:
        f.write("\n0,1\n")
    with pytest.raises(ValueError):
        load_series(path)


def test_labels_and_direction_are_distinct():
    first = metadata("SR-O0-F0-B2-S7-L1-L-0059.csv")
    second = metadata("SR-O0-F0-B2-S7-L1-R-0059.csv")
    assert first["candidate_group"] == second["candidate_group"]
    assert first["L"] == 1 and second["approach"] == "R"
    with pytest.raises(ValueError):
        metadata("WS-O10-F0-B2-S7-L1-R-0059.csv")


def test_geometry_preserves_visibility_and_missing_frames():
    df = pd.DataFrame([dict(frame=i,landmark=j,x_norm=.2,y_norm=.4,z_model=.1,visibility=.8)
                       for i in (0,2) for j in reversed(JOINTS)])
    points = from_runform(df,640,480)
    assert np.isnan(points[1]).all()
    np.testing.assert_allclose(points[0,0],[128,-192,.1,.8])
    raw = np.tile(points[:1],(12,1,1))
    with pytest.raises(ValueError):
        spatial(raw,"L")
    raw[:,6,1] -= 20
    raw[:,7,1] -= 40
    _,center,out = spatial(raw,"R")
    np.testing.assert_allclose(center[:,:,:3].mean(axis=1),0,atol=1e-10)
    np.testing.assert_allclose(out[:,0,1]-out[:,6,1],500)
    np.testing.assert_array_equal(out[:,:,3],raw[:,:,3])
