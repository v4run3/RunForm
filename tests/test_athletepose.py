import io
import zipfile

import numpy as np
import pytest

from runform.ml.athletepose import Ranges, member, project, joints, agreement


class Response(io.BytesIO):
    status = 206

    def geturl(self):
        return "https://example.org/redirected"


def server(data):
    def fetch(req,timeout):
        start,end = map(int, req.get_header("Range")[6:].split("-"))
        r = Response(data[start:end+1])
        r.headers = {"Content-Range":f"bytes {start}-{end}/{len(data)}"}
        return r
    return fetch


def test_zip64_remote_directory_crc_and_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(zipfile,"ZIP64_LIMIT",80)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        z.writestr("skip", b"z"*100000)
        z.writestr("trial",b"chosen")
    data = buf.getvalue()
    assert b"PK\x06\x06" in data
    # Force the classic EOCD offset sentinel used by the actual release.
    data = data[:-6]+b"\xff"*4+data[-2:]
    for attempt in range(2):
        source = Ranges(tmp_path,len(data),limit=2048,opener=server(data))
        with zipfile.ZipFile(source) as z:
            assert member(z,"trial")==b"chosen"
        assert source.requested==0 if attempt else source.requested>0
    corrupted = data.replace(b"chosen",b"broken")
    with zipfile.ZipFile(Ranges(tmp_path/"bad",len(data),opener=server(corrupted))) as z:
        with pytest.raises(zipfile.BadZipFile):
            member(z,"trial")


@pytest.mark.parametrize("status,header",[(200,"bytes 0-1/10"),(206,"bytes 1-2/10"),(206,"bytes 0-1/11")])
def test_range_rejected_before_body(tmp_path,status,header):
    def bad(*args,**kwargs):
        response = Response()
        response.status = status
        response.headers = {"Content-Range":header}
        response.read = lambda n: pytest.fail("read an unverified body")
        return response
    with pytest.raises(OSError):
        Ranges(tmp_path,10,opener=bad).read(2)


def test_world_translation_axes_distortion_and_display_rotation():
    camera = dict(affine_intrinsics_matrix=[[100,0,50],[0,100,40],[0,0,1]],
                  extrinsic_matrix=np.eye(3),xyz=[10,0,0],distortion=[0.0]*5)
    xyz = np.array([[11.,2.,-10.],[11.,1.,1.]])
    xy = project(xyz,camera,rotate=True,width=100,undistort=True)
    np.testing.assert_allclose(xy[0],[20,40])
    assert np.isnan(xy[1]).all()
    camera["distortion"][0] = .2
    assert project(xyz,camera,rotate=False,width=100,undistort=True)[0,0] < 60


def test_missing_markers_and_metric_gates():
    raw = np.array([[[1.,2.,3.],[0.,0.,0.]]])
    assert np.isnan(joints(raw,["a","b"],{"0":["a","b"],"1":[]})).all()
    gates = dict(timing=True,geometry=True,anatomy=True,profile=True)
    def score(**options):
        return agreement([4.,1.,np.nan,8.],[1.,5.,8.,1.],[True,True,True,False],**options)
    for name in gates:
        assert score(**{**gates,name:False}) == dict(pairs=0,mae=None,rmse=None,bias=None)
    assert score(**gates)==dict(pairs=2,mae=3.5,rmse=pytest.approx(np.sqrt(12.5)),bias=-.5)
