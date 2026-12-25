"""Private AthletePose3D pilot. Only exact HTTPS ranges are accepted."""
import hashlib
import io
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np

SIZE = 37531427849
URL = "https://drive.usercontent.google.com/download?id=1xnQDxvTjS9D9eYJMWsizbsfHSvxTnCxp&export=download&confirm=t"
ROOT = Path("data/raw/athletepose3d")


class Ranges(io.RawIOBase):
    def __init__(self, cache, size=SIZE, url=URL, limit=48_000_000, opener=urlopen):
        self.cache = Path(cache)/hashlib.sha256(f"{url}-{size}".encode()).hexdigest()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.size, self.url, self.limit, self.opener = size, url, limit, opener
        self.pos = self.requested = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence]+offset
        if pos < 0:
            raise OSError("Invalid ZIP offset")
        self.pos = pos
        return pos

    def read(self, size=-1):
        start = self.pos
        end = self.size if size < 0 else min(self.size,start+size)
        n = end-start
        if n <= 0:
            return b""
        if n > 24_000_000 or n == self.size:
            raise OSError("Refusing large or full archive read")
        path = self.cache/f"{start}-{end}"
        if path.exists() and path.stat().st_size == n:
            data = path.read_bytes()
        else:
            if self.requested+n > self.limit:
                raise OSError("Range budget exceeded")
            self.requested += n
            req = Request(self.url,headers={"Range":f"bytes={start}-{end-1}", "Accept-Encoding":"identity"})
            with self.opener(req,timeout=45) as res:
                if (res.status!=206 or res.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{self.size}"
                        or res.headers.get("Content-Encoding","identity")!="identity"
                        or not res.geturl().startswith("https://")):
                    raise OSError(f"Range rejected HTTP {res.status}, Content-Range {res.headers.get('Content-Range')}")
                data = res.read(n+1)
                if len(data)!=n:
                    raise OSError("Incomplete range")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        self.pos = end
        return data


def member(z, name):
    info = z.getinfo(name)
    if (info.file_size>24_000_000 or info.compress_size>24_000_000 or info.is_dir()
            or sum(x.filename==name for x in z.infolist())!=1):
        raise ValueError("Ambiguous or oversized member")
    payload = z.read(info)
    if len(payload) != info.file_size:
        raise ValueError("Unexpected member length")
    return payload


def joints(raw, labels, rig):
    if raw.ndim != 3 or raw.shape[1:] != (len(labels),3) or len(set(labels))!=len(labels):
        raise ValueError("Ambiguous marker layout")
    out = np.full((len(raw),len(rig),3),np.nan)
    for i in range(len(rig)):
        group = rig[str(i)]
        if not group:
            continue
        pts = raw[:,[labels.index(k) for k in group]]
        ok = np.isfinite(pts).all(axis=(1,2)) & ~np.all(pts==0,axis=2).any(axis=1)
        out[ok,i] = pts[ok].mean(axis=1)
    return out


def project(points, camera, *, rotate, width, undistort=False):
    """Demo convention for raw running coordinates in the same units as camera xyz."""
    k = np.array(camera["affine_intrinsics_matrix"],float)
    r = np.array(camera["extrinsic_matrix"],float)
    if not np.allclose(r@r.T,np.eye(3),atol=1e-4) or np.linalg.det(r)<0:
        raise ValueError("Invalid rotation")
    r[1:] *= -1
    cam = (points-np.asarray(camera["xyz"]))@r.T
    valid = np.isfinite(cam).all(axis=-1) & (cam[...,2]>0)
    xy = np.full((*points.shape[:-1],2),np.nan)
    xyz = cam[valid]
    xy[valid] = xyz[:,:2]/xyz[:,2:] * k.diagonal()[:2]+k[:2,2]
    if undistort and valid.any():
        xy[valid] = cv2.undistortPoints(xy[valid].reshape(-1,1,2), k,
                                        np.array(camera["distortion"],float), P=k).reshape(-1,2)
    if rotate:
        xy = np.stack([xy[...,1],width-xy[...,0]],axis=-1)
    return xy


def agreement(estimated, reference, valid, *, timing, geometry, anatomy, profile):
    ok = np.asarray(valid,bool) & np.isfinite(estimated) & np.isfinite(reference)
    if not all((timing,geometry,anatomy,profile)):
        ok = np.zeros_like(ok)
    d = np.asarray(estimated)[ok]-np.asarray(reference)[ok]
    return dict(pairs=len(d),mae=float(np.mean(abs(d))) if d.size else None,
                rmse=float(np.sqrt(np.mean(d*d))) if d.size else None,
                bias=float(d.mean()) if d.size else None)
