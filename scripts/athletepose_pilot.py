"""Single private running trial. Run from repository root."""
import hashlib
import json
import re
from urllib.request import urlopen
from zipfile import ZipFile

from runform.ml.athletepose import ROOT, Ranges, member, SIZE, URL

REV = "2db1f8d1b5878c081a07322e290e83cacd1003b9"
BASE = "data/train_set/S3/Running_50_cam_"
CAM = "https://drive.usercontent.google.com/download?id=1C6ljWV5kJyTciIKNb0ZRre3f0cNh1Ll8&export=download"


def acquire(cameras=(2,3), manifest_name="manifest.json"):
    ROOT.mkdir(exist_ok=True,parents=True)
    manifest = dict(revision=REV, archive=URL, bytes=SIZE, files=[])
    for name, url in [("cam.json",CAM),("rig.json",f"https://raw.githubusercontent.com/calvinyeungck/AthletePose3D/{REV}/utils/rig.json")]:
        path = ROOT/name
        if not path.exists():
            with urlopen(url,timeout=30) as response:
                content = response.read(1000000)
                json.loads(content)
                path.write_bytes(content)
        manifest["files"].append(dict(source=url, local=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
    reader = Ranges(ROOT/"cache")
    with ZipFile(reader) as z:
        inventory = [dict(name=i.filename,size=i.file_size,compressed=i.compress_size,crc=i.CRC) for i in z.infolist()]
        (ROOT/"directory.json").write_text(json.dumps(inventory))
        running = []
        for entry in inventory:
            match = re.fullmatch(r"data/(\w+)/(S\d+)/Running_(\d+)_cam_(\d+)\.mp4", entry["name"])
            if match:
                split, subject, trial, view = match.groups()
                running.append(dict(split=split,subject=subject,trial=trial,camera_number=view,
                                    video=entry["name"],bytes=entry["size"]))
        (ROOT/"running.json").write_text(json.dumps(running,indent=1))
        manifest["entries"] = len(inventory)
        manifest["central_offset"] = z.start_dir
        for camera,suffix in [(c,s) for c in cameras for s in (".json",".npy","_coco.npy","_h36m.npy",".mp4")]:
            name = BASE+str(camera)+suffix
            data = member(z,name)
            local = ("trial" if camera==2 else f"cam{camera}")+suffix
            (ROOT/local).write_bytes(data)
            manifest["files"].append(dict(source=name, local=local, bytes=len(data), crc32=z.getinfo(name).CRC,
                                          sha256=hashlib.sha256(data).hexdigest()))
            print(local,len(data),flush=True)
    (ROOT/manifest_name).write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    import argparse
    from runform.ml.athlete_review import inspect
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-pose", action="store_true")
    parser.add_argument("--remaining-cameras", action="store_true", help="Only cameras 1 and 4 of the same trial")
    args = parser.parse_args()
    acquire((1,4), "followup_manifest.json") if args.remaining_cameras else acquire()
    results = [inspect(prefix, args.refresh_pose) for prefix in (("cam1","cam4") if args.remaining_cameras else ("trial","cam3"))]
    (ROOT/("followup_results.json" if args.remaining_cameras else "results.json")).write_text(json.dumps(results,indent=2,allow_nan=False))
    print("Private results written to",ROOT)
