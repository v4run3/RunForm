"""Read-only dataset enumeration and selective transfer."""
import os
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import requests

VIDEO = re.compile(r"subject_(\d+)_run_(\d+)_([A-Za-z]\d+)\.mp4", re.I)
C3D = re.compile(r"P(\d+)_RUN_(\d+)\.c3d", re.I)


class Graph:
    def __init__(self, drive, root, token=None):
        self.drive, self.root = drive, root
        self.token = token or os.getenv("RUNFORM_GRAPH_TOKEN")
        if not self.token:
            raise ValueError("Supply an authorized Graph token using a secret")

    def get(self, url):
        if urlparse(url).scheme != "https" or urlparse(url).netloc != "graph.microsoft.com":
            raise ValueError("Unexpected pagination host")
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Authorization": "Bearer " + self.token},
                                 timeout=60, allow_redirects=False)
            except requests.RequestException:
                raise RuntimeError("Graph transport failed") from None
            if r.status_code in (429, 500, 502, 503, 504):
                try:
                    delay = float(r.headers.get("Retry-After", 2**attempt))
                except ValueError:
                    delay = 2**attempt
                time.sleep(min(120, max(0, delay)))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"Graph HTTP {r.status_code}")
            return r.json()
        raise RuntimeError("Graph retries exhausted")

    def inventory(self):
        pending, rows = [(self.root, "")], []
        while pending:
            item, prefix = pending.pop()
            url = f"https://graph.microsoft.com/v1.0/drives/{self.drive}/items/{item}/children"
            while url:
                page = self.get(url)
                for entry in page["value"]:
                    name = prefix + entry["name"]
                    if "folder" in entry:
                        pending.append((entry["id"], name + "/"))
                    elif "file" in entry:
                        rows.append(dict(name=name, size=entry["size"], item=entry["id"],
                                         revision=entry.get("eTag"), kind="graph"))
                url = page.get("@odata.nextLink")
        return rows

    def acquire(self, entry, destination):
        item = self.get(f"https://graph.microsoft.com/v1.0/drives/{self.drive}/items/{entry['item']}")
        if item.get("eTag") != entry["revision"]:
            raise ValueError("Remote source changed")
        url = item.get("@microsoft.graph.downloadUrl")
        if not url or urlparse(url).scheme != "https":
            raise ValueError("Download unavailable")
        try:
            with requests.get(url, stream=True, timeout=90) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"Download HTTP {response.status_code}")
                with destination.open("wb") as stream:
                    for block in response.iter_content(1024*1024):
                        stream.write(block)
        except requests.RequestException:
            raise RuntimeError("Transfer failed") from None


def local_inventory(roots):
    rows = []
    for root in map(Path, roots):
        for path in ([root] if root.is_file() else sorted(root.rglob("*"))):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".zip":
                with ZipFile(path) as z:
                    rows.extend(dict(name=i.filename, size=i.file_size, kind="zip", source=str(path.resolve()),
                                     revision=i.CRC) for i in z.infolist() if not i.is_dir())
            else:
                rows.append(dict(name=path.name, size=path.stat().st_size, kind="local",
                                 source=str(path.resolve()), revision=path.stat().st_mtime_ns))
    return rows


def matches(inventory):
    videos, points = {}, {}
    for entry in inventory:
        name = Path(entry["name"]).name
        m = VIDEO.fullmatch(name)
        if m:
            videos.setdefault((int(m[1]), int(m[2]), m[3].upper()), []).append(entry)
        m = C3D.fullmatch(name)
        if m:
            points.setdefault((int(m[1]), int(m[2])), []).append(entry)
    rows = []
    for (participant, trial, camera), candidates in sorted(videos.items()):
        refs = points.get((participant, trial), [])
        rows.append(dict(participant_id=f"P{participant:02}", trial_id=f"RUN_{trial:02}", camera_id=camera,
                         video_filename=candidates[0]["name"], c3d_filename=refs[0]["name"] if refs else "",
                         video_size=candidates[0]["size"], c3d_size=refs[0]["size"] if refs else None,
                         match_status="candidate" if len(candidates)==len(refs)==1 else "ambiguous_or_missing",
                         validation_status="alignment_unverified", video=candidates[0],
                         reference=refs[0] if refs else None))
    return rows


def acquire(entry, destination, graph=None):
    if entry["kind"] == "graph":
        graph.acquire(entry, destination)
    elif entry["kind"] == "zip":
        with ZipFile(entry["source"]) as z, z.open(entry["name"]) as source, destination.open("wb") as out:
            shutil.copyfileobj(source, out)
    else:
        shutil.copyfile(entry["source"], destination)
    if destination.stat().st_size != entry["size"]:
        raise ValueError("Source size differs from inventory")
