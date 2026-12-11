"""Download official, explicitly selected Zenodo files and extract selected members."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

ZENODO_RECORD = "18399031"
METADATA_FILES = ("01_participant_metadata.zip", "04_ code_and_model_data.zip")
DEMO = {
    "treadmill-3ms-rear.mov": ("rear", "unknown", "running"),
    "treadmill-3ms-side.mov": ("side", "left", "running"),
    "treadmill-walking.mp4": ("oblique", "unknown", "walking"),
}


def _checksum(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _crc32(path):
    value = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value = zlib.crc32(block, value)
    return value


def acquire_zenodo(root, files=METADATA_FILES, *, max_bytes=2_000_000):
    """Use a version-specific manifest; large transfers require an explicit byte limit."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
    metadata = root / "record.json"
    if not metadata.is_file():
        with urlopen(base, timeout=40) as stream:
            record = json.load(stream)
        metadata.write_text(json.dumps(record, indent=2), encoding="utf8")
    record = json.loads(metadata.read_text(encoding="utf8"))
    license_id = record.get("metadata", {}).get("license", {}).get("id", "").lower()
    if str(record["id"]) != ZENODO_RECORD or license_id != "cc-by-4.0":
        raise ValueError("Zenodo version or reuse terms do not match the dataset audit.")
    by_name = {entry["key"]: entry for entry in record["files"]}
    if not files or any(key not in by_name or Path(key).name != key for key in files):
        raise ValueError("Choose exact file names from the pinned Zenodo record.")
    if sum(by_name[key]["size"] for key in set(files)) > max_bytes:
        raise ValueError("Selected archives exceed the configured download budget.")
    outputs = []
    for key in files:
        info = by_name[key]
        algorithm, expected = info["checksum"].split(":", 1)
        local = root / key
        if not local.is_file() or _checksum(local, algorithm) != expected:
            part = local.with_suffix(local.suffix + ".part")
            with urlopen(f"{base}/files/{quote(key)}/content", timeout=60) as stream, part.open("wb") as out:
                remaining = info["size"]
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        break
                    out.write(block)
                    remaining -= len(block)
                if remaining or stream.read(1):
                    raise ValueError(f"Unexpected size for {key}.")
            if _checksum(part, algorithm) != expected:
                raise ValueError(f"Zenodo checksum failed for {key}.")
            part.replace(local)
        outputs.append(local)
    return outputs


def acquire_public_demo(root, registry):
    """Build an unlabelled descriptive pilot from the existing licensed media registry."""
    root = Path(root)
    raw = root / "plos-demo"
    raw.mkdir(parents=True, exist_ok=True)
    with Path(registry).open(encoding="utf-8-sig", newline="") as stream:
        sources = {PurePosixPath(row["file"]).name: row for row in csv.DictReader(stream)}
    rows = []
    for name, (view, facing, activity) in DEMO.items():
        source = sources[name]
        if source["license"] != "CC BY 4.0" or not source["download_url"].startswith(
            "https://journals.plos.org/plosone/article/file?"
        ):
            raise ValueError("A demo source does not match its audited publisher and license.")
        local = raw / name
        if not local.is_file() or _checksum(local, "sha256") != source["sha256"]:
            part = local.with_suffix(local.suffix + ".part")
            with urlopen(source["download_url"], timeout=35) as stream, part.open("wb") as out:
                remaining = 24_000_000
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError("Unexpected demo file size.")
                    out.write(block)
            if _checksum(part, "sha256") != source["sha256"]:
                raise ValueError(f"Publisher media checksum did not match: {name}")
            part.replace(local)
        rows.append(["plos-demo", "", "", local.stem, f"plos-demo/{name}", view, facing, activity,
                     "publisher supplementary video", source["source_page"]])
    manifest = root / "pilot_manifest.csv"
    with manifest.with_suffix(".csv.part").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dataset_id", "runner_id", "session_id", "video_id", "video_path", "camera_view",
                         "facing_direction", "activity", "dataset_version", "source_reference"])
        writer.writerows(rows)
    manifest.with_suffix(".csv.part").replace(manifest)
    return manifest


def extract_members(archive_path, destination, members, *, max_bytes=250_000_000):
    """Select exact entries from the audited archive rather than unpacking everything."""
    destination = Path(destination).resolve()
    with ZipFile(archive_path) as archive:
        entries = [archive.getinfo(name) for name in dict.fromkeys(members)]
        if sum(entry.file_size for entry in entries) > max_bytes:
            raise ValueError("Selected archive members exceed the extraction budget.")
        outputs = []
        for entry in entries:
            name = PurePosixPath(entry.filename)
            output = (destination / name).resolve()
            if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename
                    or not output.is_relative_to(destination) or entry.is_dir()):
                raise ValueError(f"Unsafe archive entry: {entry.filename}")
            output.parent.mkdir(parents=True, exist_ok=True)
            part = output.with_suffix(output.suffix + ".part")
            with archive.open(entry) as stream, part.open("wb") as out:
                shutil.copyfileobj(stream, out)
            part.replace(output)
            outputs.append(output)
        return outputs


class ZenodoRanges:
    """Read exact byte ranges from a versioned ZIP without fetching other trials."""

    def __init__(self, url, size, budget):
        self.url, self.size, self.budget = url, size, budget
        self.position = 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Negative archive offset.")
        return self.position

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(self.size, start + size)
        length = stop - start
        if length <= 0:
            return b""
        if length > self.budget:
            raise OSError("Zenodo range request exceeds the configured budget.")
        blocks = []
        for first in range(start, stop, 2_000_000):
            last = min(first + 2_000_000, stop)
            expected = last - first
            request = Request(self.url, headers={
                "Range": f"bytes={first}-{last - 1}", "Accept-Encoding": "identity",
            })
            for attempt in range(2):
                if expected > self.budget:
                    raise OSError("Zenodo range request exceeds the configured budget.")
                self.budget -= expected
                with urlopen(request, timeout=25) as stream:
                    if stream.status != 206 or stream.headers.get("Content-Range") != f"bytes {first}-{last - 1}/{self.size}":
                        raise OSError("Zenodo did not return the requested archive byte range.")
                    block = stream.read(expected + 1)
                if len(block) == expected:
                    break
                if attempt:
                    raise OSError("Incomplete Zenodo archive range.")
            blocks.append(block)
        self.position = stop
        return b"".join(blocks)


def acquire_zenodo_members(root, archive_name, members=(), *, budget=24_000_000):
    """List entries or retrieve selected members with ZIP CRC validation."""
    root = Path(root)
    record = json.loads((root / "record.json").read_text(encoding="utf8"))
    archives = {entry["key"]: entry for entry in record["files"]}
    if str(record["id"]) != ZENODO_RECORD or archive_name not in archives:
        raise ValueError("Use the pinned Zenodo record and an exact archive filename.")
    size = archives[archive_name]["size"]
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{quote(archive_name)}/content"
    with ZipFile(ZenodoRanges(url, size, budget)) as archive:
        if not members:
            return archive.namelist()
        output = root / "selected"
        output.mkdir(exist_ok=True)
        selected = []
        for name in members:
            entry = archive.getinfo(name)
            if entry.is_dir() or entry.file_size > 64_000_000:
                raise ValueError(f"Select a single file up to 64 MB: {name}")
            # Read, decompress, and validate the member against the archive directory CRC.
            local = output / (name.replace("/", "__").replace("\\", "__"))
            if not local.is_file() or local.stat().st_size != entry.file_size or _crc32(local) != entry.CRC:
                part = local.with_suffix(local.suffix + ".part")
                part.write_bytes(archive.read(entry))
                part.replace(local)
            selected.append(local)
        return selected
