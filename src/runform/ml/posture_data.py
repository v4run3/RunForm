"""Acquire and inspect the pinned Running Posture Analysis Dataset, v1."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

from .batch import write_json
from .inference import sha256

BASE = "https://data.mendeley.com"
DATASET = "9cr3fjhrzy"
DOI = "10.17632/9cr3fjhrzy.1"
LICENSE = "CC BY 4.0"
RAW = Path("data/raw/running_posture")
PROCESSED = Path("data/processed/running_posture")
FEATURES = Path("data/features/running_posture.csv")
CURL = ["curl", "-fsSL", "--proto", "=https", "--retry", "3", "--max-time", "1200"]


def inventory():
    meta = json.loads((RAW / "dataset.json").read_bytes())
    files = json.loads((RAW / "files.json").read_bytes())
    if (meta["doi"]["id"] != DOI or meta["version"] != 1
            or meta["data_licence"]["short_name"] != LICENSE or not meta["available"]):
        raise ValueError("Check dataset identity and licence.")
    if not files or len({item["id"] for item in files}) != len(files):
        raise ValueError("Empty or duplicate inventory.")
    for item in files:
        if (str(UUID(item["id"])) != item["id"] or item["status"] != "COMPLETED"
                or item["content_details"]["content_type"] != "video/quicktime"):
            raise ValueError("Unexpected content. Repeat the eligibility audit.")
    return sorted(files, key=lambda row: row["filename"].startswith("IMG_"))


def video_path(item):
    return RAW / (item["id"] + ".mov")


def verified(item):
    path = video_path(item)
    return (path.is_file() and path.stat().st_size == item["size"]
            and sha256(path) == item["content_details"]["sha256_hash"])


def unpack():
    files = inventory()
    with ZipFile(RAW / "dataset.zip") as archive:
        names = archive.namelist()
        expected = {"Running Posture Analysis Dataset/" + i["filename"]: i for i in files}
        if set(names) != set(expected) or len(names) != len(files):
            raise ValueError("Unexpected files in download. Repeat the eligibility audit.")
        for name, item in expected.items():
            if verified(item):
                continue
            if archive.getinfo(name).file_size != item["size"]:
                raise ValueError(f"Size mismatch for {name}")
            data = archive.read(name)
            path = video_path(item)
            part = path.with_suffix(".part")
            part.write_bytes(data)
            if sha256(part) != item["content_details"]["sha256_hash"]:
                raise ValueError(f"Content mismatch for {path}")
            part.replace(path)
    print("Verified all", len(files), "recordings.")


def download():
    for name, query in [("dataset", "?version=1"), ("files", "/files?folder_id=root&version=1")]:
        url = f"{BASE}/public-api/datasets/{DATASET}{query}"
        write_json(RAW / f"{name}.json", json.loads(subprocess.check_output([*CURL, url])))
    inventory()
    path = RAW / "dataset.zip"
    if not path.exists():
        part = path.with_suffix(".zip.part")
        url = f"{BASE}/public-api/zip/{DATASET}/download/1"
        subprocess.run([*CURL, "-o", str(part), url], check=True)
        part.replace(path)
    unpack()


if __name__ == "__main__":
    download()
