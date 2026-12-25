"""Prepare the review-only bundle or score one independent pilot return."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from runform.pose.phase4c import evaluate

ROOT = Path("data/processed/phase4d")


def prepare():
    source = Path("data/processed/phase4c/reviewer")
    template = Path("scripts/phase4c.html").read_text(encoding="utf8")
    (source / "index.html").write_text(template, encoding="utf8")
    ROOT.mkdir(exist_ok=True, parents=True)
    with ZipFile(ROOT / "pilot.zip", "w") as z:
        z.writestr("index.html", template.replace("<canvas", "<body data-pilot><canvas", 1))
        z.write("docs/phase4d_reviewer.md", "README.txt")
        for clip in "AB":
            for i in range(165, 285):
                name = f"{clip}{i}.jpg"
                z.write(source / name, name)


def score_pilot(data):
    expected = {f"{c}/{i}/{s}" for c in "AB" for i in range(180,270) for s in ("left", "right")}
    if (data["protocol"] != "4d-pilot-v1" or set(data["rows"]) != expected
            or any(not r["event"] for r in data["rows"].values())):
        raise ValueError("Expected a complete 360-decision pilot return.")
    result = evaluate(dict(data, protocol="4c-v1"))
    for clip, key in zip("AB", ("011ce0", "a0071a")):
        report = json.loads(Path(f"reports/phase4b_{key}.json").read_bytes())
        strides = [s for s in report["strides"] if 180 <= s["contact_frame"] <= 269]
        accepted = sum(not s["flags"] for s in strides)
        result[clip].update(missing_side_frames=0, candidate_strides=len(strides), accepted_strides=accepted,
                            rejected_stride_fraction=(len(strides)-accepted)/len(strides) if strides else None)
    return dict(protocol=data["protocol"], reviewer=data["reviewer"], tolerance_sec=.1, clips=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.review and args.output:
        result = score_pilot(json.loads(args.review.read_bytes()))
        with args.output.open("x", encoding="utf8") as out:
            json.dump(result, out, allow_nan=False, indent=2)
    elif args.review or args.output:
        parser.error("Supply both --review and --output")
    else:
        prepare()
