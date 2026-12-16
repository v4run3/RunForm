"""Decode all v1 video streams and retain the container inspection log locally."""

import re
import subprocess

import imageio_ffmpeg

from .batch import write_json
from .posture_data import PROCESSED, inventory, verified, video_path


def verify():
    results = []
    for item in inventory():
        if not verified(item):
            raise ValueError(f"Unverified file {item['id']}")
        # Include every stream in the input inventory. Only decode the video for analysis.
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostats",
                   "-xerror", "-threads", "2", "-i", str(video_path(item)),
                   "-map", "0:v:0", "-an", "-f", "null", "-"]
        log = subprocess.run(command, capture_output=True, check=True).stderr.decode("utf8")
        header, _, tail = log.partition("Stream mapping:")
        streams = re.findall(r"Stream #.*?: (\w+):", header)
        frames = int(re.search(r"frame=\s*(\d+)", tail)[1])
        if streams not in (["Video"], ["Video", "Audio"]) or frames != 870:
            raise ValueError(f"Unexpected streams or length for {item['id']}. Recheck eligibility.")
        results.append({"recording_id": item["id"], "streams": streams, "frames": frames,
                        "header": header})
        print(item["id"], streams, frames, flush=True)
    write_json(PROCESSED / "media_audit.json", results)


if __name__ == "__main__":
    verify()
