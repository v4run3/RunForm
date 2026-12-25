"""Bundle the pilot for private Colab use, without any local reviewer files."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.phase4f import PILOT

if __name__ == "__main__":
    out = Path("data/processed/phase4f/phase4f_colab.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for p in sorted(Path("src/runform").rglob("*.py")):
            z.write(p)
        for name in ("scripts/phase4f.py","data/models/pose_landmarker_lite.task",
                     "reports/phase4e_video_results.csv"):
            z.write(name)
        for rid in PILOT:
            z.write(f"data/raw/running_posture/{rid}.mov")
        z.writestr("ATTRIBUTION.txt", "Two renamed original videos from Ian Chester Tabumpama, Running Posture Analysis Dataset v1, https://doi.org/10.17632/9cr3fjhrzy.1 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . MediaPipe pose landmarker lite from Google. Private research runtime.")
    print(out, out.stat().st_size)
