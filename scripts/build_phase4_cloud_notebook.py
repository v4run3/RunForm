"""Package the local acquisition modules into a standalone Colab notebook."""
import base64
import json
from pathlib import Path

cells = []


def section(title, code):
    cells.append(dict(cell_type="markdown", metadata={}, source=[title]))
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(True)))


payload = {p.name: base64.b64encode(p.read_bytes()).decode() for p in
           [Path("src/runform/ml")/n for n in ("cloud_access.py","cloud_paired.py","paired_reference.py")]}

section("# 1. Install dependencies\nCPU runtime. Embedded Phase 4 modules use the public v3.0 baseline. A fresh Colab run has not been executed here.", """
import sys, subprocess, pathlib, json, base64, os, importlib.util
IN_COLAB = importlib.util.find_spec("google.colab") is not None
if IN_COLAB:
    subprocess.run([sys.executable,"-m","pip","install","ezc3d==1.6.0","mediapipe==1.0.1","pandas","scipy","requests"],check=True)
    repo=pathlib.Path("/content/RunForm")
    if not repo.exists():
        subprocess.run(["git","clone","--depth","1","--branch","v3.0","https://github.com/v4run3/RunForm.git",str(repo)],check=True)
    os.chdir(repo)
""" + "\nPAYLOAD = " + repr(payload) + """
if IN_COLAB:
    for name, contents in PAYLOAD.items():
        pathlib.Path("src/runform/ml",name).write_bytes(base64.b64decode(contents))
sys.path.insert(0,str(pathlib.Path("src").resolve()))
from runform.ml.cloud_access import Graph, local_inventory, matches
from runform.ml.cloud_paired import run
import pandas as pd
""")
section("## 2. Configure cloud storage", """
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
OUTPUT = pathlib.Path("/content/drive/MyDrive/RunForm/phase4/paired") if IN_COLAB else pathlib.Path("data/processed/phase4/paired")
# Supply bulk ZIPs, folders or already downloaded files.
LOCAL_ROOTS = []
ACCESS = "local"   # local or graph
DRY_RUN = True     # Change to False to run the pilot after reviewing volume.
CONFIGS = {}       # Key P01_RUN_01_A1, value a documented calibration/time mapping.
""")
section("## 3. Configure authorized dataset access\nGraph uses an authorized drive and folder item ID. Keep the token in Colab Secrets. Bulk ZIP paths require no API credentials.", """
GRAPH_DRIVE_ID = ""
GRAPH_FOLDER_ID = ""
graph = None
if ACCESS == "graph":
    token = None
    if IN_COLAB:
        from google.colab import userdata
        token = userdata.get("RUNFORM_GRAPH_TOKEN")
    graph=Graph(GRAPH_DRIVE_ID,GRAPH_FOLDER_ID,token)
    del token
""")
section("## 4. Build file inventory\nActual names and sizes are listed. Potential calibration and synchronization files require content review.", """
inventory = graph.inventory() if graph else local_inventory(LOCAL_ROOTS)
table = pd.DataFrame(inventory)
display(table.drop(columns=["source","item"],errors="ignore"))
if len(table):
    display(table[table.name.str.contains("calib|intrinsic|extrinsic|sync|trigger|readme|manual",case=False,regex=True)].drop(columns=["source","item"],errors="ignore"))
""")
section("## 5. Match running trials", """
pairs=matches(inventory)
OUTPUT.mkdir(parents=True,exist_ok=True)
public=pd.DataFrame([{k:v for k,v in p.items() if k not in ("video","reference")} for p in pairs])
public.to_csv(OUTPUT/"candidate_manifest.csv",index=False)
display(public)
""")
section("## 6. Run single-pair pilot\nThe default selects P01 RUN_01 camera A1 and 20 uniformly spaced frames.", """
outcomes=run(pairs,OUTPUT,configs=CONFIGS,graph=graph,mode="pilot",dry_run=DRY_RUN,samples=20)
display(pd.DataFrame(outcomes))
""")
section("## 7. Inspect synchronization and calibration\nPopulate CONFIGS only from verified source documentation. C3D event times alone do not establish video alignment.", """
pilot=OUTPUT/"P01_RUN_01_A1"
if (pilot/"inspection.json").exists():
    inspection=json.loads((pilot/"inspection.json").read_bytes())
    print(inspection["video"])
    print("Optical rate",inspection["optical"]["rate_hz"],"frames",inspection["optical"]["frames"])
    print("Label blocks",inspection["optical"]["label_blocks"])
    print("Alignment verified",inspection["alignment_valid"])
# Configuration fields are documented in reports/phase4_cloud_acquisition.md.
""")
section("## 8. Display validation results", """
if (pilot/"summary.csv").exists():
    display(pd.read_csv(pilot/"summary.csv"))
""")
section("## 9. Run optional small batch\nRequires a completed aligned pilot and documented configuration for every selected pair.", """
RUN_SMALL = False
PARTICIPANT_LIMIT = 2
TRIAL_LIMIT = 2
if RUN_SMALL:
    display(pd.DataFrame(run(pairs,OUTPUT,configs=CONFIGS,graph=graph,mode="small",
        participant_limit=PARTICIPANT_LIMIT,trial_limit=TRIAL_LIMIT,dry_run=DRY_RUN)))
""")
section("## 10. Run optional full batch", """
RUN_FULL = False
if RUN_FULL:
    display(pd.DataFrame(run(pairs,OUTPUT,configs=CONFIGS,graph=graph,mode="full",enable_full=True,dry_run=DRY_RUN)))
""")
section("## 11. Export training-ready data if valid\nAssign participants to partitions before fitting. Unknown assignments remain unassigned.", """
from runform.ml.cloud_paired import saved
PARTITIONS = {} # e.g. participant ID -> train, calibration or test, after protocol review
tables=[]
for marker in OUTPUT.glob("*/complete.json"):
    state=json.loads(marker.read_bytes())
    if saved(marker.parent,state["signature"]):
        frame=pd.read_csv(marker.parent/"measurements.csv")
        tables.append(frame[frame.measurement_valid & frame.alignment_valid & frame.reference_valid])
if tables:
    data=pd.concat(tables,ignore_index=True)
    data["partition"]=data.participant_id.map(PARTITIONS).fillna("unassigned")
    data.to_csv(OUTPUT/"valid_reference_pairs.csv",index=False)
    print("Valid independent rows",len(data),"unassigned",int((data.partition=="unassigned").sum()))
else:
    print("No verified output tables yet")
""")
notebook=dict(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
              nbformat=4,nbformat_minor=4)
Path("notebooks/Phase4A_Cloud_Paired_Validation.ipynb").write_text(json.dumps(notebook,indent=1)+"\n",encoding="utf8")
