"""Public Google Drive folder acquisition. No credentials or external code execution."""
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError

ROOT = Path("data/raw/gait_author")
FOLDERS = ["18AfEIRwG_wfpa8DFj7NodUCNTXnVDMTt","1xeJqwD9slQdIoWy9-58wOK8N70FeTYTi",
           "14v-HAVJC-rhjrZ2B78b-oOJ5dKs3Groi","1zx57YMXBpGsvp0ai0e2fvAvM8imnY3xM",
           "1ISi7EH5CgHymR4EHcxlMWrZvrsmmZaRm"]


def get(url, target):
    if target.is_file():
        return target.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
                if response.headers.get("Content-Length") and len(data)!=int(response.headers["Content-Length"]):
                    raise OSError("truncated")
            if target.suffix == ".csv" and not data.startswith(b"left_shoulder_x,"):
                raise ValueError("unexpected response")
            temp = target.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(target)
            return data
        except HTTPError as e:
            if e.code not in (429,500,502,503,504) or attempt==2:
                raise
            time.sleep(min(90,int(e.headers.get("Retry-After",10))))
        except OSError:
            if attempt==2:
                raise
            time.sleep(2**attempt)


def download(row):
    try:
        get("https://drive.usercontent.google.com/download?id="+row["id"]+"&export=download",
            ROOT/row["path"])
        return ""
    except Exception as exc:
        return str(exc)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for stage,folder in enumerate(FOLDERS,1):
        (ROOT/str(stage)).mkdir(exist_ok=True)
        page=get("https://drive.google.com/embeddedfolderview?id="+folder,ROOT/f"index{stage}.html").decode()
        items=re.findall(r'href="https://drive.google.com/file/d/([\w-]+)/[^"]*".*?class="flip-entry-title">([^<]+)</div>',page,re.S)
        if len(items)!=page.count('.csv') or not items:
            raise ValueError((stage,len(items),page.count('.csv')))
        print(stage,len(items),flush=True)
        for key,name in items:
            rows.append(dict(stage=stage,id=key,name=html.unescape(name),path=f"{stage}/{key}.csv"))
    (ROOT/"drive.json").write_text(json.dumps(rows,indent=1))
    errors=[]
    with ThreadPoolExecutor(6) as pool:
        for i,(row,error) in enumerate(zip(rows,pool.map(download,rows)),1):
            if error:
                errors.append((row["path"],error))
            if i%100==0:
                print(i,len(errors),flush=True)
    (ROOT/"errors.json").write_text(json.dumps(errors))
    print(len(rows),len(errors),errors[:2])


if __name__=="__main__":
    main()
