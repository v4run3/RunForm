"""Run live local services with temporary accounts and an actual Chrome upload."""

import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from runform.ml.phase3_baseline import ARTIFACT, PIN


def main():
    for port in (8000, 5173):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    servers = []
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, RUNFORM_MOTION_MODEL=str(ARTIFACT), RUNFORM_MOTION_SHA256=PIN,
                   RUNFORM_CHECK_DIR=temp)
        try:
            servers.append(subprocess.Popen([sys.executable, "-c", """
import os, uvicorn
from pathlib import Path
from runform import api
folder=Path(os.environ["RUNFORM_CHECK_DIR"])
api.DB_PATH=folder/"test.db"
api.SECRET_PATH=folder/"secret"
api.MEDIA_DIR=folder/"media"
api.POSE_MEDIA_DIR=folder/"pose"
api.init_db()
uvicorn.run(api.app,host="127.0.0.1",port=8000,log_level="warning")
"""], env=env, creationflags=flags))
            servers.append(subprocess.Popen(["node", "node_modules/vite/bin/vite.js", "--host",
                                             "127.0.0.1", "--configLoader", "native"], cwd=Path("frontend"),
                                            creationflags=flags))
            for port in (8000, 5173):
                for _ in range(120):
                    if any(p.poll() is not None for p in servers):
                        raise RuntimeError("Test server stopped during startup.")
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=.5):
                            break
                    except OSError:
                        time.sleep(.5)
                else:
                    raise TimeoutError(port)
            result = subprocess.run(["node", "scripts/check_phase3_browser.mjs"], capture_output=True,
                                    text=True, creationflags=flags)
            print(result.stdout, result.stderr)
            result.check_returncode()
        finally:
            for server in servers:
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=20)


if __name__ == "__main__":
    main()
