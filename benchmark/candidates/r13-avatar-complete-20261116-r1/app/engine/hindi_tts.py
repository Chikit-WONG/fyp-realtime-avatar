"""Run the upstream Hindi service against read-only local model weights."""
import os
import runpy
import sys
import subprocess
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/data/models/hindi-hf")
subprocess.run([sys.executable, "/app/engine/check_models.py", "hindi"], check=True)
# This CPU service does not alter the platform's GPU allocation.
sys.argv = ["kokoro_server.py", "--host", "127.0.0.1", "--port", "8004", "--device", "cpu"]
runpy.run_path(str(Path("/app/scripts/kokoro_server.py")), run_name="__main__")
