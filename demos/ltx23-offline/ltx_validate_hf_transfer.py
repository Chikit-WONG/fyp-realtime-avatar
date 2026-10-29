#!/usr/bin/env python3
"""CPU-only anonymous API/HEAD checks; never downloads a weight payload."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    assert root == Path("/data/user/ckwong627/workdir/fyp-senior-study-20261015")
    assert Path(sys.prefix) == root / "envs/hf-transfer-conda"
    assert (Path(sys.prefix) / "conda-meta/history").is_file()
    assert sys.version_info[:3] == (3, 12, 12)
    assert os.environ["HF_HOME"] == str(root / "cache/hf-transfer-hub")
    assert not os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN")
    import huggingface_hub
    assert huggingface_hub.__version__ == "0.36.0"
    spec = importlib.util.spec_from_file_location("hf_resumable_download", root / "tools/hf_resumable_download.py")
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    report = {"status": "started", "prefix": sys.prefix, "python": sys.version.split()[0],
              "huggingface_hub": huggingface_hub.__version__, "anonymous": True,
              "weight_payload_downloaded": False, "gpu_used": False}
    started = time.monotonic()
    def timeout(_signum, _frame):
        raise TimeoutError("metadata_wall_deadline")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(40)
    try:
        metadata = helper.OfficialMetadata("ltx", False)
        files = metadata.describe(helper.REPOS["ltx"]["files"])
        public = {"repo": helper.REPOS["ltx"]["repo"], "revision": helper.REPOS["ltx"]["revision"],
                  "source": "Official Hugging Face anonymous model_info(files_metadata=True)",
                  "files": [file.public() for file in files]}
        (root / "tools/ltx_public_official_checksums.json").write_text(json.dumps(public, indent=2) + "\n")
        # Exercise the exact SDK HEAD signature used by the transfer helper.
        # Do not log the signed location or call transfer_segment/download_file.
        location = metadata.resolve(files[-1])
        report.update(status="passed", helper_describe=True, helper_resolve=True,
                      resolved_host=urlsplit(location.url).hostname, files=public["files"])
    except Exception as error:
        report.update(status="failed", error=helper.safe_error(error))
    finally:
        signal.alarm(0)
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (root / "tools/ltx_hf_transfer_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
