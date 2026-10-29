#!/usr/bin/env python3
"""Copy verified-owner continuous HTTP prefixes before stopping that downloader.

No network, credentials, signals, model execution, or deletion of the source files.
The operator has confirmed this SDK downloader has HF_HUB_DISABLE_XET=1.
"""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path("/data/user/ckwong627/workdir/fyp-senior-study-20261015")
DIRECTORY = ROOT / "models/public/LTX-2.3"
DOWNLOADER_PID = 3045976


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    proc = Path("/proc") / str(DOWNLOADER_PID)
    assert proc.stat().st_uid == os.getuid()
    args = (proc / "cmdline").read_bytes().split(b"\0")
    assert b"Lightricks/LTX-2.3" in args and b"download" in args
    assert args[0] == b"/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922/envs/qwen-container/bin/python"
    metadata = json.loads((ROOT / "tools/ltx_public_official_checksums.json").read_text())
    assert metadata["revision"] == "3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc"
    files = {item["file"]: item for item in metadata["files"]}
    report_path = ROOT / "tools/ltx_http_prefix_snapshot-20261015.json"
    assert not report_path.exists(), "Prior snapshot record exists; inspect before another migration"
    report = {"downloader_pid": DOWNLOADER_PID, "revision": metadata["revision"],
              "origin": "operator_confirmed_HF_HUB_DISABLE_XET_1_continuous_HTTP", "copies": []}
    up = files["ltx-2.3-spatial-upscaler-x2-1.1.safetensors"]
    up_path = DIRECTORY / up["file"]
    assert up_path.stat().st_size == up["size"]
    assert digest_file(up_path) == up["digest"]
    report["upscaler_full_sha256_verified"] = True
    print(json.dumps({"upscaler": "fully_verified"}), flush=True)
    for name in ("ltx-2.3-22b-dev.safetensors", "ltx-2.3-22b-distilled-lora-384.safetensors"):
        spec = files[name]
        candidates = []
        for fd in (proc / "fd").iterdir():
            try:
                target = os.readlink(fd)
            except FileNotFoundError:
                continue
            if (target.startswith(str(DIRECTORY / ".cache/huggingface/download") + "/")
                    and "." + spec["digest"] + "." in target and target.endswith(".incomplete")):
                candidates.append((fd, target))
        assert len(candidates) == 1, "Expected one open HTTP file for the official LFS digest"
        fd, original = candidates[0]
        part = DIRECTORY / (name + ".part")
        temporary = DIRECTORY / (name + ".part.snapshot-copying")
        assert not part.exists() and not temporary.exists()
        with fd.open("rb") as source:
            before = os.fstat(source.fileno())
            length = before.st_size
            assert 0 < length <= spec["size"]
            assert before.st_blocks * 512 + 4096 >= length, "Sparse source is not an HTTP prefix"
            assert before.st_uid == os.getuid()
            digest = hashlib.sha256()
            copied, last_log = 0, time.monotonic()
            with temporary.open("xb") as destination:
                while copied < length:
                    block = source.read(min(4 * 1024 * 1024, length - copied))
                    assert block, "Source became shorter than the captured prefix"
                    destination.write(block)
                    digest.update(block)
                    copied += len(block)
                    if time.monotonic() - last_log > 20:
                        print(json.dumps({"file": name, "status": "copying", "bytes": copied,
                                          "captured_prefix_bytes": length}), flush=True)
                        last_log = time.monotonic()
                destination.flush()
                os.fsync(destination.fileno())
            after = os.fstat(source.fileno())
            assert after.st_ino == before.st_ino and after.st_size >= length
        expected_prefix = digest.hexdigest()
        assert temporary.stat().st_size == length
        assert digest_file(temporary) == expected_prefix, "Copied-prefix SHA256 mismatch"
        # No-clobber publication; source remains an independent, unchanged inode.
        os.link(temporary, part)
        temporary.unlink()
        assert part.stat().st_nlink == 1
        record = {"file": name, "source_path": original, "source_inode": before.st_ino,
                  "source_bytes_at_capture": length, "source_bytes_after_copy": after.st_size,
                  "part_path": str(part), "copied_bytes": length,
                  "copied_prefix_sha256": expected_prefix,
                  "expected_full_bytes": spec["size"], "expected_full_sha256": spec["digest"],
                  "copy_integrity_verified": True, "full_model_integrity_verified": False}
        report["copies"].append(record)
        print(json.dumps(record), flush=True)
    report["status"] = "ready_for_verified_downloader_handover"
    with report_path.open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(json.dumps({"status": report["status"], "report": str(report_path)}), flush=True)


if __name__ == "__main__":
    main()
