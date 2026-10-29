#!/usr/bin/env python3
"""Download only recorded public wheel URLs; resumable, hashed, at most 3 workers.

No credentials are read. urllib uses the explicitly supplied HTTP(S)_PROXY environment.
Failures print package/file names and error type only, never URLs or HTTP response bodies.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SEGMENT_BYTES = 4 * 1024 * 1024
REQUEST_SECONDS = 60
SOCKET_SECONDS = 10


def remaining_timeout(response, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("request_wall_deadline")
    # urllib's CPython HTTPResponse exposes its active socket here. Keep each
    # blocking read within the remaining whole-request budget, even if it trickles.
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    if sock is not None:
        sock.settimeout(min(SOCKET_SECONDS, remaining))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(item, directory, segment_bytes=None):
    segment_bytes = segment_bytes or SEGMENT_BYTES
    name = item["filename"]
    url = urllib.parse.urlsplit(item["url"])
    expected = item["hash"].removeprefix("sha256:")
    if (Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".whl")
            or not re.fullmatch("[a-f0-9]{64}", expected) or url.scheme != "https"
            or url.hostname not in {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
            or url.username or url.password):
        return {"file": name, "status": "failed", "error": "invalid_manifest_record"}
    target = directory / name
    partial = directory / (name + ".part")
    if target.is_symlink() or partial.is_symlink():
        return {"file": name, "status": "failed", "error": "symlink_target"}
    if target.exists():
        if sha256(target) == expected:
            return {"file": name, "status": "verified_existing", "bytes": target.stat().st_size}
        return {"file": name, "status": "failed", "error": "existing_file_hash_mismatch"}
    total = item.get("size")
    if partial.exists() and sha256(partial) == expected:
        os.replace(partial, target)
        return {"file": name, "status": "verified_partial", "bytes": target.stat().st_size}
    error_name, failures, request_number = "unknown", 0, 0
    while failures < 3:
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if total and offset >= total:
                # A complete/oversize partial with the wrong hash cannot be resumed.
                with partial.open("wb"):
                    pass
                offset = 0
            end = offset + segment_bytes - 1
            if total:
                end = min(end, total - 1)
            headers = {"User-Agent": "LTX-public-wheel-stager/1.1", "Range": f"bytes={offset}-{end}"}
            request = urllib.request.Request(item["url"], headers=headers)
            deadline = time.monotonic() + REQUEST_SECONDS
            request_number += 1
            with urllib.request.urlopen(request, timeout=SOCKET_SECONDS) as response:
                status = response.status
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match:
                        raise ValueError("invalid_range_response")
                    first, last, observed_total = map(int, match.groups())
                    if first != offset or not first <= last <= end or last >= observed_total:
                        raise ValueError("invalid_range_response")
                    if total is not None and total != observed_total:
                        raise ValueError("range_total_changed")
                    total = observed_total
                    response_bytes = last - first + 1
                    mode = "ab" if offset else "wb"
                elif status == 200:
                    header_size = response.headers.get("Content-Length")
                    response_bytes = int(header_size) if header_size else total
                    if response_bytes and response_bytes > segment_bytes:
                        # A server ignoring Range for a large file cannot safely resume
                        # a bounded transfer. Preserve the previous partial unchanged.
                        raise ValueError("range_unsupported_for_large_file")
                    if header_size:
                        if total is not None and total != response_bytes:
                            raise ValueError("response_size_changed")
                        total = response_bytes
                    mode = "wb"  # Small complete response: restart instead of appending.
                else:
                    raise ValueError("unexpected_http_status")
                written = offset if mode == "ab" else 0
                started = last_progress = time.monotonic()
                initial = written
                print(json.dumps({"file": name, "status": "downloading", "bytes": written,
                                  "request": request_number, "http_status": status,
                                  "range_end": end, "total_bytes": total}), flush=True)
                # read1 performs at most one buffered read: a trickling long response
                # must not wait for an entire 4 MiB block before visible progress.
                read_chunk = getattr(response, "read1", response.read)
                with partial.open(mode) as output:
                    received = 0
                    while response_bytes is None or received < response_bytes:
                        remaining_timeout(response, deadline)
                        size = min(256 * 1024, response_bytes - received) if response_bytes else 256 * 1024
                        chunk = read_chunk(size)
                        if not chunk:
                            if response_bytes is not None and received != response_bytes:
                                raise EOFError("incomplete_range_response")
                            break
                        output.write(chunk)
                        written += len(chunk)
                        received += len(chunk)
                        now = time.monotonic()
                        if now - last_progress >= 30:
                            output.flush()
                            print(json.dumps({"file": name, "status": "progress", "bytes": written,
                                              "request": request_number,
                                              "bytes_per_second": round((written - initial) / (now - started))}), flush=True)
                            last_progress = now
                        if now >= deadline:
                            raise TimeoutError("request_wall_deadline")
                        if received > segment_bytes:
                            raise ValueError("unbounded_response")
            if total is not None and partial.stat().st_size < total:
                failures = 0  # Normal bounded-range EOF is progress, not a failed attempt.
                continue
            if sha256(partial) == expected:
                os.replace(partial, target)
                return {"file": name, "status": "downloaded_verified", "bytes": target.stat().st_size}
            raise ValueError("download_hash_mismatch")
        except urllib.error.HTTPError as error:
            error_name = f"HTTP_{error.code}"
            if error.code == 416 and partial.exists():
                # Unknown-size wrong/incomplete partial needs a clean retry.
                with partial.open("wb"):
                    pass
        except Exception as error:
            error_name = type(error).__name__
        failures += 1
        print(json.dumps({"file": name, "status": "retry" if failures < 3 else "failed_request",
                          "request": request_number, "error": error_name,
                          "bytes": partial.stat().st_size if partial.exists() else 0}), flush=True)
        if failures < 3:
            time.sleep(2 ** (failures - 1))
    return {"file": name, "status": "failed", "error": error_name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--segment-mib", type=int, default=4, choices=(1, 4, 16, 32),
                        help="Maximum bytes per HTTP Range; smaller ranges bound slow connections.")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "tools/ltx_wheels.json").read_text(encoding="utf-8"))
    directory = root / "cache/ltx-wheels"
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.resolve().is_relative_to(root):
        raise ValueError("Wheel directory escapes experiment root")
    filenames = [item["filename"] for item in manifest["wheels"]]
    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames in wheel manifest")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(fetch, item, directory, args.segment_mib * 1024 * 1024) for item in manifest["wheels"]]
        for task in concurrent.futures.as_completed(pending):
            result = task.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    report = root / "tools/ltx_wheels_download_report.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if any(r["status"] == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
