"""Fetch only the hand subset of VBench-2.0's human-anomaly dataset.

    python3 -m engine.tests.action_lab.fetch_anomaly_data --out /data/.../anomaly-data

The published archive is 2.3 GB (11 GB uncompressed) and the box this lab runs on
has ~24 GB free on a shared root, so downloading it whole was not on.  The zip is
range-addressable and stores every crop as its own entry, so the central
directory can be read with one small range request and only the entries that
matter (``hand_train.jsonl``, ``hand_test.jsonl`` and the images they name) can
be pulled one by one.

The point of the data is a *hand realism* scorer trained on real vs generated
crops - an independent check on "does this hand look drawn", which the lab has so
far only had from human eyes and from a sharpness proxy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
import urllib.request
import zlib
from pathlib import Path

BASE = (
    "https://huggingface.co/datasets/Vchitect/VBench-2.0_human_anomaly/resolve/main/"
)
# The archive is *split*: zip -s wrote opensource.z01/.z02 as the first 4 GiB each
# and opensource.zip as the tail that carries the central directory.  The offsets
# in that directory are relative to the concatenated stream, so a byte range has to
# be mapped onto the right segment (and split again if it straddles one).
SEGMENTS: tuple[tuple[str, int], ...] = (
    ("opensource.z01", 4294967296),
    ("opensource.z02", 4294967296),
    ("opensource.zip", 2319717137),
)
CD_CHUNK = 400_000


def _fetch(name: str, start: int, end: int, *, tries: int = 4) -> bytes:
    last: Exception | None = None
    for _ in range(tries):
        try:
            request = urllib.request.Request(
                BASE + name, headers={"Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
    raise RuntimeError(f"{name} range {start}-{end} failed: {last}")


def _range(start: int, end: int) -> bytes:
    """Read a global byte range across the split segments."""
    out = b""
    base = 0
    for name, size in SEGMENTS:
        if end < base or start >= base + size:
            base += size
            continue
        local_start = max(0, start - base)
        local_end = min(size, end - base + 1) - 1
        if local_end >= local_start:
            out += _fetch(name, local_start, local_end)
        base += size
    return out


def central_directory() -> dict[str, tuple[int, int, int]]:
    """name -> (global local-header offset, compressed size, method).

    The end-of-central-directory record lives in the *tail* segment, and its own
    ``cd_offset`` is relative to that segment, so those two reads stay inside
    ``opensource.zip`` while the entry offsets are global.
    """
    tail_name, tail_size = SEGMENTS[-1]
    tail = _fetch(tail_name, max(0, tail_size - CD_CHUNK), tail_size - 1)
    end = tail.rfind(b"PK\x06\x06")          # zip64 EOCD: more than 65535 entries
    if end >= 0:
        _, _, _, _, _, _, _, cd_size, cd_offset = struct.unpack_from("<QHHIIQQQQ", tail, end + 4)
    else:
        end = tail.rfind(b"PK\x05\x06")
        if end < 0:
            raise RuntimeError("no end-of-central-directory record")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack_from("<IHHHHIIH", tail, end)
    directory = _fetch(tail_name, cd_offset, cd_offset + cd_size - 1)
    entries: dict[str, tuple[int, int, int]] = {}
    position = 0
    while position < len(directory) - 4 and directory[position : position + 4] == b"PK\x01\x02":
        (_, _, _, method, _, _, _, csize, usize, nlen, elen, clen, _, _, _, lho) = (
            struct.unpack_from("<HHHHHHIIIHHHHHII", directory, position + 4)
        )
        name = directory[position + 46 : position + 46 + nlen].decode("utf-8", "replace")
        if not name.endswith("/"):
            entries[name] = (lho, csize, method)
        position += 46 + nlen + elen + clen
    return entries


def entry_bytes(local_header: int, csize: int, method: int) -> bytes:
    header = _range(local_header, local_header + 29)
    nlen, elen = struct.unpack_from("<HH", header, 26)
    start = local_header + 30 + nlen + elen
    data = _range(start, start + csize - 1)
    return zlib.decompress(data, -15) if method == 8 else data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", default="hand")
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    entries = central_directory()
    print(f"archive lists {len(entries)} entries")

    labels: dict[str, list] = {}
    for split in ("train", "test"):
        name = f"opensource/dataset/{args.kind}_{split}.jsonl"
        if name not in entries:
            print("missing", name)
            continue
        raw = entry_bytes(*entries[name])
        (out / f"{args.kind}_{split}.jsonl").write_bytes(raw)
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        labels[split] = rows
        print(f"{split}: {len(rows)} rows")

    wanted: list[tuple[str, str]] = []
    for split, rows in labels.items():
        for row in rows:
            filename = str(row[0])
            entry = f"opensource/dataset/all_images/{filename}"
            if entry in entries:
                wanted.append((entry, filename))
    if args.limit:
        wanted = wanted[: args.limit]
    total_bytes = sum(entries[name][1] for name, _ in wanted)
    print(f"need {len(wanted)} images, {round(total_bytes/1e6,1)} MB compressed")

    def fetch(item: tuple[str, str]) -> str:
        entry, filename = item
        target = out / "images" / filename
        if target.exists() and target.stat().st_size:
            return "cached"
        target.write_bytes(entry_bytes(*entries[entry]))
        return "fetched"

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch, wanted))
    print(f"images: {results.count('fetched')} fetched, {results.count('cached')} cached")

    manifest = []
    for split, rows in labels.items():
        for row in rows:
            filename = str(row[0])
            if (out / "images" / filename).exists():
                manifest.append({"split": split, "file": filename,
                                 "label": int(row[1]), "score": float(row[2])})
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    positives = sum(1 for item in manifest if item["label"] == 1)
    print(f"manifest: {len(manifest)} crops, {positives} labelled abnormal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
