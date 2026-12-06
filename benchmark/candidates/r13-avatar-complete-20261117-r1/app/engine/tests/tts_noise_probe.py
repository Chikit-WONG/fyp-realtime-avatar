"""Replay actual fragment requests and isolate delivery cues for noise audits."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = args.root / "tts-noise-probe"
    out.mkdir(exist_ok=True)
    cases = json.loads((args.root / "tts-delivery-0.23.1/results.json").read_text())
    actual = next(r for r in cases if r["arm"] == "commas_inherited")
    phrase = "先歇一会儿，明天再想办法吧。"
    payloads = [(f"actual-seg{i + 1}", request) for i, request in enumerate(actual["requests"])]
    for name, cue in (("plain", ""), ("natural", "日常聊天的语气，轻松自然"),
                      ("gentle", "轻声细语，语气柔和"), ("encouraging", "语气温和，带着鼓励")):
        payloads.append((f"same-text-{name}", {"text": f"({cue}){phrase}" if cue else phrase,
                        "spk_id": "delivery_lab", "preempt": False}))
    for i in range(2):
        payloads.append((f"same-text-gentle-repeat{i + 1}", {
            "text": "(轻声细语，语气柔和)" + phrase, "spk_id": "delivery_lab", "preempt": False}))
    rows, joined = [], bytearray()
    for name, payload in payloads:
        request = urllib.request.Request(args.url + "/tts", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=120) as response:
            head = response.read(2)
            first_ms = (time.monotonic() - start) * 1000
            pcm = head + response.read()
        elapsed = (time.monotonic() - start) * 1000
        if not pcm or len(pcm) % 2:
            raise ValueError("expected nonempty PCM16")
        path = out / f"{args.label}-{name}.wav"
        with wave.open(str(path), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(24000)
            target.writeframes(pcm)
        if name.startswith("actual-"):
            joined.extend(pcm)
        row = {"label": args.label, "case": name, "file": str(path.resolve()), "request": payload,
               "first_pcm_ms": first_ms, "elapsed_ms": elapsed, "audio_sec": len(pcm) / 48000,
               "sha256_pcm": hashlib.sha256(pcm).hexdigest()}
        rows.append(row)
        (out / f"{args.label}-results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    with wave.open(str(out / f"{args.label}-actual-joined.wav"), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(24000)
        target.writeframes(joined)


if __name__ == "__main__":
    main()
