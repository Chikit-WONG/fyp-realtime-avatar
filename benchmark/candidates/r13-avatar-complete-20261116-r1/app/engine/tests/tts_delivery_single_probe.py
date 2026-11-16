"""Separate single-request continuity from inline delivery control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18105")
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    existing = json.loads((args.input / "results.json").read_text())
    sample = next(r for r in existing if r["case"] == "comfort" and r["arm"] == "inline_experimental")
    text = sample["text"]
    speaker = sample["requests"][0]["spk_id"]
    lines = ["准备了这么久，没赶上确实挺可惜的。", "不过，我们还有机会。", "先歇一会儿，明天再想办法吧。"]
    assert "".join(lines) == text
    cues = ["轻声细语，语气柔和", "语气温和，带着鼓励", "日常聊天的语气，轻松自然"]
    controls = [
        ("single_plain", text),
        ("single_front_gentle", f"({cues[0]})" + text),
        ("single_front_encouraging", f"({cues[1]})" + text),
        ("single_multi_original", "".join(f"({cue}){line}" for cue, line in zip(cues, lines))),
        ("single_multi_reversed", "".join(f"({cue}){line}" for cue, line in zip(reversed(cues), lines))),
    ]
    out = args.input / "single-request-controls"
    out.mkdir(exist_ok=True)
    results = []
    for name, request_text in controls:
        payload = {"text": request_text, "spk_id": speaker, "preempt": False}
        request = urllib.request.Request(args.url + "/tts", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=90) as response:
            first = response.read(2)
            first_ms = (time.monotonic() - started) * 1000
            pcm = first + response.read()
        if not pcm or len(pcm) % 2:
            raise ValueError("expected nonempty PCM16 audio")
        path = out / f"{name}.wav"
        with wave.open(str(path), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(24000)
            target.writeframes(pcm)
        row = {"case": "comfort", "arm": name, "run": 1, "text": text,
               "file": str(path.resolve()), "requests": [payload],
               "first_pcm_ms": first_ms, "audio_sec": len(pcm) / 48000}
        results.append(row)
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
