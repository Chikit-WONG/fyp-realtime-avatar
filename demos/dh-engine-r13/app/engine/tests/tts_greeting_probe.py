"""Compare plain and natural Chinese delivery on an existing Omni voice."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8105")
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--text", default="你好，你现在在做什么？")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    info = json.load(urllib.request.urlopen(base + "/info", timeout=10))
    if info.get("engine") != "vllm-omni" or "voxcpm" not in str(info.get("model", "")).lower():
        parser.error("this probe requires the VoxCPM vLLM-Omni facade")
    registry = json.load(urllib.request.urlopen(base + "/speakers", timeout=10))
    speaker = next((s for s in registry.get("speakers", []) if s.get("id") == args.speaker), None)
    if speaker is None or str(speaker.get("prompt_text") or "").strip():
        parser.error("choose a known reference-only speaker; continuation voices can speak the cue")
    if args.runs < 1 or not args.text.strip():
        parser.error("runs must be positive and text must be nonempty")
    rate = int(info["sample_rate"])
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for run in range(args.runs):
        for name, text in (("plain", args.text), ("natural", "(平静自然地说话)" + args.text)):
            request = urllib.request.Request(
                base + "/tts",
                json.dumps({"text": text, "spk_id": args.speaker, "preempt": False}).encode(),
                {"Content-Type": "application/json"},
            )
            started = time.monotonic()
            with urllib.request.urlopen(request, timeout=90) as response:
                first = response.read(2)
                first_ms = (time.monotonic() - started) * 1000
                pcm = first + response.read()
            total_ms = (time.monotonic() - started) * 1000
            if not pcm or len(pcm) % 2:
                raise ValueError("expected nonempty PCM16 audio")
            path = args.output / f"{name}-{run}.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(rate)
                output.writeframes(pcm)
            row = {"variant": name, "run": run, "text": text, "file": path.name,
                   "first_pcm_ms": round(first_ms, 1), "total_ms": round(total_ms, 1),
                   "audio_sec": len(pcm) / (2 * rate)}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
