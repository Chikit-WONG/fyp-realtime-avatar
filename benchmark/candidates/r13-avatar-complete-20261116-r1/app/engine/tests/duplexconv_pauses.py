"""Measure source-channel pauses with the production 80 ms Silero VAD adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from server.turn.vad import SileroVAD


def speech_spans(probabilities, threshold=0.5):
    spans = []
    start = None
    for i, probability in enumerate([*probabilities, 0.0]):
        if probability >= threshold and start is None:
            start = i
        elif probability < threshold and start is not None:
            if i - start >= 2:
                spans.append((start * 80, i * 80))
            start = None
    return spans


def analyze(root: Path):
    from scipy.signal import resample_poly
    manifest = json.loads((root / "manifest.json").read_text())
    recordings = []
    for entry in manifest["files"]:
        path = root / entry["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Audio checksum mismatch: {path}")
        annotation_path = path.with_suffix(".json")
        if hashlib.sha256(annotation_path.read_bytes()).hexdigest() != entry["annotation_sha256"]:
            raise ValueError(f"Annotation checksum mismatch: {annotation_path}")
        annotation = json.loads(annotation_path.read_text())
        with wave.open(str(path)) as source:
            if source.getsampwidth() != 2:
                raise ValueError("Expected signed 16-bit PCM")
            rate, channels = source.getframerate(), source.getnchannels()
            samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, channels)
        if rate != annotation["fs"] or channels != annotation["nTrack"]:
            raise ValueError(f"Metadata mismatch: {path}")
        tracks = []
        for channel in range(channels):
            # Preserve channel isolation, timing and gain; never concatenate speakers.
            audio = resample_poly(samples[:, channel].astype(np.float32), 16000, rate)
            audio = np.clip(np.rint(audio), -32768, 32767).astype(np.int16)
            vad = SileroVAD(onnx=True)
            probabilities = []
            for offset in range(0, len(audio), 1280):
                frame = audio[offset:offset + 1280]
                probabilities.append(vad(np.pad(frame, (0, 1280 - len(frame)))))
            spans = speech_spans(probabilities)
            pauses = []
            for left, right in zip(spans, spans[1:]):
                for utterance_index, utterance in enumerate(annotation["asr"][channel]):
                    if (utterance.get("LID") == "cn"
                            and utterance.get("state") in ("<|complete|>", "<|incomplete|>")
                            and max((event.get("Music", 0.0) for event in utterance.get("AED_dasheng", [])), default=0.0) < 0.35
                            and not utterance.get("privacyFlag", False)
                            and utterance.get("speaker", {}).get("numSpeakers") == 1
                            and not utterance.get("speaker", {}).get("multiSpeaker", False)
                            and utterance["startInMs"] <= left[0]
                            and right[1] <= utterance["endInMs"]):
                        pauses.append({"start_ms": left[1], "end_ms": right[0],
                                       "duration_ms": right[0] - left[1],
                                       "utterance_index": utterance_index,
                                       "state": utterance.get("state", "")})
                        break
            tracks.append({"channel": channel, "vad_probabilities_80ms": probabilities,
                           "speech_spans_ms": spans, "within_utterance_pauses": pauses})
        for track in tracks:
            for pause in track["within_utterance_pauses"]:
                pause["other_channel_speech_ms"] = sum(
                    max(0, min(pause["end_ms"], end) - max(pause["start_ms"], start))
                    for other in tracks if other["channel"] != track["channel"]
                    for start, end in other["speech_spans_ms"])
        recordings.append({"name": path.name, "split": entry["split"], "tracks": tracks})
        print(f"Analyzed {path.name}: {sum(len(x['within_utterance_pauses']) for x in tracks)} internal pauses", flush=True)
    summary = {}
    for split in ("calibration", "validation"):
        pauses = [p["duration_ms"] for r in recordings if r["split"] == split
                  for t in r["tracks"] for p in t["within_utterance_pauses"]]
        summary[split] = {"internal_pause_count": len(pauses),
                          "percentiles_ms": dict(zip(("p50", "p90", "p95", "max"),
                                                     np.percentile(pauses, [50, 90, 95, 100]).tolist())) if pauses else {},
                          "solo_pause_count": sum(p["other_channel_speech_ms"] == 0 for r in recordings if r["split"] == split for t in r["tracks"] for p in t["within_utterance_pauses"]),
                          "fixed_floor_reached_inside_utterance": {
                              str(floor): sum(p >= floor for p in pauses)
                              for floor in (300, 480, 640, 800, 1000, 1200, 1400, 1500)}}
    return {"frame_ms": 80, "vad_threshold": 0.5,
            "warning": "Offline pause exposure counts are not measured session commits. Machine annotations may be incorrect; inspect cases before tuning.",
            "summary": summary, "recordings": recordings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "fixtures" / "duplexconv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
