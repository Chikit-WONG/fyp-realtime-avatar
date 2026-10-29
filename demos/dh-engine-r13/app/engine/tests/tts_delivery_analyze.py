"""Audit saved TTS comparisons with independent ASR and waveform measurements.

No reference text is supplied to the recognizer. CER is an ASR-based check,
not a human transcript or a perceptual naturalness score.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import librosa
import numpy as np
import soundfile as sf


def normalize(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def edits(reference, hypothesis):
    a, b = normalize(reference), normalize(hypothesis)
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1,
                             rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, changes = len(a), len(b), []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                changes.append({"type": "substitute", "expected": a[i - 1], "asr": b[j - 1]})
            i, j = i - 1, j - 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            changes.append({"type": "delete", "expected": a[i - 1]})
            i -= 1
        else:
            changes.append({"type": "insert", "asr": b[j - 1]})
            j -= 1
    return {"cer": rows[-1][-1] / max(1, len(a)), "edit_count": rows[-1][-1],
            "reference_chars": len(a), "changes": list(reversed(changes))}


def waveform(path):
    samples, sr = sf.read(path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    samples = librosa.resample(samples, orig_sr=sr, target_sr=16000)
    sr, hop, frame = 16000, 160, 320
    rms = librosa.feature.rms(y=samples, frame_length=frame, hop_length=hop)[0]
    threshold = max(10 ** (-45 / 20), float(rms.max()) * .06)
    active = rms >= threshold
    edges = np.flatnonzero(np.diff(np.r_[True, active, True]))
    quiet = [(int(lo), int(hi)) for lo, hi in zip(edges[::2], edges[1::2])]
    internal = [(lo * .01, hi * .01) for lo, hi in quiet
                if lo > 0 and hi < len(active) and (hi - lo) * .01 >= .15]
    voiced = np.flatnonzero(active)
    leading = float(voiced[0] * .01) if len(voiced) else len(samples) / sr
    trailing = float((len(active) - 1 - voiced[-1]) * .01) if len(voiced) else 0
    pitch, flag, _ = librosa.pyin(samples, fmin=65, fmax=600, sr=sr,
                                frame_length=1024, hop_length=320)
    f0 = pitch[flag & np.isfinite(pitch)]
    return {"duration_sec": len(samples) / sr,
            "rms_dbfs": float(20 * np.log10(max(1e-10, np.sqrt(np.mean(samples ** 2))))),
            "peak_dbfs": float(20 * np.log10(max(1e-10, np.max(np.abs(samples))))),
            "clipping_fraction": float(np.mean(np.abs(samples) >= .999)),
            "leading_quiet_sec": leading, "trailing_quiet_sec": trailing,
            "quiet_threshold_dbfs": float(20 * np.log10(threshold)),
            "internal_quiet_intervals": internal,
            "longest_internal_quiet_sec": max((hi - lo for lo, hi in internal), default=0),
            "pitch_median_hz": float(np.median(f0)) if len(f0) else None,
            "pitch_iqr_semitones": float(12 * np.log2(np.percentile(f0, 75) / np.percentile(f0, 25))) if len(f0) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    output = args.input / "audio-audit"
    output.mkdir(exist_ok=True)
    rows = json.loads((args.input / "results.json").read_text())
    rows += [{**r, "arm": "real_llm", "run": 1} for r in json.loads((args.input / "real-llm-results.json").read_text())]
    extra = args.input / "single-request-controls/results.json"
    if extra.is_file():
        rows += json.loads(extra.read_text())
    for name in ("plain", "natural", "excited"):
        rows.append({"case": "short_phrase", "arm": name, "run": 1, "text": "太棒了！",
                     "file": str(args.input / "short-phrase-probe" / f"{name}.wav")})
    groups = defaultdict(list)
    for row in rows:
        digest = hashlib.sha256(Path(row["file"]).read_bytes()).hexdigest()
        row["sha256"] = digest
        groups[digest].append(row)
    import torch
    from qwen_asr import Qwen3ASRModel

    cached_path = output / "results.json"
    previous = json.loads(cached_path.read_text()) if cached_path.exists() else []
    cached = {row["sha256"]: row for row in previous}
    model = Qwen3ASRModel.from_pretrained(args.model, device_map="cuda:0", dtype=torch.bfloat16,
                                         max_inference_batch_size=4, max_new_tokens=256)
    audited = []
    for digest, copies in groups.items():
        row = copies[0]
        if digest in cached:
            prior = cached[digest]
            text = prior["asr"]
            metrics = {key: prior[key] for key in ("duration_sec", "rms_dbfs", "peak_dbfs",
                "clipping_fraction", "leading_quiet_sec", "trailing_quiet_sec", "quiet_threshold_dbfs",
                "internal_quiet_intervals", "longest_internal_quiet_sec", "pitch_median_hz", "pitch_iqr_semitones")}
        else:
            result = model.transcribe(row["file"], language="Chinese", context="")[0]
            text = result.text
            metrics = waveform(row["file"])
        for original in copies:
            alignment = edits(original["text"], text)
            expected = normalize(original["text"])
            actual = normalize(text)
            cue_terms = ["日常聊天", "轻松自然", "轻声细语", "语气柔和", "带着鼓励",
                         "语气温和", "尾音上扬", "非常开心", "语气兴奋", "语速稍快", "一点好奇"]
            leaks = [term for term in cue_terms if normalize(term) in actual and normalize(term) not in expected]
            item = {"case": original["case"], "arm": original["arm"], "run": original["run"],
                    "file": original["file"], "sha256": digest, "expected": original["text"],
                    "asr": text, **alignment, **metrics, "possible_spoken_cues": leaks,
                    "text_chars_per_audio_sec": len(expected) / metrics["duration_sec"]}
            audited.append(item)
            print(json.dumps({k: item[k] for k in ("case", "arm", "run", "asr", "cer", "possible_spoken_cues")}, ensure_ascii=False), flush=True)
        (output / "results.json").write_text(json.dumps(audited, ensure_ascii=False, indent=2))
    summary = []
    for arm in ("baseline", "natural", "segmented", "inline_experimental"):
        selected = [r for r in audited if r["arm"] == arm and r["run"] == 1 and r["case"] != "short_phrase"]
        summary.append({"arm": arm, "files": len(selected),
                        "cer": sum(r["edit_count"] for r in selected) / sum(r["reference_chars"] for r in selected),
                        "possible_cue_leak_files": sum(bool(r["possible_spoken_cues"]) for r in selected),
                        "longest_internal_quiet_sec": max(r["longest_internal_quiet_sec"] for r in selected)})
    (output / "summary.json").write_text(json.dumps({"recognizer": "Qwen3-ASR-1.7B",
        "recognizer_context": "", "model": args.model, "files": len(rows), "unique_waveforms": len(groups),
        "arms": summary, "limitations": "ASR hypotheses are not human transcripts. Pitch/energy/pause measurements do not establish emotion accuracy or naturalness."}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
