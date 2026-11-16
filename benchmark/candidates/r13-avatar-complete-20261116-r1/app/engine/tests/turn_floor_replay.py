"""Replay pinned full-duplex clips through one endpoint policy arm.

Runs inside the deployed engine runtime with read-only speech models. Replies and
media are disabled: this isolates endpoint cuts and speech-end-to-commit timing.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np

from engine import hindi_indicconformer_rnnt
from engine.tests.turn_audio_regression import replay
from server.asr import whisper_asr
from server.asr.firered_aed import FireRedASR
from server.asr.whisper_asr import WhisperASR
from server.config import CONFIG, models_for_lang
from server.turn.smart_turn import SmartTurn
from server.turn.text_eot import FireRedTextEOT, NamoTextEOT
from server.turn.vad import build_vad


def channel_pcm(path: Path, channel: int, start_ms: int, end_ms: int) -> np.ndarray:
    with wave.open(str(path)) as source:
        if source.getsampwidth() != 2:
            raise ValueError(f"unexpected audio format: {path}")
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        samples = samples.reshape(-1, source.getnchannels())[:, channel]
    segment = samples[round(start_ms * rate / 1000):round(end_ms * rate / 1000)]
    if rate != 16_000:
        source_x = np.arange(len(segment), dtype=np.float64)
        target_x = np.arange(round(len(segment) * 16_000 / rate), dtype=np.float64) * rate / 16_000
        segment = np.interp(target_x, source_x, segment).astype(np.int16)
    return np.array(segment, copy=True)


def zh_cases(root: Path, limit: int = -1, start: int = 0) -> list[tuple[str, np.ndarray, str]]:
    rows = json.loads((root / "floor_cases.json").read_text())
    rows = rows[start:]
    if limit >= 0:
        rows = rows[:limit]
    result = []
    for row in rows:
        source = root / row["source"]
        annotation = json.loads(source.with_suffix(".json").read_text())
        utterance = annotation["asr"][row["channel"]][row["utterance"]]
        name = f"{source.stem}-c{row['channel']}-u{row['utterance']}"
        result.append((
            name,
            channel_pcm(source, row["channel"], utterance["startInMs"], utterance["endInMs"]),
            utterance["labels"].get("txt", ""),
        ))
    return result


def hi_cases(root: Path, limit: int) -> list[tuple[str, np.ndarray, str]]:
    manifest = json.loads((root / "manifest.json").read_text())
    selected = [case for case in manifest["cases"] if "high-pause" in case.get("tags", [])]
    result = []
    for case in selected[:limit]:
        with wave.open(str(root / "wav" / f"{case['id']}.wav")) as source:
            pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").copy()
        result.append((case["id"], pcm, case["text"]))
    return result


def load_policy(path: Path):
    spec = importlib.util.spec_from_file_location("candidate_turn_endpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install("adaptive")
    return module


def summarize(rows: list[dict]) -> dict:
    commits = [
        row["fragments"][0]["speech_end_to_commit_ms"]
        for row in rows if len(row["fragments"]) == 1
    ]
    all_commits = [
        fragment["speech_end_to_commit_ms"]
        for row in rows for fragment in row["fragments"]
    ]
    return {
        "clips": len(rows),
        "single_turn": sum(len(row["fragments"]) == 1 for row in rows),
        "cut": sum(len(row["fragments"]) > 1 for row in rows),
        "empty": sum(not row["fragments"] for row in rows),
        "commit_p50_ms": sorted(commits)[len(commits) // 2] if commits else None,
        "commit_p95_ms": sorted(all_commits)[min(len(all_commits) - 1, int(len(all_commits) * .95))] if all_commits else None,
        "total_fragments": sum(len(row["fragments"]) for row in rows),
    }


async def run(args) -> None:
    load_policy(args.policy)
    models = CONFIG.models
    smart = SmartTurn(models.smart_turn_model)
    asr_factory = lambda: FireRedASR(
        models.asr_model, models.firered_asr_root, models.asr_device,
    )
    asr_factory()
    components = SimpleNamespace(
        langs={},
        vad_factory=lambda: build_vad("silero", onnx=True),
        asr_factory=asr_factory,
        speaker_embedder=None,
        frag_cache=None,
        text_eot=FireRedTextEOT(models.firered_eot_dir, models.firered_eot_model),
        smart_turn=smart,
        asr_final=None,
        avatar=None,
    )
    cfg = replace(
        CONFIG,
        models=replace(models, speaker_lock=False),
        turn=replace(
            CONFIG.turn,
            speculative=False,
            speculative_tts=False,
            backchannel=False,
        ),
    )
    output = {"policy": str(args.policy), "zh": [], "hi": []}
    for language, cases in (
        ("zh", zh_cases(args.zh_root, args.zh_limit, args.zh_start)),
        ("hi", hi_cases(args.hi_root, args.hi_limit)),
    ):
        if not cases:
            continue
        if language == "hi":
            hi = models_for_lang(models, "hi")
            hindi_indicconformer_rnnt.install(whisper_asr)
            components.asr_factory = lambda: WhisperASR(
                hi.asr_whisper_model, hi.asr_device, "hi",
            )
            components.asr_factory()
            components.text_eot = NamoTextEOT(hi.namo_eot_dir, hi.namo_eot_model)
            cfg = replace(cfg, models=replace(hi, speaker_lock=False))
        for name, pcm, expected in cases:
            result = await replay(cfg, components, name, pcm, language)
            result["expected"] = expected
            output[language].append(result)
            print(language, name, json.dumps(result["fragments"], ensure_ascii=False), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({
                **output,
                "summary": {
                    "zh": summarize(output["zh"]),
                    "hi": summarize(output["hi"]),
                },
            }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--zh-root", type=Path, required=True)
    parser.add_argument("--hi-root", type=Path, required=True)
    parser.add_argument("--zh-start", type=int, default=0)
    parser.add_argument("--zh-limit", type=int, default=-1)
    parser.add_argument("--hi-limit", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
