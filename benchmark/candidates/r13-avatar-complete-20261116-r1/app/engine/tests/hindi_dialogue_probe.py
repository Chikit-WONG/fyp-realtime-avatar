"""Run the pinned Hindi dialogue corpus through a live dh-engine session."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

try:
    from hindi_dialogue_corpus import (
        DEFAULT_CACHE_ROOT,
        DEFAULT_CORPUS_DIR,
        DEFAULT_MANIFEST,
        character_error_rate,
        compare_reports,
        keyword_recall,
        lattice_word_error_rate,
        load_manifest,
        select_cases,
    )
except ModuleNotFoundError:  # imported as engine.tests.* by pytest
    from engine.tests.hindi_dialogue_corpus import (
        DEFAULT_CACHE_ROOT,
        DEFAULT_CORPUS_DIR,
        DEFAULT_MANIFEST,
        character_error_rate,
        compare_reports,
        keyword_recall,
        lattice_word_error_rate,
        load_manifest,
        select_cases,
    )


def probe_args(options: argparse.Namespace, wav: Path) -> argparse.Namespace:
    return argparse.Namespace(
        url=options.url,
        sample=wav.name,
        artifact=str(wav),
        lang="hi",
        voice=options.voice,
        key=options.key,
        runs=1,
        between=0.0,
        lead_ms=options.lead_ms,
        tail_ms=options.tail_ms,
        wait=options.wait,
        audio_threshold=options.audio_threshold,
        pause_ms=0,
        pause_at=0.5,
        speed=1.0,
        utterances=1,
        audio_end=options.scripted,
        unmarked=not options.scripted,
    )


def assess(case: dict, run: dict, options: argparse.Namespace) -> dict:
    transcript = " ".join(run.get("asr_finals") or [])
    cer = character_error_rate(case["text"], transcript)
    asr_error = lattice_word_error_rate(case["lattice"], transcript) if case.get("lattice") else cer
    recall = keyword_recall(case.get("keywords", []), transcript)
    turns = len(run.get("asr_finals") or [])
    per_turn = (run.get("per_utterance") or [{}])[0]
    gap = per_turn.get("client_max_gap_ms")
    audio_ms = per_turn.get("client_audio_ms")
    video_ms = per_turn.get("client_video_ms")
    checks = {
        "no_errors": not run.get("errors"),
        "one_turn": turns == 1,
        "not_cut_off": not run.get("asr_before_end") and not run.get("reply_before_end"),
        "asr_cer": asr_error <= options.max_cer,
        # Monsoon's lattice already treats Hindi/Latin orthographic variants as
        # equivalent; a single-script keyword check would incorrectly fail
        # "hello good evening" against हेलो/गुड/इवनिंग after OIWER passed.
        "keyword_recall": bool(case.get("lattice")) or recall >= options.min_keyword_recall,
        "host_replied": run.get("replies", 0) >= 1,
        "first_audio": isinstance(audio_ms, (int, float)) and audio_ms <= options.max_first_audio_ms,
        "first_video": isinstance(video_ms, (int, float)) and video_ms <= options.max_first_video_ms,
        "audio_continuity": gap is None or gap <= options.max_audio_gap_ms,
        "video_received": run.get("video_frames", 0) > 0,
    }
    return {
        "id": case["id"],
        "segment_id": case["segment_id"],
        "tags": case["tags"],
        "expected": case["text"],
        "transcript": transcript,
        "cer": round(cer, 4),
        "asr_error_rate": round(asr_error, 4),
        "scoring_metric": "oiwer" if case.get("lattice") else "cer",
        "keyword_recall": round(recall, 4),
        "turns": turns,
        "reply_texts": run.get("reply_texts"),
        "client_audio_ms": audio_ms,
        "client_video_ms": video_ms,
        "client_max_gap_ms": gap,
        "video_frames": run.get("video_frames"),
        "checks": checks,
        "passed": all(checks.values()),
    }


async def run_suite(options: argparse.Namespace) -> dict:
    try:
        import latency_probe
    except ModuleNotFoundError:
        from engine.tests import latency_probe

    manifest = load_manifest(options.manifest)
    corpus_root = options.corpus_dir or options.cache_root / manifest["corpus_id"] / "wav"
    selected = set(options.case) if options.case else None
    cases = select_cases(manifest, options.suite, selected)
    results = []
    for index, case in enumerate(cases, 1):
        wav = corpus_root / f"{case['id']}.wav"
        if not wav.is_file():
            raise FileNotFoundError(f"missing {wav}; run prepare_hindi_dialogue_corpus.py first")
        print(f"[{index}/{len(cases)}] {case['id']} {case['tags']}", flush=True)
        pcm = latency_probe.read_wav(wav)
        run = await latency_probe.one_run(probe_args(options, wav), pcm)
        result = assess(case, run, options)
        results.append(result)
        print(
            f"  passed={result['passed']} turns={result['turns']} {result['scoring_metric']}={result['asr_error_rate']:.3f} "
            f"keywords={result['keyword_recall']:.2f} audio={result['client_audio_ms']}ms "
            f"video={result['client_video_ms']}ms gap={result['client_max_gap_ms']}ms",
            flush=True,
        )
        if index < len(cases):
            await asyncio.sleep(options.between)
    revisions = (
        {source["id"]: source["revision"] for source in manifest["sources"]}
        if "sources" in manifest else {"source": manifest["source"]["revision"]}
    )
    report = {
        "schema_version": 1,
        "corpus_id": manifest["corpus_id"],
        "source_revisions": revisions,
        "suite": options.suite,
        "scripted": options.scripted,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime": {
            "engine_version": os.environ.get("DH_ENGINE_VERSION"),
            "engine_image": options.engine_image or None,
            "transport": "native WebRTC",
            "input": "scripted 80 ms frames" if options.scripted else "unmarked 80 ms microphone frames",
        },
        "thresholds": {
            "max_cer": options.max_cer,
            "min_keyword_recall": options.min_keyword_recall,
            "max_first_audio_ms": options.max_first_audio_ms,
            "max_first_video_ms": options.max_first_video_ms,
            "max_audio_gap_ms": options.max_audio_gap_ms,
        },
        "passed": all(result["passed"] for result in results),
        "results": results,
    }
    if options.baseline:
        baseline = json.loads(options.baseline.read_text())
        report["comparison"] = compare_reports(
            baseline,
            report,
            cer_delta=options.max_cer_regression,
            recall_delta=options.max_recall_regression,
            latency_delta_ms=options.max_latency_regression_ms,
            gap_delta_ms=options.max_gap_regression_ms,
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8080/internal/ws")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--key", default=os.environ.get("DH_INTERNAL_API_KEY", ""))
    parser.add_argument("--voice", default="voice_native_hi")
    parser.add_argument("--engine-image", default=os.environ.get("DH_ENGINE_IMAGE", ""))
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--lead-ms", type=int, default=400)
    parser.add_argument("--tail-ms", type=int, default=1600)
    parser.add_argument("--wait", type=float, default=16.0)
    parser.add_argument("--between", type=float, default=2.0)
    parser.add_argument("--audio-threshold", type=float, default=0.01)
    parser.add_argument("--max-cer", type=float, default=0.65)
    parser.add_argument("--min-keyword-recall", type=float, default=0.5)
    parser.add_argument("--max-first-audio-ms", type=float, default=6000.0)
    parser.add_argument("--max-first-video-ms", type=float, default=6000.0)
    parser.add_argument("--max-audio-gap-ms", type=float, default=1200.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-cer-regression", type=float, default=0.10)
    parser.add_argument("--max-recall-regression", type=float, default=0.25)
    parser.add_argument("--max-latency-regression-ms", type=float, default=750.0)
    parser.add_argument("--max-gap-regression-ms", type=float, default=500.0)
    options = parser.parse_args()
    if not options.key:
        parser.error("DH_INTERNAL_API_KEY or --key is required")
    report = asyncio.run(run_suite(options))
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if options.report:
        options.report.parent.mkdir(parents=True, exist_ok=True)
        options.report.write_text(encoded + "\n")
    print(encoded)
    gate = report.get("comparison", {}).get("passed", report["passed"])
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
