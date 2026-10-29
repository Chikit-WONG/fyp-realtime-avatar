"""Exercise Hindi multi-turn conversations without changing the caller voice."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

try:
    from hindi_dialogue_corpus import DEFAULT_CORPUS_DIR, DEFAULT_MANIFEST, load_manifest
except ModuleNotFoundError:  # imported as engine.tests.* by pytest
    from engine.tests.hindi_dialogue_corpus import DEFAULT_CORPUS_DIR, DEFAULT_MANIFEST, load_manifest


SCENARIOS = (
    {
        "id": "humyn-hi1-speaker-b",
        "speaker": {"source_id": "humyn", "source_audio_path": "Hindi_1.wav", "speaker_role": "Speaker B"},
        "cases": (
            "humyn-hi1-005", "humyn-hi1-007", "humyn-hi1-017", "humyn-hi1-019",
            "humyn-hi1-027", "humyn-hi1-033", "humyn-hi1-045",
        ),
    },
    {
        "id": "humyn-hi1-speaker-a",
        "speaker": {"source_id": "humyn", "source_audio_path": "Hindi_1.wav", "speaker_role": "Speaker A"},
        "cases": ("humyn-hi1-002", "humyn-hi1-004", "humyn-hi1-008", "humyn-hi1-022"),
    },
    {
        "id": "humyn-hi3-speaker-b",
        "speaker": {"source_id": "humyn", "source_audio_path": "Hindi_3.wav", "speaker_role": "Speaker B"},
        "cases": (
            "humyn-hi3-001", "humyn-hi3-003", "humyn-hi3-005",
            "humyn-hi3-037", "humyn-hi3-075",
        ),
    },
    {
        "id": "monsoon-speaker-23497411",
        "speaker": {"source_id": "monsoon", "speaker_id": "23497411"},
        "cases": (
            "monsoon-m-52275169_188_88_201_18",
            "monsoon-m-74800210_228_69_232_17",
            "monsoon-m-99533674_233_85_243_33",
        ),
    },
)


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def resolve_scenarios(manifest: dict, selected: set[str] | None = None) -> list[dict]:
    cases = {case["id"]: case for case in manifest["cases"]}
    resolved = []
    for definition in SCENARIOS:
        if selected and definition["id"] not in selected:
            continue
        turns = []
        for case_id in definition["cases"]:
            if case_id not in cases:
                raise ValueError(f"scenario {definition['id']} references missing case {case_id}")
            case = cases[case_id]
            mismatches = {
                key: (case.get(key), expected)
                for key, expected in definition["speaker"].items()
                if str(case.get(key)) != str(expected)
            }
            if mismatches:
                raise ValueError(
                    f"scenario {definition['id']} mixes speaker identity at {case_id}: {mismatches}"
                )
            turns.append(case)
        resolved.append({**definition, "turns": turns})
    return resolved


def probe_args(options: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        url=options.url, lang="hi", voice=options.voice, key=options.key,
        lead_ms=options.lead_ms, tail_ms=options.tail_ms, wait=options.wait,
        audio_threshold=options.audio_threshold, pause_ms=0, pause_at=0.5,
        audio_end=options.scripted, unmarked=not options.scripted,
    )


def assess_scenario(scenario: dict, run: dict) -> dict:
    measured = run.get("per_utterance") or []
    turns = []
    for index, case in enumerate(scenario["turns"]):
        result = measured[index] if index < len(measured) else {}
        checks = {
            "one_asr_final": len(result.get("asr_finals") or []) == 1,
            "host_replied": bool(result.get("reply_texts")),
            "not_cut_off": not result.get("asr_before_end") and not result.get("reply_before_end"),
        }
        turns.append({
            "turn": index + 1,
            "case_id": case["id"],
            "expected": case["text"],
            "expected_zh": case.get("text_zh"),
            "asr_finals": result.get("asr_finals") or [],
            "reply_texts": result.get("reply_texts") or [],
            "client_audio_ms": result.get("client_audio_ms"),
            "client_video_ms": result.get("client_video_ms"),
            "client_max_gap_ms": result.get("client_max_gap_ms"),
            "checks": checks,
            "passed": all(checks.values()),
        })
    return {
        "id": scenario["id"],
        "speaker": scenario["speaker"],
        "retry_count": 0,
        "retry_wait_seconds": 0.0,
        "errors": run.get("errors") or [],
        "turns": turns,
        "passed": not run.get("errors") and all(turn["passed"] for turn in turns),
    }


def _latency_probe():
    try:
        import latency_probe
    except ModuleNotFoundError:
        from engine.tests import latency_probe
    return latency_probe


def _is_busy(error: BaseException) -> bool:
    if error.__class__.__name__ != "ConnectionClosedError":
        return False
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code == 1013
    return any(
        getattr(getattr(error, side, None), "code", None) == 1013
        for side in ("rcvd", "sent")
    )


async def run_scenario(options: argparse.Namespace, scenario: dict, corpus_dir: Path) -> dict:
    latency_probe = _latency_probe()
    audio = []
    for case in scenario["turns"]:
        wav = corpus_dir / f"{case['id']}.wav"
        if not wav.is_file():
            raise FileNotFoundError(wav)
        audio.append(latency_probe.read_wav(wav))
    retry_wait = 0.0
    for attempt in range(options.busy_retries + 1):
        try:
            result = assess_scenario(
                scenario, await latency_probe.one_session(probe_args(options), audio)
            )
            result["retry_count"] = attempt
            result["retry_wait_seconds"] = retry_wait
            return result
        except Exception as error:
            if not _is_busy(error) or attempt >= options.busy_retries:
                raise
            delay = options.busy_retry_delay * (2 ** attempt)
            retry_wait += delay
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def run_suite(options: argparse.Namespace) -> dict:
    manifest = load_manifest(options.manifest)
    corpus_dir = options.corpus_dir or options.manifest.parent / "wav"
    scenarios = resolve_scenarios(manifest, set(options.scenario) or None)
    report = {
        "schema_version": 1,
        "corpus_id": manifest["corpus_id"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "complete": False,
        "results": [],
    }
    if options.resume and options.report.is_file():
        previous = json.loads(options.report.read_text())
        report["results"] = previous.get("results") or []
    completed = {result["id"] for result in report["results"]}
    for index, scenario in enumerate(scenarios, 1):
        if scenario["id"] in completed:
            continue
        print(f"[{index}/{len(scenarios)}] {scenario['id']} ({len(scenario['turns'])} turns)", flush=True)
        report["results"].append(await run_scenario(options, scenario, corpus_dir))
        _write_json_atomic(options.report, report)
        await asyncio.sleep(options.between)
    report["complete"] = all(scenario["id"] in {r["id"] for r in report["results"]} for scenario in scenarios)
    report["passed"] = report["complete"] and all(result["passed"] for result in report["results"])
    _write_json_atomic(options.report, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8080/internal/ws")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--key", default=os.environ.get("DH_INTERNAL_API_KEY", ""))
    parser.add_argument("--voice", default="voice_native_hi")
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--lead-ms", type=int, default=400)
    parser.add_argument("--tail-ms", type=int, default=1600)
    parser.add_argument("--wait", type=float, default=16.0)
    parser.add_argument("--between", type=float, default=2.0)
    parser.add_argument("--audio-threshold", type=float, default=0.01)
    parser.add_argument("--busy-retries", type=int, default=3)
    parser.add_argument("--busy-retry-delay", type=float, default=2.0)
    options = parser.parse_args()
    if not options.key:
        parser.error("DH_INTERNAL_API_KEY or --key is required")
    report = asyncio.run(run_suite(options))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
