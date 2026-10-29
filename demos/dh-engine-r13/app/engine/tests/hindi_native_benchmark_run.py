"""Run the pinned Hindi corpus through platform Native WebRTC in Chromium."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from hindi_native_benchmark_avtrace import analyze as analyze_avtrace


HERE = Path(__file__).resolve().parent


def engine_slot_released(host: str) -> bool:
    for _ in range(60):
        response = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host,
             "curl -fsS --max-time 4 http://127.0.0.1:8080/healthz"],
            capture_output=True, text=True, check=False,
        )
        if response.returncode == 0:
            try:
                if json.loads(response.stdout).get("active") is False:
                    return True
            except json.JSONDecodeError:
                pass
        time.sleep(1)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="hindi-dialogue checkout")
    parser.add_argument("snorbyte_turn_wavs", type=Path, help="output of derive_turns.py --materialize-dir")
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--av-trace-log-dir", type=Path,
                        help="store one isolated DH_AV_TRACE log per session")
    parser.add_argument("--engine-ssh", help="SSH host for collecting per-session engine logs")
    parser.add_argument("--engine-container", default="dh1-webrtc-engine-1")
    parser.add_argument("--case-id", help="run one source case for smoke verification")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if bool(args.av_trace_log_dir) != bool(args.engine_ssh):
        parser.error("--av-trace-log-dir and --engine-ssh must be used together")
    corpus = args.corpus.resolve()
    manifest = json.loads((corpus / "benchmark/manifest.json").read_text())
    turns = json.loads((corpus / "benchmark/turns.json").read_text())
    by_recording = defaultdict(list)
    for turn in turns["turns"]:
        by_recording[turn["recording_id"]].append(turn)
    cases = [(case_id, [case_id], [corpus / "wav" / f"{case_id}.wav"])
             for case_id in manifest["legacy_corpus"]["case_ids"]]
    for case in manifest["snorbyte"]["cases"]:
        parts = by_recording[case["id"]]
        cases.append((case["id"], [part["id"] for part in parts],
                      [args.snorbyte_turn_wavs / f"{part['id']}.wav" for part in parts]))
    if args.case_id is not None:
        cases = [case for case in cases if case[0] == args.case_id]
        if not cases:
            parser.error(f"unknown case ID: {args.case_id}")
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    if args.av_trace_log_dir is not None:
        args.av_trace_log_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for number, (case_id, turn_ids, files) in enumerate(cases, 1):
        if args.resume:
            existing = [args.evidence_dir / f"{turn_id}.json" for turn_id in turn_ids]
            if all(file.is_file() and json.loads(file.read_text()).get("status") == "recorded"
                   and (args.av_trace_log_dir is None
                        or json.loads(file.read_text()).get("avf1_index_trace_complete") is True)
                   for file in existing):
                continue
        missing = [str(file) for file in files if not file.is_file()]
        if missing:
            print(f"{number}/{len(cases)} {case_id}: missing input {missing[0]}", flush=True)
            failures += 1
            continue
        with tempfile.TemporaryDirectory() as temporary:
            input_file = Path(temporary) / "input.json"
            raw_file = Path(temporary) / "evidence.json"
            input_file.write_text(json.dumps([str(file.resolve()) for file in files]))
            command = ["node", str(HERE / "hindi_native_browser_case.cjs"), case_id,
                       str(input_file), str(raw_file)]
            started = datetime.now(timezone.utc) - timedelta(seconds=2)
            completed = subprocess.run(command, env=os.environ.copy(), check=False)
            ended = datetime.now(timezone.utc) + timedelta(seconds=2)
            if not raw_file.is_file():
                print(f"{number}/{len(cases)} {case_id}: browser runner produced no evidence", flush=True)
                failures += 1
                continue
            raw = json.loads(raw_file.read_text())
            capture = raw.get("sync_pcm_capture")
            if isinstance(capture, dict) and capture.get("status") == "captured":
                source = Path(capture.get("path", ""))
                if source.is_file():
                    destination = args.evidence_dir / f"{case_id}.receiver-pcm.json"
                    shutil.copyfile(source, destination)
                    capture["path"] = str(destination)
                else:
                    capture.update(status="failed", reason="receiver PCM sidecar missing",
                                   av_sync_status="not_verified")
                    capture.pop("path", None)
            if args.engine_ssh:
                raw["resource_released"] = engine_slot_released(args.engine_ssh)
                if not raw["resource_released"]:
                    raw["status"] = "failed"
                    raw["error"] = "; ".join(filter(None, [raw.get("error"),
                                                         "engine slot not released"]))
            trace = None
            if args.av_trace_log_dir is not None:
                log_file = args.av_trace_log_dir / f"{case_id}.log"
                remote = "sudo -n docker logs --since {} --until {} {} 2>&1".format(
                    shlex.quote(started.isoformat()), shlex.quote(ended.isoformat()),
                    shlex.quote(args.engine_container))
                log = subprocess.run(["ssh", "-o", "BatchMode=yes", args.engine_ssh, remote],
                                     capture_output=True, text=True, check=False)
                if log.returncode == 0:
                    trace_lines = [line for line in log.stdout.splitlines() if "avtrace " in line]
                    log_file.write_text("\n".join(trace_lines) + "\n")
                    trace = analyze_avtrace(raw, log_file.read_text().splitlines())
                    raw["avf1_trace"] = {key: value for key, value in trace.items() if key != "turns"}
                    raw["avf1_index_trace_complete"] = trace["trace_complete"]
                else:
                    raw.setdefault("limitations", []).append("engine trace collection failed")
            session_file = args.evidence_dir / f"{case_id}.session.json"
            session_file.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
            raw_turns = raw.get("turns", [])
            if completed.returncode or len(raw_turns) != len(turn_ids):
                print(f"{number}/{len(cases)} {case_id}: failed or incomplete turns", flush=True)
                failures += 1
            for index, turn_id in enumerate(turn_ids):
                detail = raw_turns[index] if index < len(raw_turns) else {}
                evidence = {key: value for key, value in raw.items()
                            if key not in ("turns", "measurements", "case_id", "events", "browser")}
                evidence["case_id"] = turn_id
                evidence["recording_id"] = case_id
                evidence["turn_index"] = index + 1
                evidence["session_evidence_file"] = session_file.name
                evidence["turn"] = detail
                evidence["measurements"] = {**detail.get("measurements", {}),
                    **(trace["turns"][index] if trace and index < len(trace["turns"]) else {})}
                if trace is not None:
                    evidence["avf1_index_trace_complete"] = trace["trace_complete"]
                (args.evidence_dir / f"{turn_id}.json").write_text(
                    json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
        print(f"{number}/{len(cases)} {case_id}: {len(turn_ids)} turns", flush=True)
        if args.engine_ssh and not raw["resource_released"]:
            print("engine slot remained busy; stopping the benchmark", flush=True)
            return 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
