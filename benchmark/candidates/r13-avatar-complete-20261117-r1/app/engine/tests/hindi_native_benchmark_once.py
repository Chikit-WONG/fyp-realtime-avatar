"""Run the fixed Hindi benchmark once and write JSON and HTML reports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def execute(command: list[str], log_path: Path) -> int:
    with log_path.open("w") as output:
        return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT,
                              check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="hindi-dialogue checkout")
    parser.add_argument("snorbyte_turn_wavs", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--engine-ssh", required=True)
    parser.add_argument("--engine-container", default="dh1-webrtc-engine-1")
    args = parser.parse_args()
    server = os.environ.get("BENCHMARK_SERVER")
    chrome = os.environ.get("CHROME_PATH")
    required = ("BENCHMARK_SERVER", "CHROME_PATH", "BENCHMARK_PLATFORM_IMAGE",
                "BENCHMARK_ENGINE_IMAGE", "BENCHMARK_LIVEACT_IMAGE")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        parser.error("set " + ", ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.chmod(0o700)
    evidence = args.output_dir / "evidence"
    if evidence.exists() and any(evidence.glob("*.json")):
        parser.error("output_dir already contains evidence; use a fresh directory")
    trace_logs = args.output_dir / "engine-logs"
    manifest = args.corpus / "benchmark/manifest.json"
    turns = args.corpus / "benchmark/turns.json"
    environment = {
        "started_at": now(), "server": server,
        "transport": "Native WebRTC", "voice_id": os.environ.get("BENCHMARK_HINDI_VOICE_ID", ""),
        "platform_image": os.environ.get("BENCHMARK_PLATFORM_IMAGE", "unknown"),
        "engine_image": os.environ.get("BENCHMARK_ENGINE_IMAGE", "unknown"),
        "liveact_image": os.environ.get("BENCHMARK_LIVEACT_IMAGE", "unknown"),
        "browser": subprocess.check_output([chrome, "--version"], text=True).strip(),
        "speaker_lock": os.environ.get("BENCHMARK_SPEAKER_LOCK_VERIFIED") == "1",
        "av_trace": True, "microphone_noise_peak": 0.003,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns_sha256": hashlib.sha256(turns.read_bytes()).hexdigest(),
    }
    (args.output_dir / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    state = {"status": "running", "runs": [{"run": 1, "started_at": now(), "status": "running"}]}
    state_path = args.output_dir / "state.json"
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    command = ["python3", "-u", str(HERE / "hindi_native_benchmark_run.py"),
               str(args.corpus), str(args.snorbyte_turn_wavs), str(evidence),
               "--av-trace-log-dir", str(trace_logs), "--engine-ssh", args.engine_ssh,
               "--engine-container", args.engine_container]
    state["runs"][0]["runner_exit_code"] = execute(command, args.output_dir / "runner.log")
    report = args.output_dir / "report.json"
    state["runs"][0]["report_exit_code"] = execute([
        "python3", str(HERE / "hindi_benchmark_report.py"), str(manifest), str(evidence),
        "--server", server, "--output", str(report),
    ], args.output_dir / "report.log")
    execute(["python3", str(HERE / "hindi_native_asr_score.py"),
             str(args.corpus / "manifest.json"), str(evidence),
             "--output", str(args.output_dir / "asr-report.json")], args.output_dir / "asr.log")
    state["runs"][0]["finished_at"] = now()
    state["runs"][0]["status"] = "finished"
    result = json.loads(report.read_text())
    state["runs"][0]["report_status"] = result["status"]
    state["status"] = "finished"
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    html = args.output_dir / "report.html"
    html_exit = execute(["python3", str(HERE / "hindi_native_html_report.py"), str(report),
                         str(args.output_dir / "asr-report.json"),
                         str(args.output_dir / "environment.json"), str(state_path),
                         "--output", str(html)], args.output_dir / "html.log")
    if html_exit or not html.is_file():
        raise RuntimeError("HTML report generation failed; see html.log")
    print(f"{result['status']}: {args.output_dir / 'report.html'}")
    return 0 if result["status"] == "executed_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
