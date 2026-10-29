"""Opt-in real-inference probe of an already running LiveAct v8 gateway.

No SSH, job submission, credential-file access, or original deployment edits.
Dry-run is the default and makes no requests and writes no result files.
"""
from __future__ import annotations

import argparse
import array
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
DEFAULT_AUDIO = HERE.parent / "renderer-lab/results/voice-input-16k.wav"
MAX_LINE = 16 * 1024 * 1024
MAX_RESPONSE = 128 * 1024 * 1024


class ProbeError(Exception):
    """Only fixed, non-secret diagnostics should be supplied here."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def safe_error(exc):
    if isinstance(exc, ProbeError):
        return str(exc)
    if isinstance(exc, KeyboardInterrupt):
        return "Interrupted by caller; own lease cleanup attempted."
    return "Local/transport failure: " + type(exc).__name__


def redact(value, token):
    if isinstance(value, str):
        return value.replace(token, "[REDACTED]")
    if isinstance(value, dict):
        return {key: redact(item, token) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, token) for item in value]
    return value


def gateway_url(value):
    parts = urllib.parse.urlsplit(value)
    if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parts.username or parts.password or parts.query or parts.fragment
            or parts.path not in {"", "/"}):
        raise argparse.ArgumentTypeError("Use an HTTP loopback gateway URL, without credentials or query.")
    try:
        port = parts.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid gateway port.") from exc
    if port is None or not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Specify an explicit gateway port.")
    return value.rstrip("/")


class Client:
    def __init__(self, url, token, timeout):
        self.url, self.token, self.timeout = url, token, timeout

    def open(self, path, payload=None, timeout=None):
        headers = {"Authorization": "Bearer " + self.token}
        headers.update(getattr(self, 'extra_headers', {}))
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, headers=headers)
        # Do not send bearer credentials through a configured proxy or redirect.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            return opener.open(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            raise ProbeError("Gateway HTTP status " + str(code) + ".") from None
        except urllib.error.URLError:
            raise ProbeError("Gateway transport failed.") from None

    def json(self, path, payload=None, timeout=None):
        with self.open(path, payload, timeout) as response:
            body = response.read(1024 * 1024 + 1)
        if len(body) > 1024 * 1024:
            raise ProbeError("Oversized gateway JSON response.")
        value = json.loads(body)
        if not isinstance(value, dict):
            raise ProbeError("Expected a gateway JSON object.")
        return value


def check_health(client, expected_job):
    state = client.json("/health", timeout=15)
    if str(state.get("job_id", "")) != str(expected_job):
        raise ProbeError("Gateway job ID does not match --expected-job-id.")
    if state.get("variant") != "liveact":
        raise ProbeError("Gateway is not the LiveAct variant.")
    if state.get("ready") is not True:
        raise ProbeError("Gateway health is not ready; no inference was started.")
    if state.get("busy") is not False:
        raise ProbeError("Gateway is occupied; no existing session was interrupted.")


def read_audio(path):
    data = path.read_bytes()
    if not data or len(data) > 1_400_000:
        raise ProbeError("Input WAV must be nonempty and <=1.4 MB.")
    with wave.open(io.BytesIO(data), "rb") as source:
        if (source.getframerate() != 16000 or source.getsampwidth() != 2
                or source.getnchannels() != 1 or source.getcomptype() != "NONE"
                or not 0 < source.getnframes() <= 30 * 16000):
            raise ProbeError("Input must be mono 16 kHz PCM16 WAV, 0-30 seconds.")
        pcm = source.readframes(source.getnframes())
        duration = source.getnframes() / 16000
    if not any(pcm):
        raise ProbeError("Input WAV is silent; use a real short Mandarin recording.")
    return data, {"path": str(path.resolve()), "duration_s": duration,
                  "sha256": hashlib.sha256(data).hexdigest(), "transcript_verified": False}


def image_bytes(data, image_module, max_side=1920):
    with image_module.open(io.BytesIO(data)) as frame:
        if frame.format != "JPEG" or min(frame.size) < 1 or max(frame.size) > max_side:
            raise ProbeError("Invalid JPEG dimensions or format.")
        frame.load()
        return list(frame.size)


def normalized(text):
    return re.sub(r"[^\w]", "", text.lower())


def character_error_rate(reference, actual):
    reference, actual = normalized(reference), normalized(actual)
    row = list(range(len(actual) + 1))
    for i, left in enumerate(reference, 1):
        next_row = [i]
        for j, right in enumerate(actual, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (left != right)))
        row = next_row
    return row[-1] / max(1, len(reference))


def run_one(client, config, stage, iteration, inputs, output, image_module):
    record = {"stage": stage, "phase": "first_observed" if iteration == 0 else "warm_repeat",
              "iteration": iteration, "success": False, "lease_released": False,
              "browser_playback": "not measured", "gpu_inference": "not yet established"}
    session = None
    stop, ping_failed = threading.Event(), threading.Event()
    ping_thread = None
    pcm = bytearray()
    frames, packets, reply_parts, transcript = 0, [], [], ""
    first_jpeg, last_jpeg, dimensions, rate, fps = None, None, None, None, None
    start = None
    try:
        check_health(client, config.expected_job_id)
        acquired = client.json("/api/session", {})
        session = acquired.get("id")
        if not isinstance(session, str) or not session:
            raise ProbeError("Gateway did not return a valid lease.")

        def ping():
            while not stop.wait(10):
                try:
                    if client.json("/api/ping", {"session": session}, timeout=5).get("ok") is not True:
                        ping_failed.set()
                        return
                except Exception:
                    ping_failed.set()
                    return

        ping_thread = threading.Thread(target=ping, daemon=True)
        ping_thread.start()
        start, done, consumed = time.monotonic(), None, 0
        with client.open("/api/turn", {"session": session, "action": "none", **inputs}) as response:
            while True:
                line = response.readline(MAX_LINE + 1)
                if not line:
                    break
                arrival = time.monotonic() - start
                consumed += len(line)
                if len(line) > MAX_LINE or consumed > MAX_RESPONSE or arrival > config.timeout:
                    raise ProbeError("Inference exceeded bounded time or output size.")
                if ping_failed.is_set():
                    raise ProbeError("Own lease heartbeat failed during inference.")
                if not line.strip():
                    continue
                if done is not None:
                    raise ProbeError("Unexpected event after the final done event.")
                packet = json.loads(line)
                kind = packet.get("type")
                if kind == "error":
                    # Upstream free-form messages may echo request headers; never persist them.
                    raise ProbeError("Gateway emitted an inference error event.")
                if kind == "user":
                    transcript = str(packet.get("text", ""))
                if kind == "reply":
                    reply_parts.append(str(packet.get("text", "")))
                if kind == "media":
                    encoded_frames = packet.get("frames")
                    new_rate, new_fps = packet.get("sample_rate"), packet.get("fps")
                    if (not isinstance(encoded_frames, list) or not encoded_frames
                            or not isinstance(new_rate, int) or not 8000 <= new_rate <= 96000
                            or not isinstance(new_fps, (float, int)) or not 1 <= new_fps <= 60):
                        raise ProbeError("Invalid media packet metadata.")
                    if rate is not None and (rate != new_rate or fps != new_fps):
                        raise ProbeError("Sample rate or FPS changed within one turn.")
                    rate, fps = new_rate, new_fps
                    samples = base64.b64decode(packet.get("audio", ""), validate=True)
                    if not samples or len(samples) % 2:
                        raise ProbeError("Missing or malformed PCM16 packet.")
                    for encoded in encoded_frames:
                        jpeg = base64.b64decode(encoded, validate=True)
                        new_dimensions = image_bytes(jpeg, image_module)
                        if dimensions is not None and dimensions != new_dimensions:
                            raise ProbeError("Frame dimensions changed within one turn.")
                        dimensions = new_dimensions
                        if first_jpeg is None:
                            first_jpeg = jpeg
                        last_jpeg = jpeg
                    frames += len(encoded_frames)
                    pcm.extend(samples)
                    packets.append({"arrival_s": arrival, "frames": len(encoded_frames),
                                    "audio_s": len(samples) / 2 / rate, "fps": fps})
                if kind == "done":
                    if packet.get("cancelled"):
                        raise ProbeError("Inference ended with cancellation.")
                    done = packet
        if done is None or not frames or not pcm or not "".join(reply_parts).strip():
            raise ProbeError("No complete reply with real JPEG/PCM/done was received.")
        if stage == "audio" and not transcript.strip():
            raise ProbeError("ASR did not produce a nonempty transcript.")
        samples = array.array("h", pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        rms = math.sqrt(sum(value * value for value in samples) / len(samples)) / 32768
        clipping = sum(abs(value) >= 32735 for value in samples) / len(samples)
        if rms <= 0.00001:
            raise ProbeError("Output PCM is silent; loading success is insufficient.")
        if clipping > 0.01:
            raise ProbeError("Output PCM clipping exceeds 1 percent.")
        if stage == "audio" and config.expected_transcript:
            cer = character_error_rate(config.expected_transcript, transcript)
            record["asr_character_error_rate"] = cer
            if cer > config.max_cer:
                raise ProbeError("ASR transcript exceeded the configured error threshold.")
        first = packets[0]["arrival_s"]
        play_end, underflow = first, 0.0
        for packet in packets:
            underflow += max(0, packet["arrival_s"] - play_end)
            play_end = max(play_end, packet["arrival_s"]) + packet["audio_s"]
        timing = done.get("timings", {})
        safe_timings = {name: timing[name] for name in
                        ("asr_s", "first_token_s", "first_tts_s", "last_tts_s", "first_media_s", "total_s")
                        if isinstance(timing.get(name), (int, float)) and math.isfinite(timing[name])}
        output.mkdir(parents=True, exist_ok=False)
        (output / "first.jpg").write_bytes(first_jpeg)
        (output / "last.jpg").write_bytes(last_jpeg)
        with wave.open(str(output / "reply.wav"), "wb") as destination:
            destination.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            destination.writeframes(pcm)
        record.update(success=True, gpu_inference="gateway produced decoded video and non-silent audio; inspect backend provenance separately",
                      first_media_received_s=first, total_received_s=time.monotonic() - start,
                      server_timings=safe_timings, frames=frames, frame_dimensions=dimensions,
                      audio_s=len(pcm) / 2 / rate, sample_rate=rate, rms=rms, clipped_fraction=clipping,
                      decoded_jpeg_count=frames, server_arrival_audio_underflow_s=underflow,
                      audio_video_duration_difference_s=abs(len(pcm) / 2 / rate - frames / fps),
                      packets=packets, recognized_input=transcript, reply="".join(reply_parts),
                      human_audio_lipsync_identity_review="not performed")
    except (Exception, KeyboardInterrupt) as exc:
        record["error"] = safe_error(exc)
    finally:
        stop.set()
        if ping_thread:
            ping_thread.join(timeout=6)
        if session:
            try:
                released = client.json("/api/release", {"session": session}, timeout=15)
                record["lease_released"] = released.get("released") is True
                if not record["lease_released"]:
                    record["release_error"] = "Gateway did not acknowledge own lease release."
            except Exception as exc:
                record["release_error"] = safe_error(exc)
            if not record["lease_released"]:
                record["success"] = False
        if start is not None:
            record["probe_elapsed_including_release_s"] = time.monotonic() - start
    return record


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", action="store_true", help="Actually issue bounded inference requests to an existing job.")
    result.add_argument("--gateway", type=gateway_url, default="http://127.0.0.1:18090")
    result.add_argument("--expected-job-id", help="Required with --run; must match gateway /health.")
    result.add_argument("--token-env", default="FYP_DEMO_KEY", help="Caller-provided token environment variable name.")
    result.add_argument("--text", default="请只说：你好。", help="Short fixed Mandarin text for repeated inference.")
    result.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="16 kHz mono PCM16 WAV, <=30 seconds.")
    result.add_argument("--expected-transcript", default="", help="Optional known reference for the input WAV.")
    result.add_argument("--max-cer", type=float, default=0.25)
    result.add_argument("--image", type=Path, help="Optional JPEG to additionally exercise Qwen vision twice.")
    result.add_argument("--timeout", type=float, default=180, help="Per-read timeout and checked per-turn wall limit (seconds).")
    result.add_argument("--output", type=Path, help="New result directory; defaults to a unique subdirectory of results/.")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    config = {"mode": "run" if args.run else "dry-run", "gateway": args.gateway,
              "expected_job_id": args.expected_job_id, "token_environment_variable": args.token_env,
              "text": args.text, "audio_path": str(args.audio.resolve()),
              "audio_exists": args.audio.is_file(), "image_path": str(args.image.resolve()) if args.image else None,
              "requests": ["text:first_observed", "text:warm_repeat", "audio:first_observed", "audio:warm_repeat"]
              + (["camera:first_observed", "camera:warm_repeat"] if args.image else []),
              "cold_state": "unknown: first observed request may already be warm; no service restart is performed",
              "no_side_effects_without_run": True, "will_not_start_or_release_gpu_allocation": True,
              "result_directory": str(args.output.resolve()) if args.output else "new results/warmup-<UTC timestamp>",
              "camera_validation": "configured" if args.image else "not tested"}
    if not args.run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    if not args.expected_job_id or not re.fullmatch(r"[0-9]+", args.expected_job_id):
        print("--run requires a numeric --expected-job-id.", file=sys.stderr)
        return 2
    if not 5 <= args.timeout <= 300 or not 0 <= args.max_cer <= 1 or not 1 <= len(args.text) <= 100:
        print("Invalid timeout, transcript threshold, or short text length.", file=sys.stderr)
        return 2
    token = os.environ.get(args.token_env, "")
    if not token or "\n" in token or "\r" in token:
        print("Caller token environment variable is missing or invalid; no request sent.", file=sys.stderr)
        return 2
    try:
        from PIL import Image
        audio, metadata = read_audio(args.audio)
        stages = [("text", {"text": args.text}), ("audio", {"audio": base64.b64encode(audio).decode("ascii")})]
        if args.image:
            picture = args.image.read_bytes()
            if len(picture) > 500_000:
                raise ProbeError("Input camera JPEG exceeds 500 KB.")
            image_bytes(picture, Image)
            stages.append(("camera", {"text": "请用一句话描述图片。", "image": base64.b64encode(picture).decode("ascii")}))
        client = Client(args.gateway, token, args.timeout)
        check_health(client, args.expected_job_id)
        folder = args.output or HERE / "results" / ("warmup-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        folder.mkdir(parents=True, exist_ok=False)
        report = {"configuration": config, "input_audio": metadata, "measurements": [], "success": False,
                  "status": "real requests requested; no deployment changes", "limitations": [
                      "First-observed versus repeat is not a controlled cold-start benchmark.",
                      "Fresh lease per turn clears history. Text warms shared TTS/renderer before the first ASR test.",
                      "No real browser/audio-device/camera-device, subjective lip-sync, or identity assessment.",
                      "Health readiness alone does not establish inference success."]}
        for stage, inputs in stages:
            for iteration in range(2):
                record = run_one(client, args, stage, iteration, inputs, folder / (stage + "-" + str(iteration)), Image)
                report["measurements"].append(record)
                (folder / "result.json").write_text(json.dumps(redact(report, token), ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({"stage": stage, "phase": record["phase"], "success": record["success"],
                                  "first_media_received_s": record.get("first_media_received_s"),
                                  "lease_released": record["lease_released"]}, ensure_ascii=False))
                if not record["success"]:
                    print("Probe failed; see sanitized result.json. No further inference requests sent.", file=sys.stderr)
                    return 1
        report["success"] = True
        report["status"] = "inference smoke checks passed; browser and subjective quality remain unverified"
        (folder / "result.json").write_text(json.dumps(redact(report, token), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"success": True, "result": str((folder / "result.json").resolve())}, ensure_ascii=False))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
