"""Measure end-of-speech to first sound / first picture over a real session.

The console's samples are injected as marked frames (one turn per clip). This
probe drives that same path over the internal WebSocket with a real WebRTC
peer, then reports how long after the last speech frame the user actually
hears the first syllable and sees the first new picture:

* ``signal``   - server sent ``avatar_audio_start`` (mouth epoch announced)
* ``audio``    - first non-silent RTP audio frame the peer decoded
* ``video``    - first video frame delivered after that signal
* ``metrics``  - the server-side split from the ``metrics`` message
  (``first_chunk_ms`` / ``commit_to_first_chunk_ms`` / ``first_frame_ms``)

    docker exec -e DH_INTERNAL_API_KEY=... <engine container> \
      env PYTHONPATH=/opt/gateway-site /opt/engine/bin/python \
      /app/engine/tests/latency_probe.py \
      ws://127.0.0.1:8080/internal/ws zh/01.wav --runs 3

The clip is marked (``scripted``) so its own pauses do not split the turn; the
probe's trailing silence is what ends it, exactly like the console's padding.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import inspect
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

FRAME_SAMPLES = 1280  # 80 ms at 16 kHz: the cadence the console uses
FRAME_MS = 80
SAMPLES = Path(__file__).resolve().parents[1] / "assets" / "samples"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as source:
        if source.getsampwidth() != 2:
            raise ValueError("a sample must be signed 16-bit PCM")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        if source.getnchannels() > 1:
            samples = samples.reshape(-1, source.getnchannels())[:, 0]
        rate = source.getframerate()
    if rate == 16000:
        return samples
    # TTS output is 24 kHz; the session takes 16 kHz mono, so resample here
    # rather than refusing a perfectly good recording.
    size = round(len(samples) * 16000 / rate)
    source_x = np.arange(len(samples), dtype=np.float64)
    target_x = np.arange(size, dtype=np.float64) * rate / 16000
    return np.interp(target_x, source_x, samples).astype(np.int16)


class Recorder:
    """Timestamps the first interesting audio/video frame after speech ends."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.t_end: float | None = None
        self.t_signal: float | None = None
        self.t_audio: float | None = None
        self.t_video: float | None = None
        self.audio_frames = 0
        self.video_frames = 0
        self.t_last_video: float | None = None
        self.video_max_gap_ms = 0.0
        # Truncation signature: the host produced a final transcript (and a
        # reply) while the caller was still sending speech.
        self.t_last_speech: float | None = None
        self.t_first_asr_final: float | None = None
        self.t_first_reply: float | None = None
        # Whole-reply shape: the last audible frame and the largest silent
        # stretch inside the reply (a stalling avatar shows up here).
        self.t_last_audio: float | None = None
        self.max_gap_ms = 0.0
        self.asr_finals: list[str] = []
        self.replies: list[str] = []
        # One entry per spoken utterance, so a multi-turn session reports the
        # client-side latency of every turn (the adaptive floor changes it).
        self.per_utterance: list[dict] = []

    def new_utterance(self) -> None:
        """Mark the start of the next utterance; its clock is recorded by t_end."""
        # Clear the global "first seen" stamps too: they gate recording, and a
        # multi-turn session needs one set per turn.
        self.t_end = None
        self.t_signal = None
        self.t_audio = None
        self.t_video = None
        self.per_utterance.append({
            "signal_ms": None, "audio_ms": None, "video_ms": None,
            "reply_span_ms": None, "max_gap_ms": None,
            "t_signal": None, "t_audio": None, "t_video": None,
            "t_last_audio": None, "running_max_gap_ms": 0.0,
            "t_last_video": None, "video_max_gap_ms": 0.0,
        })
        self.t_last_audio = None
        self.max_gap_ms = 0.0

    def _current(self) -> dict | None:
        return self.per_utterance[-1] if self.per_utterance else None

    def audio(self, frame) -> None:
        samples = frame.to_ndarray().reshape(-1).astype(np.float64) / 32768.0
        if not len(samples):
            return
        rms = float(np.sqrt(np.mean(samples * samples)))
        if self.t_end is None:
            return
        now = time.monotonic()
        if rms >= self.threshold:
            current = self._current()
            if self.t_audio is not None and self.t_last_audio is not None:
                gap_ms = (now - self.t_last_audio) * 1000.0
                self.max_gap_ms = max(self.max_gap_ms, gap_ms)
                if current is not None:
                    current["running_max_gap_ms"] = max(current["running_max_gap_ms"], gap_ms)
            self.t_last_audio = now
            if current is not None:
                current["t_last_audio"] = now
        if self.t_audio is not None:
            self.audio_frames += 1
            return
        if rms >= self.threshold:
            self.t_audio = now
            current = self._current()
            if current is not None and current["audio_ms"] is None:
                current["t_audio"] = self.t_audio
        self.audio_frames += 1

    def video(self, frame) -> None:  # noqa: ARG002 - frame body unused
        now = time.monotonic()
        current = self._current()
        if self.t_end is not None and self.t_last_video is not None:
            gap_ms = (now - self.t_last_video) * 1000.0
            self.video_max_gap_ms = max(self.video_max_gap_ms, gap_ms)
            if current is not None:
                current["video_max_gap_ms"] = max(current["video_max_gap_ms"], gap_ms)
        self.t_last_video = now
        if current is not None:
            current["t_last_video"] = now
        self.video_frames += 1
        if self.t_end is None or self.t_video is not None:
            return
        if self.t_signal is not None:
            self.t_video = time.monotonic()
            current = self._current()
            if current is not None and current["video_ms"] is None:
                current["t_video"] = self.t_video

    def signal(self) -> None:
        if self.t_end is None or self.t_signal is not None:
            return
        self.t_signal = time.monotonic()
        current = self._current()
        if current is not None and current["signal_ms"] is None:
            current["t_signal"] = self.t_signal

    def finish_utterance(self, t_end: float) -> None:
        """Stamp the end of the current utterance; its reply is timed later."""
        current = self._current()
        if current is None:
            return
        current["t_end"] = t_end
        self.t_end = t_end  # arm recording for this turn's reply

    def finalize(self) -> None:
        """Turn the per-utterance stamps into milliseconds (call after the wait)."""
        for item in self.per_utterance:
            base = item.get("t_end")
            if base is None:
                continue
            for key, stamp in (("signal_ms", "t_signal"), ("audio_ms", "t_audio"),
                               ("video_ms", "t_video")):
                if item[stamp] is not None and item[key] is None:
                    item[key] = round((item[stamp] - base) * 1000, 1)
            if item["t_audio"] is not None and item["t_last_audio"] is not None:
                item["reply_span_ms"] = round((item["t_last_audio"] - item["t_audio"]) * 1000, 1)
                item["max_gap_ms"] = round(item["running_max_gap_ms"], 1)

    def ms(self, stamp: float | None) -> float | None:
        if stamp is None or self.t_end is None:
            return None
        return round((stamp - self.t_end) * 1000, 1)


async def consume(track, recorder: Recorder) -> None:
    try:
        while True:
            frame = await track.recv()
            if track.kind == "audio":
                recorder.audio(frame)
            else:
                recorder.video(frame)
    except Exception:  # noqa: BLE001 - the peer is closed on purpose
        return


async def one_session(args: argparse.Namespace, utterances: list[np.ndarray]) -> dict:
    """Send different utterances through one connection and preserve context."""
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    recorder = Recorder(args.audio_threshold)
    metrics: list[dict] = []
    errors: list[str] = []
    lines: list[str] = []
    answered = asyncio.Event()

    @peer.on("track")
    def on_track(track) -> None:
        asyncio.ensure_future(consume(track, recorder))

    peer.addTransceiver("audio", direction="recvonly")
    peer.addTransceiver("video", direction="recvonly")
    from urllib.parse import urlencode
    query = "?" + urlencode({"lang": args.lang, "image_id": args.image, "voice_id": args.voice})
    header_kwarg = (
        "additional_headers"
        if "additional_headers" in inspect.signature(websockets.connect).parameters
        else "extra_headers"
    )
    async with websockets.connect(
        args.url + query,
        max_size=None,
        **{header_kwarg: {"Authorization": f"Bearer {args.key}"}},
    ) as socket:
        async def reader() -> None:
            async for raw in socket:
                try:
                    packet = json.loads(raw)
                except Exception as exc:  # noqa: BLE001
                    print(f"  reader: dropped {type(raw).__name__} frame: {exc!r}", flush=True)
                    continue
                if os.environ.get("PROBE_DEBUG"):
                    print(f"  reader: {packet.get('type')}", flush=True)
                kind = packet.get("type")
                if kind == "answer":
                    await peer.setRemoteDescription(
                        RTCSessionDescription(sdp=packet["sdp"], type="answer")
                    )
                    answered.set()
                elif kind == "avatar_audio_start":
                    recorder.signal()
                elif kind == "metrics":
                    metrics.append(packet)
                elif kind == "asr_final":
                    recorder.asr_finals.append(str(packet.get("text") or ""))
                    if recorder.t_first_asr_final is None:
                        recorder.t_first_asr_final = time.monotonic()
                elif kind == "llm_done":
                    text = str(packet.get("text") or "")
                    lines.append(text)
                    recorder.replies.append(text)
                    if recorder.t_first_reply is None:
                        recorder.t_first_reply = time.monotonic()
                elif kind == "command.error":
                    errors.append(str(packet.get("message")))

        reading = asyncio.create_task(reader())
        await peer.setLocalDescription(await peer.createOffer())
        await socket.send(json.dumps({"type": "offer", "sdp": peer.localDescription.sdp}))
        await asyncio.wait_for(answered.wait(), 60)

        silence = np.zeros(FRAME_SAMPLES, dtype="<i2")
        trailing = args.tail_ms // FRAME_MS
        # Several utterances in one session: the adaptive floor learns from the
        # first turns, so the reported per-utterance commit times should shrink.
        per_utterance: list[dict] = []
        turn_asr_before_end: list[bool] = []
        turn_reply_before_end: list[bool] = []
        for utterance, original_pcm in enumerate(utterances):
            pcm = original_pcm
            if args.pause_ms > 0 and 0.0 < args.pause_at < 1.0:
                cut = int(len(pcm) * args.pause_at) // FRAME_SAMPLES * FRAME_SAMPLES
                gap = np.zeros(int(16000 * args.pause_ms / 1000), dtype="<i2")
                pcm = np.concatenate((pcm[:cut], gap, pcm[cut:]))
            body = [pcm[i : i + FRAME_SAMPLES] for i in range(0, len(pcm), FRAME_SAMPLES)]
            plan = [silence] * (args.lead_ms // FRAME_MS) + body
            recorder.new_utterance()
            recorder.t_first_asr_final = None
            recorder.t_first_reply = None
            asr_offset = len(recorder.asr_finals)
            reply_offset = len(recorder.replies)
            metrics_offset = len(metrics)
            started = time.monotonic()
            for index, frame in enumerate(plan):
                if frame.size < FRAME_SAMPLES:
                    frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size))
                command = {
                    "type": "audio",
                    "command_id": f"u{utterance}-{index}",
                    "pcm": base64.b64encode(frame.astype("<i2").tobytes()).decode(),
                    "scripted": not args.unmarked and index >= args.lead_ms // FRAME_MS,
                }
                await socket.send(json.dumps(command))
                due = started + (index + 1) * FRAME_MS / 1000
                await asyncio.sleep(max(0.0, due - time.monotonic()))
            # A commit before this instant means the host cut the utterance short.
            recorder.t_last_speech = time.monotonic()
            recorder.t_end = time.monotonic()
            recorder.finish_utterance(recorder.t_end)
            if args.audio_end:
                # The console commits a marked clip explicitly instead of
                # waiting for its padding, which is what keeps its samples
                # responsive under a silence floor.
                await socket.send(json.dumps({"type": "audio_end", "command_id": f"u{utterance}-end"}))
            for index in range(trailing):
                await socket.send(json.dumps({
                    "type": "audio",
                    "command_id": f"u{utterance}-tail-{index}",
                    "pcm": base64.b64encode(silence.astype("<i2").tobytes()).decode(),
                }))
                due = recorder.t_end + (index + 1) * FRAME_MS / 1000
                await asyncio.sleep(max(0.0, due - time.monotonic()))
            # Let the first chunk, the metrics and the reply land.
            await asyncio.sleep(args.wait)
            recorder.finalize()
            latest = metrics[-1] if len(metrics) > metrics_offset else {}
            asr_texts = [text for text in recorder.asr_finals[asr_offset:] if text]
            reply_texts = [text for text in recorder.replies[reply_offset:] if text]
            asr_before_end = (
                recorder.t_first_asr_final is not None
                and recorder.t_first_asr_final < recorder.t_last_speech
            )
            reply_before_end = (
                recorder.t_first_reply is not None
                and recorder.t_first_reply < recorder.t_last_speech
            )
            turn_asr_before_end.append(asr_before_end)
            turn_reply_before_end.append(reply_before_end)
            per_utterance.append({
                "commit_ms": latest.get("speech_end_to_commit_ms"),
                "first_audio_ms": latest.get("speech_end_to_first_audio_ms"),
                "first_chunk_ms": latest.get("first_chunk_ms"),
                "asr_finals": asr_texts,
                "reply_texts": reply_texts,
                "replies": len(reply_texts),
                "asr_before_end": asr_before_end,
                "reply_before_end": reply_before_end,
                "client_audio_ms": recorder.per_utterance[utterance]["audio_ms"],
                "client_video_ms": recorder.per_utterance[utterance]["video_ms"],
                "client_signal_ms": recorder.per_utterance[utterance]["signal_ms"],
                "client_reply_span_ms": recorder.per_utterance[utterance]["reply_span_ms"],
                "client_max_gap_ms": recorder.per_utterance[utterance]["max_gap_ms"],
                "client_video_max_gap_ms": round(
                    recorder.per_utterance[utterance]["video_max_gap_ms"], 1),
            })
        reading.cancel()
        await peer.close()

    last = metrics[-1] if metrics else {}
    return {
        "signal_ms": recorder.ms(recorder.t_signal),
        "audio_ms": recorder.ms(recorder.t_audio),
        "video_ms": recorder.ms(recorder.t_video),
        "first_chunk_ms": last.get("first_chunk_ms"),
        "commit_to_first_chunk_ms": last.get("commit_to_first_chunk_ms"),
        "commit_ms": last.get("commit_ms"),
        "first_frame_ms": last.get("first_frame_ms"),
        "liveact_ms": last.get("liveact_ms"),
        "audio_frames": recorder.audio_frames,
        "video_frames": recorder.video_frames,
        "replies": len([text for text in lines if text]),
        "asr_finals": [text for text in recorder.asr_finals if text],
        "reply_texts": [text for text in recorder.replies if text],
        "reply_before_end": any(turn_reply_before_end),
        "asr_before_end": any(turn_asr_before_end),
        "per_utterance": per_utterance,
        "errors": errors,
    }


async def one_run(args: argparse.Namespace, pcm: np.ndarray) -> dict:
    """Backward-compatible entry point for repeated identical utterances."""
    return await one_session(args, [pcm] * args.utterances)


def summarize(runs: list[dict]) -> None:
    print(f"runs={len(runs)}")
    for key in ("signal_ms", "audio_ms", "video_ms", "commit_ms",
                "first_chunk_ms", "commit_to_first_chunk_ms", "first_frame_ms"):
        values = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
        if not values:
            print(f"  {key}: n/a")
            continue
        median = statistics.median(values)
        print(f"  {key}: min={min(values)} median={median} max={max(values)}")
    for index, run in enumerate(runs):
        print(f"  run{index + 1}: signal={run['signal_ms']} audio={run['audio_ms']} "
              f"video={run['video_ms']} chunk={run['first_chunk_ms']} "
              f"fragments={len(run['asr_finals'])} replies={run['replies']} "
              f"frames={run['video_frames']} errors={run['errors']}")
        if run["asr_finals"] or run["reply_texts"]:
            print(f"    asr={run['asr_finals']}")
            print(f"    replies={run['reply_texts']}")
        if run["reply_before_end"] or run["asr_before_end"]:
            print(f"    TRUNCATED: asr_before_end={run['asr_before_end']} "
                  f"reply_before_end={run['reply_before_end']}")
    for index, item in enumerate(runs[0].get("per_utterance", []) if runs else []):
        print(f"  utterance{index + 1}: commit={item['commit_ms']} "
              f"server_first_audio={item['first_audio_ms']} chunk={item['first_chunk_ms']} "
              f"client_audio={item['client_audio_ms']} client_video={item['client_video_ms']} "
              f"reply_span={item['client_reply_span_ms']} gap={item['client_max_gap_ms']} "
              f"asr_finals={item['asr_finals']}")


async def main_async(args: argparse.Namespace) -> int:
    path = Path(args.artifact) if args.artifact else SAMPLES / args.sample
    pcm = read_wav(path)
    if args.speed and args.speed != 1.0:
        size = max(1, int(len(pcm) / args.speed))
        source_x = np.arange(len(pcm), dtype=np.float64)
        target_x = np.arange(size, dtype=np.float64) * args.speed
        pcm = np.interp(target_x, source_x, pcm).astype(np.int16)
    runs = []
    for _ in range(args.runs):
        runs.append(await one_run(args, pcm))
        await asyncio.sleep(args.between)
    summarize(runs)
    if args.output:
        Path(args.output).write_text(json.dumps(runs, ensure_ascii=False, indent=2))
    return 1 if any(run["errors"] or not run["replies"] for run in runs) else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8080/internal/ws")
    parser.add_argument("sample", nargs="?", default="zh/01.wav")
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--voice", default="voice_native_default")
    parser.add_argument("--image", default="img_native_default")
    parser.add_argument("--output", default="")
    parser.add_argument("--key", default=os.environ.get("DH_INTERNAL_API_KEY", ""))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--between", type=float, default=3.0)
    parser.add_argument("--lead-ms", type=int, default=400)
    parser.add_argument("--tail-ms", type=int, default=1600)
    parser.add_argument("--wait", type=float, default=14.0)
    parser.add_argument("--audio-threshold", type=float, default=0.01)
    # A real recording instead of a shipped sample; `--pause-ms`/`--pause-at`
    # splice silence into it to model a mid-sentence breath, and `--speed`
    # resamples to test faster and slower speakers.
    parser.add_argument("--artifact", default="")
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--pause-at", type=float, default=0.5)
    parser.add_argument("--speed", type=float, default=1.0)
    # Several utterances in one session, to watch the adaptive floor settle.
    parser.add_argument("--utterances", type=int, default=1)
    # Send the console's explicit end-of-clip command after each utterance.
    parser.add_argument("--audio-end", action="store_true")
    # The console marks a clip so its own pauses hold the floor; a real
    # microphone does not, so the unmarked run is the user-facing number.
    parser.add_argument("--unmarked", action="store_true")
    args = parser.parse_args()
    if args.lang == "hi" and args.voice == "voice_native_default":
        args.voice = "voice_native_hi"
    if not args.key:
        print("DH_INTERNAL_API_KEY is required", file=sys.stderr)
        return 2
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
