"""Avatar-Forever real-time digital-human service.

Speaks the same HTTP/SSE/HLS protocol as the SoulX-LiveAct experiment service
(``/api/preparations``, ``/api/runs``, ``/api/runs/{id}/audio``,
``/api/runs/{id}/audio/finish``, ``/api/runs/{id}/events``,
``/api/runs/{id}/cancel``, ``/stream/{id}/live.m3u8``), so the main Roadmap
server can switch between the two avatars with ``LIVEACT_BASE_URL`` only.

Run inside ``third_party/avatarforever/.venv``::

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/avatarforever_server.py --port 5002
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402

log = logging.getLogger("avatarforever.server")

DEFAULT_CKPT = str(ROOT / "models/AvatarForever/avatarforever-ltx-2.3-22b.safetensors")
DEFAULT_GEMMA = str(ROOT / "models/gemma-3-12b-it-qat-q4_0-unquantized")
DEFAULT_IMAGE = str(ROOT / "avatar/assets/default_avatar.png")
RUNS_ROOT = ROOT / "logs/avatarforever_runs"
M3U8_NAME = "live.m3u8"
AUDIO_SR = 16000
FPS = 25
FRAME_MAGIC = b"AVF1"
FRAME_HEADER = struct.Struct("!4sIIHHI")
FRAME_END_INDEX = 0xFFFFFFFF


# --------------------------------------------------------------------------- events
class EventChannel:
    """Ordered SSE event log with replay (mirrors LiveAct's RunEvent channel)."""

    TERMINAL = {"completed", "cancelled", "failed"}

    def __init__(self) -> None:
        self._events: list[tuple[int, str, dict]] = []
        self._cond = threading.Condition()
        self.closed = False

    def publish(self, event: str, **payload) -> None:
        with self._cond:
            seq = len(self._events) + 1
            self._events.append((seq, event, payload))
            if event in self.TERMINAL:
                self.closed = True
            self._cond.notify_all()

    def wait_after(self, seq: int, timeout: float) -> list[tuple[int, str, dict]]:
        with self._cond:
            if len(self._events) <= seq and not self.closed:
                self._cond.wait(timeout)
            return self._events[seq:]

    @staticmethod
    def format(seq: int, event: str, payload: dict) -> str:
        return f"id: {seq}\nevent: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class FrameBus:
    """Binary AVF1 JPEG stream (same layout as SoulX-LiveAct ``/frames``)."""

    def __init__(self) -> None:
        self.records: list[bytes] = []
        self._cond = threading.Condition()
        self.closed = False

    def push(self, record: bytes) -> None:
        with self._cond:
            self.records.append(record)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()

    def wait_from(self, start: int, timeout: float) -> list[bytes]:
        with self._cond:
            if start < len(self.records):
                return self.records[start:]
            if self.closed:
                return []
            self._cond.wait(timeout)
            return self.records[start:]


def pack_frame(index: int, pts_ms: int, width: int, height: int, jpeg: bytes) -> bytes:
    return FRAME_HEADER.pack(FRAME_MAGIC, index, pts_ms, width, height, len(jpeg)) + jpeg


# --------------------------------------------------------------------------- run
class Run:
    def __init__(self, run_id: str, directory: Path, *, stream_sr: int, prompt: str, seed: int) -> None:
        self.id = run_id
        self.dir = directory
        self.hls_dir = directory / "hls"
        self.hls_dir.mkdir(parents=True, exist_ok=True)
        self.stream_sr = stream_sr
        self.prompt = prompt
        self.seed = seed
        self.channel = EventChannel()
        self.frames = FrameBus()
        self.created = time.perf_counter()
        # audio buffer: float32 @16k
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_cond = threading.Condition()
        self._resampler = None
        self.audio_finished = False
        self.cancelled = False
        self.total_in_samples = 0
        self.state = "queued"

    # ---- audio in
    def append_pcm16(self, data: bytes, sr: int) -> float:
        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        self.total_in_samples += len(pcm)
        if sr != AUDIO_SR:
            import soxr

            if self._resampler is None:
                self._resampler = soxr.ResampleStream(sr, AUDIO_SR, 1, dtype="float32")
            pcm = self._resampler.resample_chunk(pcm)
        with self._buf_cond:
            self._buf = np.concatenate([self._buf, pcm.astype(np.float32)])
            self._buf_cond.notify_all()
        return self.total_in_samples / sr

    def finish_audio(self) -> None:
        with self._buf_cond:
            if self._resampler is not None:
                tail = self._resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                if len(tail):
                    self._buf = np.concatenate([self._buf, tail.astype(np.float32)])
            self.audio_finished = True
            self._buf_cond.notify_all()

    def cancel(self) -> None:
        with self._buf_cond:
            self.cancelled = True
            self._buf_cond.notify_all()

    def take_chunk(self, n: int, *, max_wait: float) -> Optional[np.ndarray]:
        """Block until ``n`` samples are available (or audio finished). None => nothing left / cancelled."""
        deadline = time.monotonic() + max_wait
        with self._buf_cond:
            while True:
                if self.cancelled:
                    return None
                if len(self._buf) >= n:
                    out, self._buf = self._buf[:n], self._buf[n:]
                    return out
                if self.audio_finished:
                    if len(self._buf) == 0:
                        return None
                    out = np.zeros(n, dtype=np.float32)
                    out[: len(self._buf)] = self._buf
                    self._buf = self._buf[:0]
                    return out
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # producer stalled (TTS slower than real time): keep lips moving with what we have
                    out = np.zeros(n, dtype=np.float32)
                    out[: len(self._buf)] = self._buf
                    self._buf = self._buf[:0]
                    return out
                self._buf_cond.wait(remaining)

    def buffered_seconds(self) -> float:
        with self._buf_cond:
            return len(self._buf) / AUDIO_SR


# --------------------------------------------------------------------------- HLS muxer
class HlsMuxer:
    """ffmpeg: raw RGB frames (stdin) + s16le audio (extra pipe) -> muxed mpegts HLS."""

    def __init__(self, out_dir: Path, width: int, height: int, fps: int, segment_frames: int = 8) -> None:
        self.out_dir = out_dir
        ar, aw = os.pipe()
        seg_sec = segment_frames / fps
        cmd = [
            "ffmpeg", "-y", "-loglevel", "warning",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-thread_queue_size", "1024", "-f", "s16le", "-ar", str(AUDIO_SR), "-ac", "1", "-i", f"pipe:{ar}",
            "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "64k", "-af", "aresample=async=1:first_pts=0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", "-tune", "zerolatency",
            "-g", str(segment_frames), "-keyint_min", str(segment_frames), "-sc_threshold", "0",
            "-f", "hls", "-hls_time", f"{seg_sec:.3f}", "-hls_list_size", "0", "-hls_segment_type", "mpegts",
            "-hls_flags", "independent_segments", str(out_dir / M3U8_NAME),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, pass_fds=(ar,), stderr=subprocess.PIPE)
        os.close(ar)
        self._aw = os.fdopen(aw, "wb", buffering=0)
        self._aq: "list[Optional[bytes]]" = []
        self._acond = threading.Condition()
        self._athread = threading.Thread(target=self._audio_writer, daemon=True)
        self._athread.start()

    def _audio_writer(self) -> None:
        while True:
            with self._acond:
                while not self._aq:
                    self._acond.wait()
                item = self._aq.pop(0)
            if item is None:
                break
            try:
                self._aw.write(item)
            except (BrokenPipeError, ValueError):
                break
        try:
            self._aw.close()
        except Exception:
            pass

    def write(self, frames: np.ndarray, pcm16k: np.ndarray) -> None:
        pcm16 = (np.clip(pcm16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with self._acond:
            self._aq.append(pcm16)
            self._acond.notify()
        self.proc.stdin.write(np.ascontiguousarray(frames).tobytes())
        self.proc.stdin.flush()

    def playlist_ready(self) -> bool:
        p = self.out_dir / M3U8_NAME
        return p.is_file() and p.stat().st_size > 0

    def close(self, *, kill: bool = False) -> None:
        with self._acond:
            self._aq.append(None)
            self._acond.notify()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if kill:
            self.proc.kill()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        err = self.proc.stderr.read().decode(errors="ignore").strip() if self.proc.stderr else ""
        if err:
            log.warning("ffmpeg: %s", err[-500:])


# --------------------------------------------------------------------------- worker
class AvatarWorker:
    """Owns the GPU model and executes one run at a time on a dedicated thread."""

    def __init__(self, args) -> None:
        self.args = args
        self.avatar = None
        self.first_frame_jpeg: bytes = b""
        self.runs: dict[str, Run] = {}
        self.active: Optional[Run] = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self.ready = threading.Event()
        self.load_error: Optional[str] = None
        threading.Thread(target=self._thread_main, daemon=True, name="avatar-worker").start()

    # ---- lifecycle
    def _thread_main(self) -> None:
        try:
            self._load()
        except Exception as exc:  # noqa: BLE001
            log.exception("model load failed")
            self.load_error = str(exc)
            return
        self.ready.set()
        while True:
            self._wake.wait()
            self._wake.clear()
            while True:
                with self._lock:
                    run = self.active
                if run is None or run.state != "queued":
                    break
                try:
                    self._execute(run)
                except Exception as exc:  # noqa: BLE001
                    log.exception("run %s failed", run.id)
                    run.state = "failed"
                    run.channel.publish("failed", error=str(exc))
                finally:
                    with self._lock:
                        if self.active is run:
                            self.active = None

    def _load(self) -> None:
        import cv2
        import torch

        from avatar.streaming import StreamingAvatar

        quant = None
        if self.args.fp8:
            from ltx_core.quantization import QuantizationPolicy

            quant = QuantizationPolicy.fp8_cast()
        self.avatar = StreamingAvatar(
            checkpoint_path=self.args.ckpt, gemma_root=self.args.gemma, prompt=self.args.prompt,
            image_path=self.args.image, height=self.args.height, width=self.args.width,
            chunk_latent_frames=self.args.chunk, seed=self.args.seed, quantization=quant,
            device="cuda:0", decode_prefix_latent_frames=self.args.decode_prefix,
        )
        self._cv2 = cv2
        frame0 = self.avatar.bootstrap_frames[-1]
        self.first_frame_jpeg = self._jpeg(frame0)
        log.info("worker ready: %dx%d K=%d, GPU mem %.1f GB", self.args.width, self.args.height, self.args.chunk,
                 torch.cuda.memory_allocated() / 1e9)

    def _jpeg(self, rgb: np.ndarray) -> bytes:
        ok, jpg = self._cv2.imencode(".jpg", self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR),
                                     [self._cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else b""

    # ---- API
    def submit(self, run: Run) -> None:
        with self._lock:
            prev = self.active
            self.runs[run.id] = run
            self.active = run
        if prev is not None and prev.state in {"queued", "running"}:
            log.info("pre-empting run %s with %s", prev.id, run.id)
            prev.cancel()
        self._wake.set()

    def cancel(self, run_id: str) -> bool:
        run = self.runs.get(run_id)
        if run is None:
            return False
        run.cancel()
        return True

    # ---- execution
    def _execute(self, run: Run) -> None:
        av = self.avatar
        run.state = "running"
        t0 = time.perf_counter()
        (run.dir / "first-frame.jpg").write_bytes(self.first_frame_jpeg)
        run.channel.publish(
            "first_frame",
            inline_jpeg_base64=base64.b64encode(self.first_frame_jpeg).decode("ascii"),
            inline_jpeg_mime_type="image/jpeg",
            server_ttff_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        av.reset_history()
        run.frames.push(pack_frame(0, 0, av.width, av.height, self.first_frame_jpeg))
        idx = 0
        frame_i = 1
        motion_i = 0
        try:
            while not run.cancelled:
                chunk = run.take_chunk(av.chunk_samples, max_wait=(4.0 if idx == 0 else self.args.stall_wait))
                if chunk is None:
                    break
                ts = time.perf_counter()
                frames = av.step(chunk)
                for rgb in frames:
                    jpg = self._jpeg(rgb)
                    pts_ms = int(round(motion_i * 1000.0 / FPS))
                    run.frames.push(pack_frame(frame_i, pts_ms, av.width, av.height, jpg))
                    frame_i += 1
                    motion_i += 1
                idx += 1
                run.channel.publish(
                    "chunk", index=idx, role="steady", frames=int(frames.shape[0]),
                    elapsed_ms=round((time.perf_counter() - ts) * 1000, 1),
                    buffered_audio_s=round(run.buffered_seconds(), 2), hls_ready=False,
                )
        finally:
            run.frames.push(pack_frame(FRAME_END_INDEX, 0, av.width, av.height, b""))
            run.frames.close()
        if run.cancelled:
            run.state = "cancelled"
            run.channel.publish("cancelled", chunks=idx)
        else:
            run.state = "completed"
            run.channel.publish("completed", chunks=idx, elapsed_ms=round((time.perf_counter() - t0) * 1000, 1))
        log.info("run %s %s after %d chunks (%.1fs)", run.id, run.state, idx, time.perf_counter() - t0)


# --------------------------------------------------------------------------- app
def build_app(args) -> FastAPI:
    app = FastAPI(title="Avatar-Forever realtime service")
    worker = AvatarWorker(args)
    preparations: dict[str, dict] = {}

    def require_ready() -> None:
        if worker.load_error:
            raise HTTPException(status_code=500, detail=f"model failed to load: {worker.load_error}")
        if not worker.ready.is_set():
            raise HTTPException(status_code=503, detail="model is still loading")

    @app.get("/health")
    async def health():
        return {"ok": worker.ready.is_set(), "error": worker.load_error, "backend": "avatarforever",
                "resolution": f"{args.width}x{args.height}", "chunk_latent_frames": args.chunk,
                "active_run": worker.active.id if worker.active else None}

    @app.post("/api/preparations")
    async def create_preparation(request: Request):
        body = await request.json() if "json" in (request.headers.get("content-type") or "") else {}
        pid = uuid.uuid4().hex[:24]
        preparations[pid] = {"preparation_id": pid, "params": body}
        return JSONResponse({"preparation_id": pid, "status_url": f"/api/preparations/{pid}"}, status_code=202)

    @app.get("/api/preparations/{pid}")
    async def preparation_status(pid: str):
        if pid not in preparations:
            raise HTTPException(status_code=404, detail="preparation not found")
        if worker.load_error:
            return {"preparation_id": pid, "status": "failed", "error": worker.load_error}
        return {"preparation_id": pid, "status": "ready" if worker.ready.is_set() else "loading",
                "backend": "avatarforever"}

    @app.post("/api/runs")
    async def create_run(request: Request):
        require_ready()
        form = await request.form()
        params = {k: v for k, v in form.items() if isinstance(v, str)}
        streaming = str(params.get("streaming_audio", "false")).lower() in {"1", "true", "yes"}
        run_id = uuid.uuid4().hex[:24]
        directory = RUNS_ROOT / run_id
        directory.mkdir(parents=True, exist_ok=True)
        run = Run(run_id, directory, stream_sr=int(params.get("stream_audio_sample_rate", 24000)),
                  prompt=params.get("prompt", ""), seed=int(params.get("seed", 0) or 0))
        (directory / "config.json").write_text(json.dumps({**params, "streaming_audio": streaming}, ensure_ascii=False))
        upload = form.get("audio")
        if upload is not None and not isinstance(upload, str):
            data = await upload.read()
            with wave.open(io.BytesIO(data)) as w:
                sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
                pcm = np.frombuffer(w.readframes(n), dtype=np.int16)
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(1).astype(np.int16)
            run.append_pcm16(pcm.tobytes(), sr)
            run.finish_audio()
        elif not streaming:
            raise HTTPException(status_code=400, detail="either streaming_audio=true or an audio file is required")
        worker.submit(run)
        return JSONResponse({"run_id": run_id, "events_url": f"/api/runs/{run_id}/events",
                             "first_frame_url": f"/api/runs/{run_id}/first-frame.jpg"}, status_code=202)

    def get_run(run_id: str) -> Run:
        run = worker.runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    @app.post("/api/runs/{run_id}/audio")
    async def append_audio(run_id: str, request: Request):
        run = get_run(run_id)
        if run.audio_finished:
            raise HTTPException(status_code=409, detail="stream audio is already finished")
        sr = int(request.headers.get("X-Audio-Sample-Rate", str(run.stream_sr)))
        data = await request.body()
        if not data or len(data) % 2:
            raise HTTPException(status_code=409, detail="non-empty int16-aligned PCM body is required")
        total = run.append_pcm16(data, sr)
        return JSONResponse({"accepted_bytes": len(data), "total_audio_seconds": total}, status_code=202)

    @app.post("/api/runs/{run_id}/audio/finish")
    async def finish_audio(run_id: str):
        run = get_run(run_id)
        run.finish_audio()
        return {"status": "audio_finished", "total_audio_seconds": run.total_in_samples / run.stream_sr}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str):
        if not worker.cancel(run_id):
            raise HTTPException(status_code=404, detail="run not found")
        return {"status": "cancelling", "run_id": run_id}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request):
        run = get_run(run_id)
        try:
            after = int(request.headers.get("Last-Event-ID") or request.query_params.get("after", "0"))
        except ValueError:
            after = 0

        async def gen():
            seq = after
            while True:
                events = await asyncio.to_thread(run.channel.wait_after, seq, 15.0)
                if not events:
                    yield ": keep-alive\n\n"
                    continue
                for s, ev, payload in events:
                    seq = s
                    yield EventChannel.format(s, ev, payload)
                    if ev in EventChannel.TERMINAL:
                        return

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @app.get("/api/runs/{run_id}/frames")
    async def run_frames(run_id: str, request: Request):
        run = get_run(run_id)
        try:
            after = int(request.query_params.get("after", "0"))
        except ValueError:
            after = 0

        async def gen():
            pos = max(0, after)
            while True:
                batch = await asyncio.to_thread(run.frames.wait_from, pos, 15.0)
                if not batch:
                    if run.frames.closed:
                        return
                    continue
                for rec in batch:
                    yield rec
                    pos += 1
                if run.frames.closed and pos >= len(run.frames.records):
                    return

        return StreamingResponse(gen(), media_type="application/octet-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @app.get("/api/runs/{run_id}/first-frame.jpg")
    async def first_frame(run_id: str):
        run = get_run(run_id)
        p = run.dir / "first-frame.jpg"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="not ready")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/stream/{run_id}/{filename}")
    async def stream_file(run_id: str, filename: str):
        run = get_run(run_id)
        if "/" in filename or filename.startswith("."):
            raise HTTPException(status_code=400, detail="bad filename")
        p = run.hls_dir / filename
        if not p.is_file():
            raise HTTPException(status_code=404, detail="artifact not ready")
        media = "application/vnd.apple.mpegurl" if filename.endswith(".m3u8") else "video/mp2t"
        return Response(p.read_bytes(), media_type=media, headers={"Cache-Control": "no-store"})

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("AF_PORT", 5002)))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ckpt", default=os.environ.get("AF_CKPT", DEFAULT_CKPT))
    ap.add_argument("--gemma", default=os.environ.get("AF_GEMMA", DEFAULT_GEMMA))
    ap.add_argument("--image", default=os.environ.get("AF_IMAGE", DEFAULT_IMAGE))
    ap.add_argument("--prompt", default=os.environ.get("AF_PROMPT", None))
    ap.add_argument("--width", type=int, default=int(os.environ.get("AF_W", 320)))
    ap.add_argument("--height", type=int, default=int(os.environ.get("AF_H", 512)))
    ap.add_argument("--chunk", type=int, default=int(os.environ.get("AF_K", 4)), help="latent frames per AR chunk")
    ap.add_argument("--decode-prefix", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp8", action="store_true", default=os.environ.get("AF_FP8", "0") == "1")
    ap.add_argument("--stall-wait", type=float, default=2.0,
                    help="seconds to wait for more TTS audio before padding a chunk with silence")
    args = ap.parse_args()
    if args.prompt is None:
        from avatar.streaming import DEFAULT_PROMPT

        args.prompt = DEFAULT_PROMPT
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    # keep the disk tidy: drop old run artifacts
    for old in sorted(RUNS_ROOT.iterdir(), key=lambda p: p.stat().st_mtime)[:-50]:
        shutil.rmtree(old, ignore_errors=True)
    import uvicorn

    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
