"""Roadmap-compatible HTTP facade for VoxCPM2 served by vLLM-Omni.

Roadmap's TTS client (``server/tts/cosyvoice_client.py``) speaks the CosyVoice
surface implemented by ``scripts/voxcpm_server.py``::

    GET    /info
    GET    /speakers
    POST   /tts       -> chunked int16 mono PCM
    POST   /clone     -> register reference audio (no transcript required)
    DELETE /speakers/{spk_id}

vLLM-Omni exposes the OpenAI surface instead: ``POST /v1/audio/speech`` (raw
PCM streaming) and ``GET/POST/DELETE /v1/audio/voices``.  This process keeps
Roadmap unchanged while the model runs in the engine.

Three decisions worth knowing before editing this file:

* ``voices_voxcpm/`` (``scripts/chatterbox_voices.py``) stays the single source
  of truth, so one set of clones serves both ``VOXCPM_BACKEND=python`` and
  ``VOXCPM_BACKEND=omni`` and ``/clone`` keeps its current semantics.  Voices
  are mirrored into the engine lazily, on first synthesis.
* Mirroring (rather than passing ``ref_audio`` per request) matters because the
  VoxCPM2 talker only reuses its cross-request speaker cache for requests that
  carry a registered voice name; ``ref_audio`` re-encodes the reference audio
  for every fragment.
* The engine streams native-rate PCM (48 kHz for VoxCPM2) and its adapter
  rejects ``sample_rate`` overrides, so the 24 kHz the pipeline expects is
  produced here.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import logging
import os
import re
import sys
import time
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soxr
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chatterbox_voices import MAX_UPLOAD_BYTES, VoiceStore  # noqa: E402

log = logging.getLogger("voxcpm_omni_proxy")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
# 天城文、汉字和中文标点都留下，与 scripts/voxcpm_server.py 的过滤规则一致，
# 免得同一个片段在两个后端上合成出不同的东西。
_KEEP = re.compile(
    r"[^\u0900-\u097F\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u0020-\u007E\u2018-\u201D…।॥]+"
)
_VOICE_CACHE_SEC = 5.0


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8105
    engine_url: str = "http://127.0.0.1:8106"
    model: str = "voxcpm2"
    sample_rate: int = 24000
    native_sample_rate: int = 48000
    timeout: float = 120.0
    voices_dir: Path = ROOT / "voices_voxcpm"
    speaker_id: str = "spk_hindi_video_783e"
    speaker_name: str = "Hindi 视频女生（VoxCPM2）"
    reference_wav: str = ""
    reference_text: str = ""
    consent: str = "roadmap-local-reference"
    prewarm: bool = True


class TTSReq(BaseModel):
    text: str
    speed: float | None = None
    preempt: bool = False
    spk_id: str | None = None
    instruct: str | None = None
    emotion: str | None = None


def _builtin_prompt_text(settings: Settings, reference_wav: Path) -> str:
    """Transcript for the built-in voice, same lookup order as voxcpm_server.py."""
    text = (settings.reference_text or "").strip()
    if not text:
        for candidate in (
            reference_wav.with_suffix(".txt"),
            settings.voices_dir / "hindi_builtin_prompt.txt",
        ):
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                break
    return text[:2000]


def _sanitize(text: str) -> str:
    return _KEEP.sub(" ", text or "").strip()


class Engine:
    """Thin async client for the bits of the engine this facade uses."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self._voices: set[str] = set()
        self._voices_at = 0.0
        self._lock = asyncio.Lock()
        self._inflight: dict[str, set[httpx.Response]] = {}

    def _url(self, path: str) -> str:
        return f"{self.settings.engine_url.rstrip('/')}{path}"

    @staticmethod
    def detail(response: httpx.Response) -> str:
        """Human-readable engine error. Works for unread streaming responses too."""
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001 - unread stream, empty body, non-JSON
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
            if payload.get("detail"):
                return str(payload["detail"])
        try:
            text = response.text
        except Exception:  # noqa: BLE001 - body still unread
            text = ""
        return (text or "").strip()[:400] or f"engine returned {response.status_code}"

    async def voices(self, *, force: bool = False) -> set[str]:
        if not force and time.monotonic() - self._voices_at < _VOICE_CACHE_SEC:
            return self._voices
        response = await self.client.get(self._url("/v1/audio/voices"))
        response.raise_for_status()
        payload = response.json()
        self._voices = {str(name) for name in payload.get("voices", [])}
        self._voices_at = time.monotonic()
        return self._voices

    async def register(self, name: str, meta: dict, wav_path: Path) -> None:
        """Mirror one reference wav into the engine so synthesis hits its cache."""
        if not self.settings.consent:
            raise RuntimeError("VOXCPM_OMNI_CONSENT must not be empty")
        async with self._lock:
            if name in await self.voices(force=True):
                return
            data = {
                "name": name,
                "consent": self.settings.consent,
                "speaker_description": str(meta.get("name") or name),
            }
            prompt_text = str(meta.get("prompt_text") or "").strip()
            if prompt_text:
                data["ref_text"] = prompt_text
            files = {"audio_sample": (wav_path.name, wav_path.read_bytes(), "audio/wav")}
            response = await self.client.post(
                self._url("/v1/audio/voices"),
                data=data,
                files=files,
                timeout=httpx.Timeout(self.settings.timeout, connect=5.0),
            )
            if response.status_code >= 400:
                raise RuntimeError(self.detail(response))
            self._voices = set()
            self._voices_at = 0.0
            log.info("registered voice %s in the engine (%s)", name, prompt_text and "with ref_text" or "audio only")

    async def forget(self, name: str) -> None:
        try:
            await self.client.delete(self._url(f"/v1/audio/voices/{name}"))
        except httpx.HTTPError as exc:  # engine gone or voice never mirrored
            log.warning("engine delete for %s failed: %s", name, exc)
        self._voices = set()
        self._voices_at = 0.0

    async def abort(self, name: str) -> None:
        """Drop in-flight generations for one voice, like the Python backend's preempt."""
        pending = list(self._inflight.get(name, ()))
        for response in pending:
            try:
                await response.aclose()
            except Exception:  # noqa: BLE001 - closing a half-read stream can fail
                pass

    def track(self, name: str, response: httpx.Response) -> None:
        self._inflight.setdefault(name, set()).add(response)

    def untrack(self, name: str, response: httpx.Response) -> None:
        group = self._inflight.get(name)
        if group is None:
            return
        group.discard(response)
        if not group:
            self._inflight.pop(name, None)


def parse_args(argv: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("VOXCPM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("VOXCPM_PORT", "8105")))
    parser.add_argument(
        "--engine-url",
        default=os.getenv("VOXCPM_OMNI_BASE_URL", "") or f"http://127.0.0.1:{os.getenv('VOXCPM_OMNI_PORT', '8106')}",
    )
    parser.add_argument("--model", default=os.getenv("VOXCPM_OMNI_SERVED_MODEL", "voxcpm2"))
    parser.add_argument("--sample-rate", type=int, default=int(os.getenv("TTS_SAMPLE_RATE", "24000")))
    parser.add_argument(
        "--native-sample-rate", type=int, default=int(os.getenv("VOXCPM_OMNI_NATIVE_SR", "48000"))
    )
    parser.add_argument("--timeout", type=float, default=float(os.getenv("VOXCPM_OMNI_REQUEST_TIMEOUT", "120")))
    parser.add_argument("--voices-dir", type=Path, default=Path(os.getenv("VOXCPM_VOICES_DIR", "voices_voxcpm")))
    parser.add_argument(
        "--speaker-id",
        default=os.getenv("HI_TTS_SPK_ID") or os.getenv("TTS_SPK_ID") or "spk_hindi_video_783e",
    )
    parser.add_argument("--speaker-name", default=os.getenv("VOXCPM_SPEAKER_NAME", "Hindi 视频女生（VoxCPM2）"))
    parser.add_argument("--reference-wav", default=os.getenv("VOXCPM_REF_WAV", ""))
    parser.add_argument("--reference-text", default=os.getenv("VOXCPM_REF_TEXT", ""))
    parser.add_argument("--consent", default=os.getenv("VOXCPM_OMNI_CONSENT", "roadmap-local-reference"))
    parser.add_argument("--no-prewarm", action="store_true", default=os.getenv("VOXCPM_OMNI_PREWARM", "1") == "0")
    args = parser.parse_args(argv)
    settings = Settings(
        host=args.host,
        port=args.port,
        engine_url=args.engine_url,
        model=args.model,
        sample_rate=args.sample_rate,
        native_sample_rate=args.native_sample_rate,
        timeout=args.timeout,
        voices_dir=args.voices_dir.expanduser().resolve(),
        speaker_id=args.speaker_id,
        speaker_name=args.speaker_name,
        reference_wav=args.reference_wav,
        reference_text=args.reference_text,
        consent=args.consent,
        prewarm=not args.no_prewarm,
    )
    return settings


def create_app(settings: Settings) -> FastAPI:
    reference_wav = Path(settings.reference_wav).expanduser() if settings.reference_wav else None
    if reference_wav is not None and not reference_wav.is_file():
        raise SystemExit(f"reference audio for {settings.speaker_id} not found: {reference_wav}")
    store = VoiceStore(
        settings.voices_dir,
        settings.speaker_id,
        settings.speaker_name,
        reference_wav or settings.voices_dir / "missing-reference.wav",
        _builtin_prompt_text(settings, reference_wav) if reference_wav else "",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=5.0, write=30.0, pool=5.0),
            limits=httpx.Limits(max_connections=8),
        )
        engine = Engine(settings, client)
        app.state.engine = engine
        try:
            if reference_wav is not None:
                meta, wav_path = store.get(settings.speaker_id)
                await engine.register(settings.speaker_id, meta, wav_path)
            if settings.prewarm and reference_wav is not None:
                await _probe_native_rate(settings, engine, store)
        except (httpx.HTTPError, RuntimeError) as exc:
            log.warning("engine warmup skipped: %s", exc)
        yield
        await client.aclose()

    app = FastAPI(title="VoxCPM2 vLLM-Omni facade", lifespan=lifespan)
    # 路由只依赖 state；lifespan 只负责建引擎客户端，测试可以直接替换 engine。
    app.state.settings = settings
    app.state.store = store

    @app.get("/info")
    async def info(request: Request) -> dict:
        active = request.app.state.settings
        return {
            "sample_rate": active.sample_rate,
            "native_sample_rate": active.native_sample_rate,
            "model": "VoxCPM2",
            "engine": "vllm-omni",
            "model_name": active.model,
            "default_spk": active.speaker_id,
            "streaming": True,
            "clone": True,
            "clone_requires_text": False,
            "voices_dir": str(active.voices_dir),
        }

    @app.get("/speakers")
    async def speakers(request: Request) -> dict:
        active = request.app.state.settings
        return {"default": active.speaker_id, "speakers": request.app.state.store.list()}

    @app.post("/clone")
    async def clone(
        request: Request,
        file: UploadFile = File(...),
        name: str = Form(""),
        prompt_text: str = Form(""),
        spk_id: str = Form(""),
    ) -> dict:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        store_ = request.app.state.store
        try:
            meta = store_.create(raw, name, prompt_text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            _, wav_path = store_.get(meta["id"])
            await request.app.state.engine.register(meta["id"], meta, wav_path)
        except (ValueError, KeyError, OSError, RuntimeError, httpx.HTTPError) as exc:
            store_.delete(meta["id"])
            raise HTTPException(status_code=400, detail=f"engine rejected the reference audio: {exc}") from exc
        log.info("cloned %s (%s)", meta["id"], meta["name"])
        return meta

    @app.delete("/speakers/{spk_id}")
    async def delete_speaker(request: Request, spk_id: str) -> dict:
        store_ = request.app.state.store
        try:
            result = store_.delete(spk_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown speaker") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await request.app.state.engine.forget(spk_id)
        return result

    @app.post("/tts")
    async def tts(request: Request, req: TTSReq) -> Response:
        active = request.app.state.settings
        engine = request.app.state.engine
        text = _sanitize(req.text)
        if not text:
            log.info("skip empty sanitized fragment %r", (req.text or "")[:40])
            return Response(content=b"", media_type="application/octet-stream")
        speaker = (req.spk_id or "").strip() or active.speaker_id
        try:
            meta, wav_path = request.app.state.store.get(speaker)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown speaker") from exc
        if req.preempt:
            await engine.abort(speaker)
        try:
            await engine.register(speaker, meta, wav_path)
        except (RuntimeError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail=f"cannot register voice: {exc}") from exc

        payload: dict[str, object] = {
            "model": active.model,
            "input": text,
            "voice": speaker,
            "response_format": "pcm",
            "stream": True,
            "stream_format": "audio",
        }
        # 不转发 speed/instruct/emotion：VoxCPM2 的流式 PCM 不接受 speed 调整
        # （引擎会直接报错），instructions 它也不读；Python 后端同样忽略这三项，
        # 这样两个后端的听觉行为一致。

        upstream_request = engine.client.build_request("POST", engine._url("/v1/audio/speech"), json=payload)
        try:
            upstream = await engine.client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"engine unreachable: {exc}") from exc
        if upstream.status_code >= 400:
            await upstream.aread()
            await upstream.aclose()
            raise HTTPException(status_code=502, detail=Engine.detail(upstream))

        engine.track(speaker, upstream)
        started = time.monotonic()
        first_ms: list[float] = []
        resampler = (
            soxr.ResampleStream(active.native_sample_rate, active.sample_rate, 1, dtype="int16")
            if active.native_sample_rate != active.sample_rate
            else None
        )

        async def body():
            pending = b""
            try:
                async for chunk in upstream.aiter_bytes():
                    if not chunk:
                        continue
                    pending += chunk
                    take = len(pending) - (len(pending) % 2)
                    if take <= 0:
                        continue
                    pcm, pending = pending[:take], pending[take:]
                    if resampler is None:
                        out = pcm
                    else:
                        out = resampler.resample_chunk(np.frombuffer(pcm, dtype="<i2")).tobytes()
                    if out:
                        if not first_ms:
                            first_ms.append((time.monotonic() - started) * 1000)
                        yield out
                if resampler is not None:
                    tail = resampler.resample_chunk(np.empty(0, dtype=np.int16), last=True)
                    if tail.size:
                        yield tail.tobytes()
                log.info(
                    "tts spk=%s %r: first_pcm=%s total=%.0fms",
                    speaker,
                    text[:40],
                    f"{first_ms[0]:.0f}ms" if first_ms else "none",
                    (time.monotonic() - started) * 1000,
                )
            except (httpx.HTTPError, asyncio.CancelledError) as exc:
                log.info("tts spk=%s aborted: %s", speaker, type(exc).__name__)
            finally:
                engine.untrack(speaker, upstream)
                await upstream.aclose()

        return StreamingResponse(body(), media_type="application/octet-stream")

    return app


async def _probe_native_rate(settings: Settings, engine: Engine, store: VoiceStore) -> None:
    """Learn the engine's real output rate from one short non-streaming WAV."""
    payload = {
        "model": settings.model,
        "input": "你好。",
        "voice": settings.speaker_id,
        "response_format": "wav",
        "stream": False,
    }
    started = time.monotonic()
    response = await engine.client.post(
        engine._url("/v1/audio/speech"),
        json=payload,
        timeout=httpx.Timeout(settings.timeout, connect=5.0),
    )
    if response.status_code >= 400:
        raise RuntimeError(Engine.detail(response))
    with wave.open(io.BytesIO(response.content)) as wav:
        detected = wav.getframerate()
    if detected != settings.native_sample_rate:
        log.warning(
            "engine native rate is %d Hz, not the configured %d Hz; resampling from %d",
            detected,
            settings.native_sample_rate,
            detected,
        )
        settings.native_sample_rate = detected
    log.info(
        "engine warm: %s voice=%s native_sr=%d probe=%.0fms",
        settings.engine_url,
        settings.speaker_id,
        detected,
        (time.monotonic() - started) * 1000,
    )


def main() -> None:
    settings = parse_args()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
