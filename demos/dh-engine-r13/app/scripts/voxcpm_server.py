"""VoxCPM2 TTS service with the CosyVoiceClient HTTP surface.

    GET  /info
    GET  /speakers
    POST /tts       -> chunked int16 mono PCM (24 kHz)
    POST /clone     -> register reference audio (no transcript required)

VoxCPM2 streams audio tokens. This service resamples 48 kHz model output to
24 kHz so LiveAct and the browser keep the same clock as Chatterbox/CosyVoice.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
_DEPS = ROOT / "third_party" / "VoxCPM"
if _DEPS.is_dir():
    sys.path.insert(0, str(_DEPS))

from chatterbox_voices import MAX_UPLOAD_BYTES, VoiceStore  # noqa: E402
from voxcpm_pcm import SentenceEdge, as_prompt_feat, cat_prompt_feat, newest_prompt_feat  # noqa: E402

log = logging.getLogger("voxcpm")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="0.0.0.0")
parser.add_argument("--port", type=int, default=8005)
parser.add_argument("--device", default="cuda")
parser.add_argument("--model-dir", default=os.getenv("VOXCPM_MODEL_DIR", str(ROOT / "models" / "VoxCPM2")))
parser.add_argument(
    "--reference-wav",
    default=os.getenv("VOXCPM_REF_WAV", os.getenv("CHATTERBOX_REF_WAV", "")),
)
parser.add_argument(
    "--reference-text",
    default=os.getenv("VOXCPM_REF_TEXT", ""),
    help="Transcript of --reference-wav. Empty: sidecar .txt next to the wav.",
)
parser.add_argument("--speaker-id", default=os.getenv("HI_TTS_SPK_ID", "spk_hindi_video_783e"))
parser.add_argument("--speaker-name", default="Hindi 视频女生（VoxCPM2）")
parser.add_argument("--voices-dir", default=os.getenv("VOXCPM_VOICES_DIR", str(ROOT / "voices_voxcpm")))
args = parser.parse_args()

model_dir = Path(args.model_dir).expanduser()
reference_wav = Path(args.reference_wav).expanduser()
if not (model_dir / "config.json").is_file():
    raise FileNotFoundError(f"VoxCPM2 model directory not found: {model_dir}")
if not reference_wav.is_file():
    raise FileNotFoundError(f"reference audio not found: {reference_wav}")

from voxcpm import VoxCPM  # noqa: E402

STEPS = int(os.getenv("VOXCPM_STEPS", "10") or "10")
STEPS = min(30, max(4, STEPS))
CFG = float(os.getenv("VOXCPM_CFG", "2.0") or "2.0")
OPTIMIZE = os.getenv("VOXCPM_OPTIMIZE", "0").strip().lower() not in {"0", "false", "no", "off"}
_STICKY_SEC = float(os.getenv("VOXCPM_STICKY_SEC", "6") or "0")
OUT_SR = 24000
NATIVE_SR = 48000

t0 = time.monotonic()
model = VoxCPM.from_pretrained(
    str(model_dir),
    load_denoiser=False,
    local_files_only=True,
    optimize=OPTIMIZE,
    device=args.device,
)
NATIVE_SR = int(getattr(model.tts_model, "sample_rate", None) or NATIVE_SR)
if hasattr(model.tts_model, "audio_vae") and getattr(model.tts_model.audio_vae, "out_sample_rate", 0):
    NATIVE_SR = int(model.tts_model.audio_vae.out_sample_rate)
_resampler = torchaudio.transforms.Resample(NATIVE_SR, OUT_SR) if NATIVE_SR != OUT_SR else None
log.info(
    "VoxCPM2 ready in %.1fs device=%s native_sr=%d out_sr=%d steps=%d optimize=%s ref=%s",
    time.monotonic() - t0,
    args.device,
    NATIVE_SR,
    OUT_SR,
    STEPS,
    OPTIMIZE,
    reference_wav,
)

def _builtin_prompt_text() -> str:
    text = (args.reference_text or "").strip()
    if not text:
        for candidate in (
            reference_wav.with_suffix(".txt"),
            ROOT / "voices_voxcpm" / "hindi_builtin_prompt.txt",
        ):
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                break
    return text[:2000]


_BUILTIN_PROMPT = _builtin_prompt_text()
voice_store = VoiceStore(
    args.voices_dir, args.speaker_id, args.speaker_name, reference_wav, _BUILTIN_PROMPT,
)
log.info("builtin prompt_text chars=%d", len(_BUILTIN_PROMPT))
_gen_lock = threading.Lock()
_cancel_lock = threading.Lock()
_current_cancel: threading.Event | None = None
_cache_lock = threading.Lock()
_prompt_cache = None
_cache_spk = ""
_sticky: dict[str, tuple[float, str, object]] = {}
# 天城文、汉字和中文标点都留下。印地语参考音和中文参考音靠 spk_id 分开。
_KEEP = re.compile(
    r"[^\u0900-\u097F\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u0020-\u007E\u2018-\u201D…।॥]+"
)


def _sanitize(text: str) -> str:
    return _KEEP.sub(" ", text or "").strip()


def _to_pcm24(wave: np.ndarray) -> bytes:
    audio = np.asarray(wave, dtype=np.float32).reshape(-1)
    if _resampler is not None and audio.size:
        t = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
        audio = _resampler(t).squeeze(0).numpy()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.tobytes()


def _base_cache(spk_id: str, meta: dict, speaker_path: Path):
    global _prompt_cache, _cache_spk
    prompt_text = str((meta or {}).get("prompt_text") or "").strip()
    with _cache_lock:
        if _cache_spk == spk_id and _prompt_cache is not None:
            return _prompt_cache
        kwargs = {"reference_wav_path": str(speaker_path)}
        if prompt_text:
            # 有 prompt_text 时走 ref_continuation（林夏 / 印地语内置音），不改 voxcpm2.py。
            kwargs["prompt_text"] = prompt_text
            kwargs["prompt_wav_path"] = str(speaker_path)
        cache = model.tts_model.build_prompt_cache(**kwargs)
        _prompt_cache = cache
        _cache_spk = spk_id
        return cache


def _cache_for(spk_id: str, meta: dict, speaker_path: Path):
    base = _base_cache(spk_id, meta, speaker_path)
    if _STICKY_SEC <= 0:
        return base, "base"
    sticky = _sticky.get(spk_id)
    if sticky is None:
        return base, "base"
    t0, last_text, feat = sticky
    if time.monotonic() - t0 > _STICKY_SEC or not last_text or feat is None:
        return base, "base"
    try:
        packed = as_prompt_feat(feat)
        if packed is None:
            raise ValueError("sticky feat is not rank-3")
        merged = model.tts_model.merge_prompt_cache(base, last_text, packed)
        audio = as_prompt_feat(merged.get("audio_feat"))
        if audio is None:
            raise ValueError("merged audio_feat is not rank-3")
        merged["audio_feat"] = audio
        return merged, "sticky"
    except Exception:  # noqa: BLE001
        log.exception("sticky prompt merge failed for %s", spk_id)
        _sticky.pop(spk_id, None)
        return base, "base"


def _remember_sticky(spk_id: str, text: str, feat) -> None:
    if _STICKY_SEC <= 0:
        return
    packed = as_prompt_feat(feat)
    # 流式窗口只有 4 个 patch。用窗口去对整句文本，下一句会把上一句再念一遍。
    if packed is None or packed.size(0) < 8:
        return
    _sticky[spk_id] = (time.monotonic(), text, packed)


def _stream_wav(text: str, cache, cancelled: threading.Event, feat_out: list | None = None):
    gen = model.tts_model.generate_with_prompt_cache_streaming(
        target_text=text,
        prompt_cache=cache,
        inference_timesteps=STEPS,
        cfg_value=CFG,
        retry_badcase=False,
    )
    new_feats: list = []
    try:
        for item in gen:
            if cancelled.is_set():
                return
            wav = item[0] if isinstance(item, tuple) else item
            if isinstance(item, tuple) and len(item) >= 3:
                step = newest_prompt_feat(item[2])
                if step is not None:
                    new_feats.append(step)
            if hasattr(wav, "detach"):
                wav = wav.squeeze().detach().float().cpu().numpy()
            else:
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
            if wav.size:
                yield wav
        packed = cat_prompt_feat(new_feats)
        if feat_out is not None and packed is not None and not cancelled.is_set():
            feat_out.append(packed)
    finally:
        close = getattr(gen, "close", None)
        if close is not None:
            close()


app = FastAPI(title="VoxCPM2 Hindi TTS")


class TTSReq(BaseModel):
    text: str
    speed: float | None = None
    preempt: bool = False
    spk_id: str | None = None
    instruct: str | None = None
    emotion: str | None = None


@app.get("/info")
def info():
    return {
        "sample_rate": OUT_SR,
        "model": "VoxCPM2",
        "model_dir": str(model_dir),
        "default_spk": args.speaker_id,
        "speakers": voice_store.list(),
        "streaming": True,
        "clone": True,
        "clone_requires_text": False,
        "language": "hi",
        "steps": STEPS,
        "cfg": CFG,
    }


@app.get("/speakers")
def speakers():
    return {"default": args.speaker_id, "speakers": voice_store.list()}


@app.post("/clone")
def clone(file: UploadFile = File(...), name: str = Form(""), prompt_text: str = Form("")):
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)

    def validate(path):
        pt = (prompt_text or "").strip()
        if pt:
            model.tts_model.build_prompt_cache(
                prompt_text=pt,
                prompt_wav_path=str(path),
                reference_wav_path=str(path),
            )
        else:
            model.tts_model.build_prompt_cache(reference_wav_path=str(path))

    try:
        with _gen_lock:
            return voice_store.create(raw, name, prompt_text, validate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/speakers/{spk_id}")
def delete_speaker(spk_id: str):
    global _cache_spk, _prompt_cache
    try:
        with _gen_lock:
            result = voice_store.delete(spk_id)
            if _cache_spk == spk_id:
                _cache_spk = ""
                _prompt_cache = None
            _sticky.pop(spk_id, None)
            return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown speaker") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/tts")
async def tts(req: TTSReq):
    text = _sanitize(req.text)
    if not text:
        log.info("skip empty sanitized fragment %r", req.text[:40])
        return Response(content=b"", media_type="application/octet-stream")
    speaker_id = req.spk_id or args.speaker_id
    try:
        voice_store.get(speaker_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown speaker") from exc

    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancelled = threading.Event()
    if req.preempt:
        with _cancel_lock:
            if _current_cancel is not None and not _current_cancel.is_set():
                _current_cancel.set()

    def _generate() -> None:
        global _current_cancel
        started = time.monotonic()
        first_ms = None
        audio_sec = 0.0
        try:
            with _gen_lock:
                with _cancel_lock:
                    _current_cancel = cancelled
                if cancelled.is_set():
                    return
                meta, speaker_path = voice_store.get(speaker_id)
                cache, cache_mode = _cache_for(speaker_id, meta, speaker_path)
                edge = SentenceEdge(OUT_SR)
                feat_out: list = []

                def _emit(pcm: bytes) -> None:
                    nonlocal first_ms, audio_sec
                    if len(pcm) < 2 or cancelled.is_set():
                        return
                    if first_ms is None:
                        first_ms = (time.monotonic() - started) * 1000
                    audio_sec += len(pcm) / 2 / OUT_SR
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)

                for wave in _stream_wav(text, cache, cancelled, feat_out):
                    if cancelled.is_set():
                        return
                    pcm = _to_pcm24(wave)
                    for piece in edge.push(pcm):
                        _emit(piece)
                if not cancelled.is_set():
                    for piece in edge.finish():
                        _emit(piece)
                    if feat_out:
                        _remember_sticky(speaker_id, text, feat_out[-1])
                log.info(
                    "tts spk=%s cache=%s steps=%d %r: %.2fs audio first=%.0fms total=%.0fms tail_dropped=%.0fms",
                    speaker_id,
                    cache_mode,
                    STEPS,
                    text[:40],
                    audio_sec,
                    first_ms or 0,
                    (time.monotonic() - started) * 1000,
                    edge.dropped_bytes / 2 / OUT_SR * 1000,
                )
        except Exception as exc:  # noqa: BLE001
            _sticky.pop(speaker_id, None)
            log.exception("tts failed for %r", text[:40])
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            with _cancel_lock:
                if _current_cancel is cancelled:
                    _current_cancel = None
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_generate, name="voxcpm-tts", daemon=True).start()

    async def _stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    return StreamingResponse(_stream(), media_type="application/octet-stream")


if os.getenv("VOXCPM_PREWARM", "1").strip().lower() not in {"0", "false", "no", "off"}:
    warm = time.monotonic()
    cache, _mode = _cache_for(args.speaker_id, voice_store.get(args.speaker_id)[0], reference_wav)
    dummy = threading.Event()
    n = 0
    for wave in _stream_wav("नमस्ते।", cache, dummy):
        n += wave.size
    log.info("prewarm %.0fms samples=%d", (time.monotonic() - warm) * 1000, n)


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
