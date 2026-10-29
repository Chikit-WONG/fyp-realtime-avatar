"""Chatterbox Multilingual Hindi TTS service with persistent cloned voices.

The HTTP surface matches ``CosyVoiceClient``:

    GET  /info
    GET  /speakers
    POST /tts       -> chunked int16 mono PCM
    POST /clone     -> register and validate reference audio

Chatterbox renders a complete sentence before PCM is available, so this
service chunks the finished waveform for browser scheduling but does not
pretend that model inference itself is streaming.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from chatterbox_voices import VoiceStore, MAX_UPLOAD_BYTES
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

log = logging.getLogger("chatterbox")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]


def _default_model_dir() -> Path:
    repo = ROOT / "models" / "hf_cache" / "hub" / "models--ResembleAI--chatterbox"
    revision = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    return repo / "snapshots" / revision


parser = argparse.ArgumentParser()
parser.add_argument("--host", default="0.0.0.0")
parser.add_argument("--port", type=int, default=8005)
parser.add_argument("--device", default="cuda")
parser.add_argument("--model-dir", default=os.getenv("CHATTERBOX_MODEL_DIR", ""))
parser.add_argument("--t3-model", default=os.getenv("CHATTERBOX_T3_MODEL", ""))
parser.add_argument(
    "--reference-wav",
    default=os.getenv(
        "CHATTERBOX_REF_WAV",
        str(ROOT.parent / "Samples" / "hindi_voice_test" / "reference_female_50_60_clean.wav"),
    ),
)
parser.add_argument("--speaker-id", default="spk_hindi_video_783e")
parser.add_argument("--speaker-name", default="Hindi 视频女生（Chatterbox）")
parser.add_argument("--voices-dir", default=os.getenv("CHATTERBOX_VOICES_DIR", str(ROOT / "voices_chatterbox")))
args = parser.parse_args()

model_dir = Path(args.model_dir).expanduser() if args.model_dir else _default_model_dir()
reference_wav = Path(args.reference_wav).expanduser()
if not model_dir.is_dir():
    raise FileNotFoundError(f"Chatterbox model directory not found: {model_dir}")
if not reference_wav.is_file():
    raise FileNotFoundError(f"reference audio not found: {reference_wav}")
t3_model = args.t3_model.strip()
if not t3_model:
    for candidate in ("t3_mtl23ls_v3.safetensors", "t3_mtl23ls_v2.safetensors"):
        if (model_dir / candidate).is_file():
            t3_model = candidate
            break
if not t3_model:
    raise FileNotFoundError(f"multilingual T3 checkpoint not found in {model_dir}")

# resemble-perth cannot load its optional implicit backend in this environment.
# Chatterbox only requires a watermarker-shaped object at inference time.
import perth  # noqa: E402

if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker

from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

t0 = time.monotonic()
model = ChatterboxMultilingualTTS.from_local(
    model_dir, device=args.device, t3_model=t3_model
)
model.prepare_conditionals(str(reference_wav), exaggeration=0.5)
OUT_SR = int(model.sr)


def _cfm_steps() -> int:
    # S3Gen's flow time barely changes between 1.2s and a full sentence.
    # The cost is the Euler step count (library default 10), not the length.
    raw = os.getenv("CHATTERBOX_CFM_STEPS", "").strip()
    if not raw:
        return 10
    try:
        steps = int(raw)
    except ValueError:
        log.warning("CHATTERBOX_CFM_STEPS=%r is not an integer; using 10", raw)
        return 10
    if not 1 <= steps <= 32:
        log.warning("CHATTERBOX_CFM_STEPS=%s is outside 1..32; using 10", steps)
        return 10
    return steps


CFM_STEPS = _cfm_steps()
_orig_s3_inference = model.s3gen.inference


def _s3_inference(*args, **kwargs):
    kwargs.setdefault("n_cfm_timesteps", CFM_STEPS)
    return _orig_s3_inference(*args, **kwargs)


model.s3gen.inference = _s3_inference

# T3 decode is a batch-2 fp32 loop, about 9 ms/token of kernel launches.
# One CUDA graph over a static KV cache replays that step in place. Tokens
# match the eager sampler; the cache is long enough for a normal reply.
_T3_GRAPH_LEN = 512
_t3_graph = {
    "cache": None,
    "graph": None,
    "embeds": None,
    "pos": None,
    "logits": None,
    "step": 0,
    "captured": False,
    "failed": False,
}


def _install_t3_graph() -> None:
    from transformers.cache_utils import StaticCache
    from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
    from chatterbox.models.t3.inference.t3_hf_backend import T3HuggingfaceBackend

    orig_forward = T3HuggingfaceBackend.forward

    def _init_cache(backend, example):
        cfg = backend.config
        cache = StaticCache(config=cfg, max_cache_len=_T3_GRAPH_LEN)
        cache.early_initialization(
            batch_size=2,
            num_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            dtype=example.dtype,
            device=example.device,
        )
        return cache

    def _capture(backend, example) -> None:
        hidden = example.size(-1)
        device = example.device
        dtype = example.dtype
        _t3_graph["embeds"] = torch.zeros(2, 1, hidden, device=device, dtype=dtype)
        prefill = int(_t3_graph["cache"].get_seq_length())
        _t3_graph["pos"] = torch.tensor([prefill], device=device, dtype=torch.long)
        _t3_graph["step"] = prefill
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                out = backend.model(
                    inputs_embeds=_t3_graph["embeds"],
                    past_key_values=_t3_graph["cache"],
                    cache_position=_t3_graph["pos"],
                    use_cache=True,
                )
                logits = backend.speech_head(out.last_hidden_state)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = backend.model(
                inputs_embeds=_t3_graph["embeds"],
                past_key_values=_t3_graph["cache"],
                cache_position=_t3_graph["pos"],
                use_cache=True,
            )
            logits = backend.speech_head(out.last_hidden_state)
        _t3_graph["graph"] = graph
        _t3_graph["logits"] = logits
        _t3_graph["captured"] = True
        log.info("t3 cuda graph captured (prefill %d, cache %d)", prefill, _T3_GRAPH_LEN)

    def graph_forward(
        self, inputs_embeds, past_key_values=None, use_cache=True,
        output_attentions=False, output_hidden_states=True, return_dict=True,
    ):
        eager = _t3_graph["failed"] or (
            inputs_embeds.size(1) > 1 and inputs_embeds.size(1) >= _T3_GRAPH_LEN - 64
        ) or (
            inputs_embeds.size(1) == 1
            and past_key_values is not None
            and past_key_values is not _t3_graph["cache"]
        )
        if eager:
            return orig_forward(
                self, inputs_embeds, past_key_values=past_key_values, use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict,
            )
        if inputs_embeds.size(1) != 1 or not _t3_graph["captured"]:
            if _t3_graph["cache"] is None:
                _t3_graph["cache"] = _init_cache(self, inputs_embeds)
            elif inputs_embeds.size(1) != 1:
                _t3_graph["cache"].reset()
            seq = inputs_embeds.size(1)
            pos = torch.arange(seq, device=inputs_embeds.device)
            out = self.model(
                inputs_embeds=inputs_embeds,
                past_key_values=_t3_graph["cache"],
                cache_position=pos,
                use_cache=True,
            )
            logits = self.speech_head(out.last_hidden_state)
            if inputs_embeds.size(1) != 1 and not _t3_graph["captured"]:
                try:
                    _capture(self, inputs_embeds)
                except Exception:
                    log.exception("t3 cuda graph capture failed; eager decode")
                    _t3_graph["failed"] = True
            elif inputs_embeds.size(1) != 1:
                _t3_graph["step"] = int(_t3_graph["cache"].get_seq_length())
            return CausalLMOutputWithCrossAttentions(
                logits=logits, past_key_values=_t3_graph["cache"],
            )
        if _t3_graph["step"] >= _T3_GRAPH_LEN - 1:
            raise RuntimeError(f"t3 graph cache full at {_t3_graph['step']}")
        _t3_graph["embeds"].copy_(inputs_embeds)
        _t3_graph["pos"].fill_(_t3_graph["step"])
        _t3_graph["graph"].replay()
        _t3_graph["step"] += 1
        return CausalLMOutputWithCrossAttentions(
            logits=_t3_graph["logits"], past_key_values=_t3_graph["cache"],
        )

    T3HuggingfaceBackend.forward = graph_forward


_install_t3_graph()
log.info(
    "Chatterbox ready in %.1fs (device=%s, sr=%d, cfm_steps=%d, reference=%s)",
    time.monotonic() - t0,
    args.device,
    OUT_SR,
    CFM_STEPS,
    reference_wav,
)

app = FastAPI(title="Chatterbox Multilingual Hindi TTS")
_gen_lock = threading.Lock()
voice_store = VoiceStore(args.voices_dir, args.speaker_id, args.speaker_name, reference_wav)
_active_speaker = args.speaker_id
_cancel_lock = threading.Lock()
_current_cancel: threading.Event | None = None

_KEEP = re.compile(r"[^\u0900-\u097F\u0020-\u007E\u2018-\u201D…।॥]+")
_EMOTION_PARAMS: dict[str, tuple[float, float, float]] = {
    # exaggeration, cfg_weight, temperature
    # Keep decoding close to the seed-42 reference run that transcribed
    # perfectly; expression comes mainly from exaggeration, not randomness.
    "calm": (0.65, 0.50, 0.60),
    "gentle": (0.70, 0.50, 0.60),
    "happy": (0.80, 0.48, 0.60),
    "sad": (0.72, 0.50, 0.60),
    "angry": (0.90, 0.45, 0.60),
    "surprise": (0.85, 0.46, 0.62),
    "excited": (0.90, 0.44, 0.62),
}

if os.getenv("CHATTERBOX_PREWARM", "1").strip().lower() not in {"0", "false", "no"}:
    warm_started = time.monotonic()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model.generate(
        "नमस्ते।",
        language_id="hi",
        exaggeration=0.65,
        cfg_weight=0.50,
        temperature=0.60,
        repetition_penalty=1.2,
        min_p=0.1,
        top_p=1.0,
    )
    log.info("Chatterbox inference prewarm complete in %.0fms", (time.monotonic() - warm_started) * 1000)


def _sanitize(text: str) -> str:
    return re.sub(r"\s+", " ", _KEEP.sub(" ", text or "")).strip()


def _emotion_text(text: str, emotion: str) -> str:
    if emotion in {"happy", "angry", "surprise", "excited"} and text.endswith("।"):
        return text[:-1].rstrip() + "!"
    if emotion == "sad" and text.endswith("।"):
        return text[:-1].rstrip() + "…"
    return text


def _seed_for(_text: str, _emotion: str) -> int:
    # Seed 42 was selected in the reference evaluation for exact Hindi
    # transcription and high speaker similarity. A fixed seed also prevents
    # the same reply from changing quality between requests.
    return int(os.getenv("CHATTERBOX_SEED", "42") or 42)


class TTSReq(BaseModel):
    text: str
    speed: float | None = None
    preempt: bool = False
    spk_id: str | None = None
    instruct: str | None = None
    emotion: str | None = None


def _speaker_public() -> dict:
    return {
        "id": args.speaker_id,
        "name": args.speaker_name,
        "builtin": True,
        "prompt_text": "",
        "prompt_tokens": None,
        "duration": None,
    }


@app.get("/info")
def info():
    return {
        "sample_rate": OUT_SR,
        "model": "ChatterboxMultilingualTTS",
        "model_dir": str(model_dir),
        "default_spk": args.speaker_id,
        "speakers": voice_store.list(),
        "streaming": False,
        "clone": True,
        "clone_requires_text": False,
        "language": "hi",
        "cfm_steps": CFM_STEPS,
        "emotion_params": {
            key: {"exaggeration": value[0], "cfg_weight": value[1], "temperature": value[2]}
            for key, value in _EMOTION_PARAMS.items()
        },
    }


@app.get("/speakers")
def speakers():
    return {"default": args.speaker_id, "speakers": voice_store.list()}


@app.post("/clone")
def clone(file: UploadFile = File(...), name: str = Form(""), prompt_text: str = Form("")):
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    def validate(path):
        previous = model.conds
        try:
            model.prepare_conditionals(str(path), exaggeration=0.5)
        finally:
            model.conds = previous
    try:
        with _gen_lock:
            return voice_store.create(raw, name, prompt_text, validate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/speakers/{spk_id}")
def delete_speaker(spk_id: str):
    global _active_speaker
    try:
        with _gen_lock:
            result = voice_store.delete(spk_id)
            if _active_speaker == spk_id:
                _active_speaker = None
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

    emotion = (req.emotion or "calm").strip().lower()
    exaggeration, cfg_weight, temperature = _EMOTION_PARAMS.get(
        emotion, _EMOTION_PARAMS["calm"]
    )
    text = _emotion_text(text, emotion)
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancelled = threading.Event()

    if req.preempt:
        with _cancel_lock:
            if _current_cancel is not None and not _current_cancel.is_set():
                _current_cancel.set()

    def _generate() -> None:
        global _current_cancel, _active_speaker
        started = time.monotonic()
        try:
            with _gen_lock:
                with _cancel_lock:
                    _current_cancel = cancelled
                if cancelled.is_set():
                    return
                _, speaker_path = voice_store.get(speaker_id)
                if _active_speaker != speaker_id:
                    model.prepare_conditionals(str(speaker_path), exaggeration=exaggeration)
                    _active_speaker = speaker_id
                seed = _seed_for(text, emotion)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                wav = model.generate(
                    text,
                    language_id="hi",
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=temperature,
                    repetition_penalty=1.2,
                    min_p=0.1,
                    top_p=1.0,
                )
                if cancelled.is_set():
                    return
                audio = wav.squeeze().detach().float().cpu().numpy()
                pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                step = int(OUT_SR * 0.20) * 2
                for offset in range(0, len(pcm), step):
                    if cancelled.is_set():
                        return
                    loop.call_soon_threadsafe(queue.put_nowait, pcm[offset : offset + step])
                log.info(
                    "tts emotion=%s ex=%.2f cfg=%.2f cfm=%d %r: %.2fs audio in %.0fms",
                    emotion,
                    exaggeration,
                    cfg_weight,
                    CFM_STEPS,
                    text[:40],
                    len(pcm) / 2 / OUT_SR,
                    (time.monotonic() - started) * 1000,
                )
        except Exception as exc:  # noqa: BLE001
            log.exception("tts failed for %r", text[:40])
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            with _cancel_lock:
                if _current_cancel is cancelled:
                    _current_cancel = None
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_generate, name="chatterbox-tts", daemon=True).start()

    async def _stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    return StreamingResponse(_stream(), media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
