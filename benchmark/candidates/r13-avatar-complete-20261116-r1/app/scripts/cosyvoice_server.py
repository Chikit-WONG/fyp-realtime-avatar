"""CosyVoice 流式 TTS 服务（独立进程 / 独立 venv）。

    POST /tts      {"text": "...", "spk_id": "..."}  → chunked int16 PCM
    POST /clone    multipart wav + prompt_text       → 注册 zero-shot 音色
    GET  /speakers                                   → 已注册音色列表
    GET  /info                                       → {"sample_rate": 24000, ...}

启动: scripts/start_tts.sh（默认 GPU 3，Fun-CosyVoice3-0.5B，zero-shot）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
COSY = ROOT / "third_party" / "CosyVoice"
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s tts: %(message)s")
log = logging.getLogger("tts")

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir", default=str(ROOT / "models" / "Fun-CosyVoice3-0.5B"))
parser.add_argument("--prompt_wav", default=str(COSY / "asset" / "zero_shot_prompt.wav"))
parser.add_argument("--prompt_text", default="希望你以后能够做的比我还好呦。")
parser.add_argument("--instruct", default="You are a helpful assistant.", help="CosyVoice3 system prompt 前缀")
parser.add_argument("--port", type=int, default=8002)
parser.add_argument("--fp16", action="store_true")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--vllm", action="store_true", help="用 vLLM 跑 CosyVoice 内部 LLM（需 .venv-tts-vllm）")
parser.add_argument("--trt", action="store_true", help="flow 解码器走 TensorRT（首次启动要编引擎，之后复用 .plan）")
args = parser.parse_args()

if args.vllm:
    # 引擎跑在进程内：避免 spawn 子进程重新 import 本模块；0.5B 模型也省掉 IPC 开销
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import ModelRegistry  # noqa: E402
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM  # noqa: E402

    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

t0 = time.time()
model = AutoModel(model_dir=args.model_dir, fp16=args.fp16, load_vllm=args.vllm, load_trt=args.trt)
is_v3 = "cosyvoice3" in type(model).__name__.lower()
SPK_ID = "demo_spk"
TOKEN_RATE = 25  # speech tokenizer v2/v3: 25 token/s


VOICE_DIR = Path(os.environ.get("COSYVOICE_VOICE_DIR", str(ROOT / "voices")))
VOICE_DIR.mkdir(parents=True, exist_ok=True)
_SPK_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")
_speakers: dict[str, dict] = {}


def _v3_instruction(text: str) -> str:
    """Terminate the instruction itself; transcript wrapping is separate."""
    text = (text or "").strip()
    if not is_v3 or "<|endofprompt|>" in text:
        return text
    return text + "<|endofprompt|>"


def _v3_prompt(user_text: str) -> str:
    text = (user_text or "").strip()
    if is_v3:
        return args.instruct + "<|endofprompt|>" + text
    return text


def _trim_silence_tensor(wav: torch.Tensor, sr: int, thresh: float = 0.015, pad_s: float = 0.12) -> torch.Tensor:
    """去掉首尾静音，两端各留一点气口。浏览器录音经常前面空 1 秒多。"""
    x = wav.mean(dim=0) if wav.dim() == 2 else wav
    hop = max(1, int(sr * 0.02))
    if x.numel() < hop * 3:
        return wav
    frames = x[: x.numel() // hop * hop].view(-1, hop)
    energy = frames.pow(2).mean(dim=1).sqrt()
    mask = energy > thresh
    if not bool(mask.any()):
        return wav
    idx = mask.nonzero(as_tuple=False).view(-1)
    start = max(0, int(idx[0]) * hop - int(pad_s * sr))
    end = min(x.numel(), (int(idx[-1]) + 1) * hop + int(pad_s * sr))
    cut = wav[..., start:end]
    log.info("trimmed prompt silence %.2fs -> %.2fs", x.numel() / sr, cut.shape[-1] / sr)
    return cut


def _pad_prompt_to_hop_multiple(wav_path: str, hop: int, out_path: Path | None = None) -> str:
    """把提示音频补静音到 token 数为 hop 的整数倍。

    上游流式首块要多生成 prompt_token_pad = ceil(N/hop)*hop - N 个 token（最多 24 个），
    补齐后 pad=0，首包少等约 100~200ms。
    """
    import torchaudio

    wav, sr = torchaudio.load(wav_path)
    dur = wav.shape[1] / sr
    n_tok = dur * TOKEN_RATE
    target_tok = int(np.ceil(n_tok / hop)) * hop
    target_len = int(np.ceil((target_tok / TOKEN_RATE + 0.005) * sr))  # 微量冗余防止向下取整
    if target_len <= wav.shape[1]:
        return wav_path
    padded = torch.cat([wav, torch.zeros(wav.shape[0], target_len - wav.shape[1])], dim=1)
    out = out_path or (ROOT / "logs" / "prompt_padded.wav")
    out.parent.mkdir(exist_ok=True)
    torchaudio.save(str(out), padded, sr)
    log.info("prompt wav padded %.2fs -> %.2fs (%d -> %d tokens)", dur, target_len / sr, round(n_tok), target_tok)
    return str(out)


def _trim_flow_prompt(spk_id: str) -> int:
    """可选：只裁 flow 条件，缩短首包。默认关闭。"""
    spk = model.frontend.spk2info[spk_id]
    n = int(spk["flow_prompt_speech_token"].shape[1])
    if not (0 < _FLOW_PROMPT_TOK < n):
        return n
    ratio = model.model.flow.token_mel_ratio
    spk["flow_prompt_speech_token"] = spk["flow_prompt_speech_token"][:, -_FLOW_PROMPT_TOK:]
    spk["prompt_speech_feat"] = spk["prompt_speech_feat"][:, -_FLOW_PROMPT_TOK * ratio :]
    log.info("flow prompt trimmed %d -> %d tokens for %s", n, _FLOW_PROMPT_TOK, spk_id)
    return _FLOW_PROMPT_TOK


def _register_spk(spk_id: str, wav_path: str, user_text: str, *, name: str, builtin: bool) -> int:
    import torchaudio

    hop = getattr(model.model, "token_hop_len", 25)
    wav, sr = torchaudio.load(wav_path)
    wav = wav.mean(dim=0, keepdim=True)
    trimmed = _trim_silence_tensor(wav, sr)
    if trimmed.shape[-1] != wav.shape[-1]:
        torchaudio.save(wav_path, trimmed, sr)
    padded = _pad_prompt_to_hop_multiple(
        wav_path, hop, out_path=Path(wav_path).with_name("prompt_padded.wav"),
    )
    ok = model.add_zero_shot_spk(_v3_prompt(user_text), padded, spk_id)
    if not ok:
        raise RuntimeError(f"add_zero_shot_spk failed for {spk_id}")
    n_tok = _trim_flow_prompt(spk_id)
    _speakers[spk_id] = {
        "id": spk_id,
        "name": name,
        "builtin": builtin,
        "prompt_text": user_text,
        "prompt_tokens": n_tok,
    }
    return n_tok


prompt_wav = _pad_prompt_to_hop_multiple(args.prompt_wav, model.model.token_hop_len)
prompt_text = (args.instruct + "<|endofprompt|>" + args.prompt_text) if is_v3 else args.prompt_text
assert model.add_zero_shot_spk(prompt_text, prompt_wav, SPK_ID), "add_zero_shot_spk failed"
_spk = model.frontend.spk2info[SPK_ID]
_n_prompt_tok = _spk["flow_prompt_speech_token"].shape[1]
_speakers[SPK_ID] = {
    "id": SPK_ID,
    "name": "默认音色",
    "builtin": True,
    "prompt_text": args.prompt_text,
    "prompt_tokens": _n_prompt_tok,
}

# 流式合成里 flow(DiT) 每块都要把 (flow prompt + 已生成 token) 整段重算，
# 4s 提示音 = 100 token = 200 mel 帧，直接决定首包耗时。只裁 flow 的 prompt
# （LLM 侧提示与文本保持完整对齐），保留末尾 K 个 token 作为衔接上下文。
# 别开：裁到 50 token 只省 20ms（token2wav 141→121ms），10 字以上的句子声纹相似度看不出
# 差别，但「你好，」这类极短输出音色明显走样——短输出几乎全靠提示音条件，而且提示音尾部
# 为对齐 hop 补过静音，只留最后 50 个 token 时静音占比翻倍。
_FLOW_PROMPT_TOK = int(os.environ.get("COSYVOICE_FLOW_PROMPT_TOKENS", "0"))
if 0 < _FLOW_PROMPT_TOK < _n_prompt_tok:
    _ratio = model.model.flow.token_mel_ratio
    _spk["flow_prompt_speech_token"] = _spk["flow_prompt_speech_token"][:, -_FLOW_PROMPT_TOK:]
    _spk["prompt_speech_feat"] = _spk["prompt_speech_feat"][:, -_FLOW_PROMPT_TOK * _ratio :]
    log.info(
        "flow prompt trimmed %d -> %d tokens (%d mel frames)",
        _n_prompt_tok, _FLOW_PROMPT_TOK, _spk["prompt_speech_feat"].shape[1],
    )
    _n_prompt_tok = _FLOW_PROMPT_TOK

log.info(
    "model %s loaded in %.1fs, sample_rate=%d, flow prompt tokens=%d (pad to hop: %d)",
    type(model).__name__, time.time() - t0, model.sample_rate, _n_prompt_tok,
    (-_n_prompt_tok) % model.model.token_hop_len,
)

# 上游流式循环用 time.sleep(0.1) 轮询 LLM 产出，平均多等 50ms；压到 5ms 降首包
import cosyvoice.cli.model as _cm  # noqa: E402


class _FastTime:
    sleep = staticmethod(lambda s: time.sleep(min(s, 0.005)))
    time = staticmethod(time.time)


_cm.time = _FastTime

# 上游每次生成结束都 empty_cache()，占住 _gen_lock 约 100~200ms，直接拖慢下一次请求
# （投机 TTS 之后紧跟真实 TTS 时尤其明显）。显存充裕，跳过。
if os.environ.get("COSYVOICE_NO_EMPTY_CACHE", "1") == "1":
    torch.cuda.empty_cache = lambda: None
    log.info("torch.cuda.empty_cache disabled")

# 模型内部非线程安全，串行化
_gen_lock = threading.Lock()
# 允许新请求抢占正在跑的生成（投机 TTS miss 后不必等它跑完）
_current_cancel: threading.Event | None = None
_cancel_lock = threading.Lock()

# 上游问题 1：流式推理会把 self.token_hop_len 逐块翻倍且不复位，
# 导致后续请求首包要等 4 倍 token。每次请求前复位。
# 训练默认 hop=25；降到 10 可明显缩短首包（prompt token 数需能整除）。
_BASE_HOP_LEN = int(os.environ.get("COSYVOICE_HOP_LEN", "5"))
if _n_prompt_tok % _BASE_HOP_LEN != 0:
    # 回退到能整除 prompt 的最大公约因子附近
    for h in range(_BASE_HOP_LEN, 0, -1):
        if _n_prompt_tok % h == 0:
            log.warning("hop_len %d incompatible with prompt_tok=%d, use %d", _BASE_HOP_LEN, _n_prompt_tok, h)
            _BASE_HOP_LEN = h
            break
model.model.token_hop_len = _BASE_HOP_LEN
model.model.token_max_hop_len = 4 * _BASE_HOP_LEN
log.info("streaming hop_len=%d (max=%d)", _BASE_HOP_LEN, model.model.token_max_hop_len)


def _load_saved_voices() -> None:
    """重启后把上次克隆的音色重新登记进 CosyVoice。"""
    if not VOICE_DIR.exists():
        return
    loaded = 0
    for meta_path in sorted(VOICE_DIR.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            log.warning("skip voice meta %s: %s", meta_path, e)
            continue
        spk_id = str(meta.get("id") or meta_path.parent.name)
        if not _SPK_RE.match(spk_id) or spk_id == SPK_ID:
            continue
        wav = meta_path.parent / "prompt.wav"
        if not wav.exists():
            log.warning("skip voice %s: missing prompt.wav", spk_id)
            continue
        if not (meta.get("prompt_text") or "").strip():
            log.warning("skip voice %s: empty prompt_text (re-clone needed)", spk_id)
            continue
        try:
            n_tok = _register_spk(
                spk_id, str(wav), meta.get("prompt_text") or "",
                name=str(meta.get("name") or spk_id), builtin=False,
            )
            loaded += 1
            log.info("restored voice %s (%s) tokens=%d", spk_id, _speakers[spk_id]["name"], n_tok)
        except Exception as e:  # noqa: BLE001
            log.warning("restore voice %s failed: %s", spk_id, e)
    if loaded:
        log.info("restored %d cloned voice(s) from %s", loaded, VOICE_DIR)


_load_saved_voices()

# 短于此长度的文本一次性合成（见 _generate 里的说明）
_STREAM_MIN_CHARS = int(os.environ.get("COSYVOICE_STREAM_MIN_CHARS", "8"))

# flow matching 的扩散步数：上游硬编码 10，首包里 DiT 要跑 10 步 × (prompt+新 token) 的 mel 长度。
# 降到 4~6 步首包能省一半时间，听感差异很小。
_FLOW_STEPS = int(os.environ.get("COSYVOICE_FLOW_STEPS", "6"))
if _FLOW_STEPS != 10:
    _dec = model.model.flow.decoder
    _orig_dec_forward = _dec.forward

    def _dec_forward(*a, **kw):
        if "n_timesteps" in kw:
            kw["n_timesteps"] = _FLOW_STEPS
        return _orig_dec_forward(*a, **kw)

    _dec.forward = _dec_forward
    log.info("flow n_timesteps -> %d", _FLOW_STEPS)

# token2wav 走 autocast(fp16)，DiT + HiFT 提速约 1.3~1.6x
if os.environ.get("COSYVOICE_FP16", "0") == "1":
    model.model.fp16 = True
    log.info("token2wav autocast fp16 enabled")

# 上游问题 2：LLM 恰好在 hop 边界结束时尾块 token 太少，HiFT 卷积 (kernel=4) 报错。
_orig_token2wav = model.model.token2wav
_timing = threading.local()


def _safe_token2wav(*a, **kw):
    t = time.time()
    first = getattr(_timing, "first_call", True)
    try:
        return _orig_token2wav(*a, **kw)
    except RuntimeError as e:
        if kw.get("finalize") and "Kernel size can't be greater" in str(e):
            log.debug("tail chunk too short, skipped")
            return torch.zeros(1, 0)
        raise
    finally:
        if first:
            _timing.first_call = False
            t_req = getattr(_timing, "t0", t)
            log.info(
                "timing: frontend %.0fms + llm tokens %.0fms + token2wav %.0fms",
                getattr(_timing, "frontend_ms", -1),
                (t - t_req) * 1000 - getattr(_timing, "frontend_ms", 0),
                (time.time() - t) * 1000,
            )


model.model.token2wav = _safe_token2wav

# 首包里「等语音 token」这段到底是文本前端还是内部 LLM，分开看
_orig_frontend_zs = model.frontend.frontend_zero_shot


def _timed_frontend_zs(*a, **kw):
    t = time.time()
    try:
        return _orig_frontend_zs(*a, **kw)
    finally:
        _timing.frontend_ms = (time.time() - t) * 1000


model.frontend.frontend_zero_shot = _timed_frontend_zs

# 预热一次，避免首次请求 CUDA 初始化抖动
with _gen_lock:
    model.model.token_hop_len = _BASE_HOP_LEN
    for _ in model.inference_zero_shot("你好。", "", "", zero_shot_spk_id=SPK_ID, stream=True, speed=args.speed):
        pass
log.info("warmup done")

app = FastAPI(title="CosyVoice streaming TTS")


class TTSReq(BaseModel):
    text: str
    speed: float | None = None
    preempt: bool = False   # True: 取消正在跑的生成，别排队等锁
    spk_id: str | None = None
    instruct: str | None = None  # CosyVoice3 instruct2；空则走 zero-shot 保克隆音色


def _resolve_spk(spk_id: str | None) -> str:
    sid = (spk_id or "").strip() or SPK_ID
    if sid not in model.frontend.spk2info:
        raise HTTPException(status_code=404, detail=f"unknown speaker: {sid}")
    return sid


def _speaker_public(spk_id: str) -> dict:
    info = _speakers.get(spk_id, {"id": spk_id, "name": spk_id, "builtin": spk_id == SPK_ID})
    return {
        "id": spk_id,
        "name": info.get("name") or spk_id,
        "builtin": bool(info.get("builtin")),
        "prompt_text": info.get("prompt_text") or "",
        "prompt_tokens": info.get("prompt_tokens"),
    }


@app.get("/info")
def info():
    return {
        "sample_rate": model.sample_rate,
        "model": type(model).__name__,
        "model_dir": args.model_dir,
        "default_spk": SPK_ID,
        "speakers": [_speaker_public(s) for s in _speakers],
    }


@app.get("/speakers")
def speakers():
    return {"default": SPK_ID, "speakers": [_speaker_public(s) for s in _speakers]}


@app.delete("/speakers/{spk_id}")
def delete_speaker(spk_id: str):
    if not _SPK_RE.match(spk_id):
        raise HTTPException(status_code=400, detail="invalid speaker id")
    if spk_id == SPK_ID or _speakers.get(spk_id, {}).get("builtin"):
        raise HTTPException(status_code=400, detail="cannot delete builtin speaker")
    if spk_id not in _speakers and spk_id not in model.frontend.spk2info:
        raise HTTPException(status_code=404, detail="unknown speaker")
    with _gen_lock:
        model.frontend.spk2info.pop(spk_id, None)
        _speakers.pop(spk_id, None)
    dest = VOICE_DIR / spk_id
    if dest.exists():
        for p in dest.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            dest.rmdir()
        except OSError:
            pass
    return {"ok": True, "id": spk_id}


@app.post("/clone")
async def clone_voice(
    file: UploadFile = File(...),
    prompt_text: str = Form(""),
    name: str = Form(""),
    spk_id: str = Form(""),
):
    raw = await file.read()
    if len(raw) < 2000:
        raise HTTPException(status_code=400, detail="audio too small")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="audio too large (max 20MB)")
    sid = (spk_id or "").strip()
    if sid:
        if not _SPK_RE.match(sid) or sid == SPK_ID:
            raise HTTPException(status_code=400, detail="invalid speaker id")
    else:
        sid = "spk_" + uuid.uuid4().hex[:10]
    display = (name or "").strip() or sid
    user_text = (prompt_text or "").strip()
    if not user_text:
        raise HTTPException(
            status_code=400,
            detail="需要参考音频的转写文本。请填写「参考音频里说的话」，或让主服务自动转写后再提交。",
        )
    dest = VOICE_DIR / sid
    dest.mkdir(parents=True, exist_ok=True)
    upload = dest / "upload.bin"
    wav_path = dest / "prompt.wav"
    upload.write_bytes(raw)

    import torchaudio

    try:
        wav, sr = torchaudio.load(str(upload))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"cannot decode audio: {e}") from e
    if wav.numel() == 0:
        raise HTTPException(status_code=400, detail="empty audio")
    wav = wav.mean(dim=0, keepdim=True)
    if sr < 16000:
        raise HTTPException(status_code=400, detail=f"sample rate {sr} < 16000")
    wav = _trim_silence_tensor(wav, sr)
    dur = float(wav.shape[1] / sr)
    if dur < 1.2:
        raise HTTPException(status_code=400, detail="有效人声太短（裁掉静音后不足 1.2 秒），请重新录一段完整的话")
    if dur > 12:
        wav = wav[:, : int(12 * sr)]
        dur = 12.0
    torchaudio.save(str(wav_path), wav, sr)

    try:
        with _gen_lock:
            n_tok = _register_spk(sid, str(wav_path), user_text, name=display, builtin=False)
    except Exception as e:  # noqa: BLE001
        log.exception("clone failed")
        raise HTTPException(status_code=500, detail=f"clone failed: {e}") from e

    (dest / "meta.json").write_text(
        json.dumps(
            {"id": sid, "name": display, "prompt_text": user_text, "duration": round(dur, 2)},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    log.info("cloned voice %s name=%r dur=%.2fs tokens=%d", sid, display, dur, n_tok)
    out = _speaker_public(sid)
    out["duration"] = round(dur, 2)
    return out


@app.post("/tts")
async def tts(req: TTSReq):
    text = req.text.strip()
    speed = req.speed or args.speed
    try:
        spk_id = _resolve_spk(req.spk_id)
    except HTTPException:
        raise
    q: asyncio.Queue[bytes | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancelled = threading.Event()

    if req.preempt:
        with _cancel_lock:
            if _current_cancel is not None and not _current_cancel.is_set():
                _current_cancel.set()
                log.info("preempting in-flight generation for %r", text[:20])

    def _generate(t: float, attempt: int, emit: bool = True) -> tuple[int, float, int]:
        """跑一遍合成。emit=True 时边生成边推队列；近静音块不下发。"""
        global _current_cancel
        total = 0
        sq = 0.0
        first = True
        emitted = 0
        # 短文本走流式必坏：hop=5 的首块只有十来个 token，flow 条件信息不够。
        # 克隆音色与默认音色同一套流式：登记时已按 hop 对齐 prompt，再等整句
        # 会把首包拖到整句合成完（数秒），听感上就是「克隆后变慢」。
        stream = emit and len(text) >= _STREAM_MIN_CHARS
        with _gen_lock:
            with _cancel_lock:
                _current_cancel = cancelled
            _timing.t0 = time.time()
            _timing.first_call = True
            model.model.token_hop_len = _BASE_HOP_LEN
            # CosyVoice3-0.5B 的 instruct2 会把情绪指令念进音频，并替换
            # 克隆 prompt_text，音色发飘。中文一律 zero-shot。
            iterator = model.inference_zero_shot(
                text, "", "", zero_shot_spk_id=spk_id, stream=stream, speed=speed,
            )
            for out in iterator:
                if cancelled.is_set():
                    break
                wav = out["tts_speech"].squeeze(0).clamp(-1, 1)
                if wav.numel() == 0:
                    continue
                total += int(wav.numel())
                chunk_rms = float(wav.pow(2).mean().sqrt())
                sq += float(wav.pow(2).sum())
                if first:
                    log.info(
                        "first chunk %.0fms rms=%.3f%s spk=%s for %r%s",
                        (time.time() - t) * 1000, chunk_rms,
                        " (retry)" if attempt else "", spk_id, text[:40],
                        "" if stream else " [non-stream]",
                    )
                    first = False
                if emit and chunk_rms >= 0.01:
                    pcm = (wav.numpy() * 32767).astype(np.int16).tobytes()
                    loop.call_soon_threadsafe(q.put_nowait, pcm)
                    emitted += 1
        return total, (sq / total) ** 0.5 if total else 0.0, emitted

    def worker():
        t = time.time()
        try:
            n, rms, emitted = _generate(t, 0, emit=True)
            dur = n / model.sample_rate
            log.info(
                "done %.0fms audio=%.2fs rms=%.3f emitted=%d chars=%d spk=%s text=%r",
                (time.time() - t) * 1000, dur, rms, emitted, len(text), spk_id, text[:40],
            )
            # 整段静音/过短且还没出过声：再非流式重试一次，避免把静音和正常音频叠流。
            if not cancelled.is_set() and emitted == 0 and len(text) >= 2:
                log.warning("degenerate synthesis (%.2fs rms=%.3f) for %r, retrying", dur, rms, text[:40])
                n2, rms2, emitted2 = _generate(time.time(), 1, emit=True)
                log.info("retry produced %.2fs rms=%.3f emitted=%d", n2 / model.sample_rate, rms2, emitted2)
        except Exception as e:  # noqa: BLE001
            log.exception("tts failed: %s", e)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        try:
            while True:
                chunk = await q.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            cancelled.set()

    return StreamingResponse(gen(), media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
