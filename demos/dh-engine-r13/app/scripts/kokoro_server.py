"""Kokoro-82M 印地语 TTS 服务，接口与 scripts/auk_server.py / cosyvoice_server.py 一致：

    GET  /info                      {"sample_rate":24000,"default_spk":...,"speakers":[...]}
    GET  /speakers                  {"default":...,"speakers":[...]}
    POST /tts      {"text","spk_id","instruct","preempt","speed"} → chunked int16 PCM 24k
    POST /clone                     501（Kokoro 固定音色，不支持克隆）

Kokoro 印地语用 espeak-ng 做 G2P（misaki.espeak，espeakng-loader 自带数据），
82M 参数，GPU 上一句话 ~100 ms，按句流式吐出。

启动: .venv-hi/bin/python scripts/kokoro_server.py --port 8004 --device cuda:1
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import threading
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

log = logging.getLogger("kokoro")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8004)
parser.add_argument("--host", default="0.0.0.0")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--lang", default="h", help="Kokoro lang code: h=Hindi")
parser.add_argument("--repo", default="hexgrad/Kokoro-82M")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--default-spk", default="hf_alpha")
args = parser.parse_args()

OUT_SR = 24000

# Kokoro 自带的印地语音色
SPEAKERS = {
    "hf_alpha": {"id": "hf_alpha", "name": "Alpha (महिला)", "builtin": True},
    "hf_beta": {"id": "hf_beta", "name": "Beta (महिला)", "builtin": True},
    "hm_omega": {"id": "hm_omega", "name": "Omega (पुरुष)", "builtin": True},
    "hm_psi": {"id": "hm_psi", "name": "Psi (पुरुष)", "builtin": True},
}
SPK_ID = args.default_spk if args.default_spk in SPEAKERS else "hf_alpha"

t0 = time.time()
from kokoro import KPipeline  # noqa: E402

pipeline = KPipeline(lang_code=args.lang, repo_id=args.repo, device=args.device)
# 预热（首次 espeak + 模型图初始化）
for _ in pipeline("नमस्ते।", voice=SPK_ID, speed=1.0):
    pass
log.info("Kokoro ready in %.1fs (device=%s, lang=%s)", time.time() - t0, args.device, args.lang)

app = FastAPI(title="Kokoro TTS (hi)")

_gen_lock = threading.Lock()
_cancel_lock = threading.Lock()
_current_cancel: threading.Event | None = None

# 只保留天城文、拉丁、数字和基本标点；把控制标记残留和奇怪符号剥掉，espeak 才不会念符号名
_KEEP = re.compile(r"[^\u0900-\u097F\u0020-\u007E\u2018-\u201D…।॥]+")


def _sanitize(text: str) -> str:
    t = _KEEP.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class TTSReq(BaseModel):
    text: str
    speed: float | None = None
    preempt: bool = False
    spk_id: str | None = None
    instruct: str | None = None


def _speaker_public(spk_id: str) -> dict:
    info = SPEAKERS[spk_id]
    return {"id": spk_id, "name": info["name"], "builtin": True, "prompt_text": "", "prompt_tokens": None, "duration": None}


@app.get("/info")
def info():
    return {
        "sample_rate": OUT_SR,
        "model": "Kokoro-82M",
        "model_dir": args.repo,
        "default_spk": SPK_ID,
        "speakers": [_speaker_public(s) for s in SPEAKERS],
        "streaming": True,
        "native_sample_rate": OUT_SR,
        "clone": False,
    }


@app.get("/speakers")
def speakers():
    return {"default": SPK_ID, "speakers": [_speaker_public(s) for s in SPEAKERS]}


@app.post("/clone")
def clone():
    raise HTTPException(status_code=501, detail="Kokoro has fixed voices; cloning is not supported")


@app.delete("/speakers/{spk_id}")
def delete_speaker(spk_id: str):
    raise HTTPException(status_code=400, detail="cannot delete builtin speaker")


@app.post("/tts")
async def tts(req: TTSReq):
    text = _sanitize(req.text)
    if not text:
        # 句切分后偶尔只剩 emoji / 控制符。它们经清洗后没有可朗读内容，
        # 应视为静音片段而不是让整轮回复以 400 中断。
        log.info("skip empty sanitized fragment %r", req.text[:40])
        return Response(content=b"", media_type="application/octet-stream")
    speed = float(req.speed or args.speed)
    spk_id = req.spk_id if req.spk_id in SPEAKERS else SPK_ID
    q: asyncio.Queue[bytes | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancelled = threading.Event()

    if req.preempt:
        with _cancel_lock:
            if _current_cancel is not None and not _current_cancel.is_set():
                _current_cancel.set()
                log.info("preempting in-flight generation for %r", text[:20])

    def _generate() -> None:
        global _current_cancel
        with _gen_lock:
            with _cancel_lock:
                _current_cancel = cancelled
            t_start = time.time()
            first = None
            total = 0
            try:
                # 按句切开流式出：Kokoro 每段独立合成，第一句先到就先播
                for _gs, _ps, audio in pipeline(text, voice=spk_id, speed=speed, split_pattern=r"[।!?\n]+"):
                    if cancelled.is_set():
                        break
                    if audio is None:
                        continue
                    wav = audio.detach().float().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    if first is None:
                        first = time.time()
                    total += len(pcm) // 2
                    # 4800 样本 = 200 ms 一块，前端按块调度
                    step = 4800 * 2
                    for i in range(0, len(pcm), step):
                        if cancelled.is_set():
                            break
                        loop.call_soon_threadsafe(q.put_nowait, pcm[i:i + step])
                if not cancelled.is_set():
                    log.info(
                        "tts %r: first %.0f ms, %.2fs audio in %.0f ms",
                        text[:30], ((first or time.time()) - t_start) * 1000, total / OUT_SR, (time.time() - t_start) * 1000,
                    )
            except Exception:
                log.exception("tts failed for %r", text[:40])
            finally:
                with _cancel_lock:
                    if _current_cancel is cancelled:
                        _current_cancel = None
                loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_generate, name="kokoro-tts", daemon=True).start()

    async def _stream():
        while True:
            item = await q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(_stream(), media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
