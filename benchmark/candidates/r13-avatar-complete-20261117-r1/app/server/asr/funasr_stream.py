"""FunASR 流式 Paraformer（真流式 partial）。

模型: iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online
chunk_size=[0,8,4] → 每 480ms 出一次 partial，前瞻 240ms。
模型全局共享（进程内单例），每个会话维护自己的 cache。
"""
from __future__ import annotations

import asyncio
import copy
import logging
import re
import threading
from typing import Optional

import numpy as np

from .clip import _as_float_wav, trim_leading_silence

log = logging.getLogger(__name__)

_MODEL = None
_MODEL_LOCK = threading.Lock()
_LOCK_WAIT_SEC = 0.2
_INFER_TIMEOUT_SEC = 2.0


def load_model(model: str, device: str):
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from funasr import AutoModel  # type: ignore

            log.info("loading FunASR %s on %s", model, device)
            _MODEL = AutoModel(model=model, device=device, disable_update=True, disable_log=True)
            log.info("FunASR ready")
    return _MODEL


class FunASRStreaming:
    def __init__(self, model: str, device: str, chunk: str = "0,8,4"):
        self.model = load_model(model, device)
        self.chunk_size = [int(x) for x in chunk.split(",")]
        self.stride = self.chunk_size[1] * 960  # 60ms * n
        self.encoder_look_back = 4
        self.decoder_look_back = 1
        self._cache: dict = {}
        self._buf = np.zeros(0, dtype=np.float32)
        self._text = ""
        self._hotword = ""
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # 单会话内推理串行化，避免 cache 竞争
        self._lock = asyncio.Lock()

    @property
    def text(self) -> str:
        return self._text

    def set_bias(self, *, hotword: str = "", prompt: str = "") -> None:
        del prompt
        # 流式切片不喂热词，避免搅 partial / EOT；只给二遍离线识别。
        self._hotword = (hotword or "").strip()
        set_final_hotword(self._hotword)

    async def start(self) -> None:
        self._cache = {}
        self._buf = np.zeros(0, dtype=np.float32)
        self._text = ""

    def _infer(self, speech: np.ndarray, is_final: bool, cache: Optional[dict] = None) -> Optional[str]:
        # 模型是进程内单例。一次推理卡在 GPU 上时不能再排第二次，否则整段对话的
        # 收听循环会跟着停住。拿不到锁返回 None，这一片留在缓冲里下一帧再试。
        if not _MODEL_LOCK.acquire(timeout=_LOCK_WAIT_SEC):
            log.warning("funasr busy, retry chunk")
            return None
        try:
            res = self.model.generate(
                input=speech,
                cache=self._cache if cache is None else cache,
                is_final=is_final,
                chunk_size=self.chunk_size,
                encoder_chunk_look_back=self.encoder_look_back,
                decoder_chunk_look_back=self.decoder_look_back,
                disable_pbar=True,
            )
        finally:
            _MODEL_LOCK.release()
        if not res:
            return ""
        return res[0].get("text", "") or ""

    async def feed(self, frame: np.ndarray) -> str:
        self._buf = np.concatenate([self._buf, frame.astype(np.float32) / 32768.0])
        delta = ""
        async with self._lock:
            while len(self._buf) >= self.stride:
                chunk = self._buf[: self.stride]
                try:
                    piece = await asyncio.wait_for(
                        asyncio.to_thread(self._infer, chunk, False),
                        timeout=_INFER_TIMEOUT_SEC,
                    )
                except asyncio.TimeoutError:
                    log.warning("funasr chunk timed out")
                    break
                if piece is None:
                    break
                self._buf = self._buf[self.stride :]
                if piece:
                    self._text += piece
                    delta += piece
        return delta

    @staticmethod
    def _pad_tail(tail: np.ndarray) -> np.ndarray:
        if len(tail) < 1600:  # 不足 100ms 时补零，保证 is_final 能冲刷
            tail = np.concatenate([tail, np.zeros(1600, dtype=np.float32)])
        return tail

    async def peek_final(self) -> str:
        """预览版最终文本：深拷贝 cache 后做一次 is_final 冲刷，不影响在线流。

        流式 Paraformer 有 ~chunk+lookahead 的输出延迟，进入 ARMED 时 partial 往往缺最后一个词；
        用预览文本做文本 EOT 和投机 LLM，可以显著提高投机命中率。
        """
        import time as _t

        async with self._lock:
            t0 = _t.monotonic()
            cache = copy.deepcopy(self._cache)
            t1 = _t.monotonic()
            tail = self._pad_tail(self._buf.copy())
            try:
                piece = await asyncio.wait_for(
                    asyncio.to_thread(self._infer, tail, True, cache),
                    timeout=_INFER_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                log.warning("funasr peek timed out")
                piece = ""
            t2 = _t.monotonic()
        if piece is None:
            piece = ""
        log.debug(
            "peek_final: deepcopy %.0fms + infer %.0fms (tail %.0fms)",
            (t1 - t0) * 1000, (t2 - t1) * 1000, len(tail) / 16.0,
        )
        return self._text + (piece or "")

    async def finish(self) -> str:
        async with self._lock:
            if not self._buf.size:
                return self._text
            tail = self._pad_tail(self._buf)
            try:
                piece = await asyncio.wait_for(
                    asyncio.to_thread(self._infer, tail, True),
                    timeout=_INFER_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                log.warning("funasr finish timed out")
                piece = ""
            if piece is None:
                log.warning("funasr finish busy, keep stream text")
                return self._text
            self._buf = np.zeros(0, dtype=np.float32)
            if piece:
                self._text += piece
        return self._text


_FINAL_MODEL = None
_FINAL_LOCK = threading.Lock()
_FINAL_HOTWORD = ""


def set_final_hotword(text: str) -> None:
    global _FINAL_HOTWORD
    _FINAL_HOTWORD = (text or "").strip()


def _hotword_kwargs(hotword: str) -> dict:
    if not (hotword or "").strip():
        return {}
    return {"hotword": hotword.strip()}


def load_final_model(model: str, device: str):
    """第二遍用的离线 Paraformer-large（整句、带上下文）。

    流式模型 480 ms 一片、上下文有限，嘈杂/远场时 CER 30%（自建带底噪测试集）；
    同一测试集离线 large 6%，单句耗时 ~80 ms。COMMIT 后整段重认一遍，
    用它的结果喂 LLM。
    """
    global _FINAL_MODEL
    if not model:
        return None
    with _FINAL_LOCK:
        if _FINAL_MODEL is None:
            from funasr import AutoModel  # type: ignore

            log.info("loading FunASR final-pass %s on %s", model, device)
            _FINAL_MODEL = AutoModel(
                model=model, device=device, disable_update=True, disable_log=True,
                disable_pbar=True,
            )
            # 首次推理有 cuDNN/图预热，别让第一句话吃这 300 ms。
            _FINAL_MODEL.generate(input=np.zeros(16000, dtype=np.float32), disable_pbar=True)
            log.info("FunASR final-pass ready")
    return _FINAL_MODEL


def final_pass_available() -> bool:
    return _FINAL_MODEL is not None


def transcribe_final(speech: np.ndarray) -> str:
    """整段音频（int16 或 float）→ 文本；模型未加载或音频太短返回空。"""
    if _FINAL_MODEL is None:
        return ""
    wav = _as_float_wav(trim_leading_silence(speech))
    if wav.size < 1600:
        return ""
    with _FINAL_LOCK:
        res = _FINAL_MODEL.generate(input=wav, disable_pbar=True, **_hotword_kwargs(_FINAL_HOTWORD))
    text = (res[0].get("text") or "") if res else ""
    # 离线 Paraformer 按字输出、字间有空格；只去掉 CJK 之间的空格，保留英文单词间隔。
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return text.strip()


def transcribe_offline(speech: np.ndarray, chunk: str = "0,16,8") -> str:
    """克隆参考音频：整段一次 is_final，避免 480ms 流式切片听成「客隆」。"""
    if _FINAL_MODEL is not None:
        return transcribe_final(speech)
    if _MODEL is None:
        return ""
    chunk_size = [int(x) for x in chunk.split(",")]
    wav = np.asarray(speech, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return ""
    peak = float(np.max(np.abs(wav)))
    if peak > 1.5:
        wav = wav / 32768.0
    if wav.size < 1600:
        wav = np.concatenate([wav, np.zeros(1600, dtype=np.float32)])
    with _MODEL_LOCK:
        res = _MODEL.generate(
            input=wav,
            cache={},
            is_final=True,
            chunk_size=chunk_size,
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1,
            disable_pbar=True,
        )
    return ((res[0].get("text") or "") if res else "").strip()
