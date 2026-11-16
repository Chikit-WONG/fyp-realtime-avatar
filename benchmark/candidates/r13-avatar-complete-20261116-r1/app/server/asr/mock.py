"""Mock ASR：按累计语音时长吐出占位文本，用来验证状态机与编排，不做识别。"""
from __future__ import annotations

import numpy as np

_WORDS = "今天 天气 怎么样 我想 问一下 明天 北京 会不会 下雨 需要 带伞 吗".split()


class MockASR:
    def __init__(self, frame_ms: int = 80):
        self.frame_ms = frame_ms
        self._ms = 0
        self._text = ""

    @property
    def text(self) -> str:
        return self._text

    def set_bias(self, *, hotword: str = "", prompt: str = "") -> None:
        del hotword, prompt

    async def start(self) -> None:
        self._ms = 0
        self._text = ""

    async def feed(self, frame: np.ndarray) -> str:
        self._ms += self.frame_ms
        idx = self._ms // 400  # 每 400ms 一个词
        words = _WORDS[: min(idx, len(_WORDS))]
        new = "".join(words)
        delta = new[len(self._text) :]
        self._text = new
        return delta

    async def peek_final(self) -> str:
        return self._text

    async def finish(self) -> str:
        return self._text or "（模拟识别：未检测到内容）"
