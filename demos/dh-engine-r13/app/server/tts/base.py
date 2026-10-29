from __future__ import annotations

from typing import AsyncIterator, Protocol


class StreamingTTS(Protocol):
    sample_rate: int

    def synth(
        self,
        text: str,
        preempt: bool = False,
        spk_id: str | None = None,
        instruct: str | None = None,
    ) -> AsyncIterator[bytes]:
        """输入一句文本，流式产出 int16 单声道 PCM 字节块。"""
        ...
