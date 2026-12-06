from __future__ import annotations

from typing import AsyncIterator, Protocol


class ChatLLM(Protocol):
    def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """流式产出文本增量。调用方通过取消任务来中止生成。"""
        ...
