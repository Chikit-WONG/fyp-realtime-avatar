"""流式 ASR 接口。

一个 StreamingASR 实例对应一个会话；每个回合调用 `start()` 开新流，
`feed(frame)` 喂 16k int16 帧并返回新增的 partial 文本（可能为空串），
`finish()` 冲刷并返回最终整句。所有方法为协程，实现内部可用线程池包装阻塞推理。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class StreamingASR(Protocol):
    async def start(self) -> None: ...
    async def feed(self, frame: np.ndarray) -> str: ...
    async def peek_final(self) -> str: ...   # 预览完整文本，不结束流
    async def finish(self) -> str: ...
    @property
    def text(self) -> str: ...
