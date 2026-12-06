from __future__ import annotations

import asyncio
from typing import AsyncIterator


class MockLLM:
    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        user = messages[-1]["content"] if messages else ""
        reply = (
            f"[emo=happy act=smile]\n我听到你说：{user}。"
            "这是模拟回复，用来验证流式链路和打断逻辑。你可以随时插话打断我，我会立刻停下来重新听你说。"
        )
        await asyncio.sleep(0.15)  # 模拟 TTFT
        for ch in reply:
            yield ch
            await asyncio.sleep(0.02)
