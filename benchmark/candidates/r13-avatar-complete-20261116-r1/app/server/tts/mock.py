"""Mock TTS：把每个字映射为一段音调，能听出"在说话"、也能验证打断能立刻停。"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, AsyncIterator, Optional

import numpy as np


class MockTTS:
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.default_spk = "demo_spk"
        self._speakers = [
            {"id": "demo_spk", "name": "默认音色", "builtin": True, "prompt_text": ""},
        ]

    async def list_speakers(self) -> dict[str, Any]:
        return {"default": self.default_spk, "speakers": list(self._speakers)}

    async def clone(
        self,
        audio: bytes,
        filename: str = "prompt.wav",
        prompt_text: str = "",
        name: str = "",
        spk_id: str = "",
    ) -> dict[str, Any]:
        sid = spk_id or ("spk_" + uuid.uuid4().hex[:10])
        item = {
            "id": sid,
            "name": name or sid,
            "builtin": False,
            "prompt_text": prompt_text or "",
        }
        self._speakers = [s for s in self._speakers if s["id"] != sid] + [item]
        return {**item, "duration": 0.0}

    async def delete_speaker(self, spk_id: str) -> dict[str, Any]:
        if spk_id == self.default_spk:
            raise ValueError("cannot delete builtin speaker")
        self._speakers = [s for s in self._speakers if s["id"] != spk_id]
        return {"ok": True, "id": spk_id}

    async def synth(
        self,
        text: str,
        preempt: bool = False,
        spk_id: Optional[str] = None,
        instruct: Optional[str] = None,
        emotion: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        await asyncio.sleep(0.08)  # 模拟首包延迟
        dur = 0.12
        n = int(self.sample_rate * dur)
        t = np.arange(n) / self.sample_rate
        env = np.hanning(n)
        # 不同音色用不同基频，方便 mock 下听出切换
        base = 220 + (sum(ord(c) for c in (spk_id or self.default_spk)) % 16) * 12
        for i, ch in enumerate(text):
            f = base + (ord(ch) % 24) * 15
            wave = 0.25 * np.sin(2 * np.pi * f * t) * env
            yield (wave * 32767).astype(np.int16).tobytes()
            await asyncio.sleep(dur * 0.5)  # 略快于实时，让播放缓冲有余量
