"""CosyVoice 流式 TTS 客户端：调用 scripts/cosyvoice_server.py 暴露的 /tts 接口。

服务端返回 chunked int16 PCM（单声道，sample_rate 见 /info）。
"""
from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Optional

import httpx

log = logging.getLogger(__name__)


class CosyVoiceClient:
    def __init__(self, base_url: str, sample_rate: int = 24000, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.sample_rate = sample_rate
        self.default_spk = "demo_spk"
        self.accepts_emotion = any(
            token in self.base_url for token in ("8005", "8105", "chatterbox", "voxcpm")
        )
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=3.0))

    async def probe(self) -> None:
        r = await self.client.get(f"{self.base_url}/info")
        r.raise_for_status()
        info = r.json()
        self.sample_rate = int(info.get("sample_rate", self.sample_rate))
        self.default_spk = str(info.get("default_spk") or self.default_spk)
        model = str(info.get("model", "")).lower()
        if "chatterbox" in model or "voxcpm" in model:
            self.accepts_emotion = True
        log.info("CosyVoice server: %s", info)

    async def list_speakers(self) -> dict[str, Any]:
        r = await self.client.get(f"{self.base_url}/speakers")
        r.raise_for_status()
        return r.json()

    async def clone(
        self,
        audio: bytes,
        filename: str = "prompt.wav",
        prompt_text: str = "",
        name: str = "",
        spk_id: str = "",
    ) -> dict[str, Any]:
        files = {"file": (filename or "prompt.wav", audio, "application/octet-stream")}
        data = {"prompt_text": prompt_text or "", "name": name or "", "spk_id": spk_id or ""}
        r = await self.client.post(
            f"{self.base_url}/clone",
            files=files,
            data=data,
            timeout=httpx.Timeout(120.0, connect=5.0),
        )
        r.raise_for_status()
        return r.json()

    async def delete_speaker(self, spk_id: str) -> dict[str, Any]:
        r = await self.client.delete(f"{self.base_url}/speakers/{spk_id}")
        r.raise_for_status()
        return r.json()

    async def synth(
        self,
        text: str,
        preempt: bool = False,
        spk_id: Optional[str] = None,
        instruct: Optional[str] = None,
        emotion: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> AsyncIterator[bytes]:
        """Yield int16 LE PCM; always even-sized chunks so Int16 解码不会错位。

        preempt=True 让服务端取消正在跑的生成（投机合成不该把真实合成堵在锁后面）。
        CosyVoice3-0.5B 的 instruct2 会把指令念出来并把音色带歪，中文路径不传 instruct。
        Chatterbox 仍用 emotion 调情绪强度。
        """
        pending = b""
        payload = {"text": text, "preempt": preempt}
        if spk_id:
            payload["spk_id"] = spk_id
        if speed and abs(speed - 1.0) > 0.01:
            payload["speed"] = speed
        # 只给会消费 emotion 的后端（Chatterbox）；CosyVoice 收到 instruct 就会漏读。
        if self.accepts_emotion:
            if instruct:
                payload["instruct"] = instruct
            if emotion:
                payload["emotion"] = emotion
        async with self.client.stream("POST", f"{self.base_url}/tts", json=payload) as r:
            r.raise_for_status()
            async for chunk in r.aiter_bytes():
                if not chunk:
                    continue
                pending += chunk
                # 保留偶数字节边界；奇数尾巴留给下一块
                n = len(pending) - (len(pending) % 2)
                if n:
                    yield pending[:n]
                    pending = pending[n:]
            if len(pending) >= 2:
                yield pending[: len(pending) - (len(pending) % 2)]

    async def aclose(self):
        await self.client.aclose()
