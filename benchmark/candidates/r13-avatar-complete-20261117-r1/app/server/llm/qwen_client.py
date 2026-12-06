"""通过 OpenAI 兼容接口访问 vLLM。模型名由 LLM_MODEL 决定，关闭 thinking 以保证首 token 延迟。"""
from __future__ import annotations

import logging
from typing import AsyncIterator

log = logging.getLogger(__name__)


class QwenClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ):
        from openai import AsyncOpenAI  # type: ignore

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        # 贪心解码：投机用的是同一段前缀，采样一旦有随机性，投机出的句子和真实回复
        # 就对不上，投机 TTS 的音频全部作废。确定性解码是投机能省时间的前提。
        self.temperature = temperature

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        try:
            async for chunk in resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        finally:
            # 取消旧投机/字幕时立刻关闭 HTTP 流，让 vLLM 释放对应请求；
            # 单纯退出 Python 的 async for 不保证 SDK 响应已关闭。
            await resp.close()
