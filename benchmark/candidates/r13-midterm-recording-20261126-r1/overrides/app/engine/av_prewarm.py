"""Load lazy OpenAI SDK resources before the first microphone turn."""

from __future__ import annotations

from contextlib import aclosing
import hashlib
import time
from typing import Any

from . import av_trace


def prewarm_llm_resources(components: Any) -> None:
    clients = [getattr(components, "llm", None),
               getattr(components, "text_eot", None)]
    clients.extend(getattr(profile, "text_eot", None)
                   for profile in getattr(components, "langs", {}).values())
    seen = set()
    for llm in clients:
        client = getattr(llm, "client", None)
        if client is None or id(client) in seen:
            continue
        seen.add(id(client))
        started = time.monotonic()
        # Chat is a lazy SDK property. On the first speech turn it imports the
        # full resource tree synchronously and blocks the video event loop.
        _ = client.chat.completions
        av_trace.event("llm_sdk_prewarmed", ms=round((time.monotonic() - started) * 1000))


async def warm_reply_prefix(components, models, lang="zh"):
    """Use the selected profile and live LLM stream, without creating a session."""
    if models.lang != lang:
        models = components.langs[lang].models
    prompt = models.system_prompt
    if not prompt.strip():
        raise ValueError("empty reply profile")
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": "请只说一个好字。"}]
    started = time.monotonic()
    first = None
    async with aclosing(components.llm.stream(messages)) as stream:
        async for token in stream:
            if token and token.strip() and first is None:
                first = time.monotonic()
    if first is None:
        raise ValueError("no reply tokens during prefix warmup")
    av_trace.event("reply_prefix_warmed", lang=lang, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   first_token_ms=round((first-started)*1000), total_ms=round((time.monotonic()-started)*1000))
