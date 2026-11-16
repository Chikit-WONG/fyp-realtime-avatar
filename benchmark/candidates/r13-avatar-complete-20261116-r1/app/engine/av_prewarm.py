"""Load lazy OpenAI SDK resources before the first microphone turn."""

from __future__ import annotations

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
