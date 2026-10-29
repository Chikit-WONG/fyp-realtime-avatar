"""Warm the vLLM server before the gateway starts serving.

One-shot service: compiles CUDA kernels and fills the prefix cache before the
gateway starts. Exits non-zero if the server never accepts the request, so
`docker compose` stops the gateway from starting behind a cold LLM.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

URL = os.getenv("DH_WARMUP_URL", "http://127.0.0.1:8001/v1/chat/completions")
TIMEOUT = float(os.getenv("DH_WARMUP_TIMEOUT", "600"))
ROUNDS = int(os.getenv("DH_WARMUP_ROUNDS", "2"))
BODY = json.dumps({
    "model": os.getenv("LLM_MODEL", "gemma-4-26B-A4B-it"),
    "messages": [
        {"role": "system", "content": "You are a helpful assistant. Keep answers concise."},
        {"role": "user", "content": "你好"},
    ],
    "stream": True,
    "max_tokens": 64,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}).encode()


def warm() -> None:
    for _ in range(ROUNDS):
        request = urllib.request.Request(
            URL, data=BODY,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            while response.read(4096):
                pass


def main() -> None:
    deadline = time.monotonic() + TIMEOUT
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            started = time.monotonic()
            warm()
            print(f"vLLM warmup done in {time.monotonic() - started:.1f}s", flush=True)
            return
        except (OSError, urllib.error.HTTPError) as exc:
            last_error = exc
            time.sleep(1)
    raise SystemExit(f"vLLM warmup failed: {last_error}")


if __name__ == "__main__":
    main()
