"""Ask a multimodal model one *state* question about hand crops.

    python3 -m engine.tests.action_lab.vlm_hands --grid GRID.jpg --cells A,B,C,D,E

The judge is deliberately asked for a state, not a preference.  The earlier
attempt at pairwise preference judging on this avatar came back with all ties
and a verdict that flipped with the row order (see README item 24), while a
question like "are the fingers individually distinguishable" has an answer that
can be wrong, which is what makes it usable.  The cells are unlabelled, so the
caller's hypothesis cannot leak into the answer.

One request per grid, on purpose: the key belongs to the operator and is used
sparingly.  Read it from ``OPENROUTER_API_KEY`` or the key file next to the lab
data.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import httpx

KEY_FILE = Path("/data/dh-engine-lab/action-lab/openrouter.key")
URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-2.5-flash"

PROMPT = (
    "This image is a grid of close-up crops of a hand from a portrait video. "
    "For each cell, answer about the hand in that cell only:\n"
    "- fingers_readable: are the individual fingers distinguishable, or do they "
    "merge into each other or into the face/skin behind them? true/false\n"
    "- most_likely_flaw: the single most likely visual flaw, in English, at most "
    "12 words (say 'none obvious' if it looks clean)\n"
    "Answer with one JSON object mapping cell letter -> {fingers_readable, "
    "most_likely_flaw}. No other text."
)


def api_key(path: Path = KEY_FILE) -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    raise SystemExit(f"no OpenRouter key: set OPENROUTER_API_KEY or write {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--cells", default="A,B,C,D,E")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    grid = Path(args.grid)
    encoded = base64.b64encode(grid.read_bytes()).decode()
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{PROMPT}\nCells present: {args.cells}.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                ],
            }
        ],
        "max_tokens": 600,
        "temperature": 0.0,
    }
    response = httpx.post(
        URL,
        json=payload,
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
        },
        timeout=120.0,
    )
    response.raise_for_status()
    body = response.json()
    text = body["choices"][0]["message"]["content"]
    usage = body.get("usage") or {}
    print(text)
    print(f"[tokens: {usage.get('total_tokens')}]")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
