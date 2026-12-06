"""Opt-in frame identity trace for playback experiments."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
import traceback
import zlib

import numpy as np


MAGIC = 0xA5C3
CELL = 4
GRID = 8
log = logging.getLogger("engine.av_trace")


def enabled() -> bool:
    return os.environ.get("DH_AV_TRACE") == "1"


def event(stage: str, **fields: object) -> None:
    if enabled():
        log.info(
            "avtrace %s",
            json.dumps(
                {"stage": stage, "mono_ns": time.monotonic_ns(), **fields},
                separators=(",", ":"),
            ),
        )


async def watch_event_loop() -> None:
    """Record stalls that delay both queued video and incoming AVF1 messages."""
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    stopped = threading.Event()
    last_tick = time.monotonic()
    sampled = False

    def sample_stack() -> None:
        nonlocal sampled
        while not stopped.wait(0.05):
            age_ms = (time.monotonic() - last_tick) * 1000
            if age_ms < 150 or sampled:
                continue
            sampled = True
            current = sys._current_frames().get(loop_thread)
            if current is None:
                continue
            frames = traceback.extract_stack(current)
            useful = [item for item in frames if "importlib" not in item.filename]
            stack = [f"{os.path.basename(item.filename)}:{item.lineno}:{item.name}"
                     for item in useful[-18:]]
            event("loop_stack", age_ms=round(age_ms), stack=stack)

    sampler = threading.Thread(target=sample_stack, daemon=True)
    sampler.start()
    due = loop.time() + 0.05
    try:
        while True:
            await asyncio.sleep(max(0, due - loop.time()))
            now = loop.time()
            lag_ms = (now - due) * 1000
            if lag_ms > 100:
                event("loop_lag", lag_ms=round(lag_ms))
            last_tick = time.monotonic()
            sampled = False
            due = now + 0.05
    finally:
        stopped.set()
        sampler.join(timeout=0.2)


def run_code(run_id: str) -> int:
    return zlib.crc32(run_id.encode()) & 0xFFFF


def stamp(image: np.ndarray, run_id: str, index: int) -> np.ndarray:
    """Put a diagnostic source identity into a 32x32 corner of a fresh frame."""
    if image.shape[0] < GRID * CELL or image.shape[1] < GRID * CELL:
        raise ValueError("frame is too small for the diagnostic stamp")
    value = (MAGIC << 48) | (run_code(run_id) << 32) | (index & 0xFFFFFFFF)
    marked = image.copy()
    for bit in range(GRID * GRID):
        row, column = divmod(bit, GRID)
        level = 255 if (value >> (63 - bit)) & 1 else 0
        marked[row * CELL:(row + 1) * CELL,
               column * CELL:(column + 1) * CELL] = level
    return marked


def read_stamp(
    image: np.ndarray, *, source_size: tuple[int, int] | None = None
) -> tuple[int, int] | None:
    """Decode the source identity after video transport or image resizing."""
    source_width, source_height = source_size or (image.shape[1], image.shape[0])
    if source_height < GRID * CELL or source_width < GRID * CELL:
        return None
    value = 0
    for bit in range(GRID * GRID):
        row, column = divmod(bit, GRID)
        y = round((row * CELL + CELL / 2) * image.shape[0] / source_height)
        x = round((column * CELL + CELL / 2) * image.shape[1] / source_width)
        sample = image[min(y, image.shape[0] - 1), min(x, image.shape[1] - 1)]
        value = (value << 1) | int(float(np.mean(sample)) >= 128)
    if value >> 48 != MAGIC:
        return None
    return (value >> 32) & 0xFFFF, value & 0xFFFFFFFF
