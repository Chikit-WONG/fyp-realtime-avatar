"""Runtime shims for the pinned Roadmap checkout.

The engine reuses the session pipeline from the Roadmap repository, which this
project carries as the `third_party/Roadmap` submodule pinned to `main`. Changes
that are not on `main` are applied here instead of modifying the submodule:

* `server/avatar/live.py` announces `AvatarLive.LEAD_MS` to the client, and this
  engine plays back with that lead (`engine.media.DEFAULT_LEAD_SEC`). `main`
  still announces 80 ms.
* `server/main.py` gained an `initialize_avatar` hook, so the poster is uploaded
  before LiveAct prepares the parked avatar run. On `main` the same order is
  reproduced by running the upload once in front of the first
  `LiveActClient.prepare()` call, which the lifespan makes before that run
  starts.
* Idle video must keep producing distinct LiveAct frames. The upstream
  "holding still, rare small blink" listen prompt yields near-duplicate
  JPEGs even when indices increase, so the gateway sets `LISTEN_PROMPT` to
  gentle breathing / blink / head motion. This is production, not a
  playback loop of historical frames.
* The pinned LiveAct worker has `/audio/finish` but no `/cancel`. Finishing the
  persistent audio stream releases its run so another avatar can prepare.

The first two shims stand down on a checkout that already carries the changes.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
from collections.abc import Awaitable, Callable

from server import main as roadmap_main
from server.avatar.live import AvatarLive, AvatarUnavailable
from server.avatar.liveact_client import LiveActClient

from .media import DEFAULT_LEAD_SEC

AVATAR_START_LEAD_MS = int(DEFAULT_LEAD_SEC * 1000)

_upload_hook_installed = False
_upload_done = False
_cancel_hook_installed = False


def apply_avatar_start_lead() -> None:
    """Match the avatar announcements and idle motion to gateway playback."""
    AvatarLive.LEAD_MS = AVATAR_START_LEAD_MS
    AvatarLive.LISTEN_PROMPT = (
        "A person looking at the camera, breathing gently with a small natural "
        "rise and fall of the shoulders, blinking naturally, and making tiny "
        "attentive head adjustments. Mouth closed, hands lowered and still, "
        "no talking, waving, nodding, or large gestures."
    )


def apply_liveact_cancel() -> None:
    """Finish streaming runs because the pinned worker has no cancel route."""
    global _cancel_hook_installed
    if _cancel_hook_installed:
        return
    _cancel_hook_installed = True
    original_cancel = LiveActClient.cancel

    @functools.wraps(original_cancel)
    async def cancel(self, run_id: str) -> None:
        try:
            await self.finish_audio(run_id)
        except Exception:
            await original_cancel(self, run_id)

    LiveActClient.cancel = cancel


async def wait_for_parked_video(components, timeout: float = 180.0) -> None:
    """Keep the gateway unready until its parked run has fresh video."""
    live = getattr(components, "avatar_live", None)
    if live is None:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if live._closed:
            raise AvatarUnavailable("parked avatar closed during startup")
        try:
            await asyncio.wait_for(live.ensure_started(), timeout=deadline - loop.time())
        except AvatarUnavailable:
            await asyncio.sleep(0.1)
            continue
        live._mark_warm_if_ready()
        while live.alive and not live._warm.is_set() and loop.time() < deadline:
            try:
                await asyncio.wait_for(live._warm.wait(), timeout=min(0.1, deadline - loop.time()))
            except asyncio.TimeoutError:
                pass
        if live._warm.is_set():
            return
    raise TimeoutError("parked LiveAct run did not produce warm video")


def lifespan_kwargs(initialize_avatar: Callable[[], Awaitable[None]]) -> dict:
    """Keyword arguments for `server.main.lifespan`.

    Returns the native hook when the Roadmap checkout has one, otherwise
    installs the equivalent hook and returns nothing to pass.
    """
    if "initialize_avatar" in inspect.signature(roadmap_main.lifespan).parameters:
        return {"initialize_avatar": initialize_avatar}
    _upload_before_avatar_prepare(initialize_avatar)
    return {}


def _upload_before_avatar_prepare(initialize_avatar: Callable[[], Awaitable[None]]) -> None:
    global _upload_hook_installed
    if _upload_hook_installed:
        return
    _upload_hook_installed = True
    original_prepare = LiveActClient.prepare

    @functools.wraps(original_prepare)
    async def prepare(self, *args, **kwargs):
        global _upload_done
        if not _upload_done:
            # Flip before awaiting: upload_avatar_image() calls prepare() itself.
            _upload_done = True
            await initialize_avatar()
        return await original_prepare(self, *args, **kwargs)

    LiveActClient.prepare = prepare
