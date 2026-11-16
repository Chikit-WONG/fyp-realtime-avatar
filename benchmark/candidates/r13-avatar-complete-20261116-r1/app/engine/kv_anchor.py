"""KV-anchor splice experiment (opt-in, ``DH_KV_ANCHOR_REBASE=1``).

Pairs with the worker's ``LIVEACT_KV_ANCHOR_REBASE=1``. At ``begin_turn``
the gateway proposes a committed-picture floor, a measured bridge and a
conservative stage estimate. The worker resolves one complete latent under
its existing audio-truncate lock, using its actual consumed PCM boundary
when known. Both sides use the returned frame; the player never independently
caps it after acceptance. A worker without proposal support ignores the
request, so it cannot silently apply an unconfirmed legacy anchor.

The bridge uses real mouth-picture readiness before idle playback drains;
the playback watermark and the bridge's own wait are excluded. Both flags
default off.
"""
from __future__ import annotations

from functools import wraps
from contextvars import ContextVar
import asyncio
import math
import os

_installed = False

# Matches liveact_experiments.kv_anchor.RAW_TAIL_LATENTS and the flex
# temporal stride. A stage emits ``latents * stride`` frames.
_RAW_TAIL_LATENTS = 2
_TEMPORAL_STRIDE = 4
# One latent past the measured opening. The next turn is often a little
# slower than the sample already in hand; the extra frames are what keep
# the picture moving until the mouth arrives.
_ANCHOR_MARGIN_SEC = 0.20


def enabled() -> bool:
    raw = os.environ.get("DH_KV_ANCHOR_REBASE", "0")
    return (raw or "0").strip().lower() in {"1", "true", "yes", "on"}


def horizon_frames(live) -> int:
    """Frames of the current schedule stage that raw KV can still hold.

    A turn burst (``2,4`` / ``1,2`` / ``2,2`` / ``1,4``) replaces the next
    stage; otherwise the schedule's repeating last size is the stage. Both
    are capped at the two raw latents that survive every flex fold.
    """
    latents = _RAW_TAIL_LATENTS
    burst_on = getattr(live, "_burst_enabled", None)
    if callable(burst_on) and burst_on():
        pattern = live._chunk_burst_pattern()
        latents = min(_RAW_TAIL_LATENTS, int(pattern[0]))
    else:
        schedule = getattr(getattr(live, "client", None), "chunk_schedule", "") or ""
        parts = [part for part in str(schedule).replace(" ", "").split(",") if part]
        if parts:
            try:
                latents = min(_RAW_TAIL_LATENTS, max(1, int(parts[-1])))
            except ValueError:
                latents = _RAW_TAIL_LATENTS
    return max(1, latents * _TEMPORAL_STRIDE)


def _generated_frame(live):
    """Last frame index ``AvatarLive.video_frames`` has already counted."""
    count = getattr(live, "video_frames", None)
    if count is None:
        return None
    try:
        count = int(count)
    except (TypeError, ValueError):
        return None
    if count <= 0:
        return None
    return count - 1


def _picture_sec(pacer):
    """Reply-picture time. Falls back to the pacer's raw samples.

    The deployed pacer may predate ``reply_picture_sec``. Its watermark
    must not be read here.
    """
    if pacer is None:
        return None
    reader = getattr(pacer, "reply_picture_sec", None)
    if callable(reader):
        try:
            return float(reader())
        except (TypeError, ValueError):
            return None
    samples = getattr(pacer, "opening_samples", None)
    if samples:
        ordered = sorted(float(item) for item in samples)
        return ordered[math.ceil(len(ordered) * 0.95) - 1]
    initial = getattr(pacer, "initial_watermark", None)
    if initial is None:
        return None
    try:
        return float(initial)
    except (TypeError, ValueError):
        return None


def bridge_frames(live, pacer, fps) -> int:
    """Listening frames to show before the KV cut.

    The floor is one raw-tail stage of the live schedule. Above that, the
    bridge is the measured reply-picture time plus ``_ANCHOR_MARGIN_SEC``.
    A 2s watermark never enters this number.
    """
    budget = getattr(pacer, 'listen_budget', None)
    if budget is not None and budget.active and budget.supported:
        return math.ceil(budget.reserve(stage_frames(live), float(fps)) * float(fps))
    floor = horizon_frames(live)
    try:
        rate = float(fps)
    except (TypeError, ValueError):
        rate = 20.0
    if rate <= 0:
        rate = 20.0
    estimate = _picture_sec(pacer)
    if estimate is None or estimate < 0:
        return floor
    frames = int(round((estimate + _ANCHOR_MARGIN_SEC) * rate))
    return max(floor, frames)


def stage_frames(live) -> int:
    """Frames in the longest stage this schedule can still be rendering.

    Flex compression only keeps two raw latents, but the stage already
    consuming audio can be the schedule's 4-latent block (0.8s). An
    opening gesture's ``skip=1`` is that block: its frames are committed
    and not yet in the player queue.
    """
    schedule = getattr(getattr(live, "client", None), "chunk_schedule", "") or ""
    parts = [part for part in str(schedule).replace(" ", "").split(",") if part]
    latents = 1
    for part in parts:
        try:
            latents = max(latents, int(part))
        except ValueError:
            continue
    return max(1, latents * _TEMPORAL_STRIDE)


def splice_anchor_frame(drawn, received_head=None, generated_frame=None,
                        in_flight=0) -> int | None:
    """Last listening frame to show before the reply picture.

    The cut is the newest frame the worker has produced or already
    queued, plus the stage still in flight. Cutting earlier deletes
    those frames and leaves a hole until the mouth or the gesture
    arrives. ``in_flight`` may point slightly past a stage that has not
    started; the worker then keeps its generated history instead of
    rebasing onto a latent that does not exist.
    """
    if drawn is None or int(drawn) < 0:
        return None
    anchor = int(drawn)
    for value in (received_head, generated_frame):
        if value is None:
            continue
        try:
            value = int(value)
        except (TypeError, ValueError):
            continue
        if value > anchor:
            anchor = value
    try:
        extra = max(0, int(in_flight))
    except (TypeError, ValueError):
        extra = 0
    return anchor + extra


def cap_anchor_at_kept(anchor, fed_sec, fps) -> int | None:
    """Stop the bridge at the last frame this splice will still emit.

    ``fed_sec`` is the audio the worker kept. Frames past that boundary
    are not generated, and a bridge that points at them waits on nothing.
    """
    if anchor is None:
        return None
    try:
        rate = float(fps)
        kept = float(fed_sec)
    except (TypeError, ValueError):
        return anchor
    if rate <= 0 or kept < 0:
        return anchor
    count = int(round(kept * rate))
    if count <= 0:
        return int(anchor)
    return min(int(anchor), count - 1)


_anchor_scope = ContextVar("kv_anchor_scope", default=None)


class _AnchorClientProxy:
    """Keep per-avatar wrappers off the shared HTTP client and its locks."""
    def __init__(self, client, owner):
        self._wrapped = client
        self._owner = owner
        self._dh_kv_anchor_wrapped = True

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


def _make_scope(live):
    return dict(owner=live, epoch=getattr(live, "_dh_kv_anchor_epoch", None),
                task=asyncio.current_task(), sid=getattr(live, "sid", None),
                pacer=getattr(live, "_dh_idle_pacer", None), client=live.client,
                anchor=getattr(live, "_dh_pending_kv_anchor", None),
                minimum=getattr(live, "_dh_pending_kv_anchor_min", None),
                preferred=getattr(live, "_dh_pending_kv_anchor_preferred", None))


def _scope_current(scope):
    live = scope["owner"]
    return (scope["epoch"] is getattr(live, "_dh_kv_anchor_epoch", None)
            and scope["sid"] == getattr(live, "sid", None)
            and scope["pacer"] is getattr(live, "_dh_idle_pacer", None)
            and scope["client"] is live.client
            and not getattr(live, "_closed", False))


def _wrap_client(live) -> None:
    client = getattr(live, "client", None)
    if client is None:
        return
    if isinstance(client, _AnchorClientProxy):
        if client._owner is live:
            return
        client = client._wrapped
    original = client.truncate_audio
    client = _AnchorClientProxy(client, live)

    async def truncate_audio(run_id, keep_seconds, *, use_consumed_boundary=False,
                             fallback_keep_seconds=None):
        scope = _anchor_scope.get()
        # Background tasks inherit ContextVars. Only the task opening this
        # turn may negotiate its anchor; an idle truncate remains ordinary.
        if (scope is None or scope["owner"] is not live
                or scope["task"] is not asyncio.current_task()):
            return await original(
                run_id, keep_seconds, use_consumed_boundary=use_consumed_boundary,
                fallback_keep_seconds=fallback_keep_seconds)
        if (not _scope_current(scope)
                or getattr(live, "run_id", run_id) != run_id):
            raise asyncio.CancelledError("stale KV-anchor opening")
        anchor = scope["anchor"]
        if anchor is None:
            return await original(
                run_id, keep_seconds,
                use_consumed_boundary=use_consumed_boundary,
                fallback_keep_seconds=fallback_keep_seconds,
            )
        import logging
        logging.getLogger("engine.kv_anchor").info(
            "propose kv_anchor_frame=%s keep=%.2f", anchor, keep_seconds)
        minimum, preferred = scope["minimum"], scope["preferred"]
        result = await client._audio_post(
            f"{client.base_url}/api/runs/{run_id}/audio/truncate",
            json={
                "keep_seconds": float(keep_seconds),
                "use_consumed_boundary": use_consumed_boundary,
                "fallback_keep_seconds": (
                    fallback_keep_seconds
                    if fallback_keep_seconds is not None else keep_seconds
                ),
                # Old workers ignore the proposal rather than applying an
                # unconfirmed legacy anchor behind this player's back.
                "kv_anchor_proposal": {
                    "frame": int(anchor),
                    "min_frame": int(anchor if minimum is None else minimum),
                    "preferred_frame": int(anchor if preferred is None else preferred),
                },
            },
        )
        if (not _scope_current(scope)
                or getattr(live, "run_id", run_id) != run_id):
            raise asyncio.CancelledError("stale KV-anchor acknowledgement")
        # Older workers and workers with the experiment disabled must not
        # make the player wait for a KV cut they never accepted.
        final = result.get("kv_anchor_frame")
        accepted = (result.get("kv_anchor_accepted") is True
                    and isinstance(final, int) and not isinstance(final, bool)
                    and final >= (0 if minimum is None else minimum)
                    and final % _TEMPORAL_STRIDE == 0)
        logging.getLogger("engine.kv_anchor").info(
            "kv anchor agreed=%s proposed=%s min=%s preferred=%s final=%s kept=%s",
            accepted, anchor, minimum, preferred, final,
            result.get("total_audio_seconds"))
        live._dh_kv_anchor_accepted = accepted
        pacer = getattr(live, "_dh_idle_pacer", None)
        if pacer is not None:
            pacer.kv_anchor_supported = accepted
        video = getattr(pacer, "video", None) if pacer is not None else None
        if video is not None:
            video._kv_anchor_index = final if accepted else None
        return result

    client.truncate_audio = truncate_audio
    live.client = client


def install() -> None:
    global _installed
    if _installed or not enabled():
        return
    _installed = True
    from server.avatar.live import AvatarLive

    original_begin = AvatarLive.begin_turn
    original_set_io = AvatarLive._set_io

    @wraps(original_set_io)
    def set_io(self, sid, send_json, send_bytes, on_playback_start, on_timing):
        self._dh_kv_anchor_epoch = object()
        result = original_set_io(self, sid, send_json, send_bytes,
                                 on_playback_start, on_timing)
        _wrap_client(self)
        return result

    @wraps(original_begin)
    async def begin_turn(self, play_q):
        epoch = self._dh_kv_anchor_epoch = object()
        pacer = getattr(self, "_dh_idle_pacer", None)
        video = getattr(pacer, "video", None) if pacer is not None else None
        anchor = None
        minimum = preferred = None
        detail = f"pacer={'yes' if pacer is not None else 'none'}"
        if video is not None:
            drawn = getattr(video, "_drawn", None)
            queued = [frame[0] for frame in (getattr(video, "_frames", ()) or ())]
            head = max(queued) if queued else drawn
            generated = _generated_frame(self)
            horizon = bridge_frames(self, pacer, getattr(video, "fps", 20))
            in_flight = stage_frames(self)
            anchor = splice_anchor_frame(drawn, head, generated, in_flight)
            if anchor is not None:
                minimum = max(int(value) for value in (drawn, head, generated)
                              if value is not None)
                preferred = max(minimum, int(drawn) + int(horizon))
            # The measured opening is a floor. It must not pull the cut
            # back through frames the worker has already committed: that
            # hole is the freeze at the start of a gesture.
            if anchor is not None and drawn is not None and horizon:
                anchor = max(anchor, int(drawn) + int(horizon))
            schedule = getattr(getattr(self, "client", None), "chunk_schedule", "")
            detail += (
                f" drawn={drawn} head={head} generated={generated}"
                f" horizon_frames={horizon} in_flight={in_flight}"
                f" schedule={schedule} anchor={anchor}"
            )
            if anchor is not None:
                video._kv_anchor_index = anchor
        self._dh_pending_kv_anchor = anchor
        self._dh_pending_kv_anchor_min = minimum
        self._dh_pending_kv_anchor_preferred = preferred
        self._dh_kv_anchor_accepted = False
        import logging
        logging.getLogger("engine.kv_anchor").info(
            "[%s] begin_turn %s", getattr(self, "sid", "?"), detail)
        scope_token = _anchor_scope.set(_make_scope(self))
        try:
            result = await original_begin(self, play_q)
            if self._dh_kv_anchor_epoch is not epoch:
                raise asyncio.CancelledError("superseded KV-anchor opening")
            if video is not None and not self._dh_kv_anchor_accepted:
                video._kv_anchor_index = None
            # The truncate transaction already agreed the final latent boundary;
            # do not independently move the player cut after the worker ACK.
            return result
        except BaseException:
            # Failed/cancelled startup must not hold later PCM on this cut.
            if self._dh_kv_anchor_epoch is epoch and video is not None:
                video._kv_anchor_index = None
            raise
        finally:
            _anchor_scope.reset(scope_token)
            if self._dh_kv_anchor_epoch is epoch:
                self._dh_pending_kv_anchor = None
                self._dh_pending_kv_anchor_min = None
                self._dh_pending_kv_anchor_preferred = None

    AvatarLive._set_io = set_io
    AvatarLive.begin_turn = begin_turn
