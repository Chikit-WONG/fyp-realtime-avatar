"""Avatar motion policy: a speaking pose, and listening reactions that know
when the avatar is the one talking.

The deployed pipeline has one prompt for the whole persistent run, and that
prompt is a *listening* pose ("a person sitting very still, no talking, no
expression changes").  Speech is driven by the audio, so the reply works, but
the body is commanded to stay a statue the moment a gesture's hold expires:
the operator sees "one gesture, then freeze" while the mouth keeps moving.
Measured on gpu1 (2026-10-10): every stage prompt in a live session was one of
the listening cues, and the gesture path never fired at all.

This module adds the missing layer, all on the gateway side:

* **a speaking pose** applied for the reply and released when its audio ends,
  so a gesture falls back to "someone talking" instead of "someone listening";
* **listening reactions that respect the reply** - a cue can no longer land in
  the middle of the avatar's own sentence, which is what the timing metrics
  catch today;
* **a pause reaction** driven by the turn state machine, so a small nod answers
  the user's pause instead of a wall-clock timer;
* an **event sink** so the offline replay rig can record what the policy did.

``DH_MOTION=off`` restores the previous behaviour.
"""
from __future__ import annotations

import asyncio
import contextlib
from contextvars import ContextVar
import logging
import os
import time
from typing import Callable, Optional

from . import listen_style

log = logging.getLogger("engine.motion")

# The pose a speaking person holds.
#
# Keep the direction short and positive: stable head and shoulders while
# speaking, with a relaxed face and natural blinks. This is a code default,
# rather than a deployment-specific prompt override.
#
# A raised hand is already in the worker's KV state. Telling the next stage
# that the hands are already lowered makes that stage's first frame delete the
# hand (source index still continuous; measured on the cheek rest, 2026-10-22).
# The same sentence is re-read on every speech stage, so a hand that drifts up
# during an ordinary reply, an interruption, or any other pose switch vanishes
# the same way. Ask for a continuous lowering instead, and do not name a new
# hand position in front of the body: that wording pulls a hand into frame.
# A generic "keep the hand" sentence does not hold a pose the text no longer
# describes: cheek then that sentence is a smear at index 96 and gone by 104.
# Restating the gesture itself keeps the hand through the following stages
# (same boundary, hand still on the cheek at index 128, gpu2 2026-10-23).
SPEAK_PROMPT = listen_style.LISTEN_HAND_CONTINUITY + (
    "A person speaks naturally to the camera with a steady head and still "
    "shoulders, a relaxed face and natural blinks. Let only the eyes and subtle "
    "facial expression follow the words; do not turn or nod the head."
)
QUIET_SPEAK_PROMPT = listen_style.CONVERSATION_POSTURE + (
    "The lips and jaw articulate the words. The eyes blink naturally, "
    "with small facial expressions following the reply."
)
_CLOSED_MOUTH = "Mouth stays closed, head stays still, no head turn, no talking."
_SPEAK_MOUTH = "The mouth moves naturally with the words. "
_SPEAK_HEAD = "Head stays still, no head turn."

# How long after the reply's speech the picture may still be inside the spoken
# audio, in seconds.  The gateway emits frames behind the fed PCM timeline, so
# the video clock is the one that matches what the viewer hears.
REPLY_TAIL_SEC = 0.25
# The generation clock runs ahead of what the viewer hears (the engine buffers
# roughly 1.5 s), so settling on the raw comparison relaxed the body 0.4-0.8 s
# before the sentence ended (measured on gpu2, 2026-10-10, listen-reply and
# long-listen).  Wait this much longer before calling the reply over.
SETTLE_BIAS_SEC = float(os.environ.get("DH_MOTION_SETTLE_BIAS_SEC", "0.8") or 0.8)

_sink: Optional[Callable[[dict], None]] = None
_installed = False
_reply_open: ContextVar[bool] = ContextVar("motion_reply_open", default=False)


def enabled() -> bool:
    return (os.environ.get("DH_MOTION", "1") or "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
        "",
    }


def set_event_sink(sink: Optional[Callable[[dict], None]]) -> None:
    """Offline rigs attach a sink; production leaves it unset."""
    global _sink
    _sink = sink


def reset_pause_reaction(live) -> None:
    """Allow one more pause reaction on this run."""
    if live is not None:
        live._dh_motion_pause_answered = False


def cancel_pause(live) -> None:
    """Drop an in-flight pause cue when the user commits their turn."""
    task = getattr(live, "_dh_pause_task", None)
    if task is not None and not task.done():
        task.cancel()
    if live is not None:
        live._dh_pause_task = None


def _emit(kind: str, **fields: object) -> None:
    if _sink is not None:
        _sink({"kind": kind, "mono": time.monotonic(), **fields})


def reply_audible(live, *, bias: float = 0.0, pending_tail: bool = True) -> bool:
    """True while the viewer can still hear the avatar's own reply.

    ``turn.ended`` is set when TTS stops *feeding*, which happens while the
    sentence is still being heard.  The visible video clock stays behind the
    fed timeline, so "the picture has not reached the end of the speech yet" is
    the honest test for "the avatar is still the one talking".
    """
    turn = getattr(live, "turn", None)
    if turn is None:
        return False
    # end_turn means TTS stopped feeding, not that the browser heard its last
    # sample. Keep the speaking pose until media playback reports completion;
    # generated frame counts run ahead of the audio clock and used to switch
    # the worker back to REST before the reply had started in the browser.
    if pending_tail and getattr(live, "_dh_reply_tail_turn", None) is turn:
        return True
    if not getattr(turn, "ended", False):
        return True
    if getattr(turn, "aborted", False):
        return False
    fps = float(getattr(live, "fps", 0) or 0)
    if fps <= 0:
        return False
    video_sec = float(getattr(live, "video_frames", 0)) / fps
    return video_sec < float(getattr(live, "speech_end_sec", 0.0)) + REPLY_TAIL_SEC + bias


def speak_over_hand(prompt: str) -> str:
    """Keep a host hand pose while the mouth follows the reply.

    Replacing the gesture sentence with the ordinary speaking pose deletes the
    hand on the next stage. The closed-mouth tail is the only part that has to
    change, and the hand must be named again or the model still drops it.
    """
    if _CLOSED_MOUTH not in prompt:
        return SPEAK_PROMPT
    # Only the cheek rest survived a speech rewrite: the hand was still on the
    # cheek at index 128. Rewriting the hair touch the same way dropped the
    # hand by index 104 and later brought it back across the eye, so hair
    # keeps the ordinary speaking pose.
    if "against one cheek" not in prompt and "against the cheek" not in prompt:
        return SPEAK_PROMPT
    stay = "The hand stays against the cheek. "
    return prompt.replace(
        _CLOSED_MOUTH, _SPEAK_MOUTH + stay + _SPEAK_HEAD, 1,
    )


def listen_over_hand(prompt: str) -> str | None:
    """Closed-mouth form of a cheek pose that has already been shown to hold.

    The speaking form keeps the hand through the reply. Returning to listen
    must name that same hand again; the ordinary rest sentence removes it.
    """
    if "against one cheek" not in prompt and "against the cheek" not in prompt:
        return None
    stay = "The hand stays against the cheek. "
    spoken = _SPEAK_MOUTH + stay + _SPEAK_HEAD
    if spoken in prompt:
        return prompt.replace(spoken, stay + _CLOSED_MOUTH, 1)
    if _CLOSED_MOUTH in prompt:
        if stay in prompt:
            return prompt
        return prompt.replace(_CLOSED_MOUTH, stay + _CLOSED_MOUTH, 1)
    return None


def speaking_prompt(live) -> str:
    """Speaking pose, or the recent host hand pose with the mouth free to talk."""
    prompt = getattr(live, "_dh_visible_hand_prompt", None)
    until = float(getattr(live, "_dh_visible_hand_until", 0) or 0)
    if isinstance(prompt, str) and prompt and time.monotonic() < until:
        # Keep the established transition while a recently visible hand is returning.
        return speak_over_hand(prompt)
    return QUIET_SPEAK_PROMPT if listen_style.requests_only_motion() else SPEAK_PROMPT


def listening_prompt(live) -> str:
    """Listening pose. Keep a cheek the worker is still showing.

    A reply with no mapped gesture calls ``reset_listen_prompt(force=True)``
    while the sentence is playing, and playback completion does it again.
    Both otherwise send the ordinary rest sentence, and that lowering clause
    deletes the hand on the next stage.
    """
    base = getattr(live, "LISTEN_PROMPT", "") or listen_style.REST_PROMPT
    current = getattr(live, "_prompt", None) or ""
    held = listen_over_hand(current)
    if held:
        return held
    prompt = getattr(live, "_dh_visible_hand_prompt", None)
    until = float(getattr(live, "_dh_visible_hand_until", 0) or 0)
    if isinstance(prompt, str) and prompt and time.monotonic() < until:
        held = listen_over_hand(prompt)
        if held:
            return held
    return base


def listen_reset_text(live) -> str | None:
    """Prompt ``reset_listen_prompt`` should send, or None for the normal rest.

    Reply control forces a listen reset while the sentence is still playing.
    If the cheek is already on screen, repeat that sentence instead of the
    lowering rest. A later reset, once the reply has ended, closes the mouth
    and names the same hand.
    """
    speaking = False
    ask = getattr(live, "_speaking", None)
    if callable(ask):
        try:
            speaking = bool(ask())
        except Exception:
            speaking = False
    current = getattr(live, "_prompt", None) or ""
    if speaking and "The hand stays against the cheek." in current:
        return current
    replacement = speaking_prompt(live) if speaking else listening_prompt(live)
    if "The hand stays against the cheek." not in (replacement or ""):
        return None
    return replacement


def after_pose(live) -> str:
    """The pose a limited-life gesture must fall back to."""
    if _reply_open.get() or reply_audible(live):
        return speaking_prompt(live)
    return listening_prompt(live)


def _live_ready(live) -> bool:
    return bool(
        live is not None
        and getattr(live, "alive", False)
        and getattr(live, "run_id", None)
        and not getattr(live, "_closed", False)
    )


async def set_pose(live, pose: str) -> None:
    """Apply the base pose unless this run is already on it."""
    from . import avatar_scene
    if avatar_scene.busy(live):
        return
    if not _live_ready(live):
        log.info(
            "motion pose %s skipped (alive=%s run=%s closed=%s)",
            pose,
            getattr(live, "alive", None),
            getattr(live, "run_id", None),
            getattr(live, "_closed", None),
        )
        return
    text = speaking_prompt(live) if pose == "speak" else listening_prompt(live)
    text = avatar_scene.compose(live, text)
    if not text:
        return
    # The worker prompt can change outside set_pose (barge-in, action release,
    # scene reset). A cached target is safe only when the worker still reports
    # that exact prompt; trusting the label alone skipped the next speaking
    # pose and left audible speech on a listening/closed-mouth prompt.
    if (getattr(live, "_dh_motion_pose", None) == pose
            and getattr(live, "_prompt", None) == text):
        return
    live._dh_motion_gen = int(getattr(live, "_dh_motion_gen", 0)) + 1
    try:
        await live.set_prompt(text)
    except Exception as exc:  # noqa: BLE001
        log.warning("motion pose %s failed: %s", pose, exc)
        return
    # AvatarLive.set_prompt logs transport failures rather than raising them.
    # Cache only an acknowledged prompt so the next request can retry.
    if getattr(live, "_prompt", None) != text:
        return
    live._dh_motion_pose = pose
    log.info("[%s] motion pose -> %s", getattr(live, "sid", "?"), pose)
    _emit(kind="pose", pose=pose, run=getattr(live, "run_id", None))


async def _settle_pose_when_quiet(live, turn) -> None:
    """Let the reply expression decay, then return to the listening pose."""
    gen = int(getattr(live, "_dh_motion_gen", 0))
    owner = (getattr(live, "sid", None), getattr(live, "run_id", None))
    deadline = time.monotonic() + float(
        os.environ.get("DH_MOTION_SETTLE_MAX_SEC", "25") or 25
    )
    while (
        _live_ready(live)
        and reply_audible(live, bias=SETTLE_BIAS_SEC, pending_tail=False)
        and time.monotonic() < deadline
    ):
        if (
            gen != int(getattr(live, "_dh_motion_gen", 0))
            or getattr(live, "turn", None) is not turn
            or getattr(turn, "aborted", False)
        ):
            return
        await asyncio.sleep(0.1)
    if not _live_ready(live) or owner != (getattr(live, "sid", None), getattr(live, "run_id", None)):
        return
    if (
        gen != int(getattr(live, "_dh_motion_gen", 0))
        or getattr(live, "turn", None) is not turn
        or getattr(turn, "aborted", False)
    ):
        return
    if reply_audible(live, bias=SETTLE_BIAS_SEC, pending_tail=False):
        return
    from . import avatar_scene
    if await apply_reply_settle(live):
        return
    await set_pose(live, "rest")


async def settle_pose_when_quiet(live) -> None:
    """Run the reply-tail settle under an exclusive mouth-closing lock."""
    turn = getattr(live, "turn", None)
    if turn is None:
        return
    live._dh_reply_tail_turn = turn
    try:
        await _settle_pose_when_quiet(live, turn)
    finally:
        if getattr(live, "_dh_reply_tail_turn", None) is turn:
            live._dh_reply_tail_turn = None


async def apply_reply_settle(live) -> bool:
    """Return directly to REST once the reply can no longer be heard.

    A dedicated "you have just finished speaking, close your mouth" prompt
    sounds safer than it is: it is still a prompt transition, and LiveAct can
    render that transition as a new talking mouth.  REST already specifies a
    closed mouth and natural blinks, so the reliable close is to leave the
    speaking prompt for that unchanged pose without an intermediate direction.
    """
    if (
        os.environ.get("DH_MOTION_REPLY_SETTLE", "1") or "1"
    ).strip().lower() in {"0", "false", "no", "off", ""}:
        return False
    turn = getattr(live, "turn", None)
    if (
        turn is None
        or not getattr(turn, "ended", False)
        or getattr(turn, "aborted", False)
        or getattr(live, "_dh_reply_settled_turn", None) is turn
        or getattr(live, "_dh_reply_settle_pending_turn", None) is turn
    ):
        return False
    live._dh_reply_settle_pending_turn = turn
    try:
        await set_pose(live, "rest")
    except Exception as exc:  # noqa: BLE001
        live._dh_reply_settle_pending_turn = None
        log.warning("reply settle failed; using rest pose: %s", exc)
        return False
    rest = listening_prompt(live)
    if getattr(live, "_prompt", None) != rest:
        live._dh_reply_settle_pending_turn = None
        return False
    if (
        getattr(live, "turn", None) is not turn
        or getattr(turn, "aborted", False)
    ):
        live._dh_reply_settle_pending_turn = None
        return False
    live._dh_reply_settled_turn = turn
    live._dh_reply_settle_pending_turn = None
    _emit(kind="pose", pose="reply_settle", run=getattr(live, "run_id", None))
    log.info("[%s] motion pose -> reply_settle", getattr(live, "sid", "?"))
    return True


async def pause_reaction(live) -> bool:
    """One small listening behaviour for a pause in the user's speech.

    Returns True when a cue was sent.  Nothing happens while the avatar is
    still speaking; the caller may try again later.
    """
    from .avatar_actions import busy
    from . import avatar_scene
    if live is not None and listen_style.user_listening(live):
        return False
    if not listen_style.face_cues_enabled():
        return False
    if (
        not _live_ready(live)
        or reply_audible(live)
        or getattr(live, "_dh_reply_tail_turn", None) is not None
        or busy(live)
        or avatar_scene.busy(live)
    ):
        return False
    if getattr(live, "_dh_motion_pause_answered", False):
        # One reaction per pause: a listener nods once when the other person
        # stops, not every time the throttle expires during a long silence.
        return False
    now = time.monotonic()
    gap = float(os.environ.get("DH_MOTION_PAUSE_MIN_GAP_SEC", "2.5") or 2.5)
    if now - float(getattr(live, "_dh_motion_pause_at", 0.0)) < gap:
        return False
    live._dh_motion_pause_at = now
    cue = avatar_scene.compose(live, listen_style.draw_cue(live))
    stages = listen_style.cue_stages(live, "DH_MOTION_PAUSE_STAGES")
    task = asyncio.create_task(
        avatar_scene.finite_prompt(
            live, cue,
            stages=stages,
            after=avatar_scene.compose(live, getattr(live, "LISTEN_PROMPT", listen_style.REST_PROMPT)),
        )
    )
    live._dh_pause_task = task
    try:
        await asyncio.wait_for(
            task,
            timeout=float(os.environ.get("DH_MOTION_PAUSE_TIMEOUT_SEC", "5") or 5),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("pause reaction failed: %s", exc)
        return False
    finally:
        if getattr(live, "_dh_pause_task", None) is task:
            live._dh_pause_task = None
    live._dh_motion_pause_answered = True
    _emit(kind="cue", source="listen", via="pause", prompt=cue[:80], stages=stages)
    log.info("[%s] pause reaction x%d stage: %s", live.sid, stages, cue[:52])
    return True


def install() -> bool:
    """Patch ``AvatarLive`` so the pose and the cue timing follow the reply."""
    global _installed
    listen_style.install()
    if not enabled():
        log.info("motion policy off; the listening pose stays in place for speech")
        return False
    if _installed:
        return True

    from server.avatar.live import AvatarLive

    _installed = True
    original_begin_turn = AvatarLive.begin_turn
    original_flush = AvatarLive._flush_pending_action
    original_end_turn = AvatarLive.end_turn
    original_resume_idle = AvatarLive.resume_idle
    original_interrupt = AvatarLive.interrupt
    original_nudge = AvatarLive.nudge_listen
    original_idle = listen_style._idle
    original_reset = AvatarLive.reset_listen_prompt

    @contextlib.contextmanager
    def _opening_reply():
        token = _reply_open.set(True)
        try:
            yield
        finally:
            _reply_open.reset(token)

    @contextlib.contextmanager
    def _speak_after(live):
        """Shadow the class attribute the original method reads as ``after``."""
        previous = live.__dict__.get("LISTEN_PROMPT")
        live.LISTEN_PROMPT = after_pose(live)
        try:
            yield
        finally:
            if previous is None:
                live.__dict__.pop("LISTEN_PROMPT", None)
            else:
                live.LISTEN_PROMPT = previous

    async def begin_turn(self, *args, **kwargs):
        pending = bool(getattr(self, "_pending_action", ""))
        with _opening_reply():
            turn = await original_begin_turn(self, *args, **kwargs)
        # A gesture was queued for this opening: its own hold carries the
        # speaking pose as the fallback, so the base prompt stays untouched.
        if not pending or getattr(self, "_prompt", None) != speaking_prompt(self):
            await set_pose(self, "speak")
        else:
            log.info("[%s] motion pose speak carried by the opening gesture", self.sid)
            self._dh_motion_pose = "speak"
            self._dh_motion_gen = int(getattr(self, "_dh_motion_gen", 0)) + 1
            # The gesture's own hold reverts to the speaking pose, so the run is
            # on the speaking pose from here on; record it for the metrics.
            _emit(kind="pose", pose="speak", via="gesture")
        return turn

    async def _flush_pending_action(self, *args, **kwargs):
        # Only a *sent* gesture means the worker will fall back to the speaking
        # pose later; an empty flush must not claim the pose was applied.
        had_action = bool(getattr(self, "_pending_action", ""))
        if _reply_open.get() or reply_audible(self):
            with _speak_after(self):
                result = await original_flush(self, *args, **kwargs)
            if had_action and getattr(self, "_prompt", None) == speaking_prompt(self):
                self._dh_motion_pose = "speak"
            return result
        return await original_flush(self, *args, **kwargs)

    async def end_turn(self, *args, **kwargs):
        result = await original_end_turn(self, *args, **kwargs)
        turn = getattr(self, "turn", None)
        if turn is not None:
            self._dh_reply_tail_turn = turn
        previous = getattr(self, "_dh_settle_task", None)
        if previous is not None and not previous.done():
            previous.cancel()
        self._dh_settle_task = None
        return result

    async def resume_idle(self, *args, **kwargs):
        # This callback is emitted only after the media transport has drained
        # the reply's PCM and displayed mouth. It is the first safe point to
        # return the worker to REST; end_turn is too early because TTS can feed
        # much faster than real time.
        turn = getattr(self, "turn", None)
        if turn is not None and getattr(self, "_dh_reply_tail_turn", None) is turn:
            self._dh_reply_tail_turn = None
        if not self._speaking():
            await apply_reply_settle(self)
        result = await original_resume_idle(self, *args, **kwargs)
        if getattr(self, "_prompt", None) == self.LISTEN_PROMPT:
            self._dh_motion_pose = "rest"
            self._dh_motion_gen = int(getattr(self, "_dh_motion_gen", 0)) + 1
        return result

    async def interrupt(self, *args, **kwargs):
        turn = getattr(self, "turn", None)
        previous = getattr(self, "_dh_settle_task", None)
        if previous is not None and not previous.done():
            previous.cancel()
        self._dh_settle_task = None
        if turn is not None and getattr(self, "_dh_reply_tail_turn", None) is turn:
            self._dh_reply_tail_turn = None
        return await original_interrupt(self, *args, **kwargs)

    async def nudge_listen(self, *args, **kwargs):
        if listen_style.user_listening(self):
            return
        if not listen_style.face_cues_enabled():
            _emit(kind="cue", source="session", prompt="nudge_listen disabled")
            return
        if reply_audible(self):
            # The session asks for a listening nod at the user's pause; if the
            # avatar is still finishing its own sentence, answer as soon as it
            # stops instead of talking over itself.
            asyncio.create_task(_deferred_nudge(self, original_nudge))
            _emit(kind="cue", source="session", deferred=True)
            return
        _emit(kind="cue", source="session", prompt="nudge_listen")
        return await original_nudge(self, *args, **kwargs)

    async def _deferred_nudge(live, nudge) -> None:
        owner = (live.sid, live.run_id)
        turn = live.turn
        deadline = time.monotonic() + float(
            os.environ.get("DH_MOTION_DEFER_MAX_SEC", "6") or 6
        )
        while _live_ready(live) and reply_audible(live) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        if (
            not _live_ready(live) or reply_audible(live)
            or listen_style.user_listening(live)
            or owner != (live.sid, live.run_id) or live.turn is not turn
        ):
            return
        await nudge(live)
        _emit(kind="cue", source="session", prompt="nudge_listen deferred")

    async def reset_listen_prompt(self, *args, **kwargs):
        # act=none forces this during the reply. The class listen sentence
        # would replace the cheek and delete the hand. Keep the cheek form
        # that matches whether the mouth is still following audio.
        replacement = listen_reset_text(self)
        if not replacement:
            return await original_reset(self, *args, **kwargs)
        previous = self.__dict__.get("LISTEN_PROMPT", None)
        had_instance = "LISTEN_PROMPT" in self.__dict__
        self.LISTEN_PROMPT = replacement
        try:
            return await original_reset(self, *args, **kwargs)
        finally:
            if had_instance:
                self.LISTEN_PROMPT = previous
            else:
                self.__dict__.pop("LISTEN_PROMPT", None)

    def _idle(live) -> bool:
        # Listening cues are for the listening pose only: an idle cue that
        # fires while the reply is still audible is the bug the timing metrics
        # were built to catch.
        if reply_audible(live) or getattr(live, "_dh_reply_tail_turn", None) is not None:
            return False
        return original_idle(live)

    AvatarLive.begin_turn = begin_turn
    AvatarLive._flush_pending_action = _flush_pending_action
    AvatarLive.end_turn = end_turn
    AvatarLive.resume_idle = resume_idle
    AvatarLive.interrupt = interrupt
    AvatarLive.nudge_listen = nudge_listen
    AvatarLive.reset_listen_prompt = reset_listen_prompt
    listen_style._idle = _idle
    log.info("motion on: speaking pose + reply-aware listening cues")
    return True


def attach(session) -> None:
    """Watch one session's turn state so user pauses get a listening reaction."""
    if not enabled():
        return
    live = getattr(session, "_avatar_live", None)
    if live is None:
        log.warning("motion.attach: session has no avatar live yet")
    previous = getattr(session, "_dh_motion_task", None)
    if previous is not None and not previous.done():
        return
    task = asyncio.create_task(_pause_watcher(session))
    session._dh_motion_task = task


async def _pause_watcher(session) -> None:
    """Turn the state machine's "user paused, deciding" into a small nod.

    Polling is deliberate: the state machine has no pause callback of its own,
    and the reader runs on the same event loop as this coroutine.
    """
    interval = float(os.environ.get("DH_MOTION_WATCH_SEC", "0.1") or 0.1)
    # A brief inter-word pause is not a listening beat. Waiting for a stable
    # pause keeps a nod from becoming a worker prompt immediately before the
    # user's turn commits and the reply needs that same worker stage.
    armed_after = float(os.environ.get("DH_MOTION_PAUSE_ARMED_SEC", "1.2") or 1.2)
    min_speech_ms = float(os.environ.get("DH_MOTION_PAUSE_MIN_SPEECH_MS", "1200") or 1200)
    armed_since = 0.0
    try:
        while not getattr(session, "_closed", False):
            await asyncio.sleep(interval)
            if getattr(session, "_closed", False):
                return
            turn = getattr(session, "turn", None)
            live = getattr(session, "_avatar_live", None)
            state = getattr(turn, "state", None)
            name = getattr(state, "name", str(state))
            if name != "ARMED":
                # Leaving the pause re-arms the reaction for the next one.
                cancel_pause(live)
                reset_pause_reaction(live)
                armed_since = 0.0
                continue
            if float(getattr(turn, "turn_speech_ms", 0.0) or 0.0) < min_speech_ms:
                armed_since = 0.0
                continue
            now = time.monotonic()
            if armed_since == 0.0:
                armed_since = now
                continue
            if now - armed_since < armed_after:
                continue
            if await pause_reaction(live):
                armed_since = now
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("pause watcher ended: %s", exc)


async def detach(session) -> None:
    """Stop the session watcher before releasing the shared parked avatar."""
    task = getattr(session, "_dh_motion_task", None)
    session._dh_motion_task = None
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
