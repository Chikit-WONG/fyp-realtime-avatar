"""Give the persistent LiveAct run a natural listening presence.

The parked run regenerates idle video from one fixed T5 prompt for every
0.8 s stage. A prompt that asks for continuous motion ("tiny attentive head
adjustments", "rise and fall of the shoulders") makes the model settle into a
periodic cycle, so the operator sees the same head sway loop over and over —
that is what an unnatural listening pose looks like in the console preview
(host ``dh_01M39BZ4GBEK79XY1RYV134G91``, 2026-10-03).

This module replaces the single idle prompt with two layers:

* a **rest pose** that asks for stillness with natural blinks and eye life
  blinks — the pose a person actually holds while listening, and
* a small bag of **one-shot micro-behaviours** (a blink or a brief eye change)
  sent through LiveAct's
  ``stages=<n>, after=<rest>`` mechanism so the worker returns to the rest
  pose by itself.

Cues are drawn from a shuffled bag (never the same cue twice in a row) after a
randomised dwell, so minutes of idle video do not repeat one loop. Frames stay
fresh: every cue is a new T5 prompt for a new stage, never a replay.

``DH_LISTEN_STYLE=off`` restores the previous single-prompt behaviour.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
from . import av_trace
import time
from functools import wraps

log = logging.getLogger("engine.listen_style")

# Stillness first. Measured on the lab worker (host image, variant V, the
# deployed 1,2,4 schedule, 40 s of silence): the soft wording the gateway used
# to ship ("breathing gently … tiny attentive head adjustments") left the head
# moving 5.5 mean abs diff per frame with 14 px of lateral drift. Asking for a
# *portrait* — head steady and level, shoulders still, no expression changes —
# drops that to 3.1 / 9.8 px, and all of it stays fresh, moving video (0 frozen
# frames, 0 repeated frames). Natural blinks keep the picture alive without
# giving the model permission to move the head or open the mouth.
# A visible hand may still need this descent after a requested gesture. Ordinary
# request-only replies start at rest and use the shared speaking/listening posture.
LISTEN_HAND_CONTINUITY = (
    "Continue naturally from the current pose. If a hand or arm is raised, "
    "smoothly finish lowering it along a continuous path until it rests. "
    "Otherwise, keep the hands in their current resting position. "
    "Do not raise the hands again. "
)

# Ordinary turns share one body pose across the first word and the silent tail.
# Explicit hand gestures have their own approach and descent in avatar_actions.
CONVERSATION_POSTURE = (
    "Fixed camera and framing. The chin stays at the same height and angle "
    "relative to the shoulders. Both elbows and wrists stay in their resting "
    "positions relative to the torso, at the same distance from the camera. "
    "Hands keep their current placement and visibility. "
)
QUIET_REST_PROMPT = CONVERSATION_POSTURE + (
    "A neutral listening portrait. The upper and lower lips meet softly and stay together "
    "from one moment to the next. The mouth stays softly closed, the jaw relaxed and the teeth covered. "
    "The head remains level as when quietly listening to the question. The eyelids blink naturally."
)

REST_PROMPT = LISTEN_HAND_CONTINUITY + (
    "A person sitting very still in front of the camera like a portrait: head "
    "steady and level, facing straight ahead, shoulders still, lips naturally "
    "pressed together, teeth not visible, mouth closed and motionless, calm "
    "neutral face, with one natural full blink every few seconds. No head "
    "movement, no swaying side to side, no nodding, no talking, no mouth "
    "movement, no expression changes."
)

# One-shot micro-behaviours. Each describes a single small movement that ends
# by itself; LiveAct plays it for ``DH_LISTEN_CUE_STAGES`` stages and then
# reverts to ``after=REST_PROMPT``.
#
# Waiting means blinking and eye movement, not nodding: the operator reported that
# head movement while idle reads as fidgeting (2026-10-10), so the vocabulary is
# stillness plus blink/eye movement only.  Every cue also states the
# mouth is closed - the REST prompt says it, but a cue replaces the prompt for
# its stages, and the local judge measured the mouth drifting open in the tail
# of the old cues (a "deeper breath" cue was the worst: closed -> slightly open
# -> open across six frames).
CUES_LISTEN = (
    # Minimal deltas from the rest pose.  Asking for a *breath* made the model
    # open the mouth (measured: 2 of 3 listening cues showed an open mouth even
    # with "mouth closed" written into the cue, gpu2 2026-10-10), and the rest
    # pose - which says "lips gently closed" and nothing about breathing - did
    # not.  So the cues stay inside the rest pose and only change the eyes.
    LISTEN_HAND_CONTINUITY + "The same person in exactly the same still pose, one natural full blink, "
    "nothing else changes. Mouth stays closed with the lips together, head "
    "level and still, no nodding, no head movement, no change of expression.",
    LISTEN_HAND_CONTINUITY + "The same person in exactly the same still pose, one slow blink, nothing "
    "else changes. Mouth stays closed with the lips together, head level and "
    "still, no nodding, no head movement, no change of expression.",
    LISTEN_HAND_CONTINUITY + "The same person in exactly the same still pose, the eyes moving slightly "
    "as if following what they hear, nothing else changes. Mouth stays closed "
    "with the lips together, head level and still, no nodding, no head "
    "movement, no change of expression.",
    LISTEN_HAND_CONTINUITY + "The same person in exactly the same still pose, one natural blink and a "
    "calm steady face, nothing else changes. Mouth stays closed with the lips "
    "together, head level and still, no nodding, no head movement.",
)

# Rare host-like body actions. They run on a separate, much slower bag than the
# blink/eye cues: hands stay away from the eyes, garments are not redesigned,
# camera framing is locked, and every action explicitly returns to the rest
# pose. Each hair cue fixes the hand and temple to one side; mixing both sides in
# one prompt made the model reinterpret a long cue as two separate gestures.
HAIR_CONTINUITY = (
    "Keep the original hairstyle exactly as in the reference image: the same hairline, "
    "hair volume and outer silhouette throughout. Any tied hair stays securely tied "
    "in its original position. Hair remains in its original arrangement, no new loose hair. "
)


def _hair_cue(side: str, other: str) -> str:
    return (
        "Continuous fixed-camera shot of the same person looking straight at the camera, "
        "head level and motionless. "
        f"The {side} hand makes one small movement to bring two fingertips beside the "
        f"existing hairline at the {side} temple for a brief light touch in place, "
        "with barely any movement of the hair itself. The fingertips remain at this "
        "single point, the palm faces the camera, the face stays fully visible. "
        f"The {side} hand stays on the {side} side and never crosses the face. "
        f"The {other} hand stays lowered. Do not touch the {other} side of the hair. "
        "Keep the fingers visible and away from the eye and cheek. "
        + HAIR_CONTINUITY
        + "Keep the same face, clothing, room, size and framing. Mouth stays closed, "
        "head stays still, no head turn, no talking."
    )


HAIR_CUE_LEFT = _hair_cue("left", "right")
HAIR_CUE_RIGHT = _hair_cue("right", "left")
HAIR_CUES = (HAIR_CUE_LEFT, HAIR_CUE_RIGHT)
CHEEK_CUE = (
    "Continuous fixed-camera shot of the same person. Rests the backs of the "
    "fingers of one hand lightly against one cheek, fingers clearly visible. "
    "The other hand stays lowered. Keep the same face, clothing, room, size and "
    "framing. Mouth stays closed, head stays still, no head turn, no talking."
)
CUES_HOST_IDLE_ZH = (
    *HAIR_CUES,
    "Continuous fixed-camera shot of the same person. Make one small relaxed "
    "posture adjustment by settling the shoulders while remaining seated, then "
    "hold still. Keep the same face, clothing, room, size and place in frame. "
    "Mouth stays closed, no head turn, no hand-to-face movement, no talking.",
    CHEEK_CUE,
)

CUES_HOST_IDLE_HI = (
    *HAIR_CUES,
    CHEEK_CUE,
)

CUES_HOST_IDLE = CUES_HOST_IDLE_ZH

CUES_HOST_IDLE_OTHER = (
    *HAIR_CUES,
    "Continuous fixed-camera shot of the same person. Make one small relaxed "
    "posture adjustment by settling the shoulders while remaining seated, then "
    "hold still. Keep the same face, clothing, room, size and place in frame. "
    "Mouth stays closed, no head turn, no hand-to-face movement, no talking.",
    CHEEK_CUE,
)

HOST_CUE_RELEASES = {
    HAIR_CUE_LEFT: (
        "The fingertips separate from the hair first, leaving every strand in place. "
        "Lower the left hand once from the left temple straight down to the side of the body, then "
        "hold still. The left hand does not return to the face or hair, and the right "
        "hand stays lowered. " + HAIR_CONTINUITY + "Keep the same face, hairstyle, clothing, room, size and "
        "framing. Mouth stays closed, head stays still, no talking, no other gesture.",
        1,
    ),
    HAIR_CUE_RIGHT: (
        "The fingertips separate from the hair first, leaving every strand in place. "
        "Lower the right hand once from the right temple straight down to the side of the body, then "
        "hold still. The right hand does not return to the face or hair, and the left "
        "hand stays lowered. " + HAIR_CONTINUITY + "Keep the same face, hairstyle, clothing, room, size and "
        "framing. Mouth stays closed, head stays still, no talking, no other gesture.",
        1,
    ),
}

# The upstream session nudge asks for a nod; waiting is blink and eye movement here.
NUDGE_PROMPT = LISTEN_HAND_CONTINUITY + (
    "The same person in exactly the same still pose, one slow blink, nothing "
    "else changes. Mouth stays closed with the lips together, head level and "
    "still, no nodding, no head movement, no change of expression."
)

# A small smile is natural while listening, but the ``host`` persona is written
# as a still-faced Chinese host, so it stays opt-in.
SMILES = (
    LISTEN_HAND_CONTINUITY + "A person looking at the camera with one brief, warm, closed-mouth smile that "
    "fades back to a relaxed face, then holding still. Do this once only. "
    "Do not keep smiling.",
)

_installed = False


def _env_flag(name: str, default: str) -> bool:
    return (os.environ.get(name, default) or default).strip().lower() not in {
        "0", "false", "no", "off", "",
    }


def requests_only_motion() -> bool:
    return os.environ.get("DH_REPLY_MOTION", "").strip().lower() == "on_request"


def host_actions_enabled() -> bool:
    return not requests_only_motion() and _env_flag("DH_LISTEN_HOST_ACTIONS", "1")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def enabled() -> bool:
    return _env_flag("DH_LISTEN_STYLE", "1")


def face_cues_enabled() -> bool:
    """Whether eye/blink prompts may replace the persistent rest prompt.

    Each cue is a new LiveAct prompt.  The cue text can say that the mouth is
    closed, but the prompt transition itself may still make the model generate
    an open mouth after speech.  REST already asks for natural blinks, so a
    deployment can leave that prompt untouched between turns.
    """
    return _env_flag("DH_LISTEN_FACE_CUES", "1")


def cue_stages(live, env_name: str, default: int = 1) -> int:
    """How many blocks a listening cue holds.  One, unless an operator says otherwise.

    Upstream's ``nudge_listen`` sizes its hold by the current block length
    ("a listening nod: two blocks on the 2-latent burst, one on steady 4-latent,
    both about 0.8 s"), and the gateway used to hard-code one stage.  That looked
    like a bypass, so it was changed to follow the rule - and then measured, which
    sent it back: upstream's rule is for a *nod*, which needs time to complete,
    while the gateway's cues are deliberately expression-only (a blink, the eyes
    moving).  Under the 2-latent burst one block gives a 0.65-0.70 s eyelid
    closure against 0.75-0.90 s at two, and a 2.25 s smile against up to 3.95 s -
    i.e. the longer window over-holds an expression instead of completing it.  An
    explicit environment value still wins, for operators who want another count.
    """
    raw = os.environ.get(env_name)
    if raw not in (None, ""):
        try:
            return max(1, int(float(raw)))
        except ValueError:
            pass
    return max(1, int(default))


def _dwell() -> float:
    low = max(0.8, _env_float("DH_LISTEN_CUE_MIN_SEC", 4.0))
    high = max(low, _env_float("DH_LISTEN_CUE_MAX_SEC", 8.0))
    return random.uniform(low, high)


def _host_dwell() -> float:
    low = max(5.0, _env_float("DH_LISTEN_HOST_ACTION_MIN_SEC", 5.0))
    high = max(low, _env_float("DH_LISTEN_HOST_ACTION_MAX_SEC", 20.0))
    return random.uniform(low, high)


def _host_cues(live) -> tuple[str, ...]:
    lang = str(getattr(live, "lang", "zh") or "zh").lower()
    if lang == "zh":
        return CUES_HOST_IDLE_ZH
    if lang == "hi":
        return CUES_HOST_IDLE_HI
    return CUES_HOST_IDLE_OTHER


def _face_cue_posture(prompt: str) -> str:
    if requests_only_motion():
        return CONVERSATION_POSTURE + prompt.removeprefix(LISTEN_HAND_CONTINUITY)
    return prompt


def _cues() -> tuple[str, ...]:
    cues = CUES_LISTEN + SMILES if _env_flag("DH_LISTEN_SMILE", "0") else CUES_LISTEN
    return tuple(_face_cue_posture(cue) for cue in cues)


class _Bag:
    """Shuffled draw without immediate repeats."""

    def __init__(self, items=None) -> None:
        self._random = random.Random(4243 if items is not None else 4242)
        self._source = items
        self._items: list[str] = []
        self._last = ""

    def draw(self) -> str:
        if not self._items:
            self._items = list(self._source() if self._source else _cues())
            self._random.shuffle(self._items)
            if len(self._items) > 1 and self._items[-1] == self._last:
                self._items[0], self._items[-1] = self._items[-1], self._items[0]
        cue = self._items.pop()
        self._last = cue
        return cue


def _bag_for(live) -> _Bag:
    bag = getattr(live, "_dh_listen_bag", None)
    if bag is None:
        bag = _Bag()
        live._dh_listen_bag = bag
    return bag


def _host_bag_for(live) -> _Bag:
    bag = getattr(live, "_dh_host_idle_bag", None)
    if bag is None:
        bag = _Bag(lambda: _host_cues(live))
        live._dh_host_idle_bag = bag
    return bag


def draw_cue(live) -> str:
    """One micro-behaviour from the shuffled bag.

    Shared with the motion policy, which answers the user's pauses with the
    same vocabulary instead of keeping a second copy of it.
    """
    return _bag_for(live).draw()


def user_listening(live) -> bool:
    """A speech-start hold belongs only to this session and persistent run."""
    return (getattr(live, "_dh_user_listening", None) is not None
            and live._dh_user_listening == (live.sid, live.run_id))


def end_user_listening(live) -> None:
    live._dh_user_listening = None
    live._dh_user_rest_pending = False
    task = getattr(live, "_dh_user_rest_task", None)
    if task is not None and not task.done():
        task.cancel()


def start_user_listening(live) -> None:
    """Plan REST at speech start without waiting on the microphone path."""
    if not user_listening(live):
        live._dh_user_rest_pending = True
    live._dh_user_listening = (live.sid, live.run_id)
    cancel(live)
    _schedule_user_rest(live)


def _rewind_owns_prompt(live) -> bool:
    task = getattr(live, "_playback_rewind_task", None)
    return bool(getattr(live, "_rewind_prompt_blocked", False) and task is not None
                and not task.done())


def _schedule_user_rest(live) -> None:
    if (not user_listening(live) or not getattr(live, "_dh_user_rest_pending", False)
            or _rewind_owns_prompt(live)):
        return
    task = getattr(live, "_dh_user_rest_task", None)
    if task is None or task.done():
        live._dh_user_rest_task = asyncio.create_task(_user_rest(live))


async def _user_rest(live) -> None:
    from . import avatar_actions, avatar_scene
    lock = getattr(live, "_dh_gesture_lock", None)
    if lock is None:
        lock = live._dh_gesture_lock = asyncio.Lock()
    try:
        async with lock:
            # Recheck after admission: a reply or new owner can win the lock.
            # Never replace an acknowledged action/release or a camera move.
            if (not user_listening(live) or not live.alive or live._closed
                    or not live.run_id or live._speaking() or _rewind_owns_prompt(live)
                    or getattr(live, "_dh_reply_tail_turn", None) is not None
                    or avatar_actions.busy(live) or avatar_scene.busy(live)
                    or avatar_scene.cue_busy(live)
                    or getattr(live, "_dh_release_hold", False)):
                return
            prompt = avatar_scene.compose(live, live.LISTEN_PROMPT)
            # _prompt can already name REST while a finite cue still runs on
            # the worker. Explicitly replace it once, even if the strings match.
            live._prompt_reset_gen = int(getattr(live, "_prompt_reset_gen", 0)) + 1
            await asyncio.wait_for(live.client.set_prompt(live.run_id, prompt), 5.0)
            live._prompt = prompt
            live._dh_user_rest_pending = False
            log.info("[%s] user speech -> ordinary listening", live.sid)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("[%s] user listening prompt failed: %s", live.sid, exc)


def _idle(live) -> bool:
    """True when the picture is a listening pose rather than a reply."""
    from . import avatar_scene
    if avatar_scene.cue_busy(live):
        return False
    if not live.alive or not live.run_id or live._closed:
        return False
    if live._speaking():
        return False
    if user_listening(live):
        return False
    # The media track marks the user's speech before the turn is committed.
    # A cue started after this point can win the worker prompt race and block
    # the reply's first mouth chunk, so keep the listening pose stable while
    # the user is talking.
    pacer = getattr(live, "_dh_idle_pacer", None)
    if getattr(getattr(pacer, "video", None), "_user_talking", False):
        return False
    if getattr(live, "_pending_action", ""):
        return False
    if getattr(live, "_listen_hold", False) or getattr(live, "_dh_listen_cue_hold", False):
        return False
    if getattr(live, "_rotating", False):
        return False
    turn = live.turn
    return turn is None or turn.ended


def cancel(live) -> None:
    """Cancel a cue that became inappropriate when the user started speaking."""
    task = getattr(live, "_dh_listen_task", None)
    if (task is not None and not task.done()
            and getattr(live, "_dh_listen_hand_action", None) is not None):
        # A host hand cue is submitted as one worker-owned action -> release
        # plan.  User speech must win the conversational floor immediately,
        # but cancelling this observer used to drop the local visual hold while
        # the raised hand was still represented by LiveAct's KV state.  A
        # subsequent listening/speaking prompt could then replace the owed
        # descent and make the hand disappear.  Keep observing the bounded
        # plan; this does not delay VAD, ASR, interruption, or reply audio.
        log.info(
            "[%s] user speech keeps the in-flight listening hand release",
            getattr(live, "sid", "?"),
        )
        from . import avatar_actions
        avatar_actions.request_release(live)
        return
    if task is not None and not task.done():
        task.cancel()
    live._dh_listen_task = None
    live._dh_listen_cue_hold = False


# How long a just-finished host hand pose is still what the viewer sees.
# Speech that starts inside this window must restate that pose; the ordinary
# speaking sentence deletes the hand on the next stage.
VISIBLE_HAND_HOLD_SEC = 5.0


def note_visible_hand(live, prompt: str, seconds: float) -> None:
    live._dh_visible_hand_prompt = prompt
    live._dh_visible_hand_until = time.monotonic() + max(0.0, seconds)


def _arm(live) -> None:
    live._dh_listen_next_at = time.monotonic() + _dwell()
    if not hasattr(live, "_dh_host_action_next_at"):
        live._dh_host_action_next_at = time.monotonic() + _host_dwell()


async def _play_cue(live, *, host_action: bool = False) -> None:
    if host_action and not host_actions_enabled():
        return
    try:
        if not _idle(live):
            return
        if not host_action and not face_cues_enabled():
            return
        from . import avatar_scene
        bag = _host_bag_for(live) if host_action else _bag_for(live)
        raw_cue = bag.draw()
        cue = avatar_scene.compose(live, raw_cue)
        log.info('handoff-cue sid=%s host=%s prompt=%r', live.sid, host_action, cue)
        av_trace.event('pilot_idle_cue_sent', sid=live.sid, run=live.run_id, host=host_action, cue=raw_cue)
        stages = cue_stages(
            live,
            "DH_LISTEN_HOST_ACTION_STAGES" if host_action else "DH_LISTEN_CUE_STAGES",
            default=2 if host_action else 1,
        )
        # A cheek release that names the cheek is played after the hand is
        # already down, and the model touches the face again. One stage, then
        # the ordinary rest prompt, which only lowers a raised hand.
        if host_action and raw_cue == CHEEK_CUE:
            stages = 1
        # The worker can be busy mid-stage, and its client has no read timeout:
        # without a bound here a single stuck POST would leave this task pending
        # forever and ``_tick`` would never fire another cue on that run.
        hand_plan = HOST_CUE_RELEASES.get(raw_cue) if host_action else None
        if hand_plan is not None:
            release_prompt, release_stages = hand_plan
            # Hair smoothing is deliberately a single small movement. Repeating
            # its prompt makes the model elaborate the grooming motion even
            # when the global host-action budget is two blocks.
            main_stages = 1 if raw_cue in HAIR_CUES else stages
            # This is cue mutual exclusion, not upstream's user-speaking hold.
            # Keep feeding silence while the bounded prompt runs, otherwise the
            # LiveAct stage waits for audio and the listening picture freezes.
            live._dh_listen_hand_action = raw_cue
            live._dh_listen_cue_hold = True
            note_visible_hand(live, cue, 30.0)
            await asyncio.wait_for(
                avatar_scene.finite_prompt(
                    live, cue, stages=main_stages, after=live.LISTEN_PROMPT,
                    phases=[
                        (cue, main_stages),
                        (avatar_scene.compose(live, release_prompt), release_stages),
                    ],
                ),
                timeout=max(1.0, _env_float("DH_LISTEN_HAIR_TIMEOUT_SEC", 15.0)),
            )
            note_visible_hand(live, cue, VISIBLE_HAND_HOLD_SEC)
        else:
            await asyncio.wait_for(
                avatar_scene.finite_prompt(
                    live, cue, stages=stages, after=live.LISTEN_PROMPT,
                ),
                timeout=max(1.0, _env_float("DH_LISTEN_CUE_TIMEOUT_SEC", 5.0)),
            )
        live._prompt = live.LISTEN_PROMPT
        av_trace.event('pilot_idle_cue_returned', sid=live.sid, run=live.run_id, host=host_action, cue=raw_cue)
        log.info("[%s] listen cue x%d stage: %s", live.sid, stages, cue[:52])
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("[%s] listen cue failed: %s", live.sid, exc)
    finally:
        live._dh_listen_hand_action = None
        live._dh_listen_cue_hold = False
        if live.alive and not live._closed:
            _arm(live)
            if host_action:
                live._dh_host_action_next_at = time.monotonic() + _host_dwell()


def _tick(live) -> None:
    """One idle stage elapsed: fire the next cue when its dwell is up."""
    now = time.monotonic()
    if not hasattr(live, "_dh_listen_next_at"):
        _arm(live)
        return
    task = getattr(live, "_dh_listen_task", None)
    if task is not None and not task.done():
        return
    host_action = (
        host_actions_enabled()
        and now >= getattr(live, "_dh_host_action_next_at", float("inf"))
    )
    if not host_action and now < live._dh_listen_next_at:
        return
    if not _idle(live):
        # Preserve an overdue host deadline. Retry on the next idle audio tick
        # instead of adding another eye-cue dwell after every busy tick.
        _arm(live)
        return
    if not host_action and not face_cues_enabled():
        # Do not replace REST for a blink/eye cue.  Its prompt transition can
        # reopen the mouth even though the cue asks for closed lips; REST
        # already contains the natural-blink direction.
        _arm(live)
        return
    live._dh_listen_task = asyncio.create_task(
        _play_cue(live, host_action=host_action)
    )


def install(enabled_override: bool | None = None) -> bool:
    """Install the listening style. Returns True when it took over."""
    global _installed
    on = enabled() if enabled_override is None else bool(enabled_override)
    if not on:
        log.info("listen style off; the single idle prompt stays in place")
        return False
    from server.avatar.live import AvatarLive

    rest = QUIET_REST_PROMPT if requests_only_motion() else REST_PROMPT
    AvatarLive.LISTEN_PROMPT = rest
    # The session's own pause nudge reaches for ``LISTEN_CUE_PROMPT``; keep it
    # still as well, otherwise the Roadmap path nods while the gateway path does
    # not.
    AvatarLive.LISTEN_CUE_PROMPT = rest if requests_only_motion() else NUDGE_PROMPT
    # The persistent run is *created* with `CONFIG.models.liveact_prompt`
    # (`LIVEACT_PROMPT`), which is a different string from
    # `AvatarLive.LISTEN_PROMPT`; without this the run opens on the upstream
    # "head level and still" text and only reaches the rest pose after the
    # first cue a few seconds later.
    try:
        from server import config as roadmap_config

        models = getattr(getattr(roadmap_config, "CONFIG", None), "models", None)
        if models is not None and hasattr(models, "liveact_prompt"):
            models.liveact_prompt = rest
    except Exception as exc:  # noqa: BLE001
        log.warning("could not set the persistent-run prompt: %s", exc)
    if not _installed:
        _installed = True
        original = AvatarLive._keep_idle_audio

        @wraps(original)
        async def _keep_idle_audio(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            _schedule_user_rest(self)
            # Every idle stage lands here; it is the natural cue clock.
            if self.alive and not self._speaking():
                _tick(self)
            return result

        AvatarLive._keep_idle_audio = _keep_idle_audio
    log.info(
        "listen style on: rest pose + %d cues, dwell %.1f-%.1fs, stages %d; "
        "face cues %s; host actions %s, %d cues, dwell %.1f-%.1fs, stages %d",
        len(_cues()),
        _env_float("DH_LISTEN_CUE_MIN_SEC", 4.0),
        _env_float("DH_LISTEN_CUE_MAX_SEC", 8.0),
        int(_env_float("DH_LISTEN_CUE_STAGES", 1)),
        face_cues_enabled(),
        host_actions_enabled(),
        len(CUES_HOST_IDLE_ZH),
        _env_float("DH_LISTEN_HOST_ACTION_MIN_SEC", 5.0),
        _env_float("DH_LISTEN_HOST_ACTION_MAX_SEC", 20.0),
        int(_env_float("DH_LISTEN_HOST_ACTION_STAGES", 2)),
    )
    return True
