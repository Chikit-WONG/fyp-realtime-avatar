"""Keep a pause in the middle of an utterance from ending the turn.

The pinned state machine decides on its own local evidence (``maybe_joint_commit``,
``_short_text_commit``, ``_short_conflict_commit``, ``_hold_low_text_eot``,
``looks_incomplete``). Those signals describe *what has been said so far*: when a
speaker draws breath between two clauses, the transcript of the first clause is a
complete sentence and both the acoustic and the text model call it an end. A
speaker who says

    「你好，请问你现在方便吗，我想跟你确认一下明天见面的时间和地点。」

therefore got cut in half at the comma: measured on gpu1 with
`engine/tests/latency_probe.py`, every one of a six-clause Chinese corpus split
at its comma (pauses of 80-880 ms as the session's own Silero VAD sees them),
and the host answered the fragment — sometimes with 「没听清，你刚才那句是不是
没说完？」. Committing faster than that is only possible by ignoring whether the
speaker was actually finished, so the engine keeps a *time floor*: no commit
until the silence has lasted long enough that a clause pause is unlikely.

The floor is adaptive because the right value is a property of the speaker, not
of the language. It starts at ``DH_TURN_FLOOR_MS`` (700 ms), with an optional Chinese-only
``DH_TURN_FLOOR_ZH_MS`` override:

* a commit that is followed by the speaker jumping back in within
  ``DH_TURN_FLOOR_PREMATURE_MS`` (a barge-in, or a new turn that started right
  away) was premature → raise by ``DH_TURN_FLOOR_STEP_MS`` (cap
  ``DH_TURN_FLOOR_MAX_MS``);
* a confirmed within-turn continuation holds the current turn for the
  observed pause plus two VAD frames, but does not raise every later turn;
* a turn that ends and is *not* interrupted, whose observed clause pauses
  remain compatible with the shorter wait → lower by
  ``DH_TURN_FLOOR_DECAY_MS`` (floor ``DH_TURN_FLOOR_MIN_MS``), so a speaker who
  only uses short complete sentences converges back to a snappy reply.
* stable, high-confidence audio and text EOT may use
  ``DH_TURN_FLOOR_STRONG_EOT_MS`` (450 ms) instead of the session floor;
* safe complete short replies with low text EOT use
  ``DH_TURN_FLOOR_LOW_TEXT_MAX_MS`` (750 ms) rather than the full ARMED timeout.

State lives on the session's ``TurnCfg`` (``turn_for_lang`` runs once per
session), so two callers never share a floor. It is stored as plain numbers
because ``Session.hello()`` publishes ``turn_cfg.__dict__`` to the client: an
object there makes ``json.dumps`` raise, and ``Session.send_json`` swallows that
exception, which silently stops *every* message to that session (observed the
hard way — the client got its SDP answer and nothing else).

``DH_TURN_FLOOR`` selects the behaviour:

* ``adaptive`` - the learning floor above (default).
* ``off``      - no floor; whatever the state machine decides, immediately.
* ``hanging``  - hold only when the preview ends in a hanging clause.
* ``legacy``   - the 0.9.5-0.10.0 fixed floor: 480 ms before a short turn and
                 1000 ms before a long one. Kept for rollback and for the tests
                 that describe it.
"""
from __future__ import annotations

from functools import wraps
import logging
import os
import re
import sys
import time

from server import config as roadmap_config
from server.turn.state_machine import Action, OpenTurn, State, _compact_len, looks_incomplete
from server.turn.text_eot import _hanging_clause

MODES = ("adaptive", "off", "hanging", "legacy")
DEFAULT_MODE = "adaptive"
MIN_SILENCE_MS = 480
LONG_TURN_SPEECH_MS = 1200
ZH_LONG_TURN_SPEECH_MS = 640
LONG_TURN_SILENCE_MS = 1000
INCOMPLETE_SILENCE_MS = 1500


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return max(0, value)


# Adaptive floor knobs; `0` disables the corresponding step.
FLOOR_START_MS = _env_int("DH_TURN_FLOOR_MS", 700)
FLOOR_MIN_MS = _env_int("DH_TURN_FLOOR_MIN_MS", 300)
FLOOR_MAX_MS = _env_int("DH_TURN_FLOOR_MAX_MS", 1000)
CURRENT_TURN_PAUSE_MAX_MS = _env_int("DH_TURN_FLOOR_CURRENT_PAUSE_MAX_MS", 1400)
HARD_TIMEOUT_GRACE_MS = _env_int("DH_TURN_FLOOR_HARD_GRACE_MS", 500)
LONG_SPEECH_MS = _env_int("DH_TURN_FLOOR_LONG_SPEECH_MS", 1200)
LONG_SPEECH_FLOOR_MS = _env_int("DH_TURN_FLOOR_LONG_MS", 1200)
FLOOR_STEP_MS = _env_int("DH_TURN_FLOOR_STEP_MS", 250)
FLOOR_DECAY_MS = _env_int("DH_TURN_FLOOR_DECAY_MS", 100)
FLOOR_PREMATURE_MS = _env_int("DH_TURN_FLOOR_PREMATURE_MS", 900)
# `_short_ready_commit` lets the acoustic score end a turn whose transcript is
# six characters or fewer, and it only asks the text score to clear 0.15. A
# speaker who opens with "我说" and draws breath therefore gets cut off with
# FireRed at 0.20 — its own "clearly unfinished" line is 0.35, the threshold
# `_hold_low_text_eot` uses. Require that much before letting the short path
# fire, so such an opening falls through to the hold-until-armed_max branch
# (verified on gpu1: a session committed "我说" 1.0 s after the speaker paused).
SHORT_READY_TEXT_MIN = float(os.environ.get("DH_SHORT_READY_TEXT_MIN", "") or 0.35)
EARLY_FLOOR_MS = _env_int("DH_TURN_FLOOR_EARLY_MS", 0)
EARLY_EOT_MIN = float(os.environ.get("DH_TURN_FLOOR_EARLY_EOT_MIN", "") or 0.90)
EARLY_STABLE_MS = 160
EARLY_TEXT_MIN_CHARS = 3
STRONG_EOT_FLOOR_MS = _env_int("DH_TURN_FLOOR_STRONG_EOT_MS", 450)
LOW_TEXT_COMMIT_MAX_MS = _env_int("DH_TURN_FLOOR_LOW_TEXT_MAX_MS", 750)
LOW_TEXT_MAX_CHARS = 12
LOW_TEXT_STABLE_MS = 320
LOW_TEXT_SAFE_END = re.compile(r"(?:了|吧|吗|呢|么|啊|呀|嘛|谢谢|再见|拜拜|晚安)$")
LOW_TEXT_SAFE = frozenset((
    "好", "行", "可以", "没事", "没有", "不是", "是啊", "对", "真的",
    "随便", "还行", "不知道", "嗯", "哦", "你好", "在吗",
))
# Session preroll is 8 frames at 80 ms. Only listen-level speech still inside
# that window can be handed to ASR when host playback ends.
TAIL_WINDOW_MS = 640

_installed = False
_mode = DEFAULT_MODE
log = logging.getLogger("engine.turn_endpoint")


def start_floor(cfg) -> None:
    """Attach the per-session floor state (plain numbers: see the module docstring)."""
    initial = (
        _env_int("DH_TURN_FLOOR_ZH_MS", FLOOR_START_MS)
        if getattr(cfg, "_dh_endpoint_lang", "") == "zh" else FLOOR_START_MS
    )
    cfg._dh_floor_ms = float(initial)
    cfg._dh_floor_clean = False
    cfg._dh_floor_at = 0.0
    cfg._dh_floor_played_at = 0.0
    cfg._dh_floor_committed = False
    cfg._dh_clause_floor_ms = 0.0
    cfg._dh_pause_candidate_ms = 0.0


def floor_ms(cfg) -> float:
    return float(getattr(cfg, "_dh_floor_ms", FLOOR_START_MS))


def effective_floor_ms(turn: OpenTurn) -> float:
    minimum = floor_ms(turn.cfg)
    lang = getattr(turn.cfg, "_dh_endpoint_lang", "")
    # A long utterance keeps its pause protection only while completion is
    # still uncertain. Stable strong EOT votes already reject a breath, so
    # they must not be raised back to the 1200 ms long-speech floor: that
    # wait sits in front of a LiveAct chunk that is often already done.
    if _early_floor_ready(turn, lang, minimum):
        minimum = max(float(FLOOR_MIN_MS), min(
            float(STRONG_EOT_FLOOR_MS), minimum - EARLY_FLOOR_MS))
    elif float(getattr(turn, "turn_speech_ms", 0) or 0) >= float(LONG_SPEECH_MS):
        minimum = max(minimum, float(LONG_SPEECH_FLOOR_MS))
    clause = float(getattr(turn.cfg, "_dh_clause_floor_ms", 0.0))
    return max(minimum, clause)


def note_commit(cfg) -> None:
    """Remember a candidate clean ending until the caller speaks again."""
    if bool(getattr(cfg, "_dh_floor_committed", False)):
        log.debug("turn floor duplicate commit ignored")
        return
    cfg._dh_floor_clean = True
    cfg._dh_floor_at = time.monotonic()
    cfg._dh_floor_played_at = 0.0
    cfg._dh_floor_committed = True
    log.info("turn floor feedback armed at %dms", round(floor_ms(cfg)))


def note_playback_start(cfg) -> None:
    """Record when the committed reply actually became audible/visible."""
    if float(getattr(cfg, "_dh_floor_at", 0.0)):
        cfg._dh_floor_played_at = time.monotonic()


def note_speech_start(cfg, *, interrupted: bool = True) -> None:
    """Raise only when speech resumes before the committed reply starts.

    A barge-in after playback has begun is ordinary conversation and says
    nothing about whether the preceding endpoint was premature.
    """
    last = float(getattr(cfg, "_dh_floor_at", 0.0))
    if not last:
        cfg._dh_clause_floor_ms = 0.0
        log.debug("turn floor speech start without pending feedback")
        return
    waited = (time.monotonic() - last) * 1000.0
    played = float(getattr(cfg, "_dh_floor_played_at", 0.0))
    premature = interrupted and not played and waited <= FLOOR_PREMATURE_MS
    log.info(
        "turn floor feedback: interrupted=%s played=%s waited=%.0fms floor=%dms",
        interrupted, bool(played), waited, round(floor_ms(cfg)),
    )
    if premature and FLOOR_STEP_MS:
        raised = min(float(FLOOR_MAX_MS), floor_ms(cfg) + FLOOR_STEP_MS)
        if raised != floor_ms(cfg):
            cfg._dh_floor_ms = raised
            log.info("turn floor -> %dms (speaker resumed %.0fms before playback)",
                     round(raised), waited)
        cfg._dh_floor_clean = False
    elif FLOOR_DECAY_MS:
        # Completing under a clause-pause hold is not evidence that a shorter
        # floor would have been safe. Do not decay below that observed hold;
        # neither raise the session floor nor retain a global pause ratchet.
        lowered = max(float(FLOOR_MIN_MS), floor_ms(cfg) - FLOOR_DECAY_MS)
        clause = float(getattr(cfg, "_dh_clause_floor_ms", 0.0))
        if lowered != floor_ms(cfg) and clause <= lowered:
            cfg._dh_floor_ms = lowered
            log.info("turn floor -> %dms (previous turn completed cleanly)",
                     round(lowered))
        elif clause > lowered:
            log.info("turn floor decay skipped: clause hold %.0fms exceeds candidate %.0fms",
                     clause, lowered)
        cfg._dh_floor_clean = False
    cfg._dh_clause_floor_ms = 0.0
    cfg._dh_floor_at = 0.0
    cfg._dh_floor_played_at = 0.0
    cfg._dh_floor_committed = False


def note_clause_pause(cfg, pause_ms: float, frame_ms: int) -> None:
    """Protect the current turn without ratcheting every later turn."""
    if pause_ms <= 0:
        return
    learned = min(float(CURRENT_TURN_PAUSE_MAX_MS), pause_ms + 2 * frame_ms)
    previous = float(getattr(cfg, "_dh_clause_floor_ms", 0.0))
    cfg._dh_clause_floor_ms = max(previous, learned)
    if cfg._dh_clause_floor_ms > previous:
        log.info("turn floor current-turn clause pause %.0fms; hold %.0fms",
                 pause_ms, cfg._dh_clause_floor_ms)


def mode() -> str:
    return _mode


def _clear_listen_tail(turn: OpenTurn) -> None:
    turn._dh_tail_voiced = []
    turn._dh_tail_run_ms = 0
    turn._dh_promote_listen = False
    turn._dh_promote_voiced_ms = 0


def _tail_window_frames(turn: OpenTurn) -> int:
    frame = max(1, int(turn.frame_ms))
    return max(1, (TAIL_WINDOW_MS + frame - 1) // frame)


def _note_listen_tail(turn: OpenTurn, vad_prob: float) -> None:
    """Record ordinary listen-level speech while the host still owns the turn.

    This does not open a turn. Barge-in stays on the interrupt threshold.
    """
    voiced_ms = turn.frame_ms if vad_prob >= turn.cfg.vad_threshold else 0
    frames = list(getattr(turn, "_dh_tail_voiced", []) or [])
    frames.append(voiced_ms)
    window = _tail_window_frames(turn)
    del frames[:-window]
    turn._dh_tail_voiced = frames
    if voiced_ms:
        turn._dh_tail_run_ms = int(getattr(turn, "_dh_tail_run_ms", 0) or 0) + voiced_ms
    else:
        turn._dh_tail_run_ms = 0


def _tail_voiced_ms(turn: OpenTurn) -> int:
    return int(sum(getattr(turn, "_dh_tail_voiced", []) or []))


def _tail_should_promote(turn: OpenTurn) -> bool:
    if turn.state != State.SPEAKING:
        return False
    if _tail_voiced_ms(turn) >= int(turn.cfg.min_speech_for_turn_ms):
        return True
    run = int(getattr(turn, "_dh_tail_run_ms", 0) or 0)
    return run >= int(turn.cfg.vad_start_ms) and turn.last_vad >= turn.cfg.vad_threshold


def _open_playback_tail(turn: OpenTurn, actions: list) -> list:
    if not getattr(turn, "_dh_promote_listen", False):
        return actions
    turn._dh_promote_listen = False
    if turn.state != State.LISTENING or Action.USER_SPEECH_START in actions:
        return actions
    voiced = int(getattr(turn, "_dh_promote_voiced_ms", 0) or 0)
    turn.user_speaking = True
    turn.turn_speech_ms = max(int(turn.turn_speech_ms), voiced, int(turn.cfg.vad_start_ms))
    turn.speech_ms = max(int(turn.speech_ms), int(turn.cfg.vad_start_ms))
    turn.last_reason = "playback tail"
    return list(actions) + [Action.USER_SPEECH_START]


def install(floor: str | None = None) -> None:
    """Patch the state machine once; ``floor`` selects the silence policy."""
    global _installed, _mode
    _mode = _resolve_mode(floor)
    if _installed:
        return
    _installed = True

    original_turn_for_lang = roadmap_config.turn_for_lang

    @wraps(original_turn_for_lang)
    def turn_for_lang(base, lang):
        cfg = original_turn_for_lang(base, lang)
        cfg._dh_endpoint_lang = (lang or "").lower()
        start_floor(cfg)
        return cfg

    roadmap_config.turn_for_lang = turn_for_lang
    if session_module := sys.modules.get("server.session"):
        session_module.turn_for_lang = turn_for_lang

    original_joint = OpenTurn.maybe_joint_commit
    original_commit = OpenTurn.try_commit
    original_on_frame = OpenTurn.on_frame
    original_short_ready = OpenTurn._short_ready_commit
    original_short_conflict = OpenTurn._short_conflict_commit
    original_low_text = OpenTurn._hold_low_text_eot
    original_bot_speaking = OpenTurn.on_bot_speaking
    original_bot_done = OpenTurn.on_bot_done
    original_commit_turn = OpenTurn._commit

    @wraps(original_bot_speaking)
    def on_bot_speaking(self):
        _clear_listen_tail(self)
        note_playback_start(self.cfg)
        return original_bot_speaking(self)

    @wraps(original_bot_done)
    def on_bot_done(self):
        # Playback has drained. A reply that started on the host's last
        # syllables never reached the barge-in bar; keep it if it is still in
        # the preroll window. The next frame opens an ordinary listen turn.
        promote = _tail_should_promote(self)
        voiced = _tail_voiced_ms(self)
        original_bot_done(self)
        if promote and self.state == State.LISTENING:
            self._dh_promote_listen = True
            self._dh_promote_voiced_ms = voiced
            log.info(
                "playback tail keeps %.0fms of listen speech for the next frame",
                voiced,
            )

    @wraps(original_short_ready)
    def short_ready_commit(self, armed_ms, single_hold, actions):
        text_p = self.evidence.text_eot
        if text_p is not None and text_p < SHORT_READY_TEXT_MIN:
            return False
        return original_short_ready(self, armed_ms, single_hold, actions)

    @wraps(original_short_conflict)
    def short_conflict_commit(self, actions):
        # A separate upstream shortcut runs before the low-text hold. Keep
        # Chinese unfinished previews on that hold instead of letting repeated
        # high audio scores override them. Hindi retains its upstream path.
        text_p = self.evidence.text_eot
        if (getattr(self.cfg, "_dh_endpoint_lang", "") == "zh"
                and text_p is not None and text_p < SHORT_READY_TEXT_MIN):
            return False
        return original_short_conflict(self, actions)

    @wraps(original_low_text)
    def hold_low_text_eot(self, armed_ms, armed_max, actions):
        if _bounded_low_text_ready(self, armed_ms):
            self.last_reason = (
                f"bounded low text audio={self.evidence.audio_eot:.2f} "
                f"text={self.evidence.text_eot:.2f} {int(armed_ms)}ms"
            )
            self._commit(actions)
            return True
        return original_low_text(self, armed_ms, armed_max, actions)

    @wraps(original_commit_turn)
    def commit_turn(self, actions):
        evidence = getattr(self, "evidence", None)
        self.cfg._dh_last_commit_speech_ms = float(getattr(self, "turn_speech_ms", 0) or 0)
        self.cfg._dh_last_commit_audio_eot = getattr(evidence, "audio_eot", None)
        self.cfg._dh_last_commit_text_eot = getattr(evidence, "text_eot", None)
        original_commit_turn(self, actions)
        # Commit enters SPEAKING before playback. Drop the previous window so
        # an immediate on_bot_done cannot reopen the turn that just ended.
        _clear_listen_tail(self)

    @wraps(original_on_frame)
    def on_frame(self, vad_prob):
        # on_frame clears silence on the first speech frame, but confirms an
        # ARMED continuation only on the second. Retain the pause until then.
        learning = _mode == "adaptive" and hasattr(self.cfg, "_dh_floor_ms")
        if learning and self.state == State.ARMED and self.silence_ms > 0:
            if vad_prob >= self.cfg.vad_threshold:
                self.cfg._dh_pause_candidate_ms = float(self.silence_ms)
        if self.state == State.SPEAKING:
            _note_listen_tail(self, vad_prob)
        actions = original_on_frame(self, vad_prob)
        actions = _open_playback_tail(self, actions)
        if learning and Action.USER_SPEECH_RESUME in actions:
            note_clause_pause(self.cfg, self.cfg._dh_pause_candidate_ms, self.frame_ms)
            self.cfg._dh_pause_candidate_ms = 0.0
        if Action.USER_SPEECH_START in actions:
            self.cfg._dh_pause_candidate_ms = 0.0
        _observe(self, actions)
        return actions

    @wraps(original_joint)
    def maybe_joint_commit(self):
        if _hold(self):
            return []
        actions = original_joint(self)
        if Action.COMMIT in actions:
            note_commit(self.cfg)
        return actions

    @wraps(original_commit)
    def try_commit(self):
        if _hold(self):
            return []
        actions = original_commit(self)
        if Action.COMMIT in actions:
            note_commit(self.cfg)
        return actions

    OpenTurn.maybe_joint_commit = maybe_joint_commit
    OpenTurn.try_commit = try_commit
    OpenTurn.on_frame = on_frame
    OpenTurn._short_ready_commit = short_ready_commit
    OpenTurn._short_conflict_commit = short_conflict_commit
    OpenTurn._hold_low_text_eot = hold_low_text_eot
    OpenTurn.on_bot_speaking = on_bot_speaking
    OpenTurn.on_bot_done = on_bot_done
    OpenTurn._commit = commit_turn


def _observe(turn: OpenTurn, actions: list) -> None:
    """Feed commit / resume events into the session's adaptive floor."""
    if not hasattr(turn.cfg, "_dh_floor_ms"):
        return
    if Action.COMMIT in actions:
        note_commit(turn.cfg)
    if Action.INTERRUPT in actions or Action.USER_SPEECH_START in actions:
        note_speech_start(turn.cfg, interrupted=Action.INTERRUPT in actions)


def _resolve_mode(floor: str | None) -> str:
    value = (floor if floor is not None else os.getenv("DH_TURN_FLOOR", "")).strip().lower()
    if not value:
        return DEFAULT_MODE
    if value not in MODES:
        raise ValueError(f"invalid DH_TURN_FLOOR: {value!r} (expected one of {', '.join(MODES)})")
    return value


def _hold(turn: OpenTurn) -> bool:
    lang = getattr(turn.cfg, "_dh_endpoint_lang", "")
    if _mode == "off" or lang not in {"hi", "zh"}:
        _trace(turn, lang, "mode/lang")
        return False
    if turn.state not in (State.LISTENING, State.ARMED) or not turn.user_speaking:
        _trace(turn, lang, "state")
        return False
    hanging = bool(_hanging_clause(turn.evidence.text))
    if _mode == "hanging":
        return hanging and turn.silence_ms < INCOMPLETE_SILENCE_MS
    if _mode == "adaptive":
        minimum = effective_floor_ms(turn)
        if _weak_completion_evidence(turn) and not bounded_low_text_candidate(turn):
            minimum = max(minimum, min(
                float(CURRENT_TURN_PAUSE_MAX_MS),
                floor_ms(turn.cfg) + float(HARD_TIMEOUT_GRACE_MS),
            ))
        if turn.silence_ms < minimum:
            return True
        _trace(turn, lang, "floor elapsed")
        return hanging and turn.silence_ms < max(
            float(INCOMPLETE_SILENCE_MS),
            float(getattr(turn.cfg, "_dh_clause_floor_ms", 0.0)),
        )
    long_speech = ZH_LONG_TURN_SPEECH_MS if lang == "zh" else LONG_TURN_SPEECH_MS
    minimum = LONG_TURN_SILENCE_MS if turn.turn_speech_ms >= long_speech else MIN_SILENCE_MS
    if turn.silence_ms < minimum:
        return True
    return hanging and turn.silence_ms < INCOMPLETE_SILENCE_MS


def _early_floor_ready(turn: OpenTurn, lang: str, minimum: float) -> bool:
    """Allow a fast floor only after stable, independent EOT votes."""
    if lang not in {"zh", "hi"} or turn.state != State.ARMED:
        return False
    evidence = getattr(turn, "evidence", None)
    if evidence is None:
        return False
    if (evidence.audio_eot is None or evidence.audio_eot < EARLY_EOT_MIN
            or evidence.text_eot is None or evidence.text_eot < EARLY_EOT_MIN
            or getattr(turn, "high_audio_checks", 0) < 2
            or _compact_len(evidence.text or "") < EARLY_TEXT_MIN_CHARS
            or _hanging_clause(evidence.text)
            or not getattr(turn, "text_stable_since_ms", 0)):
        return False
    return turn.now_ms() - turn.text_stable_since_ms >= EARLY_STABLE_MS


def _bounded_low_text_ready(turn: OpenTurn, armed_ms: float) -> bool:
    """Cap low-text short replies without waiting for the full armed timeout."""
    if armed_ms < LOW_TEXT_COMMIT_MAX_MS or not bounded_low_text_candidate(turn):
        return False
    return True


def bounded_low_text_candidate(turn: OpenTurn) -> bool:
    """Whether a low-text transcript is safe to commit at the bounded deadline."""
    lang = getattr(turn.cfg, "_dh_endpoint_lang", "")
    if lang != "zh":
        return False
    evidence = getattr(turn, "evidence", None)
    if evidence is None:
        return False
    text_p = getattr(evidence, "text_eot", None)
    audio = getattr(evidence, "audio_eot", None)
    spoken = (getattr(evidence, "text", "") or "").strip()
    if text_p is None or text_p >= 0.35 or audio is None:
        return False
    count = _compact_len(spoken)
    if (float(getattr(turn, "turn_speech_ms", 0) or 0) >= float(LONG_SPEECH_MS)
            or count < 3 or count > LOW_TEXT_MAX_CHARS
            or looks_incomplete(spoken)
            or getattr(turn, "high_audio_checks", 0) < 2
            or not getattr(turn, "text_stable_since_ms", 0)
            or turn.now_ms() - turn.text_stable_since_ms < LOW_TEXT_STABLE_MS
            or not getattr(evidence, "audio_eot_at_ms", 0)
            or turn.now_ms() - evidence.audio_eot_at_ms > 250):
        return False
    safe_lexicon = spoken in LOW_TEXT_SAFE or LOW_TEXT_SAFE_END.search(spoken)
    safe_scores = audio >= 0.90 and text_p >= 0.20
    return bool((safe_lexicon and audio >= 0.88) or safe_scores)


def low_text_commit_deadline_ms(turn: OpenTurn) -> float:
    """Deadline used by speculative mouth opening and the endpoint itself."""
    armed_max = float(getattr(turn.cfg, "armed_max_ms", 0) or 0.0)
    if bounded_low_text_candidate(turn):
        return min(armed_max or float(LOW_TEXT_COMMIT_MAX_MS), float(LOW_TEXT_COMMIT_MAX_MS))
    return armed_max


def _weak_completion_evidence(turn: OpenTurn) -> bool:
    """Avoid turning the state-machine hard timeout into a premature commit."""
    evidence = getattr(turn, "evidence", None)
    if evidence is None:
        return True
    audio = getattr(evidence, "audio_eot", None)
    text_p = getattr(evidence, "text_eot", None)
    spoken = (getattr(evidence, "text", "") or "").strip()
    return (
        audio is None
        or text_p is None
        or audio < 0.88
        or text_p < 0.35
        or not spoken
        or looks_incomplete(spoken)
    )


_traced: set[tuple[str, str]] = set()


def _trace(turn: OpenTurn, lang: str, why: str) -> None:
    """One log line per (mode, lang) explaining why the floor did not hold."""
    key = (_mode, f"{lang}|{why}")
    if key in _traced:
        return
    _traced.add(key)
    log.info(
        "turn floor not holding (%s): mode=%s lang=%r state=%s speaking=%s "
        "silence=%dms speech=%dms floor=%dms text=%r",
        why, _mode, lang, turn.state, turn.user_speaking, turn.silence_ms,
        turn.turn_speech_ms, floor_ms(turn.cfg), (turn.evidence.text or "")[:24],
    )
