"""Keep a rendered chin hold through an acoustic barge-in until an instruction arrives."""
from dataclasses import dataclass
import logging
import re
import time
import unicodedata

log = logging.getLogger("engine.hand_instruction")

# A completed directive may arrive without punctuation from streaming ASR.
# Full-clause matching excludes narration, quotation, negation and unfinished verbs.
_ZH = re.compile(
    r"(?:嗯|啊|好|好的|等一下|等一等|稍等一下|稍等|停一下|先停一下|麻烦你|请你|请|你|现在|先|然后)*"
    r"(?:(?:把|将)(?:你的|那只|这只)?(?:左|右|双|两只)?手(?:臂)?(?:慢慢|轻轻)?(?:放下来|放下去|放下|收回来)"
    r"|(?:请)?放下(?:你的)?(?:左|右|双)?手(?:臂)?|松开(?:你的)?手|把手拿开)"
    r"(?:来|吧|好吗|可以吗|一下|然后|并且|并|停止说话|先别说了|别说了|安静一下|谢谢)*"
)
_EN = re.compile(
    r"(?:(?:wait(?: a (?:second|moment))?|hold on|okay|now|please|could you|can you) )*"
    r"(?:(?:put|lower) (?:your |the )?(?:(?:left|right) )?(?:hand|arm)s?(?: down)?"
    r"|put down (?:your |the )?(?:(?:left|right) )?(?:hand|arm)s?)"
    r"(?: (?:please|now|and stop (?:talking|speaking)|thank you))*"
)
_HI = re.compile(r"(?:रुको |ज़रा |जरा |कृपया |अब |अपना |अपने )*(?:(?:दायाँ |बायाँ |दोनों )?हाथ नीचे (?:रखो|करो|कीजिए|कर दीजिए|रख दीजिए))(?: और बोलना बंद करो)?")

_NEXT_QUESTION = re.compile(r"(?:只用|只需|请用|请你用)(?:一|两|三|几)(?:句话|句).+")
_WAIT_ONLY = frozenset(("等一下", "等一等", "稍等", "稍等一下", "等一会",
                       "wait", "hold on", "wait a moment", "wait a second", "रुको", "ज़रा रुको"))

def lowering_request(text, *, held_side=None):
    if not isinstance(text, str) or len(text) > 400:
        return False
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    if held_side is not None:
        if held_side not in ("left", "right"):
            return False
        other = r"左(?:手|臂)|\bleft\b|बायाँ" if held_side == "right" else r"右(?:手|臂)|\bright\b|दायाँ"
        if re.search(other, text):
            return False
    if not text or any(ch in text for ch in "\"'“”‘’「」"):
        return False
    plain = re.sub(r"[\s,，。.!！?？、；;]+", "", text)
    words = re.sub(r"[\s,，.!?;।]+", " ", text).strip()
    # 'put your hand' and 'put down' alone have no complete destination.
    if words.startswith("put ") and not ("down" in words.split()):
        return False
    if _ZH.fullmatch(plain) or _HI.fullmatch(words):
        return True
    # A single final ASR result may carry the physical command and p12's new
    # breakfast question together, with or without punctuation.
    following = _NEXT_QUESTION.search(plain)
    if following is not None and _ZH.fullmatch(plain[:following.start()]):
        return True
    return bool(_EN.fullmatch(words) and ("lower" in words.split() or "down" in words.split()))

@dataclass
class Waiting:
    owner_state: object
    sid: str
    run: str
    source_generation: int
    turn: object
    input_seq: int
    side: str
    expires: float
    candidate: bool = False
    confirmed: bool = False
    transferred_generation: int | None = None
    transferred_owner: object | None = None
    wait_only_final: bool = False
    continued: bool = False

def live_for(session):
    live = getattr(session, "_avatar_live", None)
    if live is None or not session._owns_live(live):
        return None
    return getattr(live, "live", live)

def arm(session):
    """Called synchronously before the old audio turn is marked aborted."""
    live = live_for(session)
    if live is None:
        return
    seq = getattr(session, "_turn_seq", None)
    claimed = getattr(live, "_dh_chin_owner", None)
    if type(seq) is not int or claimed is None:
        return
    state, owner, side = claimed
    from . import held_pose, playback_rewind
    if (not held_pose.owns_turn(live, owner) or not playback_rewind.owned_action_still(live, state)
            or side not in ("left", "right")):
        return
    live._dh_hand_wait = Waiting(state, live.sid, live.run_id, owner.generation,
                                 owner.turn, seq + 1, side, time.monotonic() + 14.0)

def old_owner(live, state):
    w = getattr(live, "_dh_hand_wait", None)
    if (w is not None and w.owner_state is state and w.sid == live.sid and w.run == live.run_id
            and getattr(live, "turn", None) is w.turn and live.alive and not live._closed
            and w.transferred_generation is None and w.source_generation == getattr(live, "_rewind_generation", None)
            and time.monotonic() < w.expires):
        return w
    return None

def observe(session, sequence, text, *, final=False):
    live = live_for(session)
    w = getattr(live, "_dh_hand_wait", None)
    if (w is None or w.confirmed or sequence != session._turn_seq
            or w.sid != live.sid or w.run != live.run_id or live._closed or not live.alive
            or time.monotonic() >= w.expires):
        return
    generation = getattr(live, "_rewind_generation", None)
    if generation != w.source_generation and generation != w.transferred_generation:
        # The marker and commit acknowledgement are separate deliveries. Recognition
        # may legitimately arrive between them, while this exact source cut owns the run.
        tx = getattr(live, "_playback_rewind_task", None)
        if not (generation == w.source_generation + 1 and w.transferred_generation is None
                and tx is not None and not tx.done() and live.turn is w.turn):
            return
    if sequence != w.input_seq:
        from . import playback_rewind
        if not (w.wait_only_final and not w.continued and sequence == w.input_seq + 1
                and w.transferred_owner is not None and generation == w.transferred_generation
                and playback_rewind.owned_action_still(live, w.transferred_owner)):
            return
        # The user paused long enough to end "wait" as its own ASR turn.
        # Bind just the immediate next utterance to this same rendered hold.
        w.input_seq = sequence
        w.wait_only_final = False
        w.continued = True
        w.candidate = False
    if final:
        w.wait_only_final = (isinstance(text, str) and len(text) <= 80 and
            unicodedata.normalize("NFKC", text).strip(" .,!。！？?！,，।").casefold() in _WAIT_ONLY)
    affirmative = lowering_request(text, held_side=w.side)
    if affirmative and (final or w.candidate):
        w.confirmed = True
        log.info("hand lowering instruction sid=%s run=%s input=%d final=%s",
                 w.sid, w.run, sequence, final)
        from . import avatar_actions
        avatar_actions.release_event(live).set()
    w.candidate = affirmative

async def signal_worker(live, command):
    result = await live.client.client.post(
        f"{live.client.base_url}/api/runs/{live.run_id}/prompt",
        json={"finish_held": command}, timeout=3.0)
    if result.status_code == 409 and result.json().get("error") in (
            "playback rewind owns prompt boundary", "held command is no longer active"):
        # A newer owner or an in-flight boundary must be observed before any
        # new command can be admitted. A rejected write changed no prompt.
        return False
    result.raise_for_status()
    if result.json().get("finish_held") != command:
        raise RuntimeError("worker did not acknowledge the held command")
    return True
