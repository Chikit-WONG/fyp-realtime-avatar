"""Persona-selected gestures on the existing persistent LiveAct stream."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import json
import math
import os
import time

log = logging.getLogger("engine.avatar_actions")


@dataclass(frozen=True)
class Gesture:
    prompt: str
    seconds: float
    needs_release: bool = False
    release: str | None = None
    release_stages: int = 1


_SHOT = "Continuous fixed-camera shot of the same person as the reference image. "
# The camera-lock clause is measured, not decorative: on gpu4 the lab rig found
# the face box growing 20-36% in frame across a hand gesture (idle drift is 10%)
# and that "keep the same framing" alone did not stop it.  Naming what the camera
# does - it does not move, the person stays the same size and place - cut the
# scale change on the cheek rest from 0.22 to 0.10, which is the idle level.
_KEEP = (
    " Natural continuous movement. Keep the same face, clothing and background. "
    "The camera is locked off: the person stays exactly the same size in the same "
    "place in frame, arms move only in front of the body."
)

# 9816e79's wrapper, verbatim.  The camera-lock clause above is what every other
# gesture carries; the operator asked for the thumbs up alone to go back to the
# 0.34.0 wording it had, on top of the three-block window, so this gesture sends
# byte-for-byte what 9816e79 sent (``test_thumbsup_sends_9816e79_verbatim``
# pins it).  Measured for this gesture before the change: hand up 1.50 s twice,
# framing change 0.14/0.10, and the frames show a clean thumbs up with no palm.
_LEGACY_KEEP = (
    " Natural slow continuous movement. Keep the same face, clothing, "
    "background and framing."
)

# What the run is told on the way *out* of a gesture.  One block, then the
# resting pose.  This sentence does not reuse ``_KEEP``: that wrapper says
# "natural continuous movement" and "arms move only in front of the body", and
# the previous descent also told the model to keep the hand visible.  Read
# together, the next block brings a hand back into frame and plays another
# gesture.  The camera-lock clause stays, because that is what kept the face
# box from growing during the descent.  The hand is told to finish down and
# stay there, so a repeated block does not start a new motion.
_RELEASE_TEXT = (
    "Moves the hand only downward, from where it already is, to the side of the body. "
    "The hand does not rise and does not wave."
)
_RELEASE_KEEP = (
    " Keep the same face, clothing and background. "
    "The camera is locked off: the person stays exactly the same size in the same "
    "place in frame. Once the hand is down it stays down, with no other gesture."
)
RELEASE_PROMPT = _SHOT + _RELEASE_TEXT + _RELEASE_KEEP
_FACE_RELEASE_TEXT = (
    "Moves the fingers away from the face first, then lowers the hand to the "
    "side of the body. The hand does not touch the face again."
)
_BOTH_ARMS_RELEASE_TEXT = (
    "Relaxes both arms from where they already are, then lowers both hands to "
    "the sides of the body. Neither hand rises again."
)


def _gesture(
    action: str, seconds: float, keep: str = _KEEP, *,
    needs_release: bool = False, release: str | None = None,
    release_stages: int = 1,
) -> Gesture:
    return Gesture(
        _SHOT + action + keep, seconds, needs_release, release, release_stages,
    )


# Hold budgets are measured, not guessed: the worker re-issues the prompt at
# every 0.8 s block, so the hold *is* how long the gesture lasts.  A one-shot or
# held pose reads as stuck when it is held (the cheek rest kept the hand on the
# face 3.5 s at four blocks against 1.9 s at two, with the same peak movement),
# while a two-step arc needs the room (the bow never brought the palms together
# at two blocks).  Bow therefore keeps its 3.2 s; everything else is one block
# pair.  Measurements: engine/tests/action_lab/README.md.
GESTURES = {
    "wave": _gesture(
        "They raise their right hand beside their face, open their palm towards "
        "the camera and gently wave hello.",
        1.6, needs_release=True,
    ),
    "heart": _gesture(
        "They raise both hands in front of their upper chest, curve their fingers "
        "and join their thumbs to form a clear heart shape.",
        1.6, needs_release=True,
        release=(
            "Separates both hands from the heart shape, then lowers both hands "
            "to the sides of the body."
        ),
        release_stages=2,
    ),
    # 9816e79, verbatim - sentence, wrapper and window.  The operator tested the
    # 0.35.1/0.35.2 variants on gpu2 and asked for this one back; the frames say
    # why: at four blocks the model opens the hand back into a palm on the last
    # block (visible at +2.8 s and +3.2 s), which reads as a weird palm rather
    # than a thumbs up.  Three blocks hold the thumbs up from +1.6 s to +2.4 s
    # and then lower the hand; two blocks are too short (hand up 1.20 s).
    # Measurements and frames: engine/tests/action_lab/README.md.
    "thumbsup": _gesture("They raise their right hand beside their face, curl four fingers into their palm and extend their thumb upwards in a clear thumbs-up gesture, hold briefly, then lower their hand.", 2.4, keep=_LEGACY_KEEP, needs_release=True),
    "kiss": _gesture(
        "They raise their right hand to their lips, touch their fingertips to "
        "their lips, then extend their open hand gently forward to blow a kiss.",
        1.6, needs_release=True, release=_FACE_RELEASE_TEXT, release_stages=2,
    ),
        # "in front of their chest" in a long sentence still landed the hands at chin
    # height (top palm y 0.50, read as "at the chest" 3-8% of the window); the short
    # version puts them lower and more consistently there (0.54, 12-16%).
    "clap": _gesture("Claps the palms together twice low in front of the chest.", 1.6, needs_release=True),
        # The long sentence put the palms at face height (the model raises them while it
    # holds "in gratitude"); the short version keeps them in front of the chest and
    # keeps the bow depth (19.3 deg against 21.0) while returning in half the time.
    "bow": _gesture("Bows the head and upper body slightly towards the camera with the palms together in front of the chest.", 3.2, needs_release=True),
    # The crossed-arm embrace renders as one arm across the chest rather than a
    # real hug, but it is the wording that *always* fires: with repeats, the
    # crossed-arm text raised the hand in 3/3 runs while the nicer-looking
    # "both open hands to the chest" replacement managed 1/3 (and 1/2 in the
    # verification sweep).  A gesture that does not happen 40-60% of the time is
    # worse than one whose pose is mediocre, so the reliable text stays and the
    # rules steer affection towards heart/kiss instead.
    "hug": _gesture(
        "They give a warm hug gesture by crossing both arms over their upper chest, "
        "placing each hand on the opposite shoulder and gently holding the embrace, "
        "then relax and lower their arms.",
        1.6,
        needs_release=True,
        release=(
            "Relaxes and uncrosses both arms from where they already are, then lowers "
            "both hands to the sides of the body."
        ),
    ),
    "cup_ear": _gesture(
        "They tilt their head slightly to one side and cup their right hand behind "
        "their ear as if listening, hold briefly, then lower their hand and straighten "
        "their head.",
        1.6,
        needs_release=True,
        release=(
            "Moves the hand away from the ear first, then lowers it to the side "
            "of the body and straightens the head."
        ),
        release_stages=2,
    ),
        # Found by the lab's automated search (engine/tests/action_lab/search.py): same pass
    # rate and hold, but the picture returns in 3.5 s against 8.25 s, the laugh reads
    # stronger (smile 0.96 vs 0.85, jaw open 0.15 vs 0.06) and the eyes close less.
    "coverlaugh": _gesture(
        "Laughs softly and covers the mouth with one hand.", 1.6,
        needs_release=True,
        release=_FACE_RELEASE_TEXT,
        release_stages=2,
    ),
    # Upstream's id said "a hand near the chin", which photographed as a rounded
    # mass merged with the jaw.  Naming the fingers - the same fix that worked for
    # the cheek rest - keeps them readable (fingers and knuckles visible, eyes
    # open) at no measured cost.  Owning the id here also gives it the
    # fixed-camera wrapper the other engine gestures carry.
    # Byte-for-byte the sentence the lab validated (a paraphrase of it measured as
    # "no action": the hand never came up), only wrapped.
    "think": _gesture(
        "A person briefly looks thoughtful with the fingers resting lightly under the chin and clearly visible, then looks back at the camera.",
        1.6, needs_release=True,
        release=_FACE_RELEASE_TEXT,
        release_stages=2,
    ),
}

MAX_DESCRIPTION_CHARS = 160
CUSTOM_SECONDS = 1.6
OPERATOR_ACTION_TTL_SEC = 2.0
ACTION_RULES = """动作选择规则（覆盖前文冲突的动作规定，情绪与台词语言、格式不变）：
动作由人物性格、双方关系、当前上下文和用户最新一句共同决定，可以不做；用户提出要求也是语境，不强制照做。
不要按情绪套固定动作，不要照搬上一轮动作，不要为了活跃而动。认真回应用户此刻的话，不用过时的喜悦动作回应新的难过内容。
常用动作优先填写简短 ID：none smile laugh coverlaugh nod shake wave bow heart think thumbsup clap peace ok salute kiss hug cup_ear。
heart=双手比心，kiss=飞吻，think=思考姿势（手指轻托下巴、手指清楚可见），hug=双臂交叉搭在对侧肩上的自抱式拥抱（这个形象画不出真正的拥抱：换成"双手按在胸口"只有约四成概率真做出动作，张开双臂则会把模糊的手怼到镜头前；要更强的亲昵感优先 heart/kiss），cup_ear=抬手扶耳朵的具体手势，不能表示普通安静倾听。
常用 ID 已有完整视频提示词，不重复描述。只有这些 ID 表达不了的特殊上身动作，才把 act 写成双引号包住的简短英文动作描述，最多 160 字符，约一句话。
例如 [emo=calm act="Rests the backs of the fingers against the cheek, fingers visible."]；常用动作仍写 [emo=calm act=heart]，不做动作写 act=none。不使用 request_ 前缀。只有非常开心才把 emo 写成 happy 或 excited，平时不要为了做动作换成开心的声音。
act 只能是上述 ID 或带双引号的描述，不要发明 stretch、shrug 等未列出的 ID；这类动作必须写简短描述。
每次 act 是本轮新发起的动作，不是上一轮姿势状态。用户让你停止、放下手、不再动时，若回应同意停止，必须写 act=none，不能用描述重复上轮动作；先前做过托腮不表示本轮仍要托腮。
多轮示例：上轮用户让托腮、你已托腮；本轮用户说“现在别动，安静听我说就好”→[emo=gentle act=none]，台词“好，我不动了，你说吧。”；不能再写 act="Rests the backs of the fingers against the cheek, fingers visible."。
台词说不动或安静听时用 none；不要为了表达倾听就抬手扶耳朵。动作具体部位和手势必须对应台词，托腮不能用扶耳手势代替。
只学以下格式，不强制照做：安静听→[emo=gentle act=none]；托腮→[emo=calm act="Rests the backs of the fingers against the cheek, fingers visible."]；伸懒腰→[emo=calm act="Raises both arms overhead in a relaxed stretch."]。是否做仍由人设和当前语境决定。
特殊描述只写本次可见动作，不写人设、衣服、背景、镜头、台词或声音指令，这些由引擎补齐；不要写复杂长动作序列。
特殊描述涉及手或手臂时必须使用英文 hand/hands/arm/arms 明确写出身体部位；靠近脸时还要明确写 cheek/chin/mouth/ear/temple/forehead 等位置，供引擎选择安全回落路径。
永远不要调整、拉动、整理或触碰领口、肩带、袖口、衣摆、披肩、围巾或首饰；衣物必须保持参考图中的原样。
知行合一：先确定对用户最新内容的回应态度，再选择与该态度和开场台词一致的动作。不愿做就自然拒绝且不执行相反动作；决定做就选对应动作，不只嘴上答应。
否定、引用、描述别人做动作不是你必须执行的命令。用户希望安静倾听时不要随意插入庆祝或亲昵动作。
动作适合回复开场，每轮最多一个主要动作；只适合后半句的动作本轮先不做。括号语气只控制声音，不能代替 act；动作描述不出现在台词中。
动作窗口只有约 1.6 秒（2 个生成块），且每个块都会重新执行一次描述——这是实测出来的约束，写动作时照它来：
只写一次完成的小动作，不写“保持/持续/缓慢”，不写多步序列（最多“先…再…”两步），否则画面像卡在一个姿势里。
常用 ID 的动作窗口与收尾由引擎执行，不追加第二个放手动作。特殊描述优先沿用下方已验证的短句；其他新描述应简短且自带收尾。
手部动作要一句话说清手从哪来、到哪去（参考图里看不到手时，就让手从画面下缘进入、结束后回到身侧或画面外）；不要让手伸向镜头（会被画成一大团模糊的手），也不要写双臂交叉搭在对侧肩上（只会画出一条手臂横过胸前，看着像抱自己）。
手和脸**重叠**时会糊在一起、读不出手指。实测规律：**短名词短语可靠、带从句的长句不可靠**——"Rests the backs of the fingers against the cheek, fingers visible." 累计 13/14（93%），手部清晰度比掌心版高 22-27%；"Rests one hand against the cheek."（掌心压脸）累计 17/17 但手与脸糊在一起；"下巴搁在指背上…"这类长句只有 3/7、"下巴搁/下巴下"0/2（这个模型做不出下巴搁手的姿势）。**默认写第一句**：两版可靠率只差 1 次（在噪声内），而清晰度差异每批复现；换任何新写法都要重复运行验证通过率。
不要指定需要精细面部控制的动作：单眼眨、挑眉这类都会被演成别的表情（wink 已从常用 ID 里去掉）。
"""

ACTION_RULES_HI = """Motion rules override conflicting gesture requirements above. Keep the configured control-tag position. Spoken replies stay in Hindi (Devanagari); action IDs and custom motion descriptions stay in English.
Choose motion from the persona, relationship, conversation and the user's latest meaning. You may decline a gesture request if that fits the character; never perform it while verbally refusing. If you agree to do it, select the corresponding visible action rather than only promising it.
Prefer these mapped IDs to save tokens: none smile laugh coverlaugh nod shake wave bow heart think thumbsup clap peace ok salute kiss hug cup_ear.
heart means a two-hand heart, kiss a blown kiss, hug a self-embrace with both arms crossed onto the opposite shoulders (this avatar cannot render an actual embrace: the "both open hands over the chest" variant only produced the motion in about 40% of runs, and open arms push a blurred hand at the lens, so prefer heart or kiss when a stronger affectionate gesture is wanted), and cup_ear physically raises a hand behind the ear. cup_ear does NOT mean ordinary quiet listening.
think is the mapped thoughtful pose with the fingers resting lightly under the chin and clearly visible; nod means nodding, shake means shaking the head. Use the bare mapped ID for these, never a quoted label or synonym such as "thinks".
Only for a special upper-body motion that the mapped IDs cannot express, put one concise English sentence in JSON double quotes as the act value (maximum 160 characters). Do not invent unmapped IDs such as stretch or shrug. The engine supplies identity, clothes, background and camera instructions; describe only the visible motion.
For every custom hand or arm motion, explicitly name hand/hands/arm/arms. If it approaches the face, also name the concrete cheek, chin, mouth, ear, temple or forehead location so the engine can select a safe release path.
Use a concrete verb phrase with body placement, not a quoted label like "stretch". For stretching, write act="Raises both arms overhead in a relaxed stretch.".
Never adjust, pull, straighten or touch the neckline, straps, sleeves, hem, dupatta, scarf or jewellery. Keep the clothing exactly as shown in the reference image.
Field examples, not mandatory reactions: act=heart; act=none for keeping still; act="Rests the backs of the fingers against the cheek, fingers visible." for a cheek-rest; act="Raises both arms overhead in a relaxed stretch." for stretching. Even for Hindi conversation, NEVER translate a custom description into Hindi.
Each act starts a NEW motion this turn; it is not a label for the previous pose. If you agree to stop moving or lower your hand, use none, never re-issue the previous motion description. After a cheek-rest request, a new request to stay still must produce act=none if you agree.
Match the concrete body movement to what you say: resting a cheek is not cupping an ear. If you say you will stay still, choose none. Negations, quotations and reports about someone else's actions are context, not commands to copy.
Respond to the latest development, not an older emotion. Do not carry a celebration gesture into new sad news. No gesture is required on every reply, and emotions do not mandate fixed gestures.
Choose at most one main motion appropriate for the reply opening; otherwise use none. Do not use request_ prefixes. Keep all motion descriptions out of the spoken Hindi line; parentheses describe voice only, not motion.
अभी शांत रहने या बिना हिले सुनने की बात हो तो act=none चुनें, nod या cup_ear नहीं। शरीर के विशेष हावभाव का वर्णन अंग्रेज़ी में ही लिखें; बाकी जवाब हिंदी में रहे।
The action window is about 1.6 seconds (two generation blocks) and the description is re-issued at every block. Write one small motion that completes itself: no "hold", no "keep", no slow multi-step sequence (two steps at most), Mapped IDs have engine-owned windows and endings; do not append a second lowering action. Prefer the validated short custom examples below; other new descriptions should be short and include their ending.
For hand motions say in one sentence where the hand comes from and where it goes (when the reference image does not show the hands, let the hand enter from the lower edge and return to the side or out of frame). Never reach towards the camera lens (it renders as a large blurred hand) and never cross both arms onto the opposite shoulders (it renders as one arm across the chest, hugging oneself).
A hand that overlaps the face blurs into it. The measured rule: short noun phrases are reliable, long sentences with clauses are not. "Rests the backs of the fingers against the cheek, fingers visible." fired in 13 of 14 runs and its hand crop is 22-27% sharper than the palm version; "Rests one hand against the cheek." fired in 17 of 17 but merges the hand with the face; the long "chin on the backs of the fingers" wording in 3 of 7, and "chin on/under the fingers" in 0 of 2 - this model cannot rest the chin on a hand. Default to the sharper wording: the reliability gap is a single run, inside noise, while the sharpness difference repeats in every batch. Verify any new wording with repeated runs.
Do not ask for fine facial control: a one-eye wink or a raised brow is rendered as a different expression (wink was removed from the mapped IDs).
"""


def action_rules(lang: str | None = None) -> str:
    return ACTION_RULES_HI if (lang or "zh").lower() == "hi" else ACTION_RULES

_installed = False
_reply_control: ContextVar[object | None] = ContextVar("avatar_action_reply", default=None)
_operator_request: ContextVar[bool] = ContextVar("avatar_action_operator", default=False)
_action_stop: ContextVar[tuple | None] = ContextVar("avatar_action_stop", default=None)


def active(live) -> bool:
    """Protect a finite prompt window on its owning session/run."""
    state = getattr(live, "_dh_gesture", None)
    return bool(state and state[0] == (live.sid, live.run_id)
                and live.alive and not live._closed
                and time.monotonic() < state[2]
                and live.video_frames < state[1])


def busy(live, *, include_pending: bool = True) -> bool:
    # ``_dh_release_hold`` stays up after ``active()`` flips off, through the
    # descent and the pose handoff.  Listening cues call the worker directly;
    # the only thing that stops them is this flag.  Clearing it when the frame
    # budget ends is what let "nothing else changes" freeze a raised hand.
    from . import avatar_scene
    return bool(live is not None and (
        avatar_scene.busy(live)
        or active(live)
        or (include_pending and getattr(live, "_pending_action", ""))
        or getattr(live, "_dh_release_hold", False)
    ))


def _hold_release(live, state) -> None:
    live._dh_release_hold = True
    live._dh_release_owner = state


def _drop_release_hold(live, state) -> None:
    if getattr(live, "_dh_release_owner", None) is state:
        live._dh_release_hold = False
        live._dh_release_owner = None


def dispatched(live) -> bool:
    state = getattr(live, "_dh_gesture", None)
    return bool(
        state is not None
        and getattr(live, "_dh_gesture_dispatched", None) is state
    )


def prepare_interrupt(live) -> bool:
    """Keep an acknowledged physical release, clear only unsent local work."""
    from . import avatar_scene
    finite = avatar_scene.cue_busy(live)
    had_action = busy(live) or finite
    request_release(live)
    if not dispatched(live) and not finite:
        clear(live)
        live._prompt = ""
    return had_action


def request_release(live) -> None:
    """Ask the owning observer to shorten a hand action at a stage boundary."""
    live._dh_action_release_requested = (live.sid, live.run_id)
    event = getattr(live, "_dh_action_release_event", None)
    if event is not None:
        event.set()


def release_event(live) -> asyncio.Event:
    event = getattr(live, "_dh_action_release_event", None)
    if event is None:
        event = live._dh_action_release_event = asyncio.Event()
    return event


async def interrupt_release(live, status, command_id, phases):
    """Keep a descent already admitted by the worker; shorten only phase zero."""
    if (getattr(live, "_dh_action_release_requested", None) != (live.sid, live.run_id)
            or str(status.get("command_id") or "") != command_id):
        return None
    if status.get("terminal") or status.get("phase") != 0 or len(phases) < 2:
        return None
    from . import avatar_scene
    release = dict(phases[-1])
    release["prompt"] = avatar_scene.compose(live,
        release["prompt"] + " Continue from the current hand position with a slow, "
        "smooth lowering motion. Lips stay closed while listening.")
    next_id = str(max(time.time_ns(), int(command_id) + 1))
    await submit_plan(live.client, live.run_id, [release], resting_pose(live), 0, next_id)
    live._dh_action_release_requested = None
    log.info("[%s] interrupted action release: previous=%s command=%s phase=%s",
             live.sid, command_id, next_id, status.get("phase"))
    return next_id


def clear(live) -> None:
    if live is None:
        return
    live._dh_gesture = None
    live._dh_action_release_requested = None
    live._dh_gesture_dispatched = None
    live._pending_action = ""
    live._dh_pending_gesture = None
    live._dh_gesture_prompt = ""
    live._dh_release_hold = False
    live._dh_release_owner = None
    task = getattr(live, "_dh_gesture_task", None)
    if task and task is not asyncio.current_task():
        task.cancel()
    live._dh_gesture_task = None


def clear_queued_operator(live) -> None:
    if live is None:
        return
    live._dh_queued_operator_action = None
    task = getattr(live, "_dh_queued_operator_task", None)
    if task and task is not asyncio.current_task():
        task.cancel()
    live._dh_queued_operator_task = None


def hold_stages(live, seconds: float) -> int:
    # Upstream adjusts STEADY_CHUNK_SEC to the selected chunk schedule.
    stage_sec = float(getattr(live, "STEADY_CHUNK_SEC", 0.8))
    stages = max(1, math.ceil(seconds / stage_sec))
    # An operator override, off by default: the per-gesture budgets above are
    # already measured, and a global cap gets them wrong in both directions (it
    # is what left the bow without enough room to bring the palms together while
    # the held poses still ran long).
    cap = int(os.environ.get("DH_ACTION_MAX_HOLD_STAGES", "0") or 0)
    return min(stages, cap) if cap > 0 else stages


# The validated cheek-rest keeps its dedicated one-hand descent. Every custom
# upper-body action also gets the generic release phase so a hand cannot remain
# stranded after the finite prompt window.
HELD_CUSTOM = frozenset({
    "Rests the backs of the fingers against the cheek, fingers visible.",
})


def custom_release(description: str) -> tuple[str | None, int]:
    """Choose a conservative release from the model's concrete body wording.

    The description is advisory, not authority: every custom upper-body action
    still receives a release.  Matching only selects the safer path away from
    the face or the longer two-arm descent; unknown wording keeps the generic
    one-hand release rather than silently opting out.
    """
    words = description.casefold()
    hand = any(token in words for token in (
        "hand", "hands", "finger", "fingers", "palm", "arm", "arms",
    ))
    near_face = any(token in words for token in (
        "face", "cheek", "chin", "mouth", "lips", "ear", "temple", "forehead",
    ))
    both = any(token in words for token in (
        "both hands", "both arms", "hands together", "palms together",
        "crosses the arms", "crosses both arms",
    ))
    if hand and near_face:
        return _FACE_RELEASE_TEXT, 2
    if both:
        return _BOTH_ARMS_RELEASE_TEXT, 2
    if not hand:
        return None, 0
    return None, 1


def resting_pose(live) -> str:
    """Pose after a hand action, an interruption, or any other return to rest.

    ``LISTEN_PROMPT`` already asks a raised hand to finish lowering. Appending
    "hands empty and lowered" describes the destination as the current frame,
    and the next generated frame deletes the hand.
    """
    from . import avatar_scene
    from .listen_style import LISTEN_HAND_CONTINUITY
    prompt = getattr(live, "LISTEN_PROMPT", "") or ""
    if LISTEN_HAND_CONTINUITY not in prompt:
        prompt = LISTEN_HAND_CONTINUITY + prompt
    return avatar_scene.compose(live, prompt)


def terminal_pose(live) -> str:
    from . import motion
    pose = motion.after_pose(live) if motion.enabled() else live.LISTEN_PROMPT
    if pose == live.LISTEN_PROMPT:
        return resting_pose(live)
    from . import avatar_scene
    return avatar_scene.compose(live, pose)


def unsupported_plan(exc: Exception) -> bool:
    """True when the worker predates bounded prompt plans."""
    return "bounded prompt plans" in str(exc)


async def legacy_gesture(live, text: str, skip: int, original_flush) -> None:
    """Old-worker path: one prompt with the hold stages, no plan bookkeeping."""
    live._pending_action = text
    await original_flush(live, skip=skip)


def plan_phases(live, spec: Gesture) -> list[dict]:
    phases = [{"prompt": spec.prompt, "stages": hold_stages(live, spec.seconds)}]
    descent = release_stages(live, spec) if spec.needs_release else 0
    if descent:
        release_text = spec.release or _RELEASE_TEXT
        release_prompt = _SHOT + release_text + _RELEASE_KEEP
        phases.append({"prompt": release_prompt, "stages": descent})
    from . import avatar_scene
    return [{**phase, "prompt": avatar_scene.compose(live, phase["prompt"])} for phase in phases]


async def submit_plan(client, run_id, phases, after, skip, command_id):
    response = await client.client.post(f"{client.base_url}/api/runs/{run_id}/prompt", json={
        "prompt": phases[0]["prompt"], "stages": phases[0]["stages"],
        "phases": phases, "after": after,
        "skip": skip, "command_id": command_id,
    })
    response.raise_for_status()
    result = response.json()
    if result.get("plan_version") != 1 or result.get("command_id") != command_id:
        raise RuntimeError("worker does not support bounded prompt plans")
    return result


async def read_plan(client, run_id):
    response = await client.client.get(f"{client.base_url}/api/runs/{run_id}/prompt-plan")
    response.raise_for_status()
    return response.json()


def release_stages(live, spec: Gesture | None = None) -> int:
    """Blocks of "the hand is on its way down" played before the speaking pose.

    Zero switches the release window off and leaves the old behaviour (the
    prompt goes straight from the gesture to the speaking pose).  The cap that
    shortens gestures deliberately does not apply here: this window *is* the
    descent, and cutting it puts the pop back.
    """
    raw = os.environ.get("DH_ACTION_RELEASE_STAGES")
    if raw in (None, ""):
        return min(16, max(0, int(getattr(spec, "release_stages", 1))))
    try:
        return min(16, max(0, int(raw)))
    except (TypeError, ValueError):
        return 1


def opening_skip(live) -> int:
    """Blocks to let pass before an action prompt takes effect.

    Upstream's ``AvatarLive`` computes the same value for the reply's own action
    tag - ``opening_skip = 1 if self._burst_enabled() else 0`` - with the comment
    "the first block of the opening 2,4 burst does not get the action, so the
    prompt does not change at the same time as the chunk shape".  The gateway's
    gesture path used to hard-code ``skip=0`` and bypass that protection; on the
    lab worker, with repeats, the cheek rest kept the same hand-up duration
    (1.4 s) either way but returned the picture in 0.55-0.60 s with the skip
    against 1.95 s without it, and its held hand measured 6.62-6.87 of sharpness
    against 5.40-5.43.  Bypassing a deliberate protection is not something to
    keep doing by accident.
    """
    try:
        return 1 if live._burst_enabled() else 0
    except (AttributeError, TypeError):
        return 0


def resolve_motion(raw: str | None) -> tuple[str, Gesture | None]:
    """Interpret an action field, never the user's natural-language input."""
    value = (raw or "").strip()
    key = value.lower()
    if key in GESTURES:
        return key, GESTURES[key]
    if value.startswith('"'):
        try:
            description = json.loads(value)
        except (ValueError, TypeError):
            return "none", None
        if (isinstance(description, str) and description.strip() and len(description) <= MAX_DESCRIPTION_CHARS
                and not any(ord(char) < 32 for char in description)):
            description = " ".join(description.split())
            release, stages = custom_release(description)
            return "custom", _gesture(
                description, CUSTOM_SECONDS, needs_release=stages > 0,
                release=release,
                release_stages=stages,
            )
    return "none", None


async def perform(live, action: str, description: str | None = None) -> None:
    """Operator action: execute immediately, including with silent input."""
    from . import avatar_scene
    if avatar_scene.busy(live):
        raise ValueError("relocation is busy")
    if not live or not live.alive or not live.run_id or live._closed:
        raise ValueError("avatar is not ready")
    _, spec = resolve_motion(json.dumps(description) if action == "custom" else action)
    if spec is None:
        raise ValueError("unknown action")
    if busy(live) and getattr(live, "_dh_gesture_prompt", None) == spec.prompt:
        return
    if busy(live):
        # Only explicit operator actions are retained, and only briefly. A
        # latest-wins slot avoids replaying a backlog of stale gestures after
        # the physical hand release that already owns the worker KV state.
        live._dh_queued_operator_action = (spec, time.monotonic() + OPERATOR_ACTION_TTL_SEC)
        task = getattr(live, "_dh_queued_operator_task", None)
        if task is None or task.done():
            live._dh_queued_operator_task = asyncio.create_task(_run_queued_operator(live))
        return
    clear(live)
    live._dh_pending_gesture = spec
    live._pending_action = spec.prompt
    token = _operator_request.set(True)
    try:
        await live._flush_pending_action(skip=opening_skip(live))
    finally:
        _operator_request.reset(token)


async def _run_queued_operator(live) -> None:
    """Run only the newest still-relevant explicit action after visual release."""
    try:
        while live and live.alive and not live._closed:
            queued = getattr(live, "_dh_queued_operator_action", None)
            if queued is None:
                return
            spec, expires = queued
            if time.monotonic() >= expires:
                live._dh_queued_operator_action = None
                return
            if not busy(live):
                live._dh_queued_operator_action = None
                live._dh_pending_gesture = spec
                live._pending_action = spec.prompt
                token = _operator_request.set(True)
                try:
                    await live._flush_pending_action(skip=opening_skip(live))
                finally:
                    _operator_request.reset(token)
                return
            await asyncio.sleep(min(0.05, max(0.0, expires - time.monotonic())))
    except asyncio.CancelledError:
        raise
    except Exception:
        log.exception("queued operator gesture failed")
    finally:
        if getattr(live, "_dh_queued_operator_task", None) is asyncio.current_task():
            live._dh_queued_operator_task = None


async def cancel(live) -> None:
    if live is None:
        return
    clear_queued_operator(live)
    from . import avatar_scene
    if avatar_scene.busy(live):
        return
    had_action = busy(live)
    if dispatched(live):
        # The worker already owns an atomic action -> release -> terminal plan.
        # Dropping local observation here would not undo the raised pose in KV;
        # let its bounded release finish instead.
        live._pending_action = ""
        live._dh_pending_gesture = None
        return
    clear(live)
    if had_action:
        # Invalidate the fallback label so an outstanding worker hold is reset.
        live._prompt = ""
        try:
            await live.set_prompt(terminal_pose(live))
        except Exception as exc:
            log.warning("gesture cancel prompt failed: %s", exc)


def install() -> bool:
    """Keep upstream files intact; install gateway-owned action policy."""
    global _installed
    if _installed:
        return False
    from server.llm import control
    from server import session as sessions
    from server.avatar.live import AvatarLive
    from . import listen_style, motion

    _installed = True
    inherited_hand_actions = {"peace", "ok", "salute"}
    for key, prompt in control.LIVEACT_ACTION.items():
        if key != "neckline" and prompt and key not in GESTURES:
            GESTURES[key] = Gesture(
                prompt, 1.6, needs_release=key in inherited_hand_actions,
            )
    control.ACT_ALIAS.pop("neckline", None)
    control.ACT_ALIAS.update({
        key: key for key in GESTURES
    })
    control.ACTIONS = tuple(
        key for key in dict.fromkeys((*control.ACTIONS, *GESTURES, "custom"))
        if key != "neckline"
    )
    control.LIVEACT_ACTION.update({key: item.prompt for key, item in GESTURES.items()})
    control.LIVEACT_ACTION.pop("neckline", None)
    # All interpretation belongs to the model. Disable upstream's lexical
    # override in both ReplyControl and Session (including speculative commit).
    control.explicit_action = sessions.explicit_action = lambda text: None

    def resolve(raw_action, user_text):
        return resolve_motion(raw_action)[0]

    control.resolve_act = resolve
    control.gate_action = lambda action, user_text: action
    from . import action_control
    action_control.install(control)
    # Preserve the model's semantic choice (including none) in every persona
    # style. No emotion-based replacement and no forced smile on a quiet host.
    sessions.fill_natural_action = lambda action, emotion, last: action
    sessions.settle_host_face = lambda action, emotion: (emotion, action)
    sessions.reply_holds_still = lambda text: False

    original_control = sessions.Session._apply_reply_control

    async def apply_control(self, ctrl):
        if not ctrl.ready:
            return
        if not ctrl.applied or not getattr(ctrl, "_dh_action_final", False):
            action, spec = resolve_motion(ctrl.raw_act)
            final = ctrl.raw_act is not None
            ctrl.act = action
            ctrl._dh_motion_spec = spec
            ctrl._dh_action = action
            ctrl._dh_action_final = final
            live = getattr(self, "_avatar_live", None)
            if final and action == "none" and self._owns_live(live):
                await cancel(getattr(live, "live", live))
        else:
            # Late emotion tags may update TTS but cannot enqueue a second
            # gesture or undo the gesture already chosen for this reply.
            ctrl.act = getattr(ctrl, "_dh_action", ctrl.act)
        token = _reply_control.set(ctrl)
        try:
            return await original_control(self, ctrl)
        finally:
            _reply_control.reset(token)

    def reply_prompt(action):
        ctrl = _reply_control.get()
        spec = getattr(ctrl, "_dh_motion_spec", None)
        return spec.prompt if action == "custom" and spec else control.liveact_prompt(action)

    sessions.liveact_prompt = reply_prompt
    sessions.Session._apply_reply_control = apply_control
    original_flush = AvatarLive._flush_pending_action
    original_apply = AvatarLive.apply_action
    original_set = AvatarLive.set_prompt
    original_reset = AvatarLive.reset_listen_prompt
    original_nudge = AvatarLive.nudge_listen
    original_interrupt = AvatarLive.interrupt
    original_close = AvatarLive.close
    original_detach = AvatarLive.detach_session
    original_idle = listen_style._idle

    def prompt_lock(live):
        lock = getattr(live, "_dh_gesture_lock", None)
        if lock is None:
            lock = live._dh_gesture_lock = asyncio.Lock()
        return lock

    async def flush(self, *, skip=0):
        from . import avatar_scene
        if avatar_scene.cue_busy(self):
            self._pending_action = ""
            return
        text = self._pending_action
        spec = getattr(self, "_dh_pending_gesture", None)
        if spec is None or spec.prompt != text:
            spec = next((item for item in GESTURES.values() if item.prompt == text), None)
        if not spec:
            from . import avatar_scene
            async with prompt_lock(self):
                if avatar_scene.busy(self):
                    return
                return await original_flush(self, skip=skip)
        if not self.run_id or not self.alive or self._closed:
            return
        clear(self)
        stages = hold_stages(self, spec.seconds)
        pose = terminal_pose(self)
        phases = plan_phases(self, spec)
        descent = sum(phase["stages"] for phase in phases[1:])
        command_id = str(time.time_ns())
        self._prompt_reset_gen += 1
        # Include one in-flight stage, the opening skip, and the descent.
        # Worker stages, rather than wall-clock sleeps, still control the hold.
        stage_sec = float(self.STEADY_CHUNK_SEC)
        frame_limit = self.video_frames + math.ceil(
            (stages + skip + 1 + descent) * stage_sec * self.fps)
        state = (
            (self.sid, self.run_id), frame_limit,
            time.monotonic() + spec.seconds + descent * stage_sec + 8,
        )
        self._dh_gesture = state
        self._dh_gesture_dispatched = None
        self._dh_gesture_prompt = text
        _hold_release(self, state)
        release_event(self).clear()
        try:
            async with prompt_lock(self):
                if self._dh_gesture is not state:
                    _drop_release_hold(self, state)
                    if _operator_request.get():
                        raise RuntimeError("gesture request superseded before dispatch")
                    return
                await asyncio.wait_for(submit_plan(
                    self.client, self.run_id, phases, pose, skip, command_id), 5.0)
        except asyncio.CancelledError:
            if self._dh_gesture is state:
                clear(self)
            else:
                _drop_release_hold(self, state)
            raise
        except Exception as exc:
            if self._dh_gesture is state:
                clear(self)
            else:
                _drop_release_hold(self, state)
            if unsupported_plan(exc):
                # gpu1 runs a pre-plan worker: keep the old single-prompt
                # gesture instead of dropping the action entirely.
                log.info("[%s] worker has no bounded plans; using legacy gesture", self.sid)
                await legacy_gesture(self, text, skip, original_flush)
                return
            if _operator_request.get():
                raise
            log.warning("gesture request failed; continuing speech: %s", exc)
            return
        if self._dh_gesture is not state:
            _drop_release_hold(self, state)
            return
        self._dh_gesture_dispatched = state
        # This is a desired terminal label, not a claim about the current image.
        self._prompt = pose
        self._action_frames0 = None
        log.info("[%s] gesture plan accepted: id=%s stages=%d skip=%d release=%d",
                 self.sid, command_id, stages, skip, descent)

        async def release():
            nonlocal command_id
            # The worker owns phase transitions. An interruption may replace
            # the remaining main phase with a bounded release-only plan.
            deadline = time.monotonic() + 60.0
            try:
                while self._dh_gesture is state:
                    if state[0] != (self.sid, self.run_id) or not self.alive or self._closed:
                        return
                    try:
                        status = await asyncio.wait_for(read_plan(self.client, self.run_id), 3.0)
                    except Exception:
                        status = {}
                    observed = str(status.get("command_id") or "")
                    async with prompt_lock(self):
                        if self._dh_gesture is not state:
                            return
                        replacement = await interrupt_release(self, status, command_id, phases)
                    if replacement:
                        command_id = replacement
                        phases[:] = phases[-1:]
                        continue
                    if observed == command_id and status.get("terminal"):
                        # video_frames is the generation event cursor, NOT the
                        # browser playback cursor. Wait for terminal generation.
                        if self.video_frames >= int(status["end_index"]):
                            async with prompt_lock(self):
                                if self._dh_gesture is not state:
                                    return
                                settled = terminal_pose(self)
                                if settled != pose:
                                    await asyncio.wait_for(self.client.set_prompt(self.run_id, settled), 5.0)
                                    self._prompt = settled
                            return
                    elif observed.isdecimal() and int(observed) > int(command_id):
                        return  # a newer worker command owns the run
                    if time.monotonic() >= deadline:
                        log.warning("[%s] gesture plan observation timed out: %s", self.sid, command_id)
                        # Bounded phases still finish autonomously if observation
                        # fails. Reset only this owner's plan, never a newer one.
                        async with prompt_lock(self):
                            if self._dh_gesture is state:
                                settled = terminal_pose(self)
                                await asyncio.wait_for(self.client.set_prompt(self.run_id, settled), 5.0)
                                self._prompt = settled
                        return
                    event = release_event(self)
                    try:
                        await asyncio.wait_for(event.wait(), 0.2)
                    except asyncio.TimeoutError:
                        pass
                    event.clear()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("gesture plan observation failed")
            finally:
                if self._dh_gesture is state:
                    self._dh_gesture = None
                if getattr(self, "_dh_gesture_dispatched", None) is state:
                    self._dh_gesture_dispatched = None
                _drop_release_hold(self, state)

        self._dh_gesture_task = asyncio.create_task(release())

    async def apply(self, prompt):
        from . import avatar_scene
        if avatar_scene.cue_busy(self):
            return
        ctrl = _reply_control.get()
        spec = getattr(ctrl, "_dh_motion_spec", None)
        if spec is None or spec.prompt != prompt:
            spec = next((item for item in GESTURES.values() if item.prompt == prompt), None)
        if spec is None:
            return await original_apply(self, prompt)
        if ctrl is not None and getattr(self, "_dh_gesture_reply", None) is ctrl:
            return
        if busy(self) and getattr(self, "_dh_gesture_prompt", None) == prompt:
            self._dh_gesture_reply = ctrl
            return
        if busy(self):
            # Speech may continue, but a later hand motion must not replace the
            # physical action already being admitted or released. Do not queue
            # stale conversational motion into a future beat.
            self._dh_gesture_reply = ctrl
            log.info("[%s] gesture skipped while prior action is busy", self.sid)
            return
        clear(self)
        self._prompt_reset_gen += 1
        self._dh_pending_gesture = spec
        self._pending_action = prompt
        if self._speaking() and not getattr(getattr(self, 'turn', None), 'aborted', False):
            await self._flush_pending_action(skip=opening_skip(self))
        self._dh_gesture_reply = ctrl

    async def set_prompt(self, prompt):
        from . import avatar_scene
        if avatar_scene.cue_busy(self):
            return
        async with prompt_lock(self):
            if avatar_scene.busy(self) or active(self) or getattr(self, "_dh_release_hold", False):
                return
            if _action_stop.get() == (self.sid, self.run_id) and prompt == self.LISTEN_PROMPT:
                prompt = resting_pose(self)
            return await asyncio.wait_for(original_set(self, prompt), 5.0)

    async def reset(self, *, delay=0.0, force=False):
        from . import avatar_scene
        if not busy(self) and not avatar_scene.cue_busy(self):
            return await original_reset(self, delay=delay, force=force)

    async def nudge(self, *args, **kwargs):
        if not busy(self):
            return await original_nudge(self, *args, **kwargs)

    async def interrupt(self):
        # A bounded worker plan owns the physical return from a hand gesture.
        # Interrupt audio immediately, but do not cancel that plan or its
        # observer: the raised pose is already in LiveAct's KV state and a
        # plain listening prompt is not an equivalent descent.
        had_action = prepare_interrupt(self)
        token = _action_stop.set((self.sid, self.run_id) if had_action else None)
        try:
            return await original_interrupt(self)
        finally:
            _action_stop.reset(token)

    async def close(self):
        clear_queued_operator(self)
        clear(self)
        return await original_close(self)

    async def detach(self, sid):
        had_action = self.sid == sid and busy(self)
        run_id = self.run_id
        if self.sid == sid:
            clear_queued_operator(self)
            clear(self)
            if had_action:
                self._prompt = ""
        # Upstream detaches websocket I/O under its lock before any network await.
        result = await original_detach(self, sid)
        if had_action and self.sid == "parked" and self.run_id == run_id:
            try:
                await self.set_prompt(resting_pose(self))
            except Exception as exc:
                log.warning("parked gesture reset failed: %s", exc)
        return result

    AvatarLive._flush_pending_action = flush
    AvatarLive.apply_action = apply
    AvatarLive.set_prompt = set_prompt
    AvatarLive.reset_listen_prompt = reset
    AvatarLive.nudge_listen = nudge
    AvatarLive.interrupt = interrupt
    AvatarLive.close = close
    AvatarLive.detach_session = detach
    listen_style._idle = lambda live: not busy(live) and original_idle(live)
    log.info("avatar actions on: mapped gestures + concise custom motion")
    return True
