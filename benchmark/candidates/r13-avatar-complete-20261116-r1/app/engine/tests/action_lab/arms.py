"""Arm specs for gesture-prompt exploration.

Every arm drives one gesture on the lab worker with the *same* mechanism the
gateway uses in production: one finite prompt window

    set_prompt(action, stages=N, after=AFTER)

The worker counts the N stages itself and then reverts to ``AFTER``.  Arms
therefore differ in exactly two knobs, and both are shippable on their own:

* ``stages`` - how many 0.8 s blocks re-issue the action description.  The
  worker re-reads the prompt at every block start, so the window is also how
  long the model keeps doing the action.
* ``after`` - the pose the worker falls back to.  The engine's own gestures
  fall back to the listening rest pose, which says nothing about arms or hands;
  upstream's listening prompt *did* say "both arms hanging relaxed straight
  down at the sides, hands empty and lowered" until :mod:`engine.listen_style`
  replaced it with ``REST_PROMPT``.

Nothing here ships in the image (``engine/tests/`` is dockerignored).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import engine  # noqa: F401  - puts the Roadmap submodule on sys.path
from server.llm.control import LIVEACT_ACTION

from engine import avatar_actions as aa
from engine import listen_style
from engine import motion

# The shipped wrapper, reused verbatim so an arm's window is byte-identical to
# what production sends for the same gesture.
SHOT = aa._SHOT  # noqa: SLF001 - the lab rig reuses the shipped wrapper on purpose
KEEP = aa._KEEP  # noqa: SLF001


def gesture_prompt(text: str) -> str:
    """Wrap one visible-action sentence the way :mod:`engine.avatar_actions` does."""
    return SHOT + text + KEEP


RETURN_TEXT = (
    "They have already finished the gesture: the hand comes back down and both "
    "hands rest still, empty, below the chest, clearly away from the face and "
    "the shoulders."
)
RETURN_PROMPT = gesture_prompt(RETURN_TEXT)

# Upstream's own listening prompt, whose arms/hands clause the engine dropped
# when it replaced LISTEN_PROMPT with REST_PROMPT.
ARMS_DOWN_PROMPT = (
    "A person looking at the camera, head level and still, shoulders quiet, "
    "no rocking, no swaying side to side, both arms hanging relaxed straight "
    "down at the sides, hands empty and lowered, not waving, not raising "
    "either hand, not touching the face, not gesturing, face relaxed and not "
    "smiling, rare small blink only, no talking, no nodding, no head sway."
)

# The rest pose everything else in the engine falls back to.
REST = listen_style.REST_PROMPT

# Apps-side rewrite of the wink description: the shipped one produces a full
# laugh (both eyes shut, mouth open) instead of one eye closing.
WINK_TEXT = (
    "A person winks once at the camera: one eye closes briefly while the other "
    "eye stays open and looking at the camera, the mouth stays closed and the "
    "face stays calm. Do not laugh, do not close both eyes, do not keep the "
    "wink."
)

# A gesture that names its own ending inside the window, so the release does not
# depend on whatever pose the run falls back to.
RELEASE_TAIL = (
    " Then the movement is over: the hand comes back down and both hands rest "
    "still and empty below the chest, well away from the face."
)

# The shipped wrapper says "keep the same ... framing", which the lab measured
# as not enough: on this avatar the person grows 20-36% in frame across a hand
# gesture (idle: 10%), which reads as the camera pushing in.  This says what to
# keep doing instead of what not to change.
CANDIDATE_KEEP = (
    " The camera is locked off: the person stays exactly the same size in the "
    "same place in frame, arms move only in front of the body."
)

# A hug with both arms crossed onto the opposite shoulder renders as one arm
# across the chest, which does not read as a hug at all.
HUG_TEXT = (
    "They open both arms wide towards the camera in a warm welcome and hold it "
    "for a moment, then lower both arms back down."
)

# Two candidates for the affection gesture, both inside what this avatar can
# render: the hands stay in front of the body instead of reaching at the lens.
HUG_HEART_TEXT = (
    "They place their right hand flat over their heart and smile warmly towards "
    "the camera, holding it for a moment, then lower the hand again."
)
HUG_OFFER_TEXT = (
    "They lean slightly towards the camera and hold both hands open in front of "
    "their chest with the palms up, as if offering a hug, then lower both hands."
)

# Two more affection poses, built from what the failures taught: the hands must
# stay in front of the body at chest height (never towards the lens, never
# crossed onto the opposite shoulder), and the arms must not have to travel out
# of frame while the action is live.
HUG_WELCOME_TEXT = (
    "They open both arms towards the camera but keep them at chest height with "
    "the elbows bent and the palms facing each other, as if about to embrace, "
    "then relax both arms down."
)
HUG_CHEST_TEXT = (
    "They bring both open hands to their chest, palms towards themselves, and "
    "lean slightly towards the camera with a warm smile, then lower both hands."
)

# 0.34.0's crossed-arm hug, kept as an arm because the replacement (hands to the
# chest) turned out to fire only half the time in the repeat sweep: reliability
# has to be measured before a "nicer" wording replaces a working one.
HUG_CROSSED_TEXT = (
    "They give a warm hug gesture by crossing both arms over their upper chest, "
    "placing each hand on the opposite shoulder and gently holding the embrace, "
    "then relax and lower their arms."
)

# The cheek rest renders as a blob with the eyes half shut: the palm pressed
# against the cheek is edge-on to the camera and the model closes the eyes as if
# falling asleep.  These variants change what is shown (the back of the hand,
# the chin) and say the eyes stay open, which the lab can now check through the
# eye-opening channel.
CHEEK_TEXTS: dict[str, str] = {
    "cheek_back": (
        "They rest the back of their right hand lightly against their cheek with "
        "the fingers together and clearly visible, eyes open and looking at the "
        "camera, then lower the hand."
    ),
    "cheek_chin": (
        "They rest their chin on the back of their right hand with the fingers "
        "curled and visible, eyes open and looking at the camera, then lower the "
        "hand."
    ),
    "cheek_awake": (
        "They rest one hand against the cheek for a moment, eyes open and looking "
        "at the camera the whole time, then lower the hand."
    ),
    # The lab's four-gesture audit found the blur is about *overlap*: a palm
    # pressed on the skin merges with it, while a hand beside the head with its
    # outline against the background (cupping an ear) keeps clear fingers.  These
    # two keep the 托腮 meaning but move the hand out of the skin's silhouette.
    "cheek_fingers": (
        "They rest their chin lightly on the backs of their fingers with the hand "
        "in front of the chin and the fingers clearly visible, eyes open and "
        "looking at the camera, then lower the hand."
    ),
    "cheek_beside": (
        "They hold one hand beside their cheek without touching it, the fingertips "
        "near the jawline with the fingers clearly visible, eyes open and looking "
        "at the camera, then lower the hand."
    ),
    # The reliable phrasing ("Rests one hand against the cheek.") is a short noun
    # phrase; every unreliable one was a long sentence with extra clauses.  These
    # keep the short shape while naming the fingers, which is the part that made
    # the hand readable.
    "cheek_s_back": "Rests the backs of the fingers against the cheek, fingers visible.",
    "cheek_s_side": "Rests the fingers lightly against the side of the cheek, fingers visible.",
    "cheek_s_chin": "Rests the chin on the backs of the fingers, fingers visible.",
    "cheek_s_low": "Rests the fingers under the chin, fingers clearly visible.",
    # The two-objective search: reliability is measured by repeated runs and hand
    # legibility by ``sharpness.py``, so a wording can now be picked on numbers
    # instead of on a single screenshot.  These all keep the short shape that has
    # been reliable and vary only how the hand is named.
    "cheek_knuckles": "Rests the knuckles against the cheek.",
    "cheek_back_short": "Rests the back of the hand against the cheek.",
    "cheek_back_show": "Rests the back of the fingers on the cheek, fingers showing.",
}


def candidate_prompt(action: str) -> str:
    """The shipped description with the gestures' measured problems fixed."""
    body = _shipped_body(action)
    if action == "hug":
        body = HUG_TEXT
    return SHOT + body + CANDIDATE_KEEP


# The release clause used inside the window: the hand is told where to go while
# the action prompt is still live, so the descent has blocks of its own.
RELEASE_TEXT = (
    "They have finished the gesture: the hand comes back down smoothly and both "
    "hands rest still, empty, below the chest, away from the face."
)

# Production's fallback while the reply is audible says nothing about the arms,
# and the lab measured what that costs: the picture takes 2.5-2.9x longer to
# return to its pre-gesture appearance (cheek 1.35 -> 3.40 s, hug 0.30 -> 2.90)
# than with the listening rest pose.  This is the same sentence with the arms
# clause the rest pose has.
# The clause 0.35.0 added to the speaking pose.  ``motion.SPEAK_PROMPT`` already
# carries it, so the arm text is the product text and the legacy arm strips it
# back out - building it by concatenation here would send it twice.
# Historical ablation removes the hand instruction from the speaking pose.
# Production now uses the continuity prefix instead of "hands already lowered".
SPEAK_ARMS_SUFFIX = (
    "Continue naturally from the current pose. If a hand or arm is raised, "
    "smoothly finish lowering it along a continuous path until it rests. "
    "Otherwise, keep the hands in their current resting position. "
    "Do not raise the hands again. "
)
SPEAK_ARMS_PROMPT = motion.SPEAK_PROMPT

# The camera-lock clause has two halves: "the camera is locked off, the person
# stays the same size and place" (a camera instruction, which is what it was
# added for) and "arms move only in front of the body" (a *pose* instruction that
# came along with it).  A gesture that legitimately goes overhead - stretch -
# measures at the lowest palm height of every gesture, so this arm keeps the
# camera half and drops the pose half.
KEEP_NO_ARMS = (
    " Natural continuous movement. Keep the same face, clothing and background. "
    "The camera is locked off: the person stays exactly the same size in the same "
    "place in frame."
)


def keep_no_arms_arm(action: str) -> Arm:
    """The shipped text with the camera-lock clause minus its arms sentence."""
    return Arm(
        f"{action}_keepnoarms",
        action,
        SHOT + _shipped_body(action) + KEEP_NO_ARMS,
        _shipped_stages(action),
        REST,
        "rest",
        note="camera locked but arms allowed out of the 'in front of the body' box",
    )


# ``think`` is the last mapped gesture whose hand overlaps the skin: the shipped
# text puts "a hand near the chin", which the audit photographed as a fist merged
# with the jaw.  Same fix as the cheek rest - rest the chin on the backs of the
# fingers, fingers in front of the chin and clearly visible - with the gaze doing
# the "thinking" instead of the hand.
THINK_FINGERS_TEXT = (
    "They rest their chin lightly on the backs of their fingers with the fingers "
    "clearly visible in front of the chin, looking away and up to one side as if "
    "thinking, then lower the hand and look back at the camera."
)

# The acceptance pass showed the bow raising the palms to face height instead of
# keeping them in front of the chest.  Its shipped sentence is long and carries
# an abstract clause ("in gratitude"), and the wording study says short noun
# phrases land reliably while long ones get reinterpreted - so try short ones.
BOW_SHORT_TEXTS: dict[str, str] = {
    "bow_short_chest": (
        "Bows the head and upper body slightly towards the camera with the palms "
        "together in front of the chest."
    ),
    "bow_short_low": (
        "Bows slightly towards the camera, palms together low in front of the chest."
    ),
}

# Same recipe as the bow: the shipped clap sentence is long, and its hands end up
# at chin height (top palm y 0.50) instead of in front of the chest.
CLAP_SHORT_TEXTS: dict[str, str] = {
    "clap_short_chest": "Claps the palms together twice in front of the chest, then lowers the hands.",
    "clap_short_low": "Claps the palms together twice low in front of the chest.",
}

# ``kiss`` is the last long multi-step sentence: raise -> touch -> "extend their
# open hand gently towards the camera" -> lower, four steps in a 1.6 s window,
# and "towards the camera" is the phrase that produced the blurred hand in the
# hug test.  The short versions keep the blown-kiss meaning and drop both.
KISS_SHORT_TEXTS: dict[str, str] = {
    "kiss_short_blow": "Blows a kiss with one hand, fingers to the lips then away, then lowers the hand.",
    "kiss_short_touch": "Touches the fingertips to the lips and blows a kiss, then lowers the hand.",
}

# ``ok`` and ``thumbsup`` are the two *static* gestures whose hand measures mushy
# (sharpness 3.95 / 4.19 against 6.6-6.8 for peace/salute/heart), and both ask for
# the hand "toward the camera" - the same phrase that produced the smeared hand in
# the open-arms hug.  These keep the gesture but hold the hand beside the face.
TOWARD_CAMERA_TEXTS: dict[str, dict[str, str]] = {
    "ok": {
        "ok_beside": "Makes an OK sign with one hand beside the face, fingers clearly visible.",
        "ok_chest": "Makes an OK sign with one hand in front of the chest, fingers clearly visible.",
    },
    "thumbsup": {
        "thumbsup_beside": "Gives a thumbs up with one hand beside the face, fingers clearly visible.",
        "thumbsup_chest": "Gives a thumbs up with one hand in front of the chest, fingers clearly visible.",
    },
}

# A listening cue, driven under the listen burst the way it happens in
# production (the burst is on while the user talks): one block against two, to
# measure what the engine's old fixed single stage cost.
# A semantic *visual* reaction (the smile/concern prompts from
# ``listening_feedback``): one block against two under the listen burst, to
# measure how long the expression stays readable.
VISUAL_TEXT = (
    "The same person shows one brief small warm smile, a steady head and still "
    "shoulders, then relaxes. Lips gently closed."
)


CUE_TEXT = (
    "The same person in exactly the same still pose, one natural full blink, "
    "nothing else changes. Mouth stays closed with the lips together, head "
    "level and still, no nodding, no head movement, no change of expression."
)

# A minimal edit of the shipped sentence: the only change is what the hand does.
THINK_FINGERS_MIN_TEXT = (
    "A person briefly looks thoughtful with the fingers resting lightly under the "
    "chin and clearly visible, then looks back at the camera."
)

# A *mid-motion* description, which is the one form of the release idea not yet
# measured: the earlier release prompts described the end state ("the hand comes
# back down and rests below the chest"), and the model simply painted the arm
# already down, or re-enacted hand motion for as long as the prompt was live.
MID_DESCENT_TEXT = (
    "Their right arm is on its way down: the hand is halfway between the cheek "
    "and the chest, the elbow lowered, the hand still visible in the frame."
)

# --- the operator's gpu2 test session, 2026-10-16 --------------------------
# Two complaints came back from the 0.35.0 test: the thumbs up reads weaker than
# in 0.34.0 (its window was cut from four blocks to two, so the pose is over in
# 1.45 s instead of 2.35 s), and the cheek rest "retracts too fast" - the prompt
# switches straight from "hand on the cheek" to the speaking pose, and the hand
# is gone in two or three frames instead of coming down.
#
# The descent is what these arms are for.  ``report.py`` scores it with
# ``down_sec``: how long the hand stays *visible* after it stops being up.  A
# pop measures 0.0-0.1 s; a hand that really lowers is visible for a few tenths.
# (The old ``descent`` column is a visibility *gap*, so it cannot see this.)
#
# The production-shippable knob is a *return window*: instead of falling back to
# a static pose, hand the run a prompt that says the hand is on its way down,
# with its own block count, and let the speaking pose be the next prompt.  The
# generation side counts those blocks, the same way the action window counts its
# own - no control-side timing.  The text is the shipped one, so an arm cannot
# drift away from the product.
SLOW_RETURN_PROMPT = aa.RELEASE_PROMPT  # noqa: SLF001 - the shipped string

# The same intent, named inside the action window itself.
SLOW_ENDING_TEXT = (
    " Then the hand leaves the face and lowers unhurriedly out of the frame, "
    "still visible on the way down."
)


HAND_ACTIONS = {
    "wave", "heart", "thumbsup", "kiss", "clap", "bow", "hug", "cup_ear",
    "coverlaugh", "neckline", "think", "peace", "ok", "salute", "stretch",
    "cheek",
}

# The 0.34.0 behaviour, kept as data so the whole change set can be measured
# against it in one batch: the old wrapper, the old per-gesture hold, and
# production's fallback pose as it was before the arms clause was added.
LEGACY_KEEP = (
    " Natural slow continuous movement. Keep the same face, clothing, "
    "background and framing."
)
LEGACY_SECONDS: dict[str, float] = {
    "wave": 2.4,
    "heart": 3.2,
    "thumbsup": 2.4,
    "kiss": 3.2,
    "clap": 2.4,
    "bow": 3.2,
    "hug": 3.2,
    "cup_ear": 2.4,
    "coverlaugh": 2.4,
    "neckline": 3.2,
    "cheek": 3.2,
    "stretch": 3.2,
}


def legacy_arm(action: str) -> Arm:
    """One gesture exactly as 0.34.0 sent it, with 0.34.0's fallback pose."""
    body = _shipped_body(action)
    text = SHOT + body + LEGACY_KEEP
    seconds = LEGACY_SECONDS.get(action, 1.6)
    return Arm(
        f"{action}_legacy",
        action,
        text,
        max(1, round(seconds / 0.8)),
        motion.SPEAK_PROMPT.replace(SPEAK_ARMS_SUFFIX, ""),
        "speak (0.34.0)",
        note="the previous release: long window, 'keep framing', fallback without arms",
    )


def speak_pose_arm(action: str) -> Arm:
    """Production's fallback before the arms clause was added."""
    return Arm(
        f"{action}_speakpose",
        action,
        _shipped_text(action),
        _shipped_stages(action),
        motion.SPEAK_PROMPT,
        "speak",
        note="production falls back to the speaking pose while the reply plays",
    )


def speak_arms_arm(action: str) -> Arm:
    """The speaking pose plus the arms/hands clause it was missing."""
    return Arm(
        f"{action}_speakarms",
        action,
        _shipped_text(action),
        _shipped_stages(action),
        SPEAK_ARMS_PROMPT,
        "speak+arms",
        note="the speaking pose plus the arms/hands clause it was missing",
    )


def mid_descent_arm(action: str) -> Arm:
    """An untested release mechanism kept for the record (it measured worse)."""
    return Arm(
        f"{action}_mid",
        action,
        _shipped_text(action),
        _shipped_stages(action),
        gesture_prompt(MID_DESCENT_TEXT),
        "mid-descent",
        settle=REST,
        settle_after_chunks=1,
        note="one block of a half-lowered arm instead of an end-state description",
    )


def release_arms(action: str) -> list[Arm]:
    """Slow the hand down on its way out, the way the operator asked for it.

    Every arm here keeps production's fallback (the speaking pose with its arms
    clause) so the release being measured is the shipped one; what changes is
    that a block or two of "the hand is on its way down" is played first.
    """
    text = _shipped_text(action)
    stages = _shipped_stages(action)
    return [
        Arm(
            f"{action}_relprod",
            action,
            text,
            stages,
            SPEAK_ARMS_PROMPT,
            "speak+arms",
            settle=SLOW_RETURN_PROMPT,
            settle_after_chunks=0,
            settle_stages=1,
            note="shipped release: the window ends, then one worker-counted "
            "block of 'the hand is on its way down' before the speaking pose",
        ),
        Arm(
            f"{action}_ret1",
            action,
            text,
            stages,
            SLOW_RETURN_PROMPT,
            "slow-return",
            settle=SPEAK_ARMS_PROMPT,
            settle_after_chunks=1,
            note="one block of descent, then the speaking pose",
        ),
        Arm(
            f"{action}_ret2",
            action,
            text,
            stages,
            SLOW_RETURN_PROMPT,
            "slow-return",
            settle=SPEAK_ARMS_PROMPT,
            settle_after_chunks=2,
            note="two blocks of descent, then the speaking pose",
        ),
        Arm(
            f"{action}_slowend",
            action,
            gesture_prompt(_shipped_body(action) + SLOW_ENDING_TEXT),
            stages + 1,
            SPEAK_ARMS_PROMPT,
            "speak+arms",
            note="the action sentence names its own slow ending, one block longer",
        ),
    ]


def phased_arms(action: str) -> list[Arm]:
    """Give the release its own blocks *inside* the action's own window budget.

    The switch is made by the worker, not by this process: ``stages=k, after=X``
    lets the generation side count its own blocks, which is the only reliable
    way (this process only learns about a block after it has been generated and
    emitted, so it is always one to two blocks behind).  ``settle`` then hands
    the run back to the resting pose, late enough that the release has really
    played.
    """
    text = _shipped_text(action)
    return [
        Arm(
            f"{action}_speakpose",
            action,
            _shipped_text(action),
            _shipped_stages(action),
            motion.SPEAK_PROMPT,
            "speak",
            note="production falls back to the speaking pose while the reply plays, "
            "which says nothing about arms or hands",
        ),
        Arm(
            f"{action}_speakarms",
            action,
            _shipped_text(action),
            _shipped_stages(action),
            SPEAK_ARMS_PROMPT,
            "speak+arms",
            note="the speaking pose plus the arms/hands clause it was missing",
        ),
        Arm(
            f"{action}_act1_rel1",
            action,
            text,
            1,
            gesture_prompt(RELEASE_TEXT),
            "release",
            settle=REST,
            settle_after_chunks=5,
            note="one action block, then the worker switches to a release prompt",
        ),
        Arm(
            f"{action}_act2_rel",
            action,
            text,
            2,
            gesture_prompt(RELEASE_TEXT),
            "release",
            settle=REST,
            settle_after_chunks=5,
            note="the shipped window, then a release prompt instead of the rest pose",
        ),
    ]

# Custom descriptions the persona rules allow, with the hold the engine gives a
# custom action (``avatar_actions.CUSTOM_SECONDS``).
CUSTOM_TEXTS: dict[str, str] = {
    # What ACTION_RULES now tells the LLM to write for a cheek-rest: the measured
    # winner on the axis that decides - reliability.  The nicer-rendering
    # "chin on the backs of the fingers" phrasing only produced the motion in 3
    # of 5 runs, this one in 5 of 5, so the shipped guidance is this one again and
    # ``cheek_fingers`` stays as the comparison arm.
    "cheek": aa._gesture(  # noqa: SLF001
        "Rests the backs of the fingers against the cheek, fingers visible.",
        aa.CUSTOM_SECONDS,
    ).prompt,
    "cheek_palm": aa._gesture(  # noqa: SLF001
        "Rests one hand against the cheek.", aa.CUSTOM_SECONDS
    ).prompt,
    "stretch": aa._gesture(  # noqa: SLF001
        "Raises both arms overhead in a relaxed stretch.", aa.CUSTOM_SECONDS
    ).prompt,
}


def _shipped_text(action: str) -> str:
    """Exactly what the engine sends for this action id today."""
    if action in aa.GESTURES:
        # Engine-owned gestures carry the fixed-camera wrapper.
        return aa.GESTURES[action].prompt
    if action in CUSTOM_TEXTS:
        # A quoted custom description is wrapped by ``resolve_motion``.
        return CUSTOM_TEXTS[action]
    # Upstream ids are installed verbatim - no wrapper, which is its own
    # inconsistency worth knowing about when their results differ.
    return LIVEACT_ACTION[action]


def _shipped_stages(action: str) -> int:
    """The hold the engine gives this action, in 0.8 s blocks.

    Read through the engine's own ``hold_stages`` so the lab follows the shipped
    cap (``DH_ACTION_MAX_HOLD_STAGES``) instead of keeping a second opinion about
    how long a gesture should run.
    """
    if action in aa.GESTURES:
        seconds = aa.GESTURES[action].seconds
    elif action in CUSTOM_TEXTS:
        seconds = aa.CUSTOM_SECONDS
    else:
        # ``avatar_actions.install`` registers every upstream id it does not
        # already own with a 1.6 s hold.
        seconds = 1.6
    return aa.hold_stages(SimpleNamespace(STEADY_CHUNK_SEC=0.8), seconds)


ACTION_IDS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *[key for key, value in LIVEACT_ACTION.items() if value],
            *aa.GESTURES,
            *CUSTOM_TEXTS,
        ]
    )
)


@dataclass(frozen=True)
class Arm:
    """One gesture run: a finite window plus the pose it falls back to."""

    name: str
    action: str
    text: str
    stages: int
    after: str
    after_name: str
    # Prompt the run is handed once the return has had time to play.  Only set
    # when ``after`` is a release pose that is not the rest pose itself.
    settle: str | None = None
    settle_after_chunks: int = 2
    # Blocks the worker should give the settle prompt before falling back to
    # ``after`` itself.  Set when the settle *is* a shipped prompt window (the
    # gesture release), so the arm reproduces production's call shape instead of
    # holding the prompt until the lab switches again.
    settle_stages: int | None = None
    prelude_sec: float = 8.0
    tail_sec: float = 10.0
    note: str = ""
    # Optional multi-block script inside the *same* finite window: each entry is
    # (prompt, blocks).  The shipped path uses a single window of ``stages``
    # blocks with the action prompt; this lets the release happen while the
    # window is still open - the arm comes down deliberately instead of being
    # painted over by the resting pose once the window closes.
    phases: tuple[tuple[str, int], ...] = ()
    # Ask the worker for short blocks right before the gesture, the way the
    # engine's turn burst does.  Without this the lab always measures the steady
    # 0.8 s blocks, while production's reply opening may hand the gesture 0.2-0.4 s
    # blocks - so "two blocks" can mean 1.6 s or 0.8 s.
    burst: tuple[int, int] | None = None
    # Blocks to let pass before the action window starts.  Upstream's AvatarLive
    # applies its opening action with ``opening_skip = 1`` when the turn burst is
    # on (the 2-latent mouth splice), while the engine's own gesture path hard
    # codes ``skip=0`` - so in production the gesture window starts one block
    # earlier than the speech opening does.
    skip: int = 0
    # A control arm sends no gesture at all: it measures the drift every run has
    # on its own, so a residual after a real gesture can be read against it.
    control: bool = False


def shipped(action: str) -> Arm:
    return Arm(
        f"{action}_shipped",
        action,
        _shipped_text(action),
        _shipped_stages(action),
        REST,
        "rest",
        note="what the engine sends today",
    )


def control_arm() -> Arm:
    return Arm(
        "control",
        "none",
        REST,
        0,
        REST,
        "rest",
        note="no gesture at all: the idle drift every threshold is read against",
        control=True,
    )


def build_arms(action: str) -> list[Arm]:
    """The shipped arm plus the fix candidates worth testing for one action."""
    text = _shipped_text(action)
    today = _shipped_stages(action)
    arms = [shipped(action)]
    if action == "wink":
        arms.append(
            Arm(
                "wink_rewrite",
                action,
                gesture_prompt(WINK_TEXT),
                2,
                REST,
                "rest",
                note="one eye, mouth closed: the shipped text laughs instead",
            )
        )
    if action == "hug":
        arms += [
            Arm(
                "hug_crossed",
                action,
                gesture_prompt(HUG_CROSSED_TEXT),
                2,
                REST,
                "rest",
                note="0.34.0's crossed-arm hug, for a like-for-like reliability check",
            ),
            Arm(
                "hug_welcome",
                action,
                gesture_prompt(HUG_WELCOME_TEXT),
                2,
                REST,
                "rest",
                note="arms open at chest height, palms facing each other",
            ),
            Arm(
                "hug_chest",
                action,
                gesture_prompt(HUG_CHEST_TEXT),
                2,
                REST,
                "rest",
                note="both open hands over the chest, leaning in",
            ),
            Arm(
                "hug_heart",
                action,
                gesture_prompt(HUG_HEART_TEXT),
                2,
                REST,
                "rest",
                note="candidate: hand on the heart instead of crossed arms",
            ),
            Arm(
                "hug_offer",
                action,
                gesture_prompt(HUG_OFFER_TEXT),
                2,
                REST,
                "rest",
                note="candidate: open palms in front of the chest",
            ),
        ]
    if action == "cheek":
        arms += [
            Arm(
                name,
                action,
                gesture_prompt(text),
                2,
                REST,
                "rest",
                note="cheek-rest wording variant: what is shown and whether the eyes stay open",
            )
            for name, text in CHEEK_TEXTS.items()
        ]
    if action == "think":
        arms += [
            Arm(
                "think_fingers",
                action,
                gesture_prompt(THINK_FINGERS_TEXT),
                _shipped_stages(action),
                REST,
                "rest",
                note="chin on the backs of the fingers, gaze doing the thinking",
            ),
            Arm(
                "think_fingers_min",
                action,
                gesture_prompt(THINK_FINGERS_MIN_TEXT),
                _shipped_stages(action),
                REST,
                "rest",
                note="the shipped sentence with only the hand description changed",
            ),
        ]
    if action == "bow":
        arms += [
            Arm(
                name,
                action,
                gesture_prompt(text),
                _shipped_stages(action),
                REST,
                "rest",
                note="short bow wording: keep the palms at the chest, not at the face",
            )
            for name, text in BOW_SHORT_TEXTS.items()
        ]
        arms.append(
            Arm(
                "bow_short_chest_n2",
                action,
                gesture_prompt(BOW_SHORT_TEXTS["bow_short_chest"]),
                2,
                REST,
                "rest",
                note="can the shorter arc also run in the one-shot window",
            )
        )
    if action == "clap":
        arms += [
            Arm(
                name,
                action,
                gesture_prompt(text),
                _shipped_stages(action),
                REST,
                "rest",
                note="short clap wording: keep the palms at the chest, not at the chin",
            )
            for name, text in CLAP_SHORT_TEXTS.items()
        ]
    if action == "kiss":
        arms += [
            Arm(
                name,
                action,
                gesture_prompt(text),
                _shipped_stages(action),
                REST,
                "rest",
                note="short kiss wording: one motion, no reach towards the lens",
            )
            for name, text in KISS_SHORT_TEXTS.items()
        ]
    if action in TOWARD_CAMERA_TEXTS:
        arms += [
            Arm(
                name,
                action,
                gesture_prompt(text),
                _shipped_stages(action),
                REST,
                "rest",
                note="no reach towards the lens: keep the hand beside the body",
            )
            for name, text in TOWARD_CAMERA_TEXTS[action].items()
        ]
    if action in {"stretch", "wave", "clap"}:
        arms.append(keep_no_arms_arm(action))
    if action in {"cheek", "wave"}:
        arms.append(
            Arm(
                f"{action}_skip1",
                action,
                _shipped_text(action),
                _shipped_stages(action),
                REST,
                "rest",
                skip=1,
                note="upstream's opening skip: let the mouth-splice block pass first",
            )
        )
        arms += [
            Arm(
                f"{action}_burst24",
                action,
                _shipped_text(action),
                _shipped_stages(action),
                REST,
                "rest",
                burst=(2, 4),
                note="production's turn-burst pattern at the gesture",
            ),
            Arm(
                f"{action}_burst12",
                action,
                _shipped_text(action),
                _shipped_stages(action),
                REST,
                "rest",
                burst=(1, 2),
                note="the shortest burst pattern the worker accepts",
            ),
        ]
    if action in {"cheek", "wave", "hug", "kiss", "thumbsup"}:
        arms += phased_arms(action)
    if action in {"cheek", "wave"}:
        arms.append(mid_descent_arm(action))
    if action in HAND_ACTIONS:
        arms += release_arms(action)
    if action in HAND_ACTIONS:
        # The thumbs up is the gesture the operator says got worse: 0.35.0 cut
        # its window from four blocks to two, and a thumbs up that is up for
        # 1.45 s reads as a flick.  Every hand action gets the same pair, so the
        # question "was two blocks right for this one too" is answered with a
        # measurement instead of an opinion.
        arms += [
            Arm(
                f"{action}_n3",
                action,
                text,
                3,
                REST,
                "rest",
                note="three blocks: 2.4 s of pose instead of 1.6 s",
            ),
            Arm(
                f"{action}_n4",
                action,
                text,
                4,
                REST,
                "rest",
                note="the full pre-0.35.0 window, for the like-for-like check",
            ),
        ]
    if action in HAND_ACTIONS:
        arms += [speak_pose_arm(action), speak_arms_arm(action)]
    if action in LEGACY_SECONDS:
        arms.append(legacy_arm(action))
    if action in {
        "cheek",
        "hug",
        "wave",
        "thumbsup",
        "kiss",
        "heart",
        "clap",
        "bow",
        "coverlaugh",
        "cup_ear",
    }:
        arms.append(
            Arm(
                f"{action}_cand",
                action,
                candidate_prompt(action),
                2,
                REST,
                "rest",
                note="two blocks and a camera-lock wrapper instead of 'keep framing'",
            )
        )
        arms += [
            Arm(
                f"{action}_n2",
                action,
                text,
                2,
                REST,
                "rest",
                note="two blocks: a one-shot gesture, not a four-block hold",
            ),
            Arm(
                f"{action}_n{today}_return",
                action,
                text,
                today,
                RETURN_PROMPT,
                "return",
                settle=REST,
                note="same window, fallback says the hand comes back down",
            ),
            Arm(
                f"{action}_n2_return",
                action,
                text,
                2,
                RETURN_PROMPT,
                "return",
                settle=REST,
                note="two blocks and an explicit release",
            ),
            Arm(
                f"{action}_n2_armsdown",
                action,
                text,
                2,
                ARMS_DOWN_PROMPT,
                "armsdown",
                settle=REST,
                note="two blocks, fallback carries upstream's arms/hands clause",
            ),
            Arm(
                f"{action}_fix",
                action,
                gesture_prompt(_shipped_body(action) + RELEASE_TAIL),
                2,
                ARMS_DOWN_PROMPT,
                "armsdown",
                settle=REST,
                note="the window names its own ending and the fallback has arms down",
            ),
        ]
    return _unique(arms)


def _unique(arms: list[Arm]) -> list[Arm]:
    """Drop duplicate arm names, keeping the first.

    ``build_arms`` grew block by block, and several blocks hand out the same
    name (``*_speakpose`` comes from both ``phased_arms`` and
    ``speak_pose_arm``; ``*_n2_return`` is emitted twice when the shipped window
    is already two blocks).  Those arms are byte-identical, so nothing measured
    wrongly - but ``ARM_INDEX`` is a dict, so a duplicate silently replaced an
    earlier arm and ``--arms`` could not tell you which one ran.  Arm names are
    the identity here; keep them unique at the source.
    """
    seen: set[str] = set()
    unique: list[Arm] = []
    for arm in arms:
        if arm.name in seen:
            continue
        seen.add(arm.name)
        unique.append(arm)
    return unique


def _shipped_body(action: str) -> str:
    """The bare action sentence, without the fixed-camera wrapper."""
    text = _shipped_text(action)
    if text.startswith(SHOT):
        text = text[len(SHOT) :]
    if text.endswith(KEEP):
        text = text[: -len(KEEP)]
    return text


ARM_INDEX: dict[str, dict[str, Arm]] = {
    action: {arm.name: arm for arm in build_arms(action)} for action in ACTION_IDS
}
# A cue arm drives a listening prompt itself instead of a gesture: it exists to
# measure how long a cue lasts under the listen burst, which is the case the
# engine used to get wrong (a fixed single stage, i.e. 0.4 s under the burst).
ARM_INDEX["cue"] = {
    "cue_stage1": Arm(
        "cue_stage1",
        "none",
        CUE_TEXT,
        1,
        REST,
        "rest",
        burst=(2, 2),
        note="the engine's old behaviour: one stage while the burst is on",
    ),
    "visual_stage1": Arm(
        "visual_stage1",
        "none",
        VISUAL_TEXT,
        1,
        REST,
        "rest",
        burst=(2, 2),
        note="the gateway's old behaviour: one stage under the burst (0.4 s)",
    ),
    "visual_stage2": Arm(
        "visual_stage2",
        "none",
        VISUAL_TEXT,
        2,
        REST,
        "rest",
        burst=(2, 2),
        note="block-length rule: two blocks under the 2-latent burst",
    ),
    "cue_stage2": Arm(
        "cue_stage2",
        "none",
        CUE_TEXT,
        2,
        REST,
        "rest",
        burst=(2, 2),
        note="upstream's rule: two blocks on the 2-latent burst",
    ),
}


def select(action: str, names: str) -> list[Arm]:
    if action in {"all", "sweep"}:
        wanted = [item.strip() for item in names.split(",") if item.strip()]
        chosen = ACTION_IDS if not wanted or names == "all" else tuple(wanted)
        arms = [control_arm()]
        arms += [shipped(item) if item in ARM_INDEX else shipped(item) for item in chosen]
        return arms
    table = ARM_INDEX[action]
    if names.strip() in {"all", ""}:
        return list(table.values())
    wanted = [item.strip() for item in names.split(",") if item.strip()]
    missing = [item for item in wanted if item not in table]
    if missing:
        raise SystemExit(
            f"unknown arm(s) {missing} for {action}; known: {sorted(table)}"
        )
    return [table[item] for item in wanted]
