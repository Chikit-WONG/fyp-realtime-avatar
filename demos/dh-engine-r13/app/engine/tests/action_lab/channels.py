"""Turn per-frame signals into a verdict for one action arm.

For each semantic channel (head pitch/yaw/roll, smile, jaw, blink asymmetry,
hands up / on the face) this reports what the action did *inside its own prompt
window* and what the subject looked like once the window was over:

* ``appeared`` - the channel really moved in the window.  Without this, a search
  converges on "do nothing", which is always smooth and always returns.
* ``returned`` - the channel is back at its pre-gesture level in the settled
  tail.  This is the operator's "it does not come back".
* ``peak_t`` / ``duration`` - when it happened and how long it lasted, so "one
  gesture" can be told from "the same gesture four times".

Thresholds come from the control arm (no gesture at all, same timeline) rather
than from taste: a channel has to beat the idle video's own wobble by a margin
before it counts as an action.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

# Absolute floors, so a freakishly still control arm cannot make the thresholds
# meaningless.  Units: face-box fractions for the head channels, MediaPipe
# blendshape scores (0-1) for the face channels, 0/1 for the hand channels.
FLOORS: dict[str, float] = {
    "head_pitch": 0.015,
    "head_yaw": 0.015,
    "head_roll": 0.35,
    "head_pitch_m": 1.5,
    "head_yaw_m": 1.5,
    "head_roll_m": 1.2,
    "face_aspect": 0.008,
    "eye_to_chin": 0.012,
    "nose_to_chin": 0.012,
    "mouth_width": 0.015,
    "smile": 0.06,
    "jaw_open": 0.06,
    "blink_asym": 0.08,
    "blink_geo": 0.01,
    "brow_up": 0.08,
    "hand_up": 0.5,
    "hand_chest": 0.5,
    "hand_face": 0.5,
    "hand_visible": 0.5,
    "wrist_high": 0.5,
    "wrist_at_head": 0.5,
    "wrist_visible": 0.5,
    "body_change": 1.5,
    "blink_min": 0.012,
}

# A blink spikes eye asymmetry for two or three frames; a wink is held.  These
# channels must stay above the threshold for this many consecutive frames.
SUSTAINED_SEC = {"blink_asym": 0.15, "blink_geo": 0.15}

# Channels whose drift has to be removed before they mean anything: the idle
# video slowly pitches and yaws by a few degrees, and a nod of five degrees is
# only distinguishable from that drift if the drift is filtered out.  These are
# measured against a rolling median instead of the pre-gesture median.
DETRENDED = {
    "head_pitch",
    "head_yaw",
    "head_pitch_m",
    "head_yaw_m",
    "face_aspect",
    "eye_to_chin",
    "nose_to_chin",
}
DETREND_WINDOW_SEC = 1.6

# What each mapped action must move to count as performed: an outer tuple of
# requirements that all have to hold, and each requirement is a set of
# alternatives that measure the same thing (a nod shows in the mesh pitch or in
# the face foreshortening; either is enough).
EXPECT: dict[str, tuple[tuple[str, ...], ...]] = {
    "nod": (("head_pitch_m", "face_aspect", "head_pitch"),),
    "shake": (("head_yaw_m", "head_yaw"),),
    "smile": (("smile",),),
    "laugh": (("jaw_open", "mouth_width"), ("smile",)),
    "wink": (("blink_asym",),),
    "think": (("hand_up", "wrist_high"),),
    "wave": (("hand_up", "wrist_high"),),
    "heart": (("hand_up", "wrist_high"),),
    "kiss": (("hand_up", "wrist_at_head", "wrist_high"),),
    "thumbsup": (("hand_up", "wrist_high"),),
    "clap": (("hand_up", "wrist_high"),),
    # The bow brings the palms together at chest height, which ``hand_up`` (palm
    # above the chin) does not see, so the chest channel carries this one.
    "bow": (("head_pitch_m", "head_pitch"), ("hand_chest", "hand_up", "wrist_high")),
    "peace": (("hand_up", "wrist_high"),),
    "ok": (("hand_up", "wrist_high"),),
    "salute": (("hand_up", "wrist_high"),),
    # Only the hand is required: the signature of this gesture is the hand over
    # the mouth, and the smile channel is polluted while the avatar is talking
    # (measured 0.64 against a 0.47 threshold with speech, so a smile-only
    # requirement flips between runs).
    "coverlaugh": (("hand_up", "wrist_at_head", "wrist_high"),),
    "cup_ear": (("hand_up", "wrist_high"),),
    "neckline": (("hand_up", "wrist_high"),),
    "hug": (("hand_up", "wrist_high"),),
    "cheek": (("hand_face", "wrist_at_head"),),
    "stretch": (("hand_up", "wrist_high"),),
}

CHANNELS = (
    "head_pitch",
    "head_yaw",
    "head_roll",
    "head_pitch_m",
    "head_yaw_m",
    "head_roll_m",
    "face_aspect",
    "eye_to_chin",
    "nose_to_chin",
    "mouth_width",
    "smile",
    "jaw_open",
    "blink_asym",
    "brow_up",
    "hand_up",
    "hand_chest",
    "hand_face",
    "hand_visible",
    "wrist_high",
    "wrist_at_head",
    "wrist_visible",
    "body_change",
    "blink_min",
)

BASELINE_SEC = 3.0
BASELINE_GAP_SEC = 0.3


def load_signals(path: str | Path) -> list[dict[str, Any]]:
    series = json.loads(Path(path).read_text(encoding="utf-8"))
    # Channels derived from what is already on disk: an old package keeps
    # working when a new way of reading the same landmarks is added, which is
    # what makes re-judging a sweep cheap.
    for item in series:
        state = item.get("hand_state")
        if state is not None:
            item["hand_chest"] = 1.0 if state == "chest" else 0.0
        # Both eyes shut shows up as the eye opening collapsing, which is the
        # "sleepy face" the cheek rest produced while the hand was up.
        left, right = item.get("blink_left"), item.get("blink_right")
        if left is not None and right is not None:
            item["blink_min"] = min(left, right)
        # How high the hand is, in frame fractions: smaller y = higher.  Derived
        # from the stored palm so old packages can be re-judged, and it is the only
        # way to tell "arms overhead" from "hands at the chin".
        palm = item.get("palm")
        if isinstance(palm, (list, tuple)) and len(palm) == 2:
            item["palm_y"] = float(palm[1])
    return series


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _mad(values: list[float], centre: float) -> float:
    return _median([abs(value - centre) for value in values]) if values else 0.0


def _window(
    series: list[dict[str, Any]], start: float, end: float
) -> list[dict[str, Any]]:
    return [item for item in series if start <= item["t"] < end]


def _sustained(
    span: list[dict[str, Any]], name: str, threshold: float, seconds: float
) -> bool:
    """True if the channel stays above threshold for ``seconds`` without a gap."""
    run_start: Optional[float] = None
    for item in span:
        value = item.get(name)
        if value is not None and abs(value) >= threshold:
            if run_start is None:
                run_start = item["t"]
            elif item["t"] - run_start >= seconds:
                return True
        else:
            run_start = None
    return False


def _detrended_peak(
    series: list[dict[str, Any]],
    name: str,
    *,
    lo: float,
    hi: float,
    window: float = DETREND_WINDOW_SEC,
) -> tuple[float, float]:
    """Largest deviation from a rolling median: the movement, not the drift.

    Returns ``(peak, t)`` inside ``[lo, hi]``, taking the rolling median from
    *all* frames (inside and outside the window) so it has both sides of the
    gesture to sit on and does not follow it.
    """
    points = [
        (item["t"], item[name])
        for item in series
        if item.get(name) is not None
    ]
    if len(points) < 8:
        return 0.0, 0.0
    # Smooth before measuring: the face mesh jitters frame to frame (a blink, a
    # bad fit), and that jitter is bigger than a nod.  A three-frame mean kills
    # the jitter and keeps the motion - the idle control's apparent pitch wobble
    # drops from 3.3 to 1.0 degrees, so a genuine 3.7-degree nod separates.
    values = [value for _, value in points]
    smoothed = [
        sum(values[max(0, index - 1) : index + 2]) / len(values[max(0, index - 1) : index + 2])
        for index in range(len(values))
    ]
    points = [(t, smoothed[index]) for index, (t, _) in enumerate(points)]
    peak, peak_t = 0.0, lo
    half = window / 2.0
    for index, (t, value) in enumerate(points):
        if not lo <= t <= hi:
            continue
        local = [
            other
            for other_t, other in points
            if abs(other_t - t) <= half
        ]
        centre = _median(local)
        deviation = abs(value - centre)
        if deviation > peak:
            peak, peak_t = deviation, t
    return peak, peak_t


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def shot_scale_series(
    series: list[dict[str, Any]], *, cmd_sec: float
) -> dict[str, float] | None:
    """Face-box height against the pre-gesture one: how much the shot zooms.

    "It does not look natural" includes this: on this avatar the person grows
    and shrinks in frame across a gesture, which reads as the camera moving in.
    The aligned appearance channel deliberately cancels it, so it is measured
    separately.
    """
    boxes = [(item["t"], item["box"]) for item in series if item.get("box") is not None]
    baseline = [
        box[3] - box[1] for t, box in boxes if cmd_sec - 3.0 <= t <= cmd_sec - 0.3
    ]
    if len(baseline) < 4:
        return None
    reference = _median(baseline)
    if reference <= 0:
        return None
    for item in series:
        box = item.get("box")
        item["shot_scale"] = (
            None if box is None else round((box[3] - box[1]) / reference, 4)
        )
    return {"reference": round(reference, 5)}


def analyse_arm(
    package_dir: str | Path,
    *,
    action: str,
    cmd_sec: float,
    window_end_sec: float,
    control: Optional[dict[str, dict[str, float]]] = None,
) -> dict[str, Any]:
    """Per-channel movement inside the window, and the settled tail after it."""
    package_dir = Path(package_dir)
    series = load_signals(package_dir / "signals.json")
    if not series:
        raise ValueError(f"{package_dir}: no signals")
    shot_scale_series(series, cmd_sec=cmd_sec)
    baseline = _window(series, cmd_sec - BASELINE_SEC, cmd_sec - BASELINE_GAP_SEC)
    # The picture trails the command by the generation lead, so the effect window
    # starts a little after the command and runs past the window end.
    span = _window(series, cmd_sec + 0.3, window_end_sec + 3.5)
    tail = _window(series, window_end_sec + 5.5, series[-1]["t"] + 1.0)
    if len(baseline) < 4 or len(span) < 4 or len(tail) < 4:
        raise ValueError(
            f"{package_dir}: need baseline/span/tail frames, got "
            f"{len(baseline)}/{len(span)}/{len(tail)}"
        )

    result: dict[str, Any] = {
        "arm": package_dir.name,
        "action": action,
        "cmd_sec": round(cmd_sec, 3),
        "window_end_sec": round(window_end_sec, 3),
        "baseline_frames": len(baseline),
        "span_frames": len(span),
        "tail_frames": len(tail),
        "channels": {},
    }
    for name in CHANNELS:
        base_values = [item[name] for item in baseline if item.get(name) is not None]
        span_values = [item[name] for item in span if item.get(name) is not None]
        tail_values = [item[name] for item in tail if item.get(name) is not None]
        if len(base_values) < 4 or len(span_values) < 4 or len(tail_values) < 4:
            result["channels"][name] = {"status": "no-data"}
            continue
        centre = _median(base_values)
        noise = _mad(base_values, centre)
        peak, peak_item = max(
            ((abs(item[name] - centre), item) for item in span if item.get(name) is not None),
            key=lambda pair: pair[0],
        )
        peak_offset = peak_item["t"]
        if name in DETRENDED:
            # Measure the movement, not the drift: the idle shot pitches and
            # yaws by a few degrees on its own, which would otherwise count as a
            # nod.  The *return* test below still uses the offset, because a head
            # that stays tilted is exactly what "it does not come back" means.
            peak, peak_offset = _detrended_peak(
                series, name, lo=cmd_sec + 0.3, hi=window_end_sec + 3.5
            )
        tail_centre = _median(tail_values)
        tail_dev = abs(tail_centre - centre)
        floor = FLOORS.get(name, 0.02)
        control_peak = (control or {}).get(name, {}).get("peak", 0.0)
        control_tail = (control or {}).get(name, {}).get("tail", 0.0)
        appear_at = max(floor, noise * 3.0, control_peak * 1.6)
        # "Came back" means "no further from the start than the idle video gets
        # on its own": an idle head rolls four degrees, so a residual of three is
        # not a defect.
        # "Came back" is judged against the *settled* idle, not against the idle's
        # own swing: the control drifts 4 degrees of roll while it is running and
        # settles to 0.26, so a 3 degree leftover tilt is a real leftover.
        return_under = max(floor * 0.8, noise * 3.0, control_tail * 2.0)
        appeared = peak >= appear_at
        if name in SUSTAINED_SEC and appeared:
            appeared = _sustained(span, name, appear_at, SUSTAINED_SEC[name])
        if name == "blink_min":
            # Half-closed eyes are a defect, not an action: this channel is read
            # downwards (a collapse means the face went sleepy), so it never
            # counts as "appeared".
            appeared = False
        result["channels"][name] = {
            "baseline": round(centre, 4),
            "noise": round(noise, 4),
            "peak": round(peak, 4),
            "peak_t": round(peak_offset - cmd_sec, 2),
            "tail": round(tail_dev, 4),
            "appear_at": round(appear_at, 4),
            "return_under": round(return_under, 4),
            "appeared": appeared,
            "returned": tail_dev <= return_under,
            "status": "ok",
        }
        if name == "blink_min":
            result["channels"][name]["opened_ratio"] = round(
                min(span_values) / centre if centre else 1.0, 3
            )

    # Shot zoom: reported, but not part of the action's own verdict - an idle
    # run rescales a little on its own, so the number only means something next
    # to the control arm's.
    scales = [
        (item["t"], item["shot_scale"])
        for item in series
        if item.get("shot_scale") is not None
    ]
    in_span = [value for t, value in scales if cmd_sec + 0.3 <= t < window_end_sec + 3.5]
    in_tail = [value for t, value in scales if t >= window_end_sec + 5.5]
    result["shot_scale"] = {
        "min": round(min(in_span), 3) if in_span else None,
        "max": round(max(in_span), 3) if in_span else None,
        "tail": round(_median(in_tail), 3) if in_tail else None,
    }
    expected_groups = EXPECT.get(action, ())
    expected = tuple(name for group in expected_groups for name in group)
    unreturned = [
        name
        for name in CHANNELS
        if result["channels"].get(name, {}).get("status") == "ok"
        and result["channels"][name]["appeared"]
        and not result["channels"][name]["returned"]
    ]
    # One requirement is satisfied when any of its alternatives appeared; the
    # action is performed when every requirement is satisfied.
    satisfied = [
        group
        for group in expected_groups
        if any(result["channels"].get(name, {}).get("appeared") for name in group)
    ]
    present = [
        name
        for group in satisfied
        for name in group
        if result["channels"].get(name, {}).get("appeared")
    ]
    missing = [
        name
        for name in expected
        if result["channels"].get(name, {}).get("status") == "ok"
        and not result["channels"][name]["appeared"]
    ]
    unreadable = [
        name
        for name in expected
        if result["channels"].get(name, {}).get("status") != "ok"
    ]
    stuck = [
        name
        for name in present
        if not result["channels"][name]["returned"]
    ]
    result["expected"] = list(expected)
    result["expected_groups"] = [list(group) for group in expected_groups]
    result["missing"] = missing
    result["stuck"] = stuck
    result["unreadable"] = unreadable
    # Anything else that moved in the window and never came back: a head that
    # stayed tilted, a smile that stayed on.  Not the action's own verdict, but
    # the same "it does not come back" complaint, so it is reported.
    result["unreturned"] = unreturned
    if unreadable and len(unreadable) == len(expected):
        result["verdict"] = "unreadable"
    elif len(satisfied) < len(expected_groups):
        result["verdict"] = "no-action"
    elif stuck:
        result["verdict"] = "no-return"
    else:
        result["verdict"] = "ok"
    # Named quality flags, separate from the action's own verdict: these are the
    # things that made a gesture read as unnatural even when it did happen.
    eyes = result["channels"].get("blink_min", {})
    # A blink is normal; the defect is the eyes *staying* shut while the hand is
    # on the face, so require a sustained collapse rather than the minimum frame.
    shut_run = 0.0
    if eyes.get("status") == "ok" and eyes.get("baseline"):
        threshold = eyes["baseline"] * 0.5
        run_start: Optional[float] = None
        longest = 0.0
        for item in span:
            value = item.get("blink_min")
            if value is not None and value < threshold:
                if run_start is None:
                    run_start = item["t"]
                longest = max(longest, item["t"] - run_start)
            else:
                run_start = None
        shut_run = longest
    result["eyes_shut_sec"] = round(shut_run, 2)
    result["flags"] = {
        "eyes_shut": shut_run >= 0.4,
        "zoom": (
            result["shot_scale"]["max"] is not None
            and result["shot_scale"]["min"] is not None
            and result["shot_scale"]["max"] - result["shot_scale"]["min"] > 0.20
        ),
    }
    result["score"] = _score(result)
    return result


def _score(verdict: dict[str, Any]) -> float:
    """One number to rank candidate wordings by, so a batch sorts itself.

    The gates matter more than the penalties: an action that did not happen is
    useless however clean the shot is, and a face that fell asleep is worse than
    a gesture that lingers a moment.  Penalties are capped so no cosmetic defect
    can outrank a missing action.
    """
    score = 0.0
    if not verdict.get("missing"):
        score += 1.0
    if verdict.get("verdict") == "no-return":
        score -= 0.6
    shot = verdict.get("shot_scale") or {}
    if shot.get("min") is not None and shot.get("max") is not None:
        spread = shot["max"] - shot["min"]
        score -= min(0.4, max(0.0, spread - 0.12) * 2.0)
    if (verdict.get("flags") or {}).get("eyes_shut"):
        score -= 0.5
    return round(score, 3)


def control_thresholds(package_dir: str | Path, *, cmd_sec: float, window_end_sec: float) -> dict[str, dict[str, float]]:
    """The idle video's own wobble, as the threshold base for every channel."""
    series = load_signals(Path(package_dir) / "signals.json")
    baseline = _window(series, cmd_sec - BASELINE_SEC, cmd_sec - BASELINE_GAP_SEC)
    span = _window(series, cmd_sec + 0.3, window_end_sec + 3.5)
    tail = _window(series, window_end_sec + 5.5, series[-1]["t"] + 1.0)
    out: dict[str, dict[str, float]] = {}
    for name in CHANNELS:
        base_values = [item[name] for item in baseline if item.get(name) is not None]
        span_values = [item[name] for item in span if item.get(name) is not None]
        tail_values = [item[name] for item in tail if item.get(name) is not None]
        if len(base_values) < 4 or len(span_values) < 4 or len(tail_values) < 4:
            continue
        centre = _median(base_values)
        peak, _ = max(
            ((abs(item[name] - centre), item) for item in span if item.get(name) is not None),
            key=lambda pair: pair[0],
        )
        if name in DETRENDED:
            peak, _ = _detrended_peak(
                series, name, lo=cmd_sec + 0.3, hi=window_end_sec + 3.5
            )
        out[name] = {
            "noise": round(_mad(base_values, centre), 4),
            "peak": round(peak, 4),
            "tail": round(abs(_median(tail_values) - centre), 4),
        }
    return out


def render_verdict(verdict: dict[str, Any]) -> str:
    """One console line per arm."""
    detail = []
    for name in verdict.get("expected", ()):
        entry = verdict["channels"].get(name, {})
        if entry.get("status") != "ok":
            detail.append(f"{name}=n/a")
            continue
        mark = "ok" if entry["appeared"] and entry["returned"] else (
            "no-action" if not entry["appeared"] else "stuck"
        )
        detail.append(f"{name}:{entry['peak']:.2f}/{entry['tail']:.2f}({mark})")
    flags = verdict.get("flags") or {}
    marks = "".join(
        name for name, on in ((" EYES-SHUT", flags.get("eyes_shut")), (" ZOOM", flags.get("zoom"))) if on
    )
    return f"{verdict['arm']:32s} {verdict['verdict']:11s} " + " ".join(detail) + marks
