"""L0/L1 metrics over one evaluation package.

L0 answers "is the picture alive and continuous": frame-to-frame motion, frozen
frames, replays, lateral head drift.  It cannot say whether motion is natural -
only whether it is dead or twitching.

L1 answers "did motion happen at the right moment", which is where the current
demo actually fails: a listening cue landing inside the avatar's own sentence,
a nod that never follows the user's pause, a reply that freezes after its first
gesture.  L1 is computed from our own labels (cue times, speech windows,
clause starts), so it is reproducible and free.

Thresholds deliberately live in :mod:`kpi`, not here.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from statistics import median
from typing import Iterable, Sequence

from .package import ASSISTANT_SPEECH, Cue, EvalPackage, Frame, USER_SPEECH, Window

# A pair of frames whose mean absolute difference is below this (0-255 scale)
# is treated as a frozen frame.  JPEG noise on a truly static source stays
# well under 0.2; the deployed listening pose measures ~3.
FROZEN_MAD = 0.20
# Motion mask threshold used for the lateral centroid.
MASK_MAD = 2.0
# The avatar is a fixed head-and-shoulders frame, so the mouth sits in a known
# place.  Lip/teeth boundaries raise the gradient energy there, which gives a
# deterministic reading for "does the mouth move while waiting" - the local
# judge turned out to be too noisy to answer it (same clip scored 4 and 0).
MOUTH_ROI = (0.30, 0.50, 0.70, 0.72)  # x0, y0, x1, y1 as fractions
# A cue that starts this soon after the user's speech began counts as landing
# inside the user's turn rather than in the pause before it.
CUE_EDGE_SEC = 0.05
# Replies may inherit the tail of the listening reaction that answered the
# user's pause; only a cue starting deeper than this is mistimed.
REPLY_GRACE_SEC = 0.5
# A prompt switch keeps the body moving for roughly this long; those samples
# are neither the settled listening pose nor the settled speaking pose.
POSE_SETTLE_SEC = 1.0
# A cue is applied at the next stage boundary (up to 0.8 s later) and the body
# keeps moving while it returns to the rest pose, so the settled-pose window
# has to start well after the cue's nominal hold.
CUE_TAIL_SEC = 1.2
# A reply gesture holds about 1.6 s at the opening, so the talking tail starts
# after it has expired.
SPEAK_TAIL_SKIP_SEC = 2.0


@dataclass(frozen=True)
class MotionStats:
    samples: int
    p50: float
    p90: float
    mean: float
    frozen_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return float(ordered[index])


def _stats(values: Sequence[float]) -> MotionStats:
    if not values:
        return MotionStats(0, 0.0, 0.0, 0.0, 0.0)
    frozen = sum(1 for value in values if value < FROZEN_MAD)
    return MotionStats(
        samples=len(values),
        p50=float(median(values)),
        p90=_quantile(values, 0.9),
        mean=float(sum(values) / len(values)),
        frozen_ratio=frozen / len(values),
    )


def frame_digest(package: EvalPackage, frame: Frame) -> str:
    digest = package._cache.get(("digest", frame.path))  # noqa: SLF001
    if digest is None:
        digest = hashlib.sha1(frame.path.read_bytes()).hexdigest()
        package._cache[("digest", frame.path)] = digest  # noqa: SLF001
    return str(digest)


def duplicate_analysis(package: EvalPackage) -> dict:
    """Replays are forbidden: every displayed frame must be a new AVF1 record."""
    repeated_keys = 0
    repeated_content = 0
    seen_keys: set[tuple[str, int]] = set()
    seen_digests: set[str] = set()
    for frame in package.frames:
        if frame.key in seen_keys:
            repeated_keys += 1
        seen_keys.add(frame.key)
        digest = frame_digest(package, frame)
        if digest in seen_digests:
            repeated_content += 1
        seen_digests.add(digest)
    return {
        "frames": len(package.frames),
        "repeated_index": repeated_keys,
        "repeated_content": repeated_content,
    }


def motion_series(
    package: EvalPackage, frames: Sequence[Frame] | None = None
) -> list[tuple[float, float]]:
    """(midpoint time, mean absolute difference) for consecutive frames."""
    import numpy as np

    series: list[tuple[float, float]] = []
    previous: tuple[Frame, object] | None = None
    for frame, image in package.iter_images(frames):
        if previous is not None and previous[0].run == frame.run:
            mad = float(np.mean(np.abs(image - previous[1])))
            series.append((round((previous[0].t + frame.t) / 2, 4), round(mad, 4)))
        previous = (frame, image)
    return series


def _in_windows(series: Sequence[tuple[float, float]], windows: Sequence[Window]) -> list[float]:
    return [
        value
        for at, value in series
        if any(window.start <= at < window.end for window in windows)
    ]


def motion_stats(package: EvalPackage, series: Sequence[tuple[float, float]] | None = None) -> dict:
    data = list(series if series is not None else motion_series(package))
    return {
        "all": _stats([value for _, value in data]).to_dict(),
        "idle": _stats(_in_windows(data, _idle_windows(package))).to_dict(),
        # The still pose alone: idle time that no cue is playing over.  The
        # speaking/listening ratio must use this, otherwise our own listening
        # micro-behaviours inflate the baseline they are compared against.
        "rest": _stats(_in_windows(data, quiet_windows(package))).to_dict(),
        "user_speech": _stats(
            _in_windows(data, package.by_kind(USER_SPEECH))
        ).to_dict(),
        "assistant_speech": _stats(
            _in_windows(data, package.by_kind(ASSISTANT_SPEECH))
        ).to_dict(),
    }


def quiet_windows(package: EvalPackage) -> list[Window]:
    """Idle time where the avatar is settled: no cue and no pose change.

    A prompt switch moves the body for about a second, so those samples belong
    to neither the listening pose nor the speaking pose; keeping them in the
    "still" baseline made the still pose look as lively as speech.
    """
    out: list[Window] = []
    holds = [(cue.t - 0.2, cue.end + CUE_TAIL_SEC) for cue in package.cues]
    holds += [
        (at - POSE_SETTLE_SEC, at + POSE_SETTLE_SEC) for at, _ in package.poses
    ]
    for window in _idle_windows(package):
        segments = [(window.start, window.end)]
        for start, end in holds:
            next_segments: list[tuple[float, float]] = []
            for seg_start, seg_end in segments:
                if end <= seg_start or start >= seg_end:
                    next_segments.append((seg_start, seg_end))
                    continue
                if start > seg_start:
                    next_segments.append((seg_start, min(start, seg_end)))
                if end < seg_end:
                    next_segments.append((max(end, seg_start), seg_end))
            segments = next_segments
        out.extend(Window("rest", start, end) for start, end in segments if end - start > 0.05)
    return out


def speak_tail(package: EvalPackage, series: Sequence[tuple[float, float]]) -> list[float]:
    """Motion late in each reply, after the opening gesture has expired.

    This is the number that answers the actual complaint: a gesture at the
    start of a sentence followed by a statue while the mouth keeps moving.
    Prompt-change transitions are excluded for the same reason as above.
    """
    transitions = [
        (at - POSE_SETTLE_SEC, at + POSE_SETTLE_SEC) for at, _ in package.poses
    ]
    values: list[float] = []
    for window in package.by_kind(ASSISTANT_SPEECH):
        start = window.start + SPEAK_TAIL_SKIP_SEC
        for at, value in series:
            if not (start <= at < window.end):
                continue
            if any(low <= at < high for low, high in transitions):
                continue
            values.append(value)
    return values


def _idle_windows(package: EvalPackage) -> list[Window]:
    """Everything that is neither the user talking nor the avatar talking."""
    busy = sorted(package.windows, key=lambda window: window.start)
    idle: list[Window] = []
    cursor = 0.0
    end_of_timeline = package.duration
    for window in busy:
        if window.start > cursor:
            idle.append(Window("idle", cursor, min(window.start, end_of_timeline)))
        cursor = max(cursor, window.end)
    if cursor < end_of_timeline:
        idle.append(Window("idle", cursor, end_of_timeline))
    return idle


def lateral_drift(package: EvalPackage, windows: Sequence[Window]) -> dict:
    """Peak-to-peak horizontal travel of the moving region, in pixels."""
    centroids = [x for _, x, _ in centroid_series(package, windows)]
    if len(centroids) < 2:
        return {"samples": len(centroids), "drift_px": 0.0, "step_p90_px": 0.0}
    steps = [abs(b - a) for a, b in zip(centroids, centroids[1:])]
    return {
        "samples": len(centroids),
        "drift_px": round(max(centroids) - min(centroids), 2),
        "step_p90_px": round(_quantile(steps, 0.9), 2),
    }


def centroid_series(
    package: EvalPackage, windows: Sequence[Window]
) -> list[tuple[float, float, float]]:
    """(t, x, y) of the moving region per frame, inside ``windows``."""
    import numpy as np

    out: list[tuple[float, float, float]] = []
    previous: tuple[Frame, object] | None = None
    for frame, image in package.iter_images():
        if previous is not None and previous[0].run == frame.run:
            delta = np.abs(image - previous[1]).mean(axis=2)
            moving = delta > MASK_MAD
            if moving.any() and any(window.start <= frame.t < window.end for window in windows):
                rows, columns = np.nonzero(moving)
                out.append((frame.t, float(columns.mean()), float(rows.mean())))
        previous = (frame, image)
    return out


def head_path(package: EvalPackage, windows: Sequence[Window], *, dead_zone: float = 0.6) -> dict:
    """Does the head oscillate (natural) or slide in one direction?

    ``drift_monotonicity`` is |correlation| between time and the horizontal
    centroid, so 1.0 is a straight slide; a real talking head reverses.

    ``reversals_per_sec`` is reported for information only: the motion mask
    includes the mouth and eyes, so its centroid wobbles every frame and both
    arms read ~7 reversals/s (gpu2 2026-10-10).  It is not a KPI.
    """
    # Per window, then averaged: concatenating two replies would turn the gap
    # between them into a fake "drift".
    parts = [
        _head_path_window(package, window, dead_zone=dead_zone) for window in windows
    ]
    parts = [part for part in parts if part["samples"] >= 8]
    if not parts:
        return {"samples": 0, "drift_monotonicity": None,
                "reversals_per_sec": None, "p2p_px": 0.0}
    return {
        "samples": sum(part["samples"] for part in parts),
        "drift_monotonicity": round(
            sum(part["drift_monotonicity"] for part in parts) / len(parts), 3
        ),
        "reversals": sum(part["reversals"] for part in parts),
        "reversals_per_sec": round(
            sum(part["reversals_per_sec"] for part in parts) / len(parts), 3
        ),
        "p2p_px": round(max(part["p2p_px"] for part in parts), 2),
    }


def _head_path_window(package: EvalPackage, window: Window, *, dead_zone: float) -> dict:
    centroids = centroid_series(package, [window])
    if len(centroids) < 8:
        return {"samples": len(centroids), "drift_monotonicity": 0.0,
                "reversals": 0, "reversals_per_sec": 0.0, "p2p_px": 0.0}
    times = [t for t, _, _ in centroids]
    xs = [x for _, x, _ in centroids]
    mean_t = sum(times) / len(times)
    mean_x = sum(xs) / len(xs)
    cov = sum((t - mean_t) * (x - mean_x) for t, x in zip(times, xs))
    var_t = sum((t - mean_t) ** 2 for t in times)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    corr = 0.0 if var_t <= 1e-9 or var_x <= 1e-9 else cov / (var_t * var_x) ** 0.5
    direction = 0
    reversals = 0
    smoothed = _moving_average(xs, 5)
    for left, right in zip(smoothed, smoothed[1:]):
        delta = right - left
        if abs(delta) < dead_zone:
            continue
        sign = 1 if delta > 0 else -1
        if direction and sign != direction:
            reversals += 1
        direction = sign
    span = max(1e-6, times[-1] - times[0])
    return {
        "samples": len(centroids),
        "drift_monotonicity": round(abs(corr), 3),
        "reversals": reversals,
        "reversals_per_sec": round(reversals / span, 3),
        "p2p_px": round(max(xs) - min(xs), 2),
    }


def _moving_average(values: Sequence[float], window: int) -> list[float]:
    if window <= 1 or len(values) <= window:
        return list(values)
    out = []
    for index in range(len(values)):
        low = max(0, index - window // 2)
        high = min(len(values), low + window)
        chunk = values[low:high]
        out.append(sum(chunk) / len(chunk))
    return out


def mouth_activity(
    package: EvalPackage, windows: Sequence[Window], *, roi: tuple = MOUTH_ROI
) -> dict:
    """Gradient energy inside the mouth region, per frame."""
    import numpy as np

    values: list[float] = []
    for frame, image in package.iter_images():
        if not any(window.start <= frame.t < window.end for window in windows):
            continue
        height, width = image.shape[:2]
        x0, y0, x1, y1 = roi
        patch = image[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
        grey = patch.mean(axis=2)
        energy = float(
            np.mean(np.abs(np.diff(grey, axis=1))) + np.mean(np.abs(np.diff(grey, axis=0)))
        ) / 2
        values.append(round(energy, 3))
    return {
        "samples": len(values),
        "p50": round(float(median(values)), 3) if values else 0.0,
        "p90": round(_quantile(values, 0.9), 3) if values else 0.0,
    }


def cue_landing(package: EvalPackage) -> dict:
    """Where each cue actually played, relative to who was talking.

    ``listen_in_user`` and ``listen_in_reply`` are the two failure modes worth
    watching: a listening nod while the user is mid-sentence, and a listening
    nod inside the avatar's own reply.

    Classification uses the cue's *start*: a listening reaction that begins on
    the user's pause and tails into the first moment of the reply is what the
    upstream pipeline is designed to do, so the reply rule ignores a short
    grace window after the reply's speech starts.  Anything deeper inside the
    reply is the production bug this work removes.
    """
    user = package.by_kind(USER_SPEECH)
    replies = package.by_kind(ASSISTANT_SPEECH)
    out: dict = {}
    for source in ("listen", "pause", "session", "action"):
        cues = package.cues_from(source)
        if not cues:
            out[source] = {"count": 0}
            continue
        in_user = in_reply = in_idle = 0
        in_opening = 0
        overlaps_user: list[float] = []
        overlaps_reply: list[float] = []
        for cue in cues:
            user_ratio = max((w.contains_ratio(cue.t, cue.end) for w in user), default=0.0)
            reply_ratio = max((w.contains_ratio(cue.t, cue.end) for w in replies), default=0.0)
            overlaps_user.append(user_ratio)
            overlaps_reply.append(reply_ratio)
            if any(w.start + CUE_EDGE_SEC <= cue.t < w.end for w in user):
                in_user += 1
            elif any(w.start + REPLY_GRACE_SEC <= cue.t < w.end for w in replies):
                in_reply += 1
            elif any(w.start <= cue.t < w.end for w in replies):
                # The reaction answered the user's pause and tails into the
                # opening of the reply: that is the designed hand-off.
                in_opening += 1
            else:
                in_idle += 1
        out[source] = {
            "count": len(cues),
            "in_user_speech": in_user,
            "in_reply": in_reply,
            "in_reply_opening": in_opening,
            "in_idle": in_idle,
            "in_user_ratio": round(in_user / len(cues), 4),
            "in_reply_ratio": round(in_reply / len(cues), 4),
            "mean_user_overlap": round(sum(overlaps_user) / len(cues), 4),
            "mean_reply_overlap": round(sum(overlaps_reply) / len(cues), 4),
        }
    return out


def pause_response(
    package: EvalPackage, *, low: float = 0.2, high: float = 0.8, min_user_sec: float = 0.3
) -> dict:
    """Does a listening behaviour follow the user's pause like a person would?"""
    pauses = [
        window.end
        for window in package.by_kind(USER_SPEECH)
        if window.duration >= min_user_sec
    ]
    if not pauses:
        return {"pauses": 0, "hits": 0, "hit_ratio": 0.0, "deltas": []}
    listening = [
        cue for cue in package.cues if cue.source in ("listen", "pause", "session")
    ]
    deltas: list[float | None] = []
    hits = 0
    for pause in pauses:
        nxt = next((cue for cue in listening if cue.t >= pause), None)
        delta = None if nxt is None else round(nxt.t - pause, 3)
        deltas.append(delta)
        if delta is not None and low <= delta <= high:
            hits += 1
    return {
        "pauses": len(pauses),
        "hits": hits,
        "hit_ratio": round(hits / len(pauses), 4),
        "deltas": deltas,
    }


def pose_coverage(package: EvalPackage) -> dict:
    """Share of the reply's audible time spent in the speaking base pose."""
    replies = package.by_kind(ASSISTANT_SPEECH)
    if not replies:
        return {"assistant_sec": 0.0, "speak_pose_ratio": 0.0, "poses": {}}
    samples = 0
    speak = 0
    for window in replies:
        step = 1.0 / max(1.0, package.fps)
        at = window.start
        while at < window.end:
            samples += 1
            if package.pose_at(at) == "speak":
                speak += 1
            at += step
    total = sum(window.duration for window in replies)
    return {
        "assistant_sec": round(total, 3),
        "speak_pose_ratio": round(speak / samples, 4) if samples else 0.0,
        "poses": {name: sum(1 for _, value in package.poses if value == name)
                  for name in {value for _, value in package.poses}},
    }


def gesture_timing(package: EvalPackage) -> dict:
    """Reply gestures: how many, and how far from the clause that explains them."""
    offsets: list[float] = []
    counts: list[int] = []
    for turn in package.turns:
        cues = [c for c in package.cues_from("action") if turn.start <= c.t <= turn.speak_end + 0.5]
        counts.append(len(cues))
        for cue in cues:
            anchors = [turn.speak_start, *turn.clauses]
            offset = min((abs(cue.t - anchor) for anchor in anchors), default=0.0)
            offsets.append(round(offset, 3))
    return {
        "turns": len(package.turns),
        "gestures": sum(counts),
        "gestures_per_turn": round(sum(counts) / len(counts), 3) if counts else 0.0,
        "clause_offset_p50": round(float(median(offsets)), 3) if offsets else 0.0,
        "clause_offset_max": round(max(offsets), 3) if offsets else 0.0,
        "offsets": offsets,
    }


def evaluate(package: EvalPackage, *, series: Sequence[tuple[float, float]] | None = None) -> dict:
    """All L0/L1 metrics for one package, in one JSON-ready dict."""
    motion = motion_series(package) if series is None else list(series)
    stats = motion_stats(package, motion)
    rest = stats["rest"]["p50"]
    tail = _stats(speak_tail(package, motion))
    speaking = stats["assistant_speech"]["p50"]
    return {
        "arm": package.arm,
        "scenario": package.meta.get("scenario"),
        # A recording whose script collapsed must not be judged: the KPIs would
        # otherwise be computed over a timeline that never happened.
        "valid": bool(package.meta.get("valid", True)),
        "script_drift_ms": package.meta.get("script_drift_ms"),
        "duration_sec": round(package.duration, 3),
        "frames": len(package.frames),
        "duplicates": duplicate_analysis(package),
        "motion": stats,
        "speak_tail": tail.to_dict(),
        # The talking-tail ratio is the KPI: the opening gesture is excluded so
        # a reply that freezes afterwards cannot pass on the gesture alone.
        "speak_tail_ratio": round(tail.p50 / rest, 3) if rest > 0 and tail.samples else None,
        "speak_motion_ratio": round(speaking / rest, 3) if rest > 0 else None,
        "drift": {
            "idle": lateral_drift(package, _idle_windows(package)),
            "assistant_speech": lateral_drift(package, package.by_kind(ASSISTANT_SPEECH)),
        },
        "mouth": {
            # Waiting only: a talking mouth is supposed to move.
            "waiting": mouth_activity(package, _idle_windows(package)),
            "speaking": mouth_activity(package, package.by_kind(ASSISTANT_SPEECH)),
        },
        "head": {
            "speaking": head_path(package, package.by_kind(ASSISTANT_SPEECH)),
            "waiting": head_path(package, _idle_windows(package)),
        },
        "cues": cue_landing(package),
        "pause_response": pause_response(package),
        "pose": pose_coverage(package),
        "gestures": gesture_timing(package),
        "samples": dict(package.samples),
        "notes": list(package.notes),
    }
