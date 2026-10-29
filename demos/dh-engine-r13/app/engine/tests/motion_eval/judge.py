"""L2 perceptual judging with a remote multimodal model.

The motion metrics can say whether motion happened at the right moment; they
cannot say whether it looks like a person.  This module asks a multimodal model
the only question that matters and keeps the answer auditable:

* **pairwise** - one image holds both arms (top row vs bottom row), each row is
  the same clip sampled at the same timestamps, and the model must pick the row
  that looks more like a real person.  Every pair is asked twice with the rows
  swapped, so a position bias cannot decide the winner.
* **rubric** - per-clip scores on the four dimensions the plan names.
* **sensitivity** - the judge is run on deliberately broken recordings (frozen
  frames, a cue in the middle of the reply).  A judge that cannot rank those
  below a live recording is not evidence, no matter what it says about us.

The frames are sampled by us, not by the provider: the avatar's gestures last
0.4-1.6 s, which a provider's default video sampling would drop entirely.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

from .package import ASSISTANT_SPEECH, EvalPackage, Window, load_package

log = logging.getLogger("motion_eval.judge")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-2.5-flash"
KEY_FILE = Path("/mnt/datadisk0/motion-eval/openrouter.key")

RUBRIC = {
    "lip_sync": "口型与说话是否对得上",
    "motion_follows_speech": "说话时头部/上身是否有随语音自然的微小动作，而不是做完一个动作就僵住",
    "listening_believable": "倾听时是否像在听对方说话（点头/眨眼/注视的时机是否自然）",
    "persona_fit": "是否符合人物设定：小幅度、不夸张、情绪与内容相称",
}

PAIRWISE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    # Scores rather than a preference: asked to *choose* a row, the model picked
    # "TOP" in both orders (first with the frozen clip on top, then with the real
    # clip on top), so its preference says nothing about the picture. Scoring
    # both rows inside one image keeps the comparison relative.
    "required": ["top_note", "bottom_note", "top_score", "bottom_score", "reason_zh"],
    "properties": {
        "top_note": {"type": "string"},
        "bottom_note": {"type": "string"},
        "top_score": {"type": "integer", "minimum": 0, "maximum": 4},
        "bottom_score": {"type": "integer", "minimum": 0, "maximum": 4},
        "reason_zh": {"type": "string"},
    },
}

RUBRIC_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [*RUBRIC, "reason_zh"],
    "properties": {
        **{name: {"type": "integer", "minimum": 0, "maximum": 4} for name in RUBRIC},
        "reason_zh": {"type": "string"},
    },
}

# Per-frame structured annotation: the model describes one arm at a time, and
# the motion statistic is computed here.  This avoids the row-position bias that
# made pairwise preference useless (every answer was "top", in both orders).
ANNOTATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["frames"],
    "properties": {
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["t", "head_x", "head_tilt", "mouth", "eyes", "expression"],
                "properties": {
                    "t": {"type": "number"},
                    "head_x": {"type": "string", "enum": ["left", "center", "right"]},
                    "head_tilt": {"type": "string", "enum": ["up", "level", "down"]},
                    "mouth": {"type": "string", "enum": ["closed", "open", "wide"]},
                    "eyes": {"type": "string", "enum": ["open", "closed", "squint"]},
                    "expression": {
                        "type": "string",
                        "enum": ["neutral", "smile", "sad", "surprise", "tense"],
                    },
                },
            },
        }
    },
}

ANNOTATE_PROMPT = """图里是同一个人在连续时间点上的画面，每一格左上角标注了相对时间，按时间从左到右排列（多行时先上后下）。
请逐格观察并标注，不要推测：每一格给出 head_x（头在画面里的水平位置：left/center/right）、head_tilt（up/level/down）、mouth（closed/open/wide）、eyes（open/closed/squint）、expression（neutral/smile/sad/surprise/tense）。
只输出 JSON：{"frames":[{"t":0.0,"head_x":"center","head_tilt":"level","mouth":"open","eyes":"open","expression":"neutral"}, ...]}，条目顺序与画面格子一致。"""

# One clip per call: with two rows in one image the model scores whatever is on
# top as better (a frozen row scored 4 against a real row scored 1, twice, in
# both orders - gpu2 2026-10-10).  A single-row question has no position to
# prefer, and the arms are compared from repeated measurements.
SINGLE_SCORE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["score", "note"],
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 4},
        "note": {"type": "string"},
    },
}

SINGLE_SCORE_PROMPT = """图里是同一个人在说话时的连续画面（每一格标了相对时间，按时间排列）。
请给这一段打 0-4 分，标准是"像不像真人在说话"：
4 = 很像：头部/上身有随语音的自然细小动作，表情自然，口型与说话相符；
2 = 一般：动作很少或生硬，但没有明显错误；
0 = 很差：完全僵住（每格几乎一模一样）、或面部/口型明显异常。
只输出 JSON：{"score":0,"note":"一句话理由"}。"""


@dataclass
class Judgement:
    ok: bool
    payload: dict
    raw: str = ""
    seconds: float = 0.0
    tokens: int = 0


def api_key(path: Path = KEY_FILE) -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        "no OpenRouter key: set OPENROUTER_API_KEY or write it to the key file"
    )


# --------------------------------------------------------------------- frames
def sample_windows(package: EvalPackage, kind: str = ASSISTANT_SPEECH) -> list[Window]:
    return package.by_kind(kind)


def _pick(package: EvalPackage, window: Window, count: int) -> list:
    span = max(1e-3, window.end - window.start)
    wanted = [window.start + span * (i + 0.5) / count for i in range(count)]
    frames = []
    for at in wanted:
        frame = min(package.frames, key=lambda item: abs(item.t - at))
        frames.append((round(at - window.start, 2), frame))
    return frames


def strip(
    package: EvalPackage,
    window: Window,
    *,
    count: int = 5,
    label: str = "",
    cell: tuple[int, int] | None = None,
) -> "object":
    """One horizontal strip of ``count`` frames covering ``window``."""
    from PIL import Image, ImageDraw

    picked = _pick(package, window, count)
    images = [Image.open(frame.path).convert("RGB") for _, frame in picked]
    width, height = cell or images[0].size
    sheet = Image.new("RGB", (width * len(images), height + 22), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for index, (offset, _) in enumerate(picked):
        sheet.paste(images[index].resize((width, height)), (index * width, 22))
        draw.text((index * width + 4, 4), f"{offset:+.1f}s", fill=(255, 255, 255))
    if label:
        draw.text((4, height + 4), label, fill=(255, 255, 255))
    return sheet


def pair_image(
    baseline: EvalPackage,
    candidate: EvalPackage,
    window_index: int = 0,
    *,
    count: int = 8,
    top: str = "baseline",
    tail_from: float = 1.6,
) -> tuple["object", str]:
    """Two labelled rows over the same clip and timestamps.

    ``top`` chooses which arm is drawn first; the pair is judged once in each
    order so a position bias cannot decide the winner.
    """
    from PIL import Image, ImageDraw

    windows_b = baseline.by_kind(ASSISTANT_SPEECH)
    windows_c = candidate.by_kind(ASSISTANT_SPEECH)
    if not windows_b or not windows_c:
        raise ValueError("both packages need at least one reply window")
    index = min(window_index, len(windows_b) - 1, len(windows_c) - 1)
    def tail(package: EvalPackage, window: Window) -> Window:
        # The opening gesture holds ~1.6 s; the question is what the body does
        # after it expires, so sample the tail of the reply closely.
        return Window(window.kind, min(window.start + tail_from, window.end - 0.4), window.end)

    window_a = tail(baseline, windows_b[index])
    window_c = tail(candidate, windows_c[index])
    first = strip(baseline, window_a, count=count) if top == "baseline" else strip(
        candidate, window_c, count=count
    )
    second = strip(candidate, window_c, count=count) if top == "baseline" else strip(
        baseline, window_a, count=count
    )
    width = max(first.width, second.width)
    layout = {
        "top_arm": top,
        "bottom_arm": "candidate" if top == "baseline" else "baseline",
    }
    height = first.height + second.height + 52
    sheet = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), "TOP", fill=(255, 220, 120))
    sheet.paste(first, (0, 26))
    draw.text((6, 26 + first.height + 4), "BOTTOM", fill=(120, 220, 255))
    sheet.paste(second, (0, 26 + first.height + 26))
    return sheet, layout


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _ask(
    *,
    model: str,
    key: str,
    prompt: str,
    image,
    schema: dict,
    # A verbose model adds a sentence of preamble and four fields; 300 tokens
    # truncated the JSON mid-object and every judgement came back unparsable.
    max_tokens: int = 900,
    timeout: float = 120.0,
) -> Judgement:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _data_url(image)}},
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "motion_judgement", "strict": True, "schema": schema},
        },
    }
    started = time.time()
    try:
        response = httpx.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        return Judgement(False, {"error": str(exc)}, seconds=round(time.time() - started, 1))
    content = (payload.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    usage = payload.get("usage") or {}
    parsed = extract_json(content)
    return Judgement(
        ok=bool(parsed) and "parse_error" not in parsed and "error" not in parsed,
        payload=parsed,
        raw=content[:2000],
        seconds=round(time.time() - started, 1),
        tokens=int(usage.get("total_tokens") or 0),
    )


def extract_json(content: str) -> dict:
    """Parse a JSON object out of a model reply.

    Some providers honour the JSON schema request and some wrap the object in a
    markdown fence or a sentence, so accept both without trusting either.
    """
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start >= 0:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:index + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return {"parse_error": (content or "")[:200]}


PAIRWISE_PROMPT = """你在评估一个数字人视频通话里的动作自然度。
图里是同一个人的两段画面拼接：上面一行标着 TOP，下面一行标着 BOTTOM，每行是同一次回复按相同时间间隔抽的帧（帧上标注了相对时间）。
两行唯一不同的是生成时使用的动作策略。请判断哪一行更像一个真人在说话：头部/上身有随说话的细小动作、表情自然、不是"做完一个动作就僵住"，也不夸张。
先分别描述两行各自看到什么（top_note / bottom_note），再分别给 0-4 分（top_score / bottom_score，4 = 非常像真人在说话，0 = 明显僵住或畸形）。
只输出 JSON：{"top_note":"...","bottom_note":"...","top_score":0,"bottom_score":0,"reason_zh":"一句话理由"}。"""

RUBRIC_PROMPT = """你在评估一个数字人视频通话里的动作自然度。
图里是同一次回复按时间抽帧的画面（帧上标注相对时间）。回复文本是：{text}
请按 0-4 分打分（0 完全不像，4 很像真人），只输出 JSON，字段为：
{dimensions}
另加一个 reason_zh 字段用一句话说明。"""


def judge_pair(
    baseline: EvalPackage,
    candidate: EvalPackage,
    *,
    model: str = DEFAULT_MODEL,
    key: str,
    count: int = 5,
    window_index: int = 0,
    swap_context: bool = False,
) -> dict:
    """Ask once in each row order; only a consistent answer counts as a win."""
    image_a, layout_a = pair_image(baseline, candidate, window_index, count=count, top="baseline")
    first = _ask(model=model, key=key, prompt=PAIRWISE_PROMPT, image=image_a, schema=PAIRWISE_SCHEMA)
    image_b, layout_b = pair_image(baseline, candidate, window_index, count=count, top="candidate")
    second = _ask(model=model, key=key, prompt=PAIRWISE_PROMPT, image=image_b, schema=PAIRWISE_SCHEMA)

    def arm(payload: dict, layout: dict) -> str:
        """Higher-scoring row wins; a 0-0 or equal score is a tie."""
        top = payload.get("top_score")
        bottom = payload.get("bottom_score")
        if not isinstance(top, int) or not isinstance(bottom, int):
            return "?"
        if top == bottom:
            return "tie"
        return layout["top_arm"] if top > bottom else layout["bottom_arm"]

    winner_first = arm(first.payload, layout_a)
    winner_second = arm(second.payload, layout_b)
    if winner_first == "?" or winner_second == "?":
        verdict = "unknown"
    elif winner_first == winner_second and winner_first != "tie":
        verdict = winner_first
    else:
        verdict = "tie"
    return {
        "verdict": verdict,
        "first": first.payload,
        "second": second.payload,
        "first_layout": layout_a,
        "second_layout": layout_b,
        "seconds": round(first.seconds + second.seconds, 1),
        "tokens": first.tokens + second.tokens,
        "model": model,
    }


def judge_rubric(
    package: EvalPackage,
    *,
    model: str = DEFAULT_MODEL,
    key: str,
    count: int = 5,
    window_index: int = 0,
) -> dict:
    windows = package.by_kind(ASSISTANT_SPEECH)
    if not windows:
        return {"ok": False, "error": "no reply window"}
    index = min(window_index, len(windows) - 1)
    window = windows[index]
    text = ""
    for turn in package.turns:
        if abs(turn.speak_start - window.start) < 0.2:
            text = turn.text
            break
    image = strip(package, window, count=count, label=package.arm)
    prompt = RUBRIC_PROMPT.format(
        text=text or "（无文本）",
        dimensions="\n".join(f'"{name}": {doc}' for name, doc in RUBRIC.items()),
    )
    result = _ask(model=model, key=key, prompt=prompt, image=image, schema=RUBRIC_SCHEMA)
    return {
        "ok": result.ok,
        "payload": result.payload,
        "seconds": result.seconds,
        "tokens": result.tokens,
        "model": model,
        "window": [window.start, window.end],
    }


def wilson_interval(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    phat = wins / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = (
        z
        * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5)
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def annotate(
    package: EvalPackage,
    *,
    model: str = DEFAULT_MODEL,
    key: str,
    count: int = 8,
    window_index: int = 0,
    tail_from: float = 1.6,
) -> dict:
    """Annotate the tail of one reply frame by frame."""
    windows = package.by_kind(ASSISTANT_SPEECH)
    if not windows:
        return {"ok": False, "error": "no reply window"}
    index = min(window_index, len(windows) - 1)
    window = windows[index]
    window = Window(window.kind, min(window.start + tail_from, window.end - 0.4), window.end)
    image = strip(package, window, count=count, label=package.arm)
    result = _ask(
        model=model,
        key=key,
        prompt=ANNOTATE_PROMPT,
        image=image,
        schema=ANNOTATE_SCHEMA,
        max_tokens=1200,
    )
    frames = (result.payload or {}).get("frames") or []
    return {
        "ok": result.ok and bool(frames),
        "arm": package.arm,
        "window": [round(window.start, 3), round(window.end, 3)],
        "frames": frames,
        "motion": head_motion(frames),
        "tokens": result.tokens,
        "seconds": result.seconds,
        "raw": result.raw,
    }


_AXIS = {"head_x": {"left": -1, "center": 0, "right": 1},
         "head_tilt": {"up": 1, "level": 0, "down": -1}}


def head_motion(frames: Sequence[dict]) -> dict:
    """How much the head actually moved across the annotated frames.

    ``change_ratio`` is the share of consecutive frame pairs whose head
    position or tilt differs - the direct answer to "did the body keep moving
    while the mouth was talking".
    """
    clean = [frame for frame in frames if isinstance(frame, dict)]
    if len(clean) < 2:
        return {"frames": len(clean), "change_ratio": 0.0, "axis_moves": 0}
    changes = 0
    axis_moves = 0
    expression_changes = 0
    for left, right in zip(clean, clean[1:]):
        moved = False
        for axis, scale in _AXIS.items():
            a, b = scale.get(left.get(axis), 0), scale.get(right.get(axis), 0)
            if a != b:
                moved = True
                axis_moves += abs(b - a)
        changes += int(moved)
        expression_changes += int(left.get("expression") != right.get("expression"))
    return {
        "frames": len(clean),
        "change_ratio": round(changes / (len(clean) - 1), 3),
        "axis_moves": axis_moves,
        "expression_changes": expression_changes,
    }


def run_annotation(
    package_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    key: str | None = None,
    windows: Iterable[int] = (0, 1, 2),
    count: int = 8,
) -> dict:
    package = load_package(package_dir)
    api = key or api_key()
    results = [
        annotate(package, model=model, key=api, count=count, window_index=index)
        for index in windows
        if index < len(package.by_kind(ASSISTANT_SPEECH))
    ]
    ok = [item for item in results if item.get("ok")]
    ratios = [item["motion"]["change_ratio"] for item in ok]
    return {
        "arm": package.arm,
        "windows": len(results),
        "annotated": len(ok),
        "change_ratio_mean": round(sum(ratios) / len(ratios), 3) if ratios else None,
        "change_ratio_values": ratios,
        "results": results,
        "model": model,
    }


def score_window(
    package: EvalPackage,
    *,
    model: str,
    key: str,
    window_index: int = 0,
    count: int = 8,
    tail_from: float = 1.6,
    repeats: int = 2,
) -> dict:
    """Score one reply clip by itself, ``repeats`` times."""
    windows = [w for w in package.by_kind(ASSISTANT_SPEECH)]
    if not windows:
        return {"ok": False, "error": "no reply window"}
    index = min(window_index, len(windows) - 1)
    window = windows[index]
    window = Window(window.kind, min(window.start + tail_from, window.end - 0.4), window.end)
    image = strip(package, window, count=count, label=package.arm)
    scores = []
    notes = []
    for _ in range(max(1, repeats)):
        result = _ask(
            model=model,
            key=key,
            prompt=SINGLE_SCORE_PROMPT,
            image=image,
            schema=SINGLE_SCORE_SCHEMA,
            max_tokens=400,
        )
        score = (result.payload or {}).get("score")
        if isinstance(score, int):
            scores.append(score)
        notes.append(str((result.payload or {}).get("note") or result.raw)[:120])
    return {
        "ok": bool(scores),
        "arm": package.arm,
        "window": [round(window.start, 3), round(window.end, 3)],
        "scores": scores,
        "mean": round(sum(scores) / len(scores), 3) if scores else None,
        "notes": notes,
    }


def run_score(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    key: str | None = None,
    windows: Iterable[int] = (0, 1),
    repeats: int = 2,
    tmp: str | Path = "/tmp/motion-eval-judge",
) -> dict:
    """Compare two arms by single-clip scores, with a frozen control."""
    api = key or api_key()
    baseline = load_package(baseline_dir)
    candidate = load_package(candidate_dir)
    paired = []
    for index in windows:
        if index >= min(len(baseline.by_kind(ASSISTANT_SPEECH)), len(candidate.by_kind(ASSISTANT_SPEECH))):
            continue
        base = score_window(baseline, model=model, key=api, window_index=index, repeats=repeats)
        cand = score_window(candidate, model=model, key=api, window_index=index, repeats=repeats)
        verdict = (
            "candidate"
            if (cand["mean"] or 0) > (base["mean"] or 0)
            else ("baseline" if (cand["mean"] or 0) < (base["mean"] or 0) else "tie")
        )
        paired.append(
            {
                "window_index": index,
                "baseline_mean": base["mean"],
                "candidate_mean": cand["mean"],
                "baseline_scores": base["scores"],
                "candidate_scores": cand["scores"],
                "verdict": verdict,
                "baseline_notes": base["notes"],
                "candidate_notes": cand["notes"],
            }
        )
    wins = sum(1 for item in paired if item["verdict"] == "candidate")
    losses = sum(1 for item in paired if item["verdict"] == "baseline")
    resolved = wins + losses
    not_worse = (resolved - losses) / resolved if resolved else 0.0

    frozen_dir = freeze_variant(candidate_dir, Path(tmp) / "frozen")
    frozen = load_package(frozen_dir)
    frozen_scores = score_window(frozen, model=model, key=api, window_index=0, repeats=repeats)
    real_scores = score_window(candidate, model=model, key=api, window_index=0, repeats=repeats)
    beats_frozen = 1.0 if (real_scores["mean"] or 0) > (frozen_scores["mean"] or 0) else 0.0
    return {
        "not_worse_than_baseline": round(not_worse, 4),
        "beats_frozen": beats_frozen,
        "paired": paired,
        "frozen_control": {
            "frozen_mean": frozen_scores["mean"],
            "real_mean": real_scores["mean"],
            "frozen_scores": frozen_scores["scores"],
            "real_scores": real_scores["scores"],
            "passed": beats_frozen == 1.0,
        },
        "model": model,
    }


def pairwise_summary(decisions: Sequence[dict]) -> dict:
    counted = [item for item in decisions if item["verdict"] in ("candidate", "baseline")]
    wins = sum(1 for item in counted if item["verdict"] == "candidate")
    rate = wins / len(counted) if counted else 0.0
    low, high = wilson_interval(wins, len(counted))
    return {
        "pairs": len(decisions),
        "decided": len(counted),
        "ties": sum(1 for item in decisions if item["verdict"] == "tie"),
        "unknown": sum(1 for item in decisions if item["verdict"] == "unknown"),
        "wins": wins,
        "pairwise_win_rate": round(rate, 4),
        "ci95_low": round(low, 4),
        "ci95_high": round(high, 4),
        "ci_low_above_half": low > 0.5,
        "tokens": sum(int(item.get("tokens") or 0) for item in decisions),
        "seconds": round(sum(float(item.get("seconds") or 0) for item in decisions), 1),
    }


def run_pairwise(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    key: str | None = None,
    windows: Iterable[int] = (0, 1, 2),
    count: int = 5,
) -> dict:
    baseline = load_package(baseline_dir)
    candidate = load_package(candidate_dir)
    api = key or api_key()
    decisions = []
    for index in windows:
        if index >= min(len(baseline.by_kind(ASSISTANT_SPEECH)), len(candidate.by_kind(ASSISTANT_SPEECH))):
            continue
        decision = judge_pair(baseline, candidate, model=model, key=api, count=count, window_index=index)
        decision["window_index"] = index
        decisions.append(decision)
        log.info("pair %d -> %s", index, decision["verdict"])
    summary = pairwise_summary(decisions)
    return {"summary": summary, "decisions": decisions, "model": model}


def run_gate(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    key: str | None = None,
    windows: Iterable[int] = (0, 1, 2),
    tmp: str | Path = "/tmp/motion-eval-judge",
) -> dict:
    """The two judgements this layer can actually make.

    A frame strip cannot resolve a ~50% difference in head micro-motion: the
    model answers a preference question by row position (measured 2026-10-10:
    both orders said "TOP"), and its per-frame head estimates are constant.  What
    it does resolve reliably is gross damage - a frozen reply, a statue - so the
    gate is "the candidate is never judged worse than the baseline" plus "the
    candidate beats a frozen copy of itself".
    """
    api = key or api_key()
    baseline = load_package(baseline_dir)
    candidate = load_package(candidate_dir)
    decisions = []
    for index in windows:
        if index >= min(
            len(baseline.by_kind(ASSISTANT_SPEECH)), len(candidate.by_kind(ASSISTANT_SPEECH))
        ):
            continue
        decision = judge_pair(
            baseline, candidate, model=model, key=api, window_index=index
        )
        decision["window_index"] = index
        decisions.append(decision)
    summary = pairwise_summary(decisions)
    losses = sum(1 for item in decisions if item["verdict"] == "baseline")
    resolved = sum(1 for item in decisions if item["verdict"] != "unknown")
    not_worse = (resolved - losses) / resolved if resolved else 0.0

    frozen = run_sensitivity(
        candidate_dir, model=model, key=api, tmp=tmp
    )
    return {
        "not_worse_than_baseline": round(not_worse, 4),
        "beats_frozen": 1.0 if frozen.get("passed") else 0.0,
        "baseline_pairwise": summary,
        "frozen_control": frozen,
        "model": model,
    }


def run_rubric(package_dir: str | Path, *, model: str = DEFAULT_MODEL, key: str | None = None) -> dict:
    package = load_package(package_dir)
    api = key or api_key()
    windows = package.by_kind(ASSISTANT_SPEECH)
    results = [
        judge_rubric(package, model=model, key=api, window_index=index)
        for index in range(min(2, len(windows)))
    ]
    scores = {
        name: [item["payload"][name] for item in results if item.get("ok") and name in item["payload"]]
        for name in RUBRIC
    }
    return {
        "arm": package.arm,
        "mean": {name: (sum(values) / len(values) if values else None) for name, values in scores.items()},
        "results": results,
        "model": model,
    }


def run_sensitivity(
    source: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    key: str | None = None,
    tmp: str | Path = "/tmp/motion-eval-judge",
) -> dict:
    """The judge must rank a deliberate freeze below the real recording.

    Synthetic packages are noise, and the judge is right to refuse them; the
    control has to be a real recording with one reply's frames frozen.
    """
    api = key or api_key()
    root = Path(tmp)
    frozen_dir = freeze_variant(source, root / "frozen")
    real = load_package(source)
    frozen = load_package(frozen_dir)
    decision = judge_pair(frozen, real, model=model, key=api, count=5, window_index=0)
    return {
        "expect_candidate": "real (未冻结)",
        "source": str(source),
        "verdict": decision["verdict"],
        "passed": decision["verdict"] == "candidate",
        "detail": decision,
    }


def freeze_variant(source: str | Path, destination: str | Path) -> Path:
    """Copy a package with every frame of the first reply frozen to one image."""
    import shutil

    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    package = load_package(destination)
    windows = package.by_kind(ASSISTANT_SPEECH)
    if not windows:
        raise ValueError("package has no reply window to freeze")
    window = windows[0]
    inside = [frame for frame in package.frames if window.start <= frame.t < window.end]
    if not inside:
        raise ValueError("no frames inside the reply window")
    frozen = inside[0].path.read_bytes()
    for frame in inside:
        frame.path.write_bytes(frozen)
    return destination


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("pairwise", "rubric", "sensitivity", "annotate", "gate"),
        default="pairwise",
    )
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--package")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="/mnt/datadisk0/motion-eval/judge")
    parser.add_argument("--tmp", default="/tmp/motion-eval-judge")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "pairwise":
        result = run_pairwise(args.baseline, args.candidate, model=args.model)
        path = out / "pairwise.json"
    elif args.mode == "gate":
        result = run_score(
            args.baseline, args.candidate, model=args.model, tmp=args.tmp
        )
        path = out / "gate.json"
    elif args.mode == "annotate":
        result = run_annotation(args.package or args.candidate, model=args.model)
        path = out / f"annotate-{Path(args.package or args.candidate).name}.json"
    elif args.mode == "rubric":
        result = run_rubric(args.package, model=args.model)
        path = out / "rubric.json"
    else:
        result = run_sensitivity(args.package, model=args.model, tmp=args.tmp)
        path = out / "sensitivity.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.mode == "pairwise":
        shown = result["summary"]
    elif args.mode == "gate":
        shown = {
            "not_worse_than_baseline": result["not_worse_than_baseline"],
            "beats_frozen": result["beats_frozen"],
            "paired": [
                {k: v for k, v in item.items() if k.endswith("_mean") or k == "verdict"}
                for item in result["paired"]
            ],
            "frozen_control": {
                k: v for k, v in result["frozen_control"].items() if k != "notes"
            },
        }
    elif args.mode == "annotate":
        shown = {k: v for k, v in result.items() if k != "results"}
    else:
        shown = result
    print(json.dumps(shown, ensure_ascii=False, indent=2))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
