"""Acceptance thresholds for the motion-naturalness work.

Every threshold here is copied from the plan this work implements, so a change
either clears them or the target was explicitly renegotiated.  ``source`` says
which layer produces the value: ``metrics`` comes from one package,
``compare`` needs a baseline package, ``judge`` needs the local VLM judge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Kpi:
    name: str
    op: str
    target: float
    source: str
    doc: str


KPI: tuple[Kpi, ...] = (
    Kpi(
        "valid",
        "==",
        1.0,
        "metrics",
        "录制有效性：脚本按计划执行、时间线没有塌缩（否则其余指标无意义）",
    ),
    Kpi(
        "cues.listen.in_user_ratio",
        "<=",
        0.10,
        "metrics",
        "倾听动作落在用户说话区间的比例",
    ),
    Kpi(
        "cues.listen.in_reply_ratio",
        "<=",
        0.05,
        "metrics",
        "倾听动作落在主播自己回复里的比例",
    ),
    Kpi(
        "pause_response.hit_ratio",
        ">=",
        0.70,
        "metrics",
        "用户停顿后 0.2-0.8 s 内出现倾听反应的比例",
    ),
    Kpi("duplicates.repeated_index", "==", 0.0, "metrics", "重复 AVF1 序号"),
    Kpi("duplicates.repeated_content", "==", 0.0, "metrics", "逐像素重复帧"),
    Kpi("motion.all.frozen_ratio", "<=", 0.01, "metrics", "冻结帧比例"),
    Kpi("pose.speak_pose_ratio", ">=", 0.80, "metrics", "回复可听时间内处于说话姿态的比例"),
    Kpi(
        "speak_tail_ratio",
        ">=",
        0.90,
        "metrics",
        "回复后段（开场手势已过）运动量 / 静止倾听姿态运动量：护栏，说话不得比静止更僵",
    ),
    Kpi(
        "speak_tail_lift",
        ">=",
        1.30,
        "compare",
        "回复后段运动量相对基线臂的提升（跨臂，避开同臂内像素噪声地板）",
    ),
    Kpi(
        "head.speaking.drift_monotonicity",
        "<=",
        0.35,
        "metrics",
        "说话时头位与时间的相关性：越接近 1 越像单向滑动，真人是回摆",
    ),
    Kpi("gestures.gestures_per_turn", ">=", 1.00, "metrics", "每回合动作数"),
    Kpi("samples.stage_elapsed_rel", "<=", 0.05, "compare", "stage_elapsed p50 相对回归"),
    Kpi(
        "samples.stage_elapsed_p95_rel",
        "<=",
        1.05,
        "compare",
        "单块生成时间 p95 相对回归：卡顿护栏（绝对值取决于 worker 与场景，只看相对）",
    ),
)

COMPARISONS = {
    "stage_elapsed": "<=",
    "early_step0": "<=",
    "wan_step": "<=",
}


def _dig(payload: Any, path: str) -> Any:
    current = payload
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _ok(value: float, op: str, target: float) -> bool:
    if op == "<=":
        return value <= target
    if op == ">=":
        return value >= target
    if op == "==":
        return value == target
    raise ValueError(f"unknown operator {op}")


def compare_samples(
    candidate: dict, baseline: dict, names: Iterable[str] = COMPARISONS
) -> dict:
    """Relative change of latency samples against a baseline package."""
    out: dict = {}
    for name in names:
        base = baseline.get(name)
        cand = candidate.get(name)
        if not base or cand is None:
            continue
        out[f"{name}_rel"] = round((cand - base) / base, 4)
    return out


def compare_percentiles(candidate: dict, baseline: dict) -> dict:
    """Percentile guardrails compared against the baseline arm."""
    out: dict = {}
    # ``stage_elapsed`` is already covered by compare_samples; keep the names
    # distinct so one cannot overwrite the other.
    for name in ("stage_elapsed_p95",):
        base = baseline.get(name)
        cand = candidate.get(name)
        if not base or cand is None:
            continue
        out[f"{name}_rel"] = round(cand / base, 4)
    return out


def compare_motion(candidate: dict, baseline: dict) -> dict:
    """Cross-arm motion comparisons that a single recording cannot express."""
    out: dict = {}
    for name, path in (
        ("speak_tail", "speak_tail.p50"),
        ("rest", "motion.rest.p50"),
        ("assistant_speech", "motion.assistant_speech.p50"),
    ):
        base = _dig(baseline, path)
        cand = _dig(candidate, path)
        if not base or cand is None:
            continue
        out[f"{name}_lift"] = round(cand / base, 3)
    return out


def evaluate_kpis(
    metrics: dict,
    *,
    baseline_metrics: dict | None = None,
    judge: dict | None = None,
    kpis: Iterable[Kpi] | None = None,
) -> dict:
    """Resolve every KPI to a value and a pass/fail verdict.

    Missing evidence is reported as ``ok: None`` rather than silently passing:
    an unmeasured requirement is not a satisfied one.
    """
    kpis = KPI if kpis is None else kpis
    flat: dict = dict(metrics)
    if baseline_metrics is not None:
        flat["samples"] = {
            **{k: v for k, v in (metrics.get("samples") or {}).items()},
            **compare_samples(metrics.get("samples") or {}, baseline_metrics.get("samples") or {}),
            **compare_percentiles(
                metrics.get("samples") or {}, baseline_metrics.get("samples") or {}
            ),
        }
        flat.update(compare_motion(metrics, baseline_metrics))
    if judge is not None:
        flat["judge"] = judge
    results: dict = {}
    for kpi in kpis:
        value = _dig(flat, kpi.name)
        if value is None:
            results[kpi.name] = {
                "value": None,
                "op": kpi.op,
                "target": kpi.target,
                "ok": None,
                "source": kpi.source,
                "doc": kpi.doc,
            }
            continue
        results[kpi.name] = {
            "value": value,
            "op": kpi.op,
            "target": kpi.target,
            "ok": _ok(float(value), kpi.op, kpi.target),
            "source": kpi.source,
            "doc": kpi.doc,
        }
    return results


def summarize(results: dict) -> dict:
    passed = sum(1 for item in results.values() if item["ok"] is True)
    failed = [name for name, item in results.items() if item["ok"] is False]
    unknown = [name for name, item in results.items() if item["ok"] is None]
    return {
        "passed": passed,
        "failed": failed,
        "unmeasured": unknown,
        "total": len(results),
        "complete": not failed and not unknown,
    }
