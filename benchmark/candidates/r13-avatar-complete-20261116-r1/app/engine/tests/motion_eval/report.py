"""Render evaluation results as Markdown and compare two arms."""
from __future__ import annotations

from typing import Iterable

from .kpi import COMPARISONS, Kpi, evaluate_kpis, summarize


def render_markdown(
    metrics: dict,
    *,
    kpis: Iterable[Kpi] | None = None,
    baseline_metrics: dict | None = None,
    judge: dict | None = None,
    title: str | None = None,
) -> str:
    results = evaluate_kpis(
        metrics, baseline_metrics=baseline_metrics, judge=judge, kpis=kpis
    )
    summary = summarize(results)
    lines: list[str] = []
    lines.append(f"# {title or ('动作评估 ' + str(metrics.get('arm')))}")
    lines.append("")
    lines.append(
        f"场景 `{metrics.get('scenario')}`，时长 {metrics.get('duration_sec')} s，"
        f"帧数 {metrics.get('frames')}，动作臂 `{metrics.get('arm')}`。"
    )
    lines.append("")
    lines.append("## KPI")
    lines.append("")
    lines.append("| 指标 | 目标 | 实测 | 结论 |")
    lines.append("| --- | --- | --- | --- |")
    for name, item in results.items():
        verdict = "通过" if item["ok"] else ("未测" if item["ok"] is None else "未达标")
        value = "—" if item["value"] is None else f"{item['value']}"
        lines.append(
            f"| `{name}` | {item['op']} {item['target']} | {value} | {verdict} |"
        )
    lines.append("")
    lines.append(
        f"通过 {summary['passed']}/{summary['total']}；"
        f"未达标 {len(summary['failed'])} 项；未测 {len(summary['unmeasured'])} 项。"
    )
    motion = metrics.get("motion") or {}
    if motion:
        lines.append("")
        lines.append("## 运动量（逐帧 mean abs diff）")
        lines.append("")
        lines.append("| 区间 | p50 | p90 | mean | 冻结比例 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name in ("all", "idle", "user_speech", "assistant_speech"):
            stats = motion.get(name) or {}
            if not stats.get("samples"):
                continue
            lines.append(
                f"| {name} | {stats['p50']} | {stats['p90']} | {stats['mean']} | "
                f"{stats['frozen_ratio']} |"
            )
    cues = metrics.get("cues") or {}
    if cues:
        lines.append("")
        lines.append("## 动作落点")
        lines.append("")
        lines.append("| 来源 | 次数 | 用户说话中 | 主播回复中 | 空闲 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for source, item in cues.items():
            if not item.get("count"):
                continue
            lines.append(
                f"| {source} | {item['count']} | {item['in_user_speech']} | "
                f"{item['in_reply']} | {item['in_idle']} |"
            )
    if baseline_metrics is not None:
        lines.append("")
        lines.append("## 与基线对比")
        lines.append("")
        lines.append("| 指标 | 基线 | 本臂 | 变化 |")
        lines.append("| --- | --- | --- | --- |")
        base_samples = baseline_metrics.get("samples") or {}
        for name in sorted(set(COMPARISONS) | set(metrics.get("samples") or {})):
            base = base_samples.get(name)
            cand = (metrics.get("samples") or {}).get(name)
            if base is None or cand is None:
                continue
            change = (cand - base) / base if base else 0.0
            lines.append(f"| {name} | {base} | {cand} | {change:+.1%} |")
        for label, key in (
            ("倾听动作落在用户说话中", "cues.listen.in_user_ratio"),
            ("静止姿态运动量 p50", "motion.rest.p50"),
            ("说话运动量 p50", "motion.assistant_speech.p50"),
            ("说话后段运动量 p50", "speak_tail.p50"),
        ):
            base = _dig(baseline_metrics, key)
            cand = _dig(metrics, key)
            if base is None or cand is None:
                continue
            lines.append(f"| {label} | {base} | {cand} | — |")
    if judge:
        lines.append("")
        lines.append("## 本地裁判")
        lines.append("")
        for name, value in judge.items():
            lines.append(f"- `{name}`: {value}")
    if metrics.get("notes"):
        lines.append("")
        lines.append("## 备注")
        lines.append("")
        for note in metrics["notes"]:
            lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def _dig(payload: dict, path: str):
    current: object = payload
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current
