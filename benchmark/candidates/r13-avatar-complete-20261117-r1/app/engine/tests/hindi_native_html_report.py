"""Render a standalone Chinese HTML summary of one Hindi benchmark run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


def percent(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator * 100:.1f}%" if denominator else "—"


def milliseconds(value: float | None) -> str:
    return f"{value:,.0f} ms" if value is not None else "—"


def score_percent(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "—"


def metric_row(title: str, metric: dict, *, count: bool = False) -> str:
    total = f"{metric.get('total', 0):,}" if count and metric.get("total") is not None else "—"
    display = (lambda value: f"{value:,.1f}" if value is not None else "—") if count else milliseconds
    return ("<tr><th>" + escape(title) + "</th><td>" + display(metric.get("p50"))
            + "</td><td>" + display(metric.get("p95")) + "</td><td>"
            + f"{metric['measured_turns']:,}/{metric['measured_turns'] + metric['missing_turns']:,}"
            + "</td><td>" + total + "</td></tr>")


def source_summary(results: list[dict], source: str) -> tuple[int, int]:
    cases: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        if result["source"] == source:
            cases[result["case_id"]].append(result)
    completed = sum(all(turn["status"] == "success" for turn in turns)
                    for turns in cases.values())
    return len(cases), completed


def render(report: dict, asr: dict, environment: dict, state: dict) -> str:
    results = report["results"]
    legacy_total, legacy_complete = source_summary(results, "legacy")
    snorbyte_total, snorbyte_complete = source_summary(results, "snorbyte")
    totals = Counter(result["status"] for result in results)
    video_missing = sum(result.get("failure_reason") == "no_reply_video" for result in results)
    rows = []
    cases: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        cases[result["case_id"]].append(result)
    for case_id, turns in cases.items():
        statuses = Counter(turn["status"] for turn in turns)
        successful = [turn for turn in turns if turn["status"] == "success"]
        audio = [turn["measurements"]["end_of_speech_to_first_audio_ms"] for turn in successful
                 if isinstance(turn.get("measurements", {}).get("end_of_speech_to_first_audio_ms"), (int, float))]
        video = [turn["measurements"]["first_video_ms"] for turn in successful
                 if isinstance(turn.get("measurements", {}).get("first_video_ms"), (int, float))]
        complete = len(successful) == len(turns)
        rows.append(
            f'<tr data-result="{"pass" if complete else "fail"}"><td>{escape(case_id)}</td>'
            f'<td>{"既有语料" if turns[0]["source"] == "legacy" else "Snorbyte"}</td>'
            f'<td><span class="pill {"pass" if complete else "fail"}">{"通过" if complete else "失败"}</span></td>'
            f'<td>{len(successful)}/{len(turns)}</td><td>{statuses["product_failure"]}</td>'
            f'<td>{statuses["skipped_after_prior_failure"]}</td>'
            f'<td>{milliseconds(statistics.median(audio) if audio else None)}</td>'
            f'<td>{milliseconds(statistics.median(video) if video else None)}</td></tr>'
        )

    metric_names = [
        ("首音 TTFA：句尾到浏览器可听回复", "end_of_speech_to_first_audio_ms", False),
        ("首回复视频 TTFV：句尾到显示帧", "first_video_ms", False),
        ("输入开始到首音", "first_audio_ms", False),
        ("音频补偿事件", "audio_stalls", True),
        ("视频帧间隔 >150 ms", "video_stalls", True),
        ("重复 AVF1 源帧", "duplicate_avf1_frames", True),
    ]
    metric_rows = "\n".join(metric_row(title, report["metrics"][name], count=count)
                            for title, name, count in metric_names)
    run = state["runs"][0]
    started = datetime.fromisoformat(run["started_at"]).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    finished = datetime.fromisoformat(run["finished_at"]).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    hard_gate = ("观测到的有效帧没有重复" if report["hard_gate_passed"] is True
                 else "检测到重复或证据不足")
    continuity = report.get("display_continuity") or {}
    av_sync = report.get("av_sync") or {}
    content_motion = report.get("content_motion") or {}
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>印地语语音基准 · gpu1 第一遍</title>
<style>
:root{{font:16px/1.55 system-ui,-apple-system,sans-serif;color:#e8edf8;background:#101722}}
*{{box-sizing:border-box}}body{{margin:0}}main{{max-width:1180px;margin:auto;padding:30px 20px 60px}}
h1{{font-size:2rem;margin:.2em 0}}h2{{font-size:1.25rem;margin:1.8em 0 .7em}}p{{color:#b9c5d9}}
.eyebrow{{color:#8fc6ff;text-transform:uppercase;letter-spacing:.12em;font-size:.75rem;font-weight:700}}
.banner{{background:#192539;border:1px solid #344966;border-radius:16px;padding:20px 24px;margin:22px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}
.card{{background:#1b2636;border:1px solid #35465d;border-radius:12px;padding:16px}}
.card strong{{display:block;font-size:1.7rem;line-height:1.2;color:#fff}}.card small{{color:#abbcd4}}
.bar{{height:10px;background:#344154;border-radius:8px;overflow:hidden;margin:12px 0 6px}}
.bar span{{display:block;height:100%;background:#66cfad}}.bar.warn span{{background:#f5b762}}
table{{width:100%;border-collapse:collapse;background:#192434;border-radius:12px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #314157;text-align:left;vertical-align:top}}
thead th{{color:#a9c4eb;background:#202e41;font-size:.86rem}}tbody tr:last-child td{{border-bottom:0}}
.table-wrap{{overflow:auto;border-radius:12px}}.table-wrap table{{min-width:850px}}
.pill{{padding:2px 8px;border-radius:99px;font-size:.77rem;font-weight:700}}
.pill.pass{{background:#214b41;color:#94e4c8}}.pill.fail{{background:#59413b;color:#ffd0ad}}
button,input{{font:inherit}}input{{background:#132033;border:1px solid #4a607d;border-radius:8px;color:white;padding:9px 12px;min-width:260px}}
button{{background:#283b55;border:1px solid #4a607d;border-radius:8px;color:white;padding:9px 12px;cursor:pointer}}
.controls{{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}}code{{color:#b6d8ff;word-break:break-all}}
ul{{color:#b9c5d9}}a{{color:#8fc6ff}}
</style>
<main>
<div class="eyebrow">Hindi Native WebRTC Benchmark · gpu1</div>
<h1>印地语语音基准测试报告</h1>
<p>第一遍 · {escape(started)} 至 {escape(finished)}（北京时间）· 执行 {escape(report['status'])} · 质量验收 {escape(report.get('acceptance_status', 'incomplete'))} · 只采用本遍数据</p>
<div class="banner"><strong>执行完整 ≠ 质量达标。</strong><p>290 段来源录音均执行到完成或有效失败。Snorbyte 自动轮次未经人工复核；本次只跑一遍，时延与通过率是初始观测值，尚未锁定跨版本数值门槛。</p></div>
<div class="grid">
<div class="card"><small>来源用例完整通过</small><strong>{report['successful_cases']}/{report['expected_cases']}</strong><small>{percent(report['successful_cases'],report['expected_cases'])}</small></div>
<div class="card"><small>成功输入轮次</small><strong>{report['successful_turns']}/{report['expected_turns']}</strong><small>{percent(report['successful_turns'],report['expected_turns'])}；失败 {report['failed_turns']}，早停后跳过 {report['skipped_turns']}</small></div>
<div class="card"><small>首音 TTFA P50 / P95</small><strong>{milliseconds(report['metrics']['end_of_speech_to_first_audio_ms']['p50'])}</strong><small>P95 {milliseconds(report['metrics']['end_of_speech_to_first_audio_ms']['p95'])}；n={report['metrics']['end_of_speech_to_first_audio_ms']['measured_turns']}</small></div>
<div class="card"><small>首回复视频 P50 / P95</small><strong>{milliseconds(report['metrics']['first_video_ms']['p50'])}</strong><small>P95 {milliseconds(report['metrics']['first_video_ms']['p95'])}；n={report['metrics']['first_video_ms']['measured_turns']}</small></div>
</div>
<h2>来源完成率</h2><div class="grid">
<div class="card"><strong>{legacy_complete}/{legacy_total}</strong><small>既有 190 条单轮录音 · {percent(legacy_complete,legacy_total)}</small><div class="bar"><span style="width:{percent(legacy_complete,legacy_total)}"></span></div></div>
<div class="card"><strong>{snorbyte_complete}/{snorbyte_total}</strong><small>Snorbyte 100 段多轮对话 · {percent(snorbyte_complete,snorbyte_total)}</small><div class="bar warn"><span style="width:{percent(snorbyte_complete,snorbyte_total)}"></span></div></div>
</div>
<h2>时延与连续性</h2><div class="table-wrap"><table><thead><tr><th>指标</th><th>P50</th><th>P95</th><th>有效轮次 / 885</th><th>事件总数</th></tr></thead><tbody>{metric_rows}</tbody></table></div>
<p>时延分位数只统计有有效测量的成功轮次。音频“补偿事件”来自浏览器 WebRTC <code>concealmentEvents</code>，不等同于人工听到的断续。视频帧间隔阈值为 150 ms。</p>
<div class="banner"><strong>全会话显示连续性：{escape(continuity.get('status', 'not_verified'))}</strong><p>从首个有效 AVF1 显示帧起，所有相邻浏览器显示帧须严格 ≤100 ms；有效会话 {continuity.get('verified_sessions', 0)}/{continuity.get('expected_sessions', report['expected_cases'])}，最大间隔 {milliseconds(continuity.get('max_gap_ms'))}，超限 {continuity.get('gaps_over_100_ms', 0)}，回调漏采帧 {continuity.get('missed_callback_frames', 0)}。旧版 150 ms 指标只覆盖部分回复生成窗口，不能代替此项。</p></div>
<div class="banner"><strong>音画同步：{escape(av_sync.get('status', 'not_verified'))}</strong><p>门槛：P95 音频领先 ≤45 ms、画面领先 ≤125 ms；任意一次音频领先 ≤90 ms、画面领先 ≤185 ms。当前首音与首视频的间隔不是同一内容的同步误差；缺少浏览器端可共同对齐的音频和画面源时间戳时，保持未验证。</p><p>画面静止抽样：{content_motion.get('identical_pairs', 0)}/{content_motion.get('sampled_pairs', 0)} 对非水印区域采样像素完全相同；这只定位静止候选，不等同于口型同步。</p></div>
<h2>识别与失败</h2><div class="grid">
<div class="card"><small>既有语料非空 ASR</small><strong>{asr['coverage']['nonempty_asr_cases']}/190</strong><small>{percent(asr['coverage']['nonempty_asr_cases'],190)}；单条 ASR final 且闭环 {asr['coverage']['single_completed_turn_cases']}/190</small></div>
<div class="card"><small>平均 CER / OIWER</small><strong>{score_percent(asr['scores']['cer_mean'])} / {score_percent(asr['scores']['oiwer_mean'])}</strong><small>仅已评分样本；OIWER n={asr['scores']['oiwer_scored_cases']}。Snorbyte 未审轮次不计 ASR 金标准。</small></div>
<div class="card"><small>产品失败轮次</small><strong>{totals['product_failure']}</strong><small>其中无对应回复视频 {video_missing}；前序失败后跳过 {totals['skipped_after_prior_failure']}</small></div>
<div class="card"><small>视频证据覆盖</small><strong>{report['metrics']['first_video_ms']['measured_turns']}/{report['expected_turns']}</strong><small>{totals['partial_evidence']} 轮部分证据，主要来自多轮会话早停后未保存完整浏览器帧时间线。</small></div>
</div>
<div class="banner"><strong>AVF1 源帧唯一性</strong><p>{hard_gate}：在 {report['metrics']['duplicate_avf1_frames']['measured_turns']} 个有数值的轮次中，重复源帧总数 {report['metrics']['duplicate_avf1_frames']['total']}。其余轮次缺失或因失败未播放，不能推定全数据集零重复。</p></div>
<h2>逐来源用例</h2><div class="controls"><input id="search" type="search" placeholder="搜索用例 ID"><button data-filter="all">全部</button><button data-filter="pass">仅通过</button><button data-filter="fail">仅失败</button></div>
<div class="table-wrap"><table id="cases"><thead><tr><th>ID</th><th>来源</th><th>结论</th><th>成功轮次</th><th>失败轮次</th><th>跳过轮次</th><th>成功轮次首音中位</th><th>成功轮次首视频中位</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>复现信息</h2><ul>
<li>平台 {escape(environment['platform_image'])}；engine {escape(environment['engine_image'])}；LiveAct {escape(environment['liveact_image'])}。</li>
<li>浏览器 {escape(environment['browser'])}；语料 manifest SHA-256 <code>{escape(environment['manifest_sha256'])}</code>。</li>
<li>自然麦克风轨、声纹开启、Native WebRTC；输入轨叠加固定峰值 0.003 的低电平噪声。测试期间 gpu1 已从生产 API worker 列表隔离。</li>
</ul>
<p>原始结构化结果：<a href="report.json">性能报告 JSON</a> · <a href="asr-report.json">ASR 报告 JSON</a> · <a href="../environment.json">环境快照 JSON</a>。</p>
</main><script>
const input=document.querySelector('#search');let filter='all';
function apply(){{const q=input.value.toLowerCase();for(const row of document.querySelectorAll('#cases tbody tr')){{row.hidden=(filter!=='all'&&row.dataset.result!==filter)||!row.cells[0].textContent.toLowerCase().includes(q)}}}}
input.addEventListener('input',apply);for(const button of document.querySelectorAll('[data-filter]'))button.addEventListener('click',()=>{{filter=button.dataset.filter;apply()}});
</script></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("asr_report", type=Path)
    parser.add_argument("environment", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(*(json.loads(path.read_text()) for path in
                                    (args.report, args.asr_report, args.environment, args.state))),
                           encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
