"""Strict event-based metrics. This module does not infer playback from packets.

Project-authored, AI-assisted code. Synthetic tests are not avatar measurements.
"""
from __future__ import annotations
import math
import random
import statistics
from collections import defaultdict

MEASUREMENT_LEVELS = {"browser_recording", "browser_clock_estimate", "acoustic_capture"}
SUMMARY_PHASE = "formal"
PAIRS = {
    "response_audio_ms": ("user_speech_end", "answer_audio_start"),
    "response_video_ms": ("user_speech_end", "answer_video_presented"),
    "interrupt_audio_stop_ms": ("interrupt_onset", "old_audio_stopped"),
    "interrupt_video_stop_ms": ("interrupt_onset", "old_video_stopped"),
    "recovery_audio_ms": ("replacement_speech_end", "replacement_audio_start"),
    "recovery_video_ms": ("replacement_speech_end", "replacement_video_presented"),
}
PRESENTATION = {b for _, b in PAIRS.values()}

def measure(trace: dict) -> dict:
    required = {"trial_id", "case_id", "condition", "renderer", "phase", "clock_domain", "measurement_level", "control_fingerprint", "success", "events"}
    if required - trace.keys():
        raise ValueError("Missing trace fields: " + ",".join(sorted(required-trace.keys())))
    if trace["measurement_level"] not in MEASUREMENT_LEVELS:
        raise ValueError("Server/packet/simulation measurements cannot be labelled browser end-to-end")
    if type(trace["success"]) is not bool:
        raise ValueError("success must be a boolean")
    by_kind = {}
    frame_times = []
    last_time = -math.inf
    for e in trace["events"]:
        if e.get("clock_domain") != trace["clock_domain"]:
            raise ValueError("Unmapped clock domains cannot be subtracted")
        t = e.get("time_ms")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError("Event time must be a finite nonnegative timestamp")
        if t < last_time:
            raise ValueError("Trace events must be in presentation order")
        last_time = t
        kind = e["kind"]
        if kind in PRESENTATION:
            if not e.get("verified") or not e.get("evidence"):
                raise ValueError("Presentation/stop events require evidence, not a server acknowledgement")
        if kind == "video_frame_presented":
            if e.get("verified") and e.get("evidence"):
                frame_times.append(t)
            continue
        if kind in by_kind:
            raise ValueError("Ambiguous duplicate event: " + kind)
        by_kind[kind] = t
    values = {}
    for name, (start, end) in PAIRS.items():
        values[name] = by_kind[end] - by_kind[start] if start in by_kind and end in by_kind else None
        if name.startswith("interrupt_") and values[name] is not None and values[name] < 0:
            raise ValueError("Stop occurred before interruption; verify that the old response was active")
    a, v = values["interrupt_audio_stop_ms"], values["interrupt_video_stop_ms"]
    values["stop_skew_ms"] = abs(a-v) if a is not None and v is not None else None
    gaps = [b-a for a,b in zip(frame_times, frame_times[1:])]
    values["max_visible_delivery_gap_ms"] = max(gaps) if gaps else None
    values["visible_gaps_over_250ms"] = sum(g > 250 for g in gaps) if gaps else None
    values["early_response"] = any(values[k] is not None and values[k] < 0 for k in ("response_audio_ms", "response_video_ms"))
    behavior = trace.get("behavior", {})
    if not isinstance(behavior, dict):
        raise ValueError("behavior must be an object")
    for name in ("should_interrupt", "detected_interrupt", "output_paused"):
        if behavior.get(name) is not None and type(behavior[name]) is not bool:
            raise ValueError("Behavior observations must be boolean or unknown")
    return {k: trace[k] for k in required if k != "events"} | {
        "repeat_id": trace.get("repeat_id"), "behavior": behavior, "metrics": values}

def summarize(rows: list[dict]) -> list[dict]:
    """Summarize genuine formal attempts; missing values never become zero.

    A nearest-rank P95 is descriptive and is flagged below 100 observed attempts.
    The final inference should additionally cluster/paired-bootstrap by scenario.
    """
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if row["trial_id"] in ids:
            raise ValueError("Duplicate trial_id")
        ids.add(row["trial_id"])
        if row["phase"] != SUMMARY_PHASE:
            continue
        key = (row["renderer"], row["condition"], row["measurement_level"], row["control_fingerprint"])
        groups[key].append(row)
    out = []
    for key, group in sorted(groups.items()):
        metrics = {}
        for name in PAIRS:
            vals = sorted(r["metrics"][name] for r in group if r["metrics"][name] is not None)
            metrics[name] = {
                "observed_n": len(vals), "missing_n": len(group)-len(vals),
                "median": statistics.median(vals) if vals else None,
                "p95_nearest_rank": vals[math.ceil(.95*len(vals))-1] if vals else None,
                "small_sample_tail_warning": len(vals) < 100,
            }
        behavior = summarize_behavior(group)
        out.append({"renderer":key[0],"condition":key[1],"measurement_level":key[2],"control_fingerprint":key[3],"attempts":len(group),"successes":sum(r["success"] for r in group),"failures":sum(not r["success"] for r in group),"metrics":metrics,"behavior":behavior})
    return out


def summarize_behavior(rows: list[dict]) -> dict:
    """Unknown outcomes remain unknown, even when an attempt failed.

    'should_interrupt' is a preregistered annotation for the scenario, not the
    model's own classification. 'output_paused' includes temporary false pauses.
    """
    output = {}
    for name, expected, observed, wanted in (
        ("interruption_recall", True, "detected_interrupt", True),
        ("false_interruption_rate", False, "detected_interrupt", True),
        ("false_pause_rate", False, "output_paused", True),
    ):
        eligible = [r.get("behavior", {}) for r in rows if r.get("behavior", {}).get("should_interrupt") is expected]
        known = [r[observed] for r in eligible if type(r.get(observed)) is bool]
        positives = sum(x is wanted for x in known)
        output[name] = {"eligible_n":len(eligible), "observed_n":len(known),
                        "missing_n":len(eligible)-len(known), "positive_n":positives,
                        "rate":positives/len(known) if known else None}
    output["unlabelled_scenario_n"] = sum(type(r.get("behavior", {}).get("should_interrupt")) is not bool for r in rows)
    return output


def paired_comparison(rows: list[dict], baseline: str, candidate: str,
                      metric: str, *, bootstrap_samples: int = 2000, seed: int = 42) -> dict:
    """Within-renderer ablation: equal-weight scenario mean paired difference.

    Replicates are first paired by (case_id, repeat_id). Cases, not individual
    replicates, are bootstrap units. Failed/missing pairs are counted and excluded
    from this conditional latency estimate, never silently converted to zero.
    This is descriptive until sample size and missingness are reviewed.
    """
    if baseline == candidate or metric not in PAIRS or bootstrap_samples < 100:
        raise ValueError("Choose distinct conditions, a latency metric and >=100 resamples")
    selected = [r for r in rows if r["phase"] == SUMMARY_PHASE and r["condition"] in (baseline,candidate)]
    if not selected:
        raise ValueError("No formal observations for the requested comparison")
    controls = {(r["renderer"],r["measurement_level"],r["control_fingerprint"]) for r in selected}
    if len(controls) != 1:
        raise ValueError("Paired ablation cannot pool different renderers, controls or measurement levels")
    pairs = defaultdict(dict)
    trial_ids = set()
    for row in selected:
        if row["trial_id"] in trial_ids or row.get("repeat_id") is None:
            raise ValueError("Unique trial_id and explicit repeat_id are required")
        trial_ids.add(row["trial_id"])
        key = (row["case_id"],str(row["repeat_id"]))
        if row["condition"] in pairs[key]:
            raise ValueError("Duplicate condition for a scenario replicate")
        pairs[key][row["condition"]] = row
    deltas = defaultdict(list)
    excluded = {"unpaired":0,"failed":0,"missing_metric":0}
    complete = 0
    for (case_id,_),pair in pairs.items():
        if len(pair) != 2:
            excluded["unpaired"] += 1; continue
        a,b = pair[baseline],pair[candidate]
        if not (a["success"] and b["success"]):
            excluded["failed"] += 1; continue
        x,y = a["metrics"].get(metric),b["metrics"].get(metric)
        if x is None or y is None:
            excluded["missing_metric"] += 1; continue
        if any(isinstance(z,bool) or not isinstance(z,(int,float)) or not math.isfinite(z) for z in (x,y)):
            raise ValueError("Invalid numeric latency")
        deltas[case_id].append(y-x); complete += 1
    case_means = [statistics.mean(v) for _,v in sorted(deltas.items())]
    ci = None
    if len(case_means) >= 2:
        rng = random.Random(seed)
        samples = sorted(statistics.mean(rng.choices(case_means,k=len(case_means))) for _ in range(bootstrap_samples))
        ci = [samples[math.ceil(.025*bootstrap_samples)-1],samples[math.ceil(.975*bootstrap_samples)-1]]
    renderer,level,fingerprint = next(iter(controls))
    return {"baseline":baseline,"candidate":candidate,"metric":metric,"renderer":renderer,
            "measurement_level":level,"control_fingerprint":fingerprint,
            "estimand":"equal-weight mean scenario paired difference, candidate minus baseline; successful complete pairs only",
            "negative_means_lower_latency":True,"mean_difference_ms":statistics.mean(case_means) if case_means else None,
            "scenario_bootstrap_ci95_ms":ci,"scenario_n":len(case_means),"complete_pair_n":complete,
            "planned_pair_observed_n":len(pairs),"excluded_pairs":excluded,
            "small_sample_warning":len(case_means)<20,"missingness_warning":any(excluded.values()),
            "bootstrap_samples":bootstrap_samples,"seed":seed,
            "all_attempt_summary":summarize(selected)}
