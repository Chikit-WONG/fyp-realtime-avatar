"""Judge Hindi dialogue probe results with a strict OpenRouter JSON contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-2.5-flash"
DIMENSIONS = (
    "asr_preserves_source_intent",
    "reply_addresses_actual_asr",
    "reply_addresses_source_intent",
)
CONTEXT_DIMENSION = "context_continuity"

SCORE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["passed", "score", "reason_zh"],
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer", "minimum": 0, "maximum": 4},
        "reason_zh": {"type": "string"},
    },
}
JUDGMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [*DIMENSIONS, "reply_is_hindi", "contradiction", "unnecessary_clarification"],
    "properties": {
        **{name: SCORE_SCHEMA for name in DIMENSIONS},
        "reply_is_hindi": {"type": "boolean"},
        "contradiction": {"type": "boolean"},
        "unnecessary_clarification": {"type": "boolean"},
    },
}


def _judgment_schema(contextual: bool) -> dict[str, Any]:
    if not contextual:
        return JUDGMENT_SCHEMA
    properties = dict(JUDGMENT_SCHEMA["properties"])
    properties[CONTEXT_DIMENSION] = SCORE_SCHEMA
    return {
        **JUDGMENT_SCHEMA,
        "required": [*JUDGMENT_SCHEMA["required"], CONTEXT_DIMENSION],
        "properties": properties,
    }

SYSTEM_PROMPT = """你是印地语语音主播测试的严格评审员。只根据给定内容评分，不补造事实。
三项评分均为 0-4：0 完全错误，1 大幅偏离，2 部分保留，3 基本正确，4 完整自然。
- asr_preserves_source_intent：ASR 是否保留来源原文的核心意图。
- reply_addresses_actual_asr：主播回复是否合理承接它实际收到的 ASR；陈述句可自然回应，不强求问答格式。
- reply_addresses_source_intent：端到端回复是否回应来源原意。
passed 仅在 score >= 3 时为 true。
reply_is_hindi：回复主体是否为自然印地语；常见 Hinglish 可算 true。
contradiction：回复是否与来源或自身明显矛盾。
unnecessary_clarification：ASR 已足够可理解时，回复却无故说没听清或要求重复。
多轮模式还需评价 context_continuity：当前回复是否正确承接此前实际 ASR 和主播回复，是否记住前文且不与前文冲突。
首轮没有历史时不使用 N/A；按当前回复自身是否连贯、自洽评分，正常自洽应为 4 分。
reason_zh 必须简短、具体，使用中文。严格按 JSON schema 输出。"""


class SemanticJudgeError(RuntimeError):
    """Raised when the remote answer cannot be used as a semantic judgment."""


def _validate_score(name: str, value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"passed", "score", "reason_zh"}:
        raise SemanticJudgeError(f"{name} must contain exactly passed, score, reason_zh")
    if type(value["passed"]) is not bool:
        raise SemanticJudgeError(f"{name}.passed must be boolean")
    if type(value["score"]) is not int or not 0 <= value["score"] <= 4:
        raise SemanticJudgeError(f"{name}.score must be an integer from 0 to 4")
    if value["passed"] != (value["score"] >= 3):
        raise SemanticJudgeError(f"{name}.passed must equal score >= 3")
    if not isinstance(value["reason_zh"], str) or not value["reason_zh"].strip():
        raise SemanticJudgeError(f"{name}.reason_zh must be a non-empty string")


def validate_judgment(value: Any, contextual: bool = False) -> dict[str, Any]:
    expected = {*DIMENSIONS, "reply_is_hindi", "contradiction", "unnecessary_clarification"}
    if contextual:
        expected.add(CONTEXT_DIMENSION)
    if not isinstance(value, dict) or set(value) != expected:
        raise SemanticJudgeError("judgment has missing or unknown fields")
    for name in DIMENSIONS:
        _validate_score(name, value[name])
    if contextual:
        _validate_score(CONTEXT_DIMENSION, value[CONTEXT_DIMENSION])
    for name in ("reply_is_hindi", "contradiction", "unnecessary_clarification"):
        if type(value[name]) is not bool:
            raise SemanticJudgeError(f"{name} must be boolean")
    return value


class OpenRouterJudge:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        opener: Callable[..., Any] | None = None,
        timeout: float = 60,
    ) -> None:
        if not api_key:
            raise SemanticJudgeError("OPENROUTER_API_KEY is required")
        self.api_key = api_key
        self.model = model
        self.opener = opener
        self.timeout = timeout

    def judge(
        self, case: dict[str, Any], result: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        contextual = history is not None
        prompt = {
            "source_hindi": case.get("text", ""),
            "source_chinese": case.get("text_zh", ""),
            "actual_asr": result.get("transcript", ""),
            "host_replies": result.get("reply_texts") or [],
        }
        if contextual:
            prompt["prior_actual_conversation"] = history
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "hindi_semantic_judgment", "strict": True,
                    "schema": _judgment_schema(contextual),
                },
            },
        }
        request = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        error: Exception | None = None
        for attempt in range(5):
            try:
                if self.opener is None:
                    process = subprocess.run(
                        [
                            "curl", "--retry", "5", "--retry-all-errors", "-fsS",
                            "--connect-timeout", "20", "--max-time", str(int(self.timeout)),
                            "-H", f"Authorization: Bearer {self.api_key}",
                            "-H", "Content-Type: application/json",
                            "--data-binary", "@-", OPENROUTER_URL,
                        ],
                        input=json.dumps(body, ensure_ascii=False).encode(),
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                    )
                    envelope = json.loads(process.stdout)
                else:
                    with self.opener(request, timeout=self.timeout) as response:
                        envelope = json.loads(response.read())
                content = envelope["choices"][0]["message"]["content"]
                return validate_judgment(json.loads(content), contextual=contextual)
            except SemanticJudgeError:
                raise
            except (urllib.error.URLError, TimeoutError, subprocess.CalledProcessError) as exc:
                error = exc
                if attempt < 4:
                    time.sleep(2 ** attempt)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise SemanticJudgeError(f"invalid OpenRouter response: {exc}") from exc
        raise SemanticJudgeError(f"OpenRouter unavailable after retries: {error}") from error


def _fingerprint(case: dict[str, Any], result: dict[str, Any]) -> str:
    value = {
        "id": case["id"], "text": case.get("text"), "text_zh": case.get("text_zh"),
        "transcript": result.get("transcript"), "reply_texts": result.get("reply_texts") or [],
    }
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _multiturn_fingerprint(
    scenario_id: str, turn: dict[str, Any], case: dict[str, Any], history: list[dict[str, Any]],
) -> str:
    value = {
        "scenario_id": scenario_id, "turn": turn.get("turn"), "history": history,
        "id": case["id"], "text": case.get("text"), "text_zh": case.get("text_zh"),
        "transcript": " ".join(turn.get("asr_finals") or []),
        "reply_texts": turn.get("reply_texts") or [],
    }
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def judge_report(
    manifest: dict[str, Any], probe_report: dict[str, Any], judge: OpenRouterJudge,
    checkpoint: Path | None = None, resume: bool = False,
) -> dict[str, Any]:
    cases = {case["id"]: case for case in manifest["cases"]}
    prior: dict[str, dict[str, Any]] = {}
    if resume and checkpoint and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        prior = {item["id"]: item for item in saved.get("results", [])}
    output: list[dict[str, Any]] = []
    for result in probe_report["results"]:
        case_id = result["id"]
        if case_id not in cases:
            raise SemanticJudgeError(f"probe result has unknown case id: {case_id}")
        fingerprint = _fingerprint(cases[case_id], result)
        existing = prior.get(case_id)
        if existing and existing.get("input_sha256") == fingerprint:
            item = existing
        else:
            judgment = judge.judge(cases[case_id], result)
            item = {"id": case_id, "input_sha256": fingerprint, "judgment": judgment}
        output.append(item)
        partial = _build_report(manifest, probe_report, judge.model, output, complete=False)
        if checkpoint:
            _write_json(checkpoint, partial)
    report = _build_report(manifest, probe_report, judge.model, output, complete=True)
    if checkpoint:
        _write_json(checkpoint, report)
    return report


def judge_multiturn_report(
    manifest: dict[str, Any], probe_report: dict[str, Any], judge: OpenRouterJudge,
    checkpoint: Path | None = None, resume: bool = False,
) -> dict[str, Any]:
    cases = {case["id"]: case for case in manifest["cases"]}
    prior: dict[tuple[str, int], dict[str, Any]] = {}
    if resume and checkpoint and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        for scenario in saved.get("results", []):
            for turn in scenario.get("turns", []):
                prior[(scenario["id"], turn["turn"])] = turn
    scenarios: list[dict[str, Any]] = []
    for source_scenario in probe_report["results"]:
        scenario_id = source_scenario["id"]
        history: list[dict[str, Any]] = []
        judged_turns: list[dict[str, Any]] = []
        for source_turn in source_scenario.get("turns", []):
            case_id = source_turn["case_id"]
            if case_id not in cases:
                raise SemanticJudgeError(f"multi-turn probe has unknown case id: {case_id}")
            case = cases[case_id]
            result = {
                "transcript": " ".join(source_turn.get("asr_finals") or []),
                "reply_texts": source_turn.get("reply_texts") or [],
            }
            fingerprint = _multiturn_fingerprint(scenario_id, source_turn, case, history)
            existing = prior.get((scenario_id, source_turn["turn"]))
            if existing and existing.get("input_sha256") == fingerprint:
                item = existing
            else:
                item = {
                    "turn": source_turn["turn"], "case_id": case_id,
                    "input_sha256": fingerprint,
                    "judgment": judge.judge(case, result, history=history),
                }
            judged_turns.append(item)
            history.append({
                "turn": source_turn["turn"],
                "actual_asr": result["transcript"],
                "host_replies": result["reply_texts"],
            })
            current = _build_multiturn_report(
                manifest, probe_report, judge.model,
                [*scenarios, _build_scenario_result(scenario_id, judged_turns)], complete=False,
            )
            if checkpoint:
                _write_json(checkpoint, current)
        scenarios.append(_build_scenario_result(scenario_id, judged_turns))
    report = _build_multiturn_report(manifest, probe_report, judge.model, scenarios, complete=True)
    if checkpoint:
        _write_json(checkpoint, report)
    return report


def _judgment_passed(judgment: dict[str, Any], contextual: bool = False) -> bool:
    dimensions = (*DIMENSIONS, CONTEXT_DIMENSION) if contextual else DIMENSIONS
    return (
        all(judgment[name]["passed"] for name in dimensions)
        and judgment["reply_is_hindi"]
        and not judgment["contradiction"]
        and not judgment["unnecessary_clarification"]
    )


def _build_scenario_result(scenario_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(_judgment_passed(turn["judgment"], contextual=True) for turn in turns)
    return {
        "id": scenario_id,
        "summary": {"evaluated_turns": len(turns), "passed_turns": passed},
        "passed": bool(turns) and passed == len(turns),
        "turns": turns,
    }


def _build_multiturn_report(
    manifest: dict[str, Any], probe: dict[str, Any], model: str,
    results: list[dict[str, Any]], complete: bool,
) -> dict[str, Any]:
    evaluated_turns = sum(item["summary"]["evaluated_turns"] for item in results)
    passed_turns = sum(item["summary"]["passed_turns"] for item in results)
    passed_scenarios = sum(item["passed"] for item in results)
    return {
        "schema_version": 1,
        "report_type": "multiturn_semantic",
        "corpus_id": manifest.get("corpus_id"),
        "probe_generated_at": probe.get("generated_at"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "judge_model": model,
        "complete": complete,
        "summary": {
            "evaluated_turns": evaluated_turns, "passed_turns": passed_turns,
            "turn_pass_rate": passed_turns / evaluated_turns if evaluated_turns else 0.0,
            "evaluated_scenarios": len(results), "passed_scenarios": passed_scenarios,
            "scenario_pass_rate": passed_scenarios / len(results) if results else 0.0,
        },
        "results": results,
    }


def _build_report(manifest: dict[str, Any], probe: dict[str, Any], model: str,
                  results: list[dict[str, Any]], complete: bool) -> dict[str, Any]:
    passed = sum(_judgment_passed(item["judgment"]) for item in results)
    return {
        "schema_version": 1,
        "corpus_id": manifest.get("corpus_id"),
        "probe_generated_at": probe.get("generated_at"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "judge_model": model,
        "complete": complete,
        "summary": {"evaluated": len(results), "passed": passed},
        "results": results,
    }


def is_multiturn_report(probe: dict[str, Any]) -> bool:
    """Distinguish nested multi-turn results from the single-turn count field."""
    return bool(
        probe.get("results")
        and isinstance(probe["results"][0].get("turns"), list)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--probe-report", type=Path)
    inputs.add_argument("--multiturn-report", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    options = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        parser.error("OPENROUTER_API_KEY is required")
    manifest = json.loads(options.manifest.read_text())
    input_path = options.multiturn_report or options.probe_report
    probe = json.loads(input_path.read_text())
    nested = bool(options.multiturn_report) or is_multiturn_report(probe)
    runner = judge_multiturn_report if nested else judge_report
    report = runner(manifest, probe, OpenRouterJudge(key, options.model),
                    checkpoint=options.checkpoint or options.report, resume=options.resume)
    _write_json(options.report, report)
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
