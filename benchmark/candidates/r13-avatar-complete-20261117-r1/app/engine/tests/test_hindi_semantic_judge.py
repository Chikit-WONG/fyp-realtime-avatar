"""Tests for strict offline orchestration of the Hindi semantic judge."""

from __future__ import annotations

import json
import urllib.error

import pytest

from engine.tests.hindi_semantic_judge import (
    OpenRouterJudge,
    SemanticJudgeError,
    judge_report,
    judge_multiturn_report,
    validate_judgment,
    is_multiturn_report,
)


def test_single_turn_count_is_not_mistaken_for_nested_turns():
    assert not is_multiturn_report({"results": [{"turns": 1}]})
    assert is_multiturn_report({"results": [{"turns": [{"turn": 1}]}]})


def valid_judgment() -> dict:
    score = {"passed": True, "score": 4, "reason_zh": "意图完整且回应自然"}
    return {
        "asr_preserves_source_intent": dict(score),
        "reply_addresses_actual_asr": dict(score),
        "reply_addresses_source_intent": dict(score),
        "reply_is_hindi": True,
        "contradiction": False,
        "unnecessary_clarification": False,
    }


def valid_contextual_judgment() -> dict:
    value = valid_judgment()
    value["context_continuity"] = {
        "passed": True, "score": 4, "reason_zh": "正确承接此前对话",
    }
    return value


class Response:
    def __init__(self, value: dict):
        self.payload = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.payload


def test_openrouter_uses_strict_schema_and_parses_judgment():
    requests = []

    def opener(request, timeout):
        requests.append((request, timeout))
        return Response({"choices": [{"message": {"content": json.dumps(valid_judgment())}}]})

    judge = OpenRouterJudge("secret", opener=opener)
    result = judge.judge(
        {"text": "आप कैसे हैं?", "text_zh": "你好吗？"},
        {"transcript": "आप कैसे हैं", "reply_texts": ["मैं ठीक हूँ।"]},
    )
    assert result["reply_is_hindi"]
    body = json.loads(requests[0][0].data)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["temperature"] == 0
    assert requests[0][0].get_header("Authorization") == "Bearer secret"


def test_openrouter_retries_transient_network_failure(monkeypatch):
    calls = 0

    def opener(_request, timeout):  # noqa: ARG001 - mirrors urlopen keyword
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.URLError("temporary")
        return Response({"choices": [{"message": {"content": json.dumps(valid_judgment())}}]})

    monkeypatch.setattr("engine.tests.hindi_semantic_judge.time.sleep", lambda _seconds: None)
    result = OpenRouterJudge("secret", opener=opener).judge(
        {"text": "नमस्ते", "text_zh": "你好"},
        {"transcript": "नमस्ते", "reply_texts": ["नमस्ते"]},
    )
    assert calls == 2 and result["reply_is_hindi"]


def test_openrouter_multiturn_sends_history_and_requires_context_score():
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return Response({"choices": [{"message": {"content": json.dumps(valid_contextual_judgment())}}]})

    result = OpenRouterJudge("secret", opener=opener).judge(
        {"text": "और तुम?", "text_zh": "你呢？"},
        {"transcript": "और तुम", "reply_texts": ["मैं भी ठीक हूँ"]},
        history=[{"turn": 1, "actual_asr": "मैं ठीक हूँ", "host_replies": ["अच्छा है"]}],
    )
    assert result["context_continuity"]["score"] == 4
    body = json.loads(requests[0].data)
    prompt = json.loads(body["messages"][1]["content"])
    assert prompt["prior_actual_conversation"][0]["turn"] == 1
    schema = body["response_format"]["json_schema"]["schema"]
    assert "context_continuity" in schema["required"]


@pytest.mark.parametrize("mutate", [
    lambda value: value.update({"extra": True}),
    lambda value: value["asr_preserves_source_intent"].update(score=5),
    lambda value: value["asr_preserves_source_intent"].update(passed=False),
    lambda value: value.update(reply_is_hindi="yes"),
])
def test_validation_rejects_non_strict_or_inconsistent_results(mutate):
    value = valid_judgment()
    mutate(value)
    with pytest.raises(SemanticJudgeError):
        validate_judgment(value)


def test_api_key_is_required():
    with pytest.raises(SemanticJudgeError, match="OPENROUTER_API_KEY"):
        OpenRouterJudge("")


def test_checkpoint_resume_skips_identical_completed_inputs(tmp_path):
    manifest = {"corpus_id": "daily", "cases": [
        {"id": "one", "text": "नमस्ते", "text_zh": "你好"},
        {"id": "two", "text": "कैसी हो?", "text_zh": "你好吗？"},
    ]}
    probe = {"generated_at": "now", "results": [
        {"id": "one", "transcript": "नमस्ते", "reply_texts": ["नमस्ते"]},
        {"id": "two", "transcript": "कैसी हो", "reply_texts": ["मैं ठीक हूँ"]},
    ]}

    class Judge:
        model = "mock"

        def __init__(self):
            self.calls = []

        def judge(self, case, result):
            self.calls.append(case["id"])
            return valid_judgment()

    checkpoint = tmp_path / "checkpoint.json"
    first = Judge()
    report = judge_report(manifest, probe, first, checkpoint)
    assert first.calls == ["one", "two"] and report["complete"]
    assert json.loads(checkpoint.read_text())["summary"] == {"evaluated": 2, "passed": 2}

    second = Judge()
    resumed = judge_report(manifest, probe, second, checkpoint, resume=True)
    assert second.calls == [] and resumed["results"] == report["results"]

    probe["results"][1]["reply_texts"] = ["समझ नहीं आया"]
    third = Judge()
    judge_report(manifest, probe, third, checkpoint, resume=True)
    assert third.calls == ["two"]


def test_unknown_probe_case_is_rejected():
    class Judge:
        model = "mock"

    with pytest.raises(SemanticJudgeError, match="unknown case"):
        judge_report({"cases": []}, {"results": [{"id": "missing"}]}, Judge())


def test_multiturn_report_scores_turns_scenarios_and_resumes(tmp_path):
    manifest = {"corpus_id": "daily", "cases": [
        {"id": "one", "text": "नमस्ते", "text_zh": "你好"},
        {"id": "two", "text": "और तुम?", "text_zh": "你呢？"},
    ]}
    probe = {"generated_at": "now", "results": [{
        "id": "chat", "turns": [
            {"turn": 1, "case_id": "one", "asr_finals": ["नमस्ते"], "reply_texts": ["नमस्ते"]},
            {"turn": 2, "case_id": "two", "asr_finals": ["और तुम"], "reply_texts": ["मैं ठीक हूँ"]},
        ],
    }]}

    class Judge:
        model = "mock"

        def __init__(self):
            self.calls = []

        def judge(self, case, result, history=None):
            self.calls.append((case["id"], list(history)))
            return valid_contextual_judgment()

    checkpoint = tmp_path / "multi.json"
    first = Judge()
    report = judge_multiturn_report(manifest, probe, first, checkpoint)
    assert first.calls[0] == ("one", [])
    assert first.calls[1][1][0]["actual_asr"] == "नमस्ते"
    assert report["summary"] == {
        "evaluated_turns": 2, "passed_turns": 2, "turn_pass_rate": 1.0,
        "evaluated_scenarios": 1, "passed_scenarios": 1, "scenario_pass_rate": 1.0,
    }
    assert report["results"][0]["passed"]

    resumed = Judge()
    same = judge_multiturn_report(manifest, probe, resumed, checkpoint, resume=True)
    assert resumed.calls == []
    assert same["results"] == report["results"]


def test_multiturn_scenario_fails_when_context_fails():
    manifest = {"cases": [{"id": "one", "text": "हाँ"}]}
    probe = {"results": [{"id": "chat", "turns": [
        {"turn": 1, "case_id": "one", "asr_finals": ["हाँ"], "reply_texts": ["ठीक"]},
    ]}]}

    class Judge:
        model = "mock"

        def judge(self, *_args, **_kwargs):
            value = valid_contextual_judgment()
            value["context_continuity"] = {"passed": False, "score": 2, "reason_zh": "承接不足"}
            return value

    report = judge_multiturn_report(manifest, probe, Judge())
    assert report["summary"]["passed_turns"] == 0
    assert not report["results"][0]["passed"]
