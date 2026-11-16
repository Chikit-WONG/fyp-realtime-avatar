import hashlib
import json

import pytest

from scripts.benchmark_matrix import (
    FOLLOWUP_COHORT_VARIANTS,
    MEASURED_RUNS,
    STEADY_CHUNKS,
    TRANSITION_COHORT_VARIANTS,
    TRANSITION_V2_COHORT_VARIANTS,
    TRANSITION_V3_COHORT_VARIANTS,
    WARMUP_RUNS,
    _aggregate_measured_runs,
    _run_cell,
    _steady_result,
    _validate_required_cohort_provenance,
    aggregate_browser_batch_artifacts,
    file_sha256,
    main as benchmark_main,
    merge_benchmark_matrices,
    overlay_browser_summaries,
    run_benchmark_matrix,
    run_steady_only_matrix,
    select_winner,
)
from scripts.build_report import (
    _quality_mean,
    build_report,
    main as report_main,
    validate_roi_diagnostics,
)


def _run_metrics(
    run_id,
    *,
    browser_ttff=None,
    steady=(),
    git_revision=None,
    git_dirty=False,
    model_revision="liveact@fixed",
):
    timings = {"server_emit": {"samples": [100.0]}}
    if browser_ttff is not None:
        timings["browser_ttff"] = {"samples": [float(browser_ttff)]}
    if steady:
        timings["steady_chunk"] = {"samples": list(steady)}
    result = {"run_id": run_id, "timings": timings}
    if git_revision is not None:
        result["metadata"] = {
            "git_revision": git_revision,
            "git_dirty": git_dirty,
            "model_revision": model_revision,
        }
    return result


def _protocol():
    return {
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "steady_chunks": STEADY_CHUNKS,
        "ttff_target_ms": 600.0,
        "resolution_aggregation": "forbidden",
    }


def _configuration(audio_sha256="a" * 64):
    return {
        "avatar_id": "avatar-1",
        "mask_revision": 3,
        "prompt": "canonical prompt",
        "seed": 42,
        "audio_sha256": audio_sha256,
    }


def test_server_first_frame_never_substitutes_for_browser_ttff():
    runs = [_run_metrics(f"run-{index}") for index in range(MEASURED_RUNS)]
    cell = _aggregate_measured_runs(runs)
    assert cell["metrics"]["server_emit"]["status"] == "ok"
    assert cell["metrics"]["browser_ttff"]["status"] == "N/A"
    assert cell["latency_status"] == "N/A"
    assert select_winner({"D": cell}) is None


def test_compile_state_is_aggregated_as_a_tri_state_not_a_timing():
    hot_runs = [
        {**_run_metrics(f"hot-{index}", browser_ttff=500.0), "cold": False}
        for index in range(MEASURED_RUNS)
    ]
    hot = _aggregate_measured_runs(hot_runs)
    assert hot["cold"] is False
    assert hot["measured_cold_states"] == [False] * MEASURED_RUNS
    # The boolean compile state must never be converted into a millisecond
    # sample.  A duration remains unavailable unless the engine records one.
    assert hot["metrics"]["cold_compile"]["status"] == "N/A"

    cold_runs = list(hot_runs)
    cold_runs[-1] = {**cold_runs[-1], "cold": True}
    cold = _aggregate_measured_runs(cold_runs)
    assert cold["cold"] is True

    unknown_runs = list(hot_runs)
    unknown_runs[-1] = {key: value for key, value in unknown_runs[-1].items() if key != "cold"}
    unknown = _aggregate_measured_runs(unknown_runs)
    assert unknown["cold"] is None

    malformed_runs = list(hot_runs)
    malformed_runs[-1] = {**malformed_runs[-1], "cold": "false"}
    with pytest.raises(ValueError, match="cold state must be boolean or null"):
        _aggregate_measured_runs(malformed_runs)


def test_followup_n_can_be_selected_as_winner():
    cell = _aggregate_measured_runs(
        [
            _run_metrics(f"n-{index}", browser_ttff=450.0 + index)
            for index in range(MEASURED_RUNS)
        ]
    )
    assert select_winner({"N": cell}) == "N"


def test_followup_cohort_requires_one_clean_git_and_model_revision():
    fingerprint = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact@fixed",
    }
    cells = {
        code: {"status": "ok", "provenance": dict(fingerprint)}
        for code in FOLLOWUP_COHORT_VARIANTS
    }
    assert _validate_required_cohort_provenance(cells, "followup") == {
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact@fixed",
    }

    cells["N"]["provenance"]["git_revision"] = "e" * 40
    with pytest.raises(ValueError, match="different Git/model revisions"):
        _validate_required_cohort_provenance(cells, "followup")


def test_transition_o_uses_an_independent_same_revision_cohort():
    assert TRANSITION_COHORT_VARIANTS == ("A", "F", "K", "N", "O")
    assert "O" not in FOLLOWUP_COHORT_VARIANTS
    fingerprint = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition",
    }
    cells = {
        code: {"status": "ok", "provenance": dict(fingerprint)}
        for code in TRANSITION_COHORT_VARIANTS
    }
    assert _validate_required_cohort_provenance(cells, "transition") == {
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition",
    }

    with pytest.raises(ValueError, match="required transition cohort cell O"):
        _validate_required_cohort_provenance(
            {code: value for code, value in cells.items() if code != "O"},
            "transition",
        )


def test_transition_v2_p_reruns_o_in_a_new_independent_cohort():
    assert TRANSITION_V2_COHORT_VARIANTS == ("A", "F", "K", "N", "O", "P")
    fingerprint = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v2",
    }
    cells = {
        code: {"status": "ok", "provenance": dict(fingerprint)}
        for code in TRANSITION_V2_COHORT_VARIANTS
    }
    assert _validate_required_cohort_provenance(cells, "transition-v2") == {
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v2",
    }
    with pytest.raises(ValueError, match="required transition-v2 cohort cell O"):
        _validate_required_cohort_provenance(
            {code: value for code, value in cells.items() if code != "O"},
            "transition-v2",
        )


def test_transition_v3_q_reruns_p_and_o_in_a_new_independent_cohort():
    assert TRANSITION_V3_COHORT_VARIANTS == ("A", "F", "K", "N", "O", "P", "Q")
    fingerprint = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v3",
    }
    cells = {
        code: {"status": "ok", "provenance": dict(fingerprint)}
        for code in TRANSITION_V3_COHORT_VARIANTS
    }
    assert _validate_required_cohort_provenance(cells, "transition-v3")[
        "model_revision"
    ] == "liveact-transition-v3"
    with pytest.raises(ValueError, match="required transition-v3 cohort cell P"):
        _validate_required_cohort_provenance(
            {code: value for code, value in cells.items() if code != "P"},
            "transition-v3",
        )


def test_aggregate_records_clean_uniform_provenance_only():
    runs = [
        _run_metrics(
            f"run-{index}",
            browser_ttff=500.0,
            git_revision="f" * 40,
        )
        for index in range(MEASURED_RUNS)
    ]
    result = _aggregate_measured_runs(runs)
    assert result["provenance"]["status"] == "ok"
    assert result["provenance"]["git_dirty"] is False

    runs[-1]["metadata"]["git_dirty"] = True
    assert _aggregate_measured_runs(runs)["provenance"]["status"] == "N/A"


def test_cell_executes_exactly_two_discarded_then_twenty_measured_runs():
    class Client:
        def __init__(self):
            self.payloads = []

        def prepare_variant(self, payload):
            return {"status": "ready", "variant": payload["variant"]}

        def run_once(self, payload):
            self.payloads.append(payload)
            return _run_metrics(f"run-{len(self.payloads)}", browser_ttff=500)

    client = Client()
    result = _run_cell(
        client,
        common_payload={"avatar_id": "avatar"},
        variant="D",
        resolution=(256, 416),
    )
    phases = [payload["benchmark"]["phase"] for payload in client.payloads]
    assert phases == ["warmup"] * WARMUP_RUNS + ["measured"] * MEASURED_RUNS
    assert result["warmup_runs_discarded"] == 2
    assert result["measured_run_count"] == 20
    assert result["metrics"]["browser_ttff"]["summary"]["count"] == 20
    assert result["latency_status"] == "pass"


def test_steady_accumulates_at_least_thirty_real_chunk_samples():
    class Client:
        def __init__(self):
            self.calls = 0
            self.payloads = []

        def run_once(self, payload):
            self.calls += 1
            self.payloads.append(payload)
            if payload["benchmark"]["phase"] == "steady_warmup":
                return _run_metrics(f"warmup-{self.calls}", steady=(9000, 9000, 9000, 9000))
            return _run_metrics(f"steady-{self.calls}", steady=(100, 101, 102, 103))

    client = Client()
    result = _steady_result(
        client,
        common_payload={},
        variant="A",
        resolution=(256, 416),
    )
    assert result["status"] == "ok"
    assert result["chunk_count"] == STEADY_CHUNKS
    assert len(result["samples_ms"]) == STEADY_CHUNKS
    assert 9000 not in result["samples_ms"]
    assert result["warmup_runs_discarded"] == WARMUP_RUNS
    assert len(result["warmup_run_ids"]) == WARMUP_RUNS
    assert [payload["benchmark"]["phase"] for payload in client.payloads[:2]] == [
        "steady_warmup",
        "steady_warmup",
    ]
    assert client.calls == 10


def test_steady_only_discards_two_warmup_runs_before_thirty_chunks(tmp_path):
    audio = tmp_path / "canonical.wav"
    audio.write_bytes(b"canonical steady audio")

    class Client:
        def __init__(self):
            self.preparations = []
            self.payloads = []

        def prepare_variant(self, payload):
            self.preparations.append(payload)
            return {"status": "ready", "variant": payload["variant"]}

        def run_once(self, payload):
            self.payloads.append(payload)
            call = len(self.payloads)
            return _run_metrics(
                f"steady-{call}",
                steady=(100.0, 101.0, 102.0, 103.0, 104.0),
            )

    client = Client()
    common_payload = {
        "avatar_id": "avatar-1",
        "mask_revision": 3,
        "prompt": "canonical prompt",
        "seed": 42,
        "audio_path": str(audio),
    }
    matrix = run_steady_only_matrix(
        client,
        common_payload=common_payload,
        resolution=(256, 416),
        winner="D",
    )

    group = matrix["resolutions"]["256x416"]
    assert matrix["mode"] == "steady_only"
    assert matrix["configuration"]["audio_sha256"] == file_sha256(audio)
    assert group["variants"] == {}
    assert group["winner"] == "D"
    assert set(group["steady"]) == {"A", "D"}
    assert group["steady"]["A"]["chunk_count"] == STEADY_CHUNKS
    assert group["steady"]["D"]["chunk_count"] == STEADY_CHUNKS
    assert [payload["variant"] for payload in client.preparations] == ["A", "D"]
    assert len(client.payloads) == 16
    assert [payload["benchmark"]["phase"] for payload in client.payloads].count(
        "steady_warmup"
    ) == 4
    assert [payload["benchmark"]["phase"] for payload in client.payloads].count("steady") == 12
    assert group["steady"]["A"]["warmup_runs_discarded"] == WARMUP_RUNS
    assert group["steady"]["D"]["warmup_runs_discarded"] == WARMUP_RUNS
    assert len(group["steady"]["A"]["warmup_run_ids"]) == WARMUP_RUNS
    assert len(group["steady"]["D"]["warmup_run_ids"]) == WARMUP_RUNS
    assert all(
        payload["benchmark"]["steady_chunks"] == STEADY_CHUNKS
        for payload in client.payloads
    )


def test_steady_only_accepts_followup_n_winner(tmp_path):
    audio = tmp_path / "followup-steady.wav"
    audio.write_bytes(b"followup steady audio")

    class Client:
        def run_once(self, payload):
            return _run_metrics(
                f"steady-{payload['variant']}",
                steady=tuple(100.0 + index for index in range(STEADY_CHUNKS)),
            )

    matrix = run_steady_only_matrix(
        Client(),
        common_payload={
            "avatar_id": "avatar-1",
            "mask_revision": 3,
            "prompt": "canonical prompt",
            "seed": 42,
            "audio_path": str(audio),
        },
        resolution=(256, 416),
        winner="N",
    )
    group = matrix["resolutions"]["256x416"]
    assert group["winner"] == "N"
    assert set(group["steady"]) == {"A", "N"}
    assert group["steady"]["N"]["chunk_count"] == STEADY_CHUNKS


def test_steady_only_matrix_merges_with_offline_browser_matrix(tmp_path):
    audio = tmp_path / "canonical.wav"
    audio.write_bytes(b"canonical merge audio")

    class Client:
        def run_once(self, payload):
            return _run_metrics(
                f"steady-{payload['variant']}",
                steady=tuple(100.0 + index for index in range(STEADY_CHUNKS)),
            )

    common_payload = {
        "avatar_id": "avatar-1",
        "mask_revision": 3,
        "prompt": "canonical prompt",
        "seed": 42,
        "audio_path": str(audio),
    }
    steady = run_steady_only_matrix(
        Client(),
        common_payload=common_payload,
        resolution=(256, 416),
        winner="D",
    )
    browser_cell = _aggregate_measured_runs([
        _run_metrics(f"browser-{index}", browser_ttff=400.0 + index)
        for index in range(MEASURED_RUNS)
    ])
    browser = {
        "protocol": _protocol(),
        "configuration": steady["configuration"],
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"D": browser_cell},
                "winner": "D",
                "steady": {"status": "N/A", "reason": "not in browser batch"},
            }
        },
    }

    merged = merge_benchmark_matrices([browser, steady])
    group = merged["resolutions"]["256x416"]
    assert "mode" not in merged
    assert set(group["variants"]) == {"D"}
    assert set(group["steady"]) == {"A", "D"}
    assert group["winner"] == "D"


def test_merge_preserves_mode_when_every_input_is_steady_only():
    configuration = _configuration()
    steady_256 = {
        "mode": "steady_only",
        "protocol": _protocol(),
        "configuration": configuration,
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {},
                "winner": "D",
                "steady": {"A": _steady_cell(1000.0), "D": _steady_cell(1500.0)},
            }
        },
    }
    steady_416 = {
        "mode": "steady_only",
        "protocol": _protocol(),
        "configuration": configuration,
        "resolutions": {
            "416x720": {
                "resolution": [416, 720],
                "variants": {},
                "winner": "E",
                "steady": {"A": _steady_cell(2000.0), "E": _steady_cell(1550.0)},
            }
        },
    }
    steady_416["resolutions"]["416x720"]["steady"]["E"]["variant"] = "E"

    merged = merge_benchmark_matrices([steady_256, steady_416])

    assert merged["mode"] == "steady_only"
    assert set(merged["resolutions"]) == {"256x416", "416x720"}
    assert set(merged["resolutions"]["256x416"]["steady"]) == {"A", "D"}
    assert set(merged["resolutions"]["416x720"]["steady"]) == {"A", "E"}


def test_steady_only_cli_requires_explicit_inputs_and_documents_mode(tmp_path, capsys):
    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        benchmark_main([
            "--request-json",
            str(request_path),
            "--steady-only",
            "--winner",
            "D",
            "--resolution",
            "256x416",
        ])
    assert error.value.code == 2
    assert "requires an explicit --base-url" in capsys.readouterr().err

    with pytest.raises(SystemExit) as help_exit:
        benchmark_main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--steady-only" in help_text
    assert "at least 30 steady chunks" in help_text


def test_merge_combines_world_sizes_but_preserves_resolution_cells():
    browser_runs = [_run_metrics(f"run-{index}", browser_ttff=400) for index in range(20)]
    a_cell = _aggregate_measured_runs(browser_runs)
    r_cell = _aggregate_measured_runs(browser_runs)
    single = {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"A": a_cell},
                "winner": "N/A",
                "steady": {},
            }
        },
    }
    dual = {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"R": r_cell},
                "winner": "N/A",
                "steady": {},
            },
            "416x720": {
                "resolution": [416, 720],
                "variants": {"R": r_cell},
                "winner": "N/A",
                "steady": {},
            },
        },
    }
    merged = merge_benchmark_matrices([single, dual])
    assert set(merged["resolutions"]) == {"256x416", "416x720"}
    assert set(merged["resolutions"]["256x416"]["variants"]) == {"A", "R"}
    with pytest.raises(ValueError, match="duplicate benchmark cell"):
        merge_benchmark_matrices([single, single])

    dual["configuration"]["audio_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="configuration fingerprints"):
        merge_benchmark_matrices([single, dual])


def test_online_matrix_records_audio_content_hash(tmp_path):
    audio = tmp_path / "canonical.wav"
    audio.write_bytes(b"canonical audio")
    matrix = run_benchmark_matrix(
        None,
        common_payload={
            "avatar_id": "avatar-1",
            "mask_revision": 3,
            "prompt": "canonical prompt",
            "seed": 42,
            "audio_path": str(audio),
        },
        variants=[],
        resolutions=[(256, 416)],
    )
    assert matrix["configuration"]["audio_sha256"] == file_sha256(audio)


def test_online_followup_cohort_rejects_missing_paired_control_before_running():
    with pytest.raises(ValueError, match="missing required followup cohort variants: B"):
        run_benchmark_matrix(
            None,
            common_payload={},
            variants=("A", "J", "K", "L", "M", "N"),
            resolutions=[(256, 416)],
            required_cohort="followup",
        )


def test_online_transition_cohort_rejects_missing_o_before_running():
    with pytest.raises(ValueError, match="missing required transition cohort variants: O"):
        run_benchmark_matrix(
            None,
            common_payload={},
            variants=("A", "F", "K", "N"),
            resolutions=[(256, 416)],
            required_cohort="transition",
        )


def test_report_refuses_green_for_noncanonical_sample_count_and_steady_claim():
    bad_cell = {
        "status": "ok",
        "warmup_runs_discarded": 2,
        "measured_run_count": 20,
        "latency_status": "pass",
        "metrics": {
            "browser_ttff": {
                "status": "ok",
                "samples": [100.0],
                "summary": {"count": 1, "p95": 100.0},
            }
        },
    }
    benchmark = {
        "protocol": _protocol(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"A": bad_cell},
                "winner": "A",
                "steady": {
                    "A": {
                        "status": "ok",
                        "chunk_count": 1,
                        "samples_ms": [100.0],
                        "summary_ms": {"count": 1, "p50": 100.0, "p95": 100.0},
                    }
                },
            }
        },
    }
    report = build_report(benchmark)
    overview_a = next(line for line in report.splitlines() if line.startswith("| A |"))
    assert "| N/A | N/A |" in overview_a
    assert "不足 30 个有效 steady chunk" in report
    assert "### 一次性准备成本与首次完整使用审计" in report
    assert "| A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |" in report


def test_report_exposes_recorded_one_time_costs_without_fabricating_missing_values():
    samples = [400.0 + index for index in range(MEASURED_RUNS)]
    cell = {
        "status": "ok",
        "warmup_runs_discarded": WARMUP_RUNS,
        "measured_run_count": MEASURED_RUNS,
        "metrics": {
            "browser_ttff": {
                "status": "ok",
                "samples": samples,
                "summary": {"count": MEASURED_RUNS, "p95": 418.05},
            },
            "cold_compile": {
                "status": "ok",
                "samples": [900.0, 1100.0],
                "summary": {"count": 2, "p50": 1000.0, "p95": 1090.0},
            },
        },
        "cold": False,
        "compile_shape_ms": {"1": 120.0, "5": 240.0},
        "preparation": {
            "status": "ready",
            "mask_model_prepare_ms": 825.0,
            "static_prepare_ms": 500.0,
            "variant_prepare_ms": 735.5,
        },
        "first_complete_use_ms": 6123.4,
    }
    benchmark = {
        "protocol": _protocol(),
        "configuration": {"avatar_upload_to_ready_ms": 1450.25},
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"A": cell},
                "winner": "A",
                "steady": {},
            }
        },
    }

    report = build_report(benchmark)

    assert (
        "| A | HOT | 360.0 ms（Σ；T1=120.0 · T5=240.0） | 1450.2 ms | "
        "825.0 ms | 500.0 ms | 735.5 ms | 6123.4 ms |"
    ) in report
    assert "| B | N/A | N/A | 1450.2 ms | N/A | N/A | N/A | N/A |" in report
    assert "不会把热态 Browser TTFF 与若干准备项相加后伪装成实测" in report


def test_report_uses_discarded_warmup_cold_compile_observations():
    cell = {
        "warmup_observations_discarded": [
            {"cold_compile": 1800.0},
            {"server_emit": 300.0},
        ]
    }
    benchmark = {
        "protocol": _protocol(),
        "resolutions": {
            "416x720": {
                "resolution": [416, 720],
                "variants": {"A": cell},
                "winner": "N/A",
                "steady": {},
            }
        },
    }

    report = build_report(benchmark)

    assert (
        "| A | N/A | 1800.0 ms（discarded warmup） | N/A | "
        "N/A | N/A | N/A | N/A |"
    ) in report


def _steady_cell(milliseconds):
    samples = [float(milliseconds)] * STEADY_CHUNKS
    return {
        "status": "ok",
        "variant": "A",
        "run_ids": ["steady-run"],
        "metric": "steady_chunk",
        "chunk_count": STEADY_CHUNKS,
        "samples_ms": samples,
        "summary_ms": {
            "count": STEADY_CHUNKS,
            "p50": float(milliseconds),
            "p95": float(milliseconds),
        },
        "warmup_runs_discarded": WARMUP_RUNS,
        "warmup_run_ids": ["steady-warmup-0", "steady-warmup-1"],
        "warmup_observations_discarded": [{}, {}],
    }


def _report_inputs_with_separate_steady():
    benchmark = {
        "protocol": _protocol(),
        "configuration": _configuration("a" * 64),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {},
                "winner": "D",
                "steady": {"status": "N/A", "reason": "separate protocol"},
            }
        },
    }
    steady = {
        "mode": "steady_only",
        "protocol": _protocol(),
        "configuration": _configuration("b" * 64),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {},
                "winner": "D",
                "steady": {"A": _steady_cell(1000.0), "D": _steady_cell(1600.0)},
            }
        },
    }
    steady["resolutions"]["256x416"]["steady"]["D"]["variant"] = "D"
    return benchmark, steady


def test_report_accepts_different_protocol_audio_and_prominently_labels_both_hashes():
    benchmark, steady = _report_inputs_with_separate_steady()

    report = build_report(benchmark, steady_matrix=steady)

    assert "`" + "a" * 64 + "`" in report
    assert "`" + "b" * 64 + "`" in report
    assert "**两个 audio SHA 不同（允许）**" in report
    assert "TTFF 音频只证明首帧延迟" in report
    assert "steady 音频只证明持续 chunk 吞吐" in report
    assert "A: 30 chunks，chunk p50/p95 1000.0/1000.0 ms" in report
    assert "对应 32.0/32.0 FPS" in report
    assert "D: 30 chunks，chunk p50/p95 1600.0/1600.0 ms" in report
    assert "对应 20.0/20.0 FPS" in report


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("avatar_id", "avatar-2"),
        ("mask_revision", 9),
        ("prompt", "different prompt"),
        ("seed", 7),
    ],
)
def test_report_rejects_non_audio_fingerprint_mismatch(field, value):
    benchmark, steady = _report_inputs_with_separate_steady()
    steady["configuration"][field] = value

    with pytest.raises(ValueError, match=field):
        build_report(benchmark, steady_matrix=steady)


def test_report_rejects_resolution_or_winner_mismatch_in_separate_steady():
    benchmark, steady = _report_inputs_with_separate_steady()
    steady["resolutions"]["256x416"]["resolution"] = [416, 720]
    with pytest.raises(ValueError, match="resolution"):
        build_report(benchmark, steady_matrix=steady)

    benchmark, steady = _report_inputs_with_separate_steady()
    steady["resolutions"]["256x416"]["winner"] = "E"
    with pytest.raises(ValueError, match="winner mismatch"):
        build_report(benchmark, steady_matrix=steady)


def test_report_rejects_steady_matrix_without_explicit_warmup_provenance():
    benchmark, steady = _report_inputs_with_separate_steady()
    steady["resolutions"]["256x416"]["steady"]["A"].pop("warmup_runs_discarded")
    with pytest.raises(ValueError, match="did not discard two warmup runs"):
        build_report(benchmark, steady_matrix=steady)

    benchmark, steady = _report_inputs_with_separate_steady()
    steady["resolutions"]["256x416"]["steady"]["A"]["warmup_run_ids"] = []
    with pytest.raises(ValueError, match="incomplete warmup provenance"):
        build_report(benchmark, steady_matrix=steady)


def test_report_without_steady_evidence_displays_na_instead_of_hiding_section():
    benchmark, _steady = _report_inputs_with_separate_steady()

    report = build_report(benchmark)

    assert "Steady ≥30 chunks（32 帧 chunk 吞吐）：`N/A`" in report
    assert "当前分辨率没有可用 steady 输入/结果" in report
    assert "- A: N/A" in report
    assert "- D: N/A" in report


def test_report_includes_j_through_n_and_uses_p95_and_uploaded_background_metric():
    variants = {}
    for index, code in enumerate(FOLLOWUP_COHORT_VARIANTS):
        variants[code] = _aggregate_measured_runs(
            [
                _run_metrics(
                    f"{code}-{run}", browser_ttff=500.0 + index * 10 + run
                )
                for run in range(MEASURED_RUNS)
            ]
        )
    benchmark = {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": variants,
                "winner": "N",
                "steady": {"status": "N/A", "reason": "separate protocol"},
            }
        },
    }
    def metric(mean, p95):
        return {"status": "ok", "mean": mean, "p95": p95}
    quality = {
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {
                    "J": {"metrics": {"bootstrap_boundary_flicker": metric(0.0001, 0.1234)}},
                    "K": {"metrics": {"bootstrap_boundary_flicker": metric(0.0002, 0.2234)}},
                    "L": {"metrics": {"bootstrap_boundary_flicker": metric(0.0003, 0.3234)}},
                    "M": {
                        "metrics": {
                            "static_background_drift": metric(0.0100, 0.0200),
                            "outside_roi_drift": metric(0.9100, 0.9200),
                            "edge_ring_difference": metric(0.0300, 0.0400),
                        }
                    },
                    "N": {
                        "metrics": {
                            "static_background_drift": metric(0.0110, 0.0210),
                            "outside_roi_drift": metric(0.9110, 0.9210),
                            "edge_ring_difference": metric(0.0310, 0.0410),
                        }
                    },
                },
            }
        }
    }

    report = build_report(benchmark, quality=quality)

    assert "### 补充实验：6×1 latent bootstrap 与背景 v2/v3" in report
    assert "| J | E→J |" in report and "0.1234 |" in report
    assert "| K | D→K |" in report and "0.2234 |" in report
    assert "| L | B→L |" in report and "0.3234 |" in report
    assert "上传头像静态背景漂移 / 边缘差异：0.0100 / 0.0300" in report
    assert "legacy A-relative ROI 外差异（仅诊断）：0.9100" in report
    assert "上传头像静态背景漂移 / 边缘差异：0.0110 / 0.0310" in report
    assert "- N: N/A" in report


def test_report_includes_q_and_separates_o_p_q_background_strategies():
    variants = {}
    for index, code in enumerate(TRANSITION_V3_COHORT_VARIANTS):
        variants[code] = _aggregate_measured_runs(
            [
                _run_metrics(
                    f"{code}-{run}", browser_ttff=500.0 + index * 10 + run
                )
                for run in range(MEASURED_RUNS)
            ]
        )
    benchmark = {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": variants,
                "winner": "Q",
                "steady": {"status": "N/A", "reason": "separate protocol"},
            }
        },
    }

    def metric(mean, p95):
        return {"status": "ok", "mean": mean, "p95": p95}

    quality = {
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {
                    code: {
                        "metrics": {
                            "static_background_drift": metric(value, value),
                            "outside_roi_drift": metric(value + 0.1, value + 0.1),
                            "edge_ring_difference": metric(value + 0.2, value + 0.2),
                        }
                    }
                    for code, value in (("O", 0.01), ("P", 0.02), ("Q", 0.03))
                },
            }
        }
    }

    report = build_report(benchmark, quality=quality)

    assert "| Q |" in report
    assert "Q 使用非矩形人物 latent token" in report
    assert "- O：" in report and "N→O" in report
    assert "- P：" in report and "O→P" in report
    assert "- Q：" in report and "P→Q" in report and "O→Q" in report
    assert "上传头像静态背景漂移 / 边缘差异：0.0300 / 0.2300" in report


def test_report_cli_reads_optional_steady_matrix(tmp_path):
    benchmark, steady = _report_inputs_with_separate_steady()
    benchmark_path = tmp_path / "benchmark.json"
    steady_path = tmp_path / "steady.json"
    output_path = tmp_path / "report.md"
    benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
    steady_path.write_text(json.dumps(steady), encoding="utf-8")

    code = report_main(
        [
            "--benchmark",
            str(benchmark_path),
            "--steady-matrix",
            str(steady_path),
            "--output",
            str(output_path),
        ]
    )

    assert code == 0
    report = output_path.read_text(encoding="utf-8")
    assert "**两个 audio SHA 不同（允许）**" in report
    assert "D: 30 chunks" in report


def test_quality_mean_aggregates_complete_sample_groups_without_crossing_resolution():
    quality = {
        "resolutions": {
            "one@256x416": {
                "resolution": [256, 416],
                "variants": {
                    "H": {"metrics": {"full_frame_ssim": {"status": "ok", "mean": 0.8}}}
                },
            },
            "two@256x416": {
                "resolution": [256, 416],
                "variants": {
                    "H": {"metrics": {"full_frame_ssim": {"status": "ok", "mean": 0.6}}}
                },
            },
            "one@416x720": {
                "resolution": [416, 720],
                "variants": {
                    "H": {"metrics": {"full_frame_ssim": {"status": "ok", "mean": 0.2}}}
                },
            },
        }
    }

    assert _quality_mean(quality, "256x416", "H", "full_frame_ssim") == pytest.approx(0.7)
    assert _quality_mean(quality, "416x720", "H", "full_frame_ssim") == pytest.approx(0.2)


def test_quality_mean_refuses_partial_or_nonfinite_sample_aggregation():
    quality = {
        "resolutions": {
            "one@256x416": {
                "resolution": [256, 416],
                "variants": {
                    "H": {"metrics": {"full_frame_ssim": {"status": "ok", "mean": 0.8}}}
                },
            },
            "two@256x416": {
                "resolution": [256, 416],
                "variants": {
                    "H": {
                        "metrics": {
                            "full_frame_ssim": {"status": "N/A", "reason": "decode failed"}
                        }
                    }
                },
            },
        }
    }
    assert _quality_mean(quality, "256x416", "H", "full_frame_ssim") is None

    quality["resolutions"]["two@256x416"]["variants"]["H"]["metrics"][
        "full_frame_ssim"
    ] = {"status": "ok", "mean": float("nan")}
    assert _quality_mean(quality, "256x416", "H", "full_frame_ssim") is None


def _roi_metric(samples):
    values = [float(value) for value in samples]
    return {
        "status": "ok",
        "unit": "ms",
        "samples": values,
        "summary": {
            "count": len(values),
            "p50": values[len(values) // 2],
            "p95": values[-1],
        },
    }


def _roi_diagnostic_fixture(tmp_path):
    audio_bytes = b"synthetic ROI diagnostic audio"
    audio_sha = hashlib.sha256(audio_bytes).hexdigest()
    avatar_bytes = b"synthetic-avatar"
    mask_bytes = b"synthetic-mask"
    resolution = [256, 416]
    variants = {}
    for code, tokens, kv_bytes, prepare_ms, browser_ms, server_ms in (
        ("F", 416, 7_156_531_200, 739.0, 566.0, 207.0),
        ("G", 416, 7_156_531_200, 737.0, 552.0, 207.0),
        ("H", 273, 4_696_473_600, 10_052.0, 580.0, 204.0),
        ("I", 273, 4_696_473_600, 38_194.0, 563.0, 202.0),
    ):
        run_ids = []
        for index in range(MEASURED_RUNS):
            run_id = f"roi-{code.lower()}-{index}"
            run_ids.append(run_id)
            directory = tmp_path / run_id
            directory.mkdir()
            (directory / "input_audio.wav").write_bytes(audio_bytes)
            (directory / "input_avatar.png").write_bytes(avatar_bytes)
            (directory / "mask-r0.png").write_bytes(mask_bytes)
            (directory / "config.json").write_text(
                json.dumps(
                    {
                        "prompt": "canonical prompt",
                        "seed": 42,
                        "resolution": resolution,
                        "variant": {"code": code},
                        "mask_revision": {
                            "avatar_id": "synthetic-avatar-id",
                            "revision": 0,
                            "coverage": 0.112344,
                            "image_sha256": "c" * 64,
                            "model_revision": "birefnet@fixed",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (directory / "metrics.json").write_text(
                json.dumps(
                    {
                        "variant_code": code,
                        "resolution": resolution,
                        "counters": {
                            "full_tokens_per_latent": 416,
                            "tokens_per_latent": tokens,
                            "roi_coverage_ppm": 656_250,
                            "kv_bytes_allocated": kv_bytes,
                            "peak_vram_bytes": 42_000_000_000,
                        },
                        "metadata": {
                            "model_revision": "liveact@fixed",
                            "variant": {"code": code},
                            "precompute": {"prepare_ms": prepare_ms},
                        },
                    }
                ),
                encoding="utf-8",
            )
        variants[code] = {
            "status": "ok",
            "audio_sha256": audio_sha,
            "warmup_runs_discarded": WARMUP_RUNS,
            "measured_run_count": MEASURED_RUNS,
            "run_ids": run_ids,
            "browser_benchmark": {
                "warmup_run_ids": [f"warmup-{code.lower()}-0", f"warmup-{code.lower()}-1"],
                "measured_run_ids": run_ids,
            },
            "metrics": {
                "browser_ttff": _roi_metric([browser_ms] * MEASURED_RUNS),
                "server_emit": _roi_metric([server_ms] * MEASURED_RUNS),
            },
        }
    configuration = {
        "avatar_id": "synthetic-avatar-id",
        "mask_revision": 0,
        "audio_sha256": audio_sha,
        "prompt": "canonical prompt",
        "seed": 42,
    }
    diagnostic = {
        "protocol": _protocol(),
        "configuration": configuration,
        "resolutions": {
            "256x416": {
                "resolution": resolution,
                "variants": variants,
                "winner": "G",
                "steady": {"status": "N/A"},
            }
        },
    }
    benchmark = {
        "protocol": _protocol(),
        "configuration": {**configuration, "avatar_id": "canonical-avatar-id"},
        "resolutions": {
            "256x416": {
                "resolution": resolution,
                "variants": {},
                "winner": "G",
                "steady": {"status": "N/A"},
            }
        },
    }
    return benchmark, diagnostic


def test_roi_diagnostic_is_strictly_isolated_and_reports_tokens_kv_and_timings(tmp_path):
    benchmark, diagnostic = _roi_diagnostic_fixture(tmp_path)

    original_winner = benchmark["resolutions"]["256x416"]["winner"]
    report = build_report(
        benchmark,
        roi_diagnostics=[diagnostic],
        roi_artifact_root=tmp_path,
    )

    assert "合成人物 ROI 诊断（非 canonical）" in report
    assert "不得与主矩阵合并、不得改变主 winner" in report
    assert "273/416 (65.625%)" in report
    assert "token 减少 34.375%，KV 减少 34.375%" in report
    assert "38194.0/38194.0 ms" in report
    assert benchmark["resolutions"]["256x416"]["winner"] == original_winner


def test_roi_diagnostic_rejects_variant_and_cross_file_fingerprint_mismatch(tmp_path):
    benchmark, diagnostic = _roi_diagnostic_fixture(tmp_path)
    diagnostic["resolutions"]["256x416"]["variants"]["A"] = {}
    with pytest.raises(ValueError, match="only and exactly variants F/G/H/I"):
        validate_roi_diagnostics(benchmark, [diagnostic], artifact_root=tmp_path)

    second_root = tmp_path / "second"
    second_root.mkdir()
    benchmark, diagnostic = _roi_diagnostic_fixture(second_root)
    benchmark["resolutions"]["416x720"] = {
        "resolution": [416, 720],
        "variants": {},
        "winner": "G",
        "steady": {"status": "N/A"},
    }
    second = json.loads(json.dumps(diagnostic))
    second["configuration"]["avatar_id"] = "different-synthetic-avatar"
    second["resolutions"] = {
        "416x720": {
            **second["resolutions"]["256x416"],
            "resolution": [416, 720],
        }
    }
    with pytest.raises(ValueError, match="different synthetic fingerprints"):
        validate_roi_diagnostics(benchmark, [diagnostic, second], artifact_root=second_root)


def test_browser_overlay_preserves_quality_run_ids_and_checks_fingerprint():
    server_runs = [_run_metrics(f"server-{index}") for index in range(20)]
    server_cell = _aggregate_measured_runs(server_runs)
    base = {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"E": server_cell},
                "winner": "N/A",
                "steady": {},
            }
        },
    }
    browser_samples = [400.0 + index for index in range(20)]
    browser = {
        "resolutions": {
            "256x416": {
                "sample_id": "avatar-1:aaaaaaaaaaaaaaaa",
                "sample_label": "canonical sample",
                "first_frame_audio_mode": "legacy-muted",
                "browser_audio_mode": "silent_benchmark",
                "kv_active_range": True,
                "benchmark_key": (
                    "E:legacy-muted:silent_benchmark:kv_active_range=true"
                ),
                "variants": {
                    "E": {
                        "status": "ok",
                        "warmup_run_ids": ["warm-0", "warm-1"],
                        "run_ids": [f"browser-{index}" for index in range(20)],
                        "metrics": {
                            "browser_ttff": {
                                "status": "ok",
                                "unit": "ms",
                                "samples": browser_samples,
                                "summary": {
                                    "count": 20,
                                    "p50": 409.5,
                                    "p95": 418.05,
                                },
                            }
                        },
                        "latency_status": "pass",
                        "seed": 42,
                        "prompt": "canonical prompt",
                        "browser_benchmark_client_id": "client-1",
                        "audio_sha256": "a" * 64,
                        "mask": {"avatar_id": "avatar-1", "revision": 3},
                    }
                }
            }
        }
    }
    result = overlay_browser_summaries(base, [browser])
    cell = result["resolutions"]["256x416"]["variants"]["E"]
    assert cell["run_ids"] == [f"server-{index}" for index in range(20)]
    assert cell["browser_benchmark"]["measured_run_ids"] == [
        f"browser-{index}" for index in range(20)
    ]
    assert cell["metrics"]["browser_ttff"]["samples"] == browser_samples
    assert cell["sample_id"] == "avatar-1:aaaaaaaaaaaaaaaa"
    assert cell["first_frame_audio_mode"] == "legacy-muted"
    assert cell["browser_audio_mode"] == "silent_benchmark"
    assert cell["kv_active_range"] is True
    assert cell["benchmark_key"] == (
        "E:legacy-muted:silent_benchmark:kv_active_range=true"
    )
    assert result["resolutions"]["256x416"]["winner"] == "E"

    browser["resolutions"]["256x416"]["variants"]["E"]["seed"] = 7
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        overlay_browser_summaries(base, [browser])

    browser["resolutions"]["256x416"]["variants"]["E"]["seed"] = 42
    browser["resolutions"]["256x416"]["variants"]["E"]["audio_sha256"] = "a" * 64
    browser["resolutions"]["256x416"]["variants"]["E"][
        "browser_audio_mode"
    ] = "audible_live"
    with pytest.raises(ValueError, match="group/cell browser_audio_mode identity mismatch"):
        overlay_browser_summaries(base, [browser])

    browser["resolutions"]["256x416"]["variants"]["E"].pop("browser_audio_mode")
    browser["resolutions"]["256x416"]["variants"]["E"][
        "first_frame_audio_mode"
    ] = "t1-audio-kv4"
    with pytest.raises(ValueError, match="group/cell first_frame_audio_mode identity mismatch"):
        overlay_browser_summaries(base, [browser])

    browser["resolutions"]["256x416"]["variants"]["E"]["seed"] = 42
    browser["resolutions"]["256x416"]["variants"]["E"].pop(
        "first_frame_audio_mode"
    )
    browser["resolutions"]["256x416"]["variants"]["E"]["audio_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        overlay_browser_summaries(base, [browser])


def _write_persisted_browser_run(
    root,
    run_id,
    *,
    phase,
    index,
    browser_ttff,
    server_emit,
    audio=b"canonical audio bytes",
    variant="E",
    client_id="browser-client-1",
    git_revision="f" * 40,
    git_dirty=False,
    model_revision="liveact@fixed",
):
    directory = root / run_id
    directory.mkdir()
    config = {
        "run_id": run_id,
        "variant": {"code": variant},
        "resolution": [256, 416],
        "seed": 42,
        "prompt": "canonical prompt",
        "first_frame_audio_mode": "legacy-muted",
        "browser_audio_mode": "silent_benchmark",
        "kv_active_range": True,
        "browser_benchmark": {
            "client_id": client_id,
            "phase": phase,
            "index": index,
        },
        "mask_revision": {
            "avatar_id": "avatar-1",
            "revision": 3,
            "image_sha256": "image-sha",
            "model_revision": "mask-model-revision",
        },
    }
    metrics = {
        "run_id": run_id,
        "variant_code": variant,
        "resolution": [256, 416],
        "cold": False,
        "timings": {
            "browser_ttff": {"samples": [float(browser_ttff)]},
            "server_emit": {"samples": [float(server_emit)]},
            "wan_step_0": {"samples": [125.0]},
        },
        "metadata": {
            "git_revision": git_revision,
            "git_dirty": git_dirty,
            "model_revision": model_revision,
        },
    }
    browser = [{
        "click_epoch_ms": 1000.0,
        "first_paint_epoch_ms": 1000.0 + browser_ttff,
        "browser_ttff_ms": float(browser_ttff),
    }]
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (directory / "browser-metrics.json").write_text(json.dumps(browser), encoding="utf-8")
    (directory / "status.json").write_text(
        json.dumps({"run_id": run_id, "status": "completed"}), encoding="utf-8"
    )
    (directory / "input_audio.wav").write_bytes(audio)


def _persisted_browser_summary(
    root,
    *,
    variant="E",
    prefix="",
    git_revision="f" * 40,
    git_dirty=False,
    model_revision="liveact@fixed",
):
    warmup_ids = []
    measured_ids = []
    measured_samples = []
    for phase, count in (("warmup", WARMUP_RUNS), ("measured", MEASURED_RUNS)):
        for index in range(count):
            run_id = f"{prefix}{phase}-{index}"
            value = 400.0 + index
            _write_persisted_browser_run(
                root,
                run_id,
                phase=phase,
                index=index,
                browser_ttff=value,
                server_emit=200.0 + index,
                variant=variant,
                client_id=f"browser-client-{variant}",
                git_revision=git_revision,
                git_dirty=git_dirty,
                model_revision=model_revision,
            )
            if phase == "warmup":
                warmup_ids.append(run_id)
            else:
                measured_ids.append(run_id)
                measured_samples.append(value)
    audio_sha256 = hashlib.sha256(b"canonical audio bytes").hexdigest()
    sample_id = f"avatar-1:{audio_sha256[:16]}"
    benchmark_key = (
        f"{variant}:legacy-muted:silent_benchmark:kv_active_range=true"
    )
    mask = {
        "avatar_id": "avatar-1",
        "revision": 3,
        "image_sha256": "image-sha",
        "model_revision": "mask-model-revision",
    }
    return {
        "protocol": _protocol(),
        "resolutions": {
            "256x416": {
                "sample_id": sample_id,
                "sample_label": "canonical sample",
                "first_frame_audio_mode": "legacy-muted",
                "browser_audio_mode": "silent_benchmark",
                "kv_active_range": True,
                "benchmark_key": benchmark_key,
                "variants": {
                    variant: {
                        "status": "ok",
                        "warmup_run_ids": warmup_ids,
                        "run_ids": measured_ids,
                        "metrics": {
                            "browser_ttff": {
                                "status": "ok",
                                "samples": measured_samples,
                                "summary": {"count": MEASURED_RUNS, "p95": 418.05},
                            }
                        },
                        "quality_status": "pending",
                        "browser_benchmark_client_id": f"browser-client-{variant}",
                        "sample_id": sample_id,
                        "sample_label": "canonical sample",
                        "first_frame_audio_mode": "legacy-muted",
                        "browser_audio_mode": "silent_benchmark",
                        "kv_active_range": True,
                        "benchmark_key": benchmark_key,
                        "mask": mask,
                    }
                }
            }
        },
    }


def test_offline_browser_batch_aggregates_server_metrics_without_new_runs(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    summary = _persisted_browser_summary(root)

    matrix = aggregate_browser_batch_artifacts([summary], root)
    cell = matrix["resolutions"]["256x416"]["variants"]["E"]
    expected_audio_hash = file_sha256(root / "measured-0" / "input_audio.wav")
    assert matrix["configuration"]["audio_sha256"] == expected_audio_hash
    assert cell["audio_sha256"] == expected_audio_hash
    assert cell["sample_id"] == f"avatar-1:{expected_audio_hash[:16]}"
    assert cell["first_frame_audio_mode"] == "legacy-muted"
    assert cell["browser_audio_mode"] == "silent_benchmark"
    assert cell["kv_active_range"] is True
    assert cell["benchmark_key"] == (
        "E:legacy-muted:silent_benchmark:kv_active_range=true"
    )
    assert cell["mask"]["image_sha256"] == "image-sha"
    assert cell["measured_run_count"] == MEASURED_RUNS
    assert cell["cold"] is False
    assert cell["measured_cold_states"] == [False] * MEASURED_RUNS
    assert cell["metrics"]["server_emit"]["summary"]["count"] == MEASURED_RUNS
    assert cell["metrics"]["server_emit"]["samples"] == [
        200.0 + index for index in range(MEASURED_RUNS)
    ]
    assert cell["metrics"]["browser_ttff"]["summary"]["count"] == MEASURED_RUNS
    assert cell["browser_benchmark"]["measured_run_ids"] == [
        f"measured-{index}" for index in range(MEASURED_RUNS)
    ]
    assert matrix["resolutions"]["256x416"]["winner"] == "E"
    assert matrix["resolutions"]["256x416"]["steady"]["status"] == "N/A"
    assert matrix["cohort"] == "partial"
    assert matrix["resolutions"]["256x416"]["cohort_provenance"] == {
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact@fixed",
    }

    (root / "measured-19" / "input_audio.wav").write_bytes(b"different audio")
    with pytest.raises(ValueError, match="share one configuration"):
        aggregate_browser_batch_artifacts([summary], root)


def test_offline_browser_batch_rejects_summary_mode_identity_conflict(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    summary = _persisted_browser_summary(root)
    summary["resolutions"]["256x416"]["variants"]["E"][
        "browser_audio_mode"
    ] = "audible_live"
    with pytest.raises(ValueError, match="group/cell browser_audio_mode identity mismatch"):
        aggregate_browser_batch_artifacts([summary], root)


def test_offline_browser_batch_rejects_dirty_or_missing_provenance(tmp_path):
    dirty_root = tmp_path / "dirty-runs"
    dirty_root.mkdir()
    dirty_summary = _persisted_browser_summary(dirty_root, git_dirty=True)
    with pytest.raises(ValueError, match="no clean provenance"):
        aggregate_browser_batch_artifacts([dirty_summary], dirty_root)

    missing_root = tmp_path / "missing-runs"
    missing_root.mkdir()
    missing_summary = _persisted_browser_summary(missing_root)
    metrics_path = missing_root / "measured-0" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    del metrics["metadata"]
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="no clean provenance"):
        aggregate_browser_batch_artifacts([missing_summary], missing_root)


@pytest.mark.parametrize(
    ("second_revision", "second_model"),
    [("e" * 40, "liveact@fixed"), ("f" * 40, "different-model")],
)
def test_offline_browser_batch_rejects_cross_variant_git_or_model_mix(
    tmp_path, second_revision, second_model
):
    root = tmp_path / "mixed-runs"
    root.mkdir()
    e_summary = _persisted_browser_summary(root, variant="E", prefix="e-")
    j_summary = _persisted_browser_summary(
        root,
        variant="J",
        prefix="j-",
        git_revision=second_revision,
        model_revision=second_model,
    )
    with pytest.raises(ValueError, match="different Git/model revisions"):
        aggregate_browser_batch_artifacts([e_summary, j_summary], root)


def test_offline_browser_summary_cli_writes_matrix(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    summary = _persisted_browser_summary(root)
    summary_path = tmp_path / "browser-summary.json"
    output = tmp_path / "matrix.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    assert benchmark_main([
        "--from-browser-summary",
        str(summary_path),
        "--artifact-root",
        str(root),
        "--output",
        str(output),
    ]) == 0
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["source"] == "persisted_browser_batch_run_artifacts"
    assert persisted["resolutions"]["256x416"]["variants"]["E"]["status"] == "ok"


def _formal_report_benchmark(cell=None):
    return {
        "protocol": _protocol(),
        "configuration": _configuration(),
        "resolutions": {
            "256x416": {
                "resolution": [256, 416],
                "variants": {"E": cell} if cell is not None else {},
                "winner": "E",
                "steady": {"status": "N/A"},
            }
        },
    }


def test_report_reads_complete_late_audio_and_final_mp4_metrics(tmp_path):
    run_ids = []
    ttff_samples = []
    for index in range(MEASURED_RUNS):
        run_id = f"audio-measured-{index}"
        ttff = 400.0 + index
        _write_persisted_browser_run(
            tmp_path,
            run_id,
            phase="measured",
            index=index,
            browser_ttff=ttff,
            server_emit=200.0 + index,
        )
        browser_path = tmp_path / run_id / "browser-metrics.json"
        browser = json.loads(browser_path.read_text(encoding="utf-8"))
        browser[0].update({
            "audio_mode": "uploaded_audio_master",
            "audio_primed": True,
            "audio_playback_blocked": False,
            "audio_playback_start_ms": 300.0,
            "audio_sensitive_segment_ready_ms": 700.0,
            "audio_sensitive_first_frame_excluded": True,
            "audio_sensitive_claim_scope": "first_continuous_audio_conditioned_chunk",
            "hls_initial_alignment_ms": 3342.678,
            "audio_video_max_drift_ms": 12.0,
            "audio_video_hard_corrections": 1,
        })
        browser_path.write_text(json.dumps(browser), encoding="utf-8")
        metrics_path = tmp_path / run_id / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["metadata"] = {
            "final_video_media": {
                "av_start_delta_seconds": 0.01,
                "av_duration_delta_seconds": 0.02,
                "av_sync_within_250ms": True,
            }
        }
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        run_ids.append(run_id)
        ttff_samples.append(ttff)

    cell = {
        "status": "ok",
        "warmup_runs_discarded": WARMUP_RUNS,
        "measured_run_count": MEASURED_RUNS,
        "browser_benchmark": {"measured_run_ids": run_ids},
        "metrics": {
            "browser_ttff": {
                "status": "ok",
                "samples": ttff_samples,
                "summary": {
                    "count": MEASURED_RUNS,
                    "p95": 418.05,
                },
            }
        },
    }
    report = build_report(
        _formal_report_benchmark(cell), main_artifact_root=tmp_path
    )

    assert "### 浏览器声音启动与 A/V 同步审计" in report
    audio_row = next(
        line
        for line in report.splitlines()
        if line.startswith("| E | uploaded_audio_master")
    )
    assert "300.0/300.0 ms" in audio_row
    assert "700.0/700.0 ms" in audio_row
    assert "排除孤立首帧; first_continuous_audio_conditioned_chunk" in audio_row
    assert "3342.7/3342.7 ms" in audio_row
    assert "12.0/12.0 ms" in audio_row
    assert "20 / 1" in audio_row
    assert "0/20" in audio_row
    assert "sync 20/20" in audio_row
    assert "start delta 0.0/0.0 s" in audio_row
    assert "duration delta 0.0/0.0 s" in audio_row

    # One absent initial-join value invalidates both the join summary and all
    # steady A/V claims: drift without 20/20 proven handoffs is not comparable.
    browser_path = tmp_path / run_ids[-1] / "browser-metrics.json"
    browser = json.loads(browser_path.read_text(encoding="utf-8"))
    browser[0].pop("hls_initial_alignment_ms")
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    report = build_report(
        _formal_report_benchmark(cell), main_artifact_root=tmp_path
    )
    audio_row = next(
        line
        for line in report.splitlines()
        if line.startswith("| E | uploaded_audio_master")
    )
    assert (
        "first_continuous_audio_conditioned_chunk | N/A | N/A | N/A"
        in audio_row
    )

    # An independently absent late-upsert value likewise invalidates only its
    # own full-coverage summary.
    browser[0]["hls_initial_alignment_ms"] = 3342.678
    browser[0].pop("audio_playback_start_ms")
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    report = build_report(
        _formal_report_benchmark(cell), main_artifact_root=tmp_path
    )
    audio_row = next(
        line
        for line in report.splitlines()
        if line.startswith("| E | uploaded_audio_master")
    )
    assert "| N/A | 700.0/700.0 ms |" in audio_row

    # A silent visual-TTFF batch must never turn its initialized zero counters
    # into a claim of measured zero A/V drift.
    for run_id in run_ids:
        browser_path = tmp_path / run_id / "browser-metrics.json"
        browser = json.loads(browser_path.read_text(encoding="utf-8"))
        browser[0]["audio_mode"] = "silent_benchmark"
        browser[0].pop("hls_initial_alignment_ms", None)
        browser[0]["audio_video_max_drift_ms"] = 0.0
        browser[0]["audio_video_hard_corrections"] = 0
        browser_path.write_text(json.dumps(browser), encoding="utf-8")
    report = build_report(
        _formal_report_benchmark(cell), main_artifact_root=tmp_path
    )
    silent_row = next(
        line for line in report.splitlines() if line.startswith("| E | silent_benchmark")
    )
    columns = [value.strip() for value in silent_row.strip("|").split("|")]
    assert columns[5:8] == ["N/A", "N/A", "N/A"]


def _audio_sensitivity_report():
    return {
        "schema_version": 1,
        "status": "ok",
        "preconditions": {
            "variant_e": True,
            "same_avatar_id": True,
            "same_mask_revision": True,
            "same_resolution": True,
            "same_seed": True,
            "same_prompt": True,
            "input_audio_sha256_different": True,
        },
        "runs": {
            "a": {"run_id": "audio-a", "variant": "E", "resolution": [256, 416]},
            "b": {"run_id": "audio-b", "variant": "E", "resolution": [256, 416]},
        },
        "first_frame": {
            "exactly_identical": True,
            "person": {
                "status": "ok",
                "normalized_mae": 0.0,
                "changed_pixel_ratio": 0.0,
            },
        },
        "frames_2_plus": {
            "frame_count": 20,
            "person": {
                "normalized_mae": {"status": "ok", "p95": 0.002, "max": 0.003},
                "changed_pixel_ratio": {"status": "ok", "p95": 0.02, "max": 0.03},
            },
            "person_response": {"status": "pass", "detected": True},
        },
    }


def _timing(samples):
    return {
        "status": "measured",
        "unit": "ms",
        "samples": samples,
        "p50": samples[0],
        "p95": samples[0],
    }


def _first_frame_context_report(*, measurements=MEASURED_RUNS):
    samples = [400.0] * measurements
    timings = {
        "visual_first_frame_ready_ms": _timing(samples),
        "wan_stage0_ms": _timing(samples),
        "vae_first_latent_ms": _timing(samples),
        "jpeg_and_d2h_ms": _timing(samples),
        "vae_full_chunk_ms": _timing(samples),
        "first_chunk_host_ready_ms": _timing(samples),
        "bootstrap_21_frames_ready_ms": _timing(samples),
    }
    arm = {
        "warmup_count": WARMUP_RUNS,
        "measurement_count": measurements,
        "latency_valid": measurements == MEASURED_RUNS,
        "timings": timings,
        "peak_vram_bytes": 10 * 1024 ** 3,
        "final_mp4_audio": {
            "aac_audio": True,
            "av_start_delta_seconds": 0.01,
            "av_duration_delta_seconds": 0.02,
            "av_sync_within_250ms": True,
        },
    }
    return {
        "schema_version": 1,
        "latency_valid": True,
        "protocol": {
            "warmups": WARMUP_RUNS,
            "measurements": measurements,
            "compiled": True,
            "diagnostic_hooks": False,
        },
        "inputs": {"resolution": [256, 416]},
        "modes": {
            "t4-full-slice1": {
                "audio_a": dict(arm),
                "audio_b": dict(arm),
            },
            "t1-control": {
                "audio_a": dict(arm),
                "audio_b": dict(arm),
            },
        },
        "within_mode_audio_comparisons": {
            "t4-full-slice1": {
                "first_frame": {
                    "cross_audio_ssim": {"mean": 0.98},
                    "full_frame_difference": {"normalized_mae": 0.01},
                    "person_difference": {"normalized_mae": 0.02},
                },
                "person_audio_sensitivity": {
                    "first_audio_sensitive_frame_one_based": 1,
                    "continuous_audio_sensitive_onset_one_based": 2,
                },
                "first_audio_sensitive_visual_available": {
                    "status": "measured",
                    "p50_ms": 400.0,
                    "p95_ms": 400.0,
                    "timing_field": "visual_first_frame_ready_ms",
                },
                "continuous_audio_sensitive_segment_available": {
                    "status": "measured",
                    "p50_ms": 800.0,
                    "p95_ms": 800.0,
                    "timing_field": "first_chunk_host_ready_ms",
                },
            }
        },
        "against_t1_control": {
            "t4-full-slice1": {
                "audio_a": {
                    "full_frame_ssim": {"mean": 0.9, "p95": 0.95},
                    "first_frame_difference": {"normalized_mae": 0.02},
                    "mean_normalized_mae": 0.03,
                },
                "audio_b": {
                    "full_frame_ssim": {"mean": 0.91, "p95": 0.96},
                    "first_frame_difference": {"normalized_mae": 0.021},
                    "mean_normalized_mae": 0.031,
                },
            }
        },
    }


def test_report_integrates_audio_sensitivity_static_plan_and_formal_t4_context():
    benchmark = _formal_report_benchmark()
    plan = {
        "schema_version": 1,
        "standalone_gpu_arm": True,
        "spec": {
            "name": "t4-full-slice1",
            "dit_query_latents": 4,
            "first_jpeg_decode_latents": 1,
            "full_chunk_decode_latents": 4,
            "computes_future_video_latents_before_jpeg": True,
            "video_kv_source": "four-current-video-latents-noncausal",
        },
    }
    report = build_report(
        benchmark,
        audio_sensitivity_reports=[_audio_sensitivity_report()],
        first_frame_context_reports=[_first_frame_context_report()],
        first_frame_plans=[plan],
    )

    assert "两段不同音频的因果敏感性检查" in report
    assert "| 256x416 | 是 | 0.000000 / 0.000000 | 20 |" in report
    assert "设计/审计，非实测" in report
    assert "| t4-full-slice1 | 4 | 1 | 4 | 是 |" in report
    assert "t4-full-slice1 / audio_a | formal 2+20 | 400.0/400.0 ms" in report
    assert "AAC; start delta 0.010s; duration delta 0.020s; pass" in report
    assert "| 256x416 | t4-full-slice1 | 0.980000 | 0.010000/0.020000 | 1 | 2 |" in report
    assert "0.900000/0.950000 | 0.020000 | 0.030000" in report


def test_short_uncompiled_context_probe_is_never_rendered_as_formal_p95():
    short = _first_frame_context_report(measurements=3)
    report = build_report(
        _formal_report_benchmark(),
        first_frame_context_reports=[short],
    )

    assert "t4-full-slice1 / audio_a | N/A | N/A | N/A" in report
    assert "formal 2+20" not in report


def test_report_cli_accepts_supplementary_audio_and_first_frame_json(tmp_path):
    benchmark_path = tmp_path / "benchmark.json"
    audio_path = tmp_path / "audio-sensitivity.json"
    context_path = tmp_path / "first-frame-context.json"
    plan_path = tmp_path / "first-frame-plan.json"
    output_path = tmp_path / "report.md"
    benchmark_path.write_text(json.dumps(_formal_report_benchmark()), encoding="utf-8")
    audio_path.write_text(json.dumps(_audio_sensitivity_report()), encoding="utf-8")
    context_path.write_text(json.dumps(_first_frame_context_report()), encoding="utf-8")
    plan_path.write_text(
        json.dumps({
            "schema_version": 1,
            "spec": {
                "name": "t1-audio-kv4",
                "dit_query_latents": 1,
                "first_jpeg_decode_latents": 1,
                "full_chunk_decode_latents": 1,
            },
        }),
        encoding="utf-8",
    )

    assert report_main([
        "--benchmark", str(benchmark_path),
        "--audio-sensitivity", str(audio_path),
        "--first-frame-context", str(context_path),
        "--first-frame-plan", str(plan_path),
        "--output", str(output_path),
    ]) == 0
    report = output_path.read_text(encoding="utf-8")
    assert "声音响应与首帧上下文专项" in report
    assert "t1-audio-kv4" in report
