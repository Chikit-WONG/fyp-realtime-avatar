from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = (ROOT / "static" / "experiment.js").read_text(encoding="utf-8")
HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_avatar_wall_clock_and_server_mask_cost_are_not_conflated():
    finish = _function_source("finishAvatarPreparation", "setAvatarStatus")
    assert "state.avatar.serverPrepareMs = firstFinite(" in finish
    assert "state.avatar.prepMs = Number.isFinite(state.avatar.prepStartedAt)" in finish
    assert "performance.now() - state.avatar.prepStartedAt" in finish
    assert '$("#prepMetric").textContent = formatMs(state.avatar.prepMs)' in finish
    assert '$("#maskPrepareMetric").textContent' in finish


def test_run_submission_snapshots_preparation_costs_outside_visual_ttff():
    run = _function_source("startCurrentRun", "resetRunState")
    for field in (
        "avatar_upload_to_ready_ms",
        "audio_upload_to_ready_ms",
        "mask_model_prepare_ms",
        "static_prepare_ms",
        "variant_prepare_ms",
    ):
        assert f'form.append("{field}"' in run
    paint = _function_source("paintFirstFrame", "decodeImageBlob")
    assert "const browserTtff = paintPerf - clickPerfMs" in paint
    assert "prepMs" not in paint
    assert "staticPrepareMs" not in paint


def test_completed_event_persists_click_to_complete_and_separate_cost_fields():
    complete = _function_source("completeRun", "failRun")
    merge = _function_source("mergeBrowserMediaFields", "queueBrowserMetricsPost")
    post = _function_source("postBrowserMetrics", "switchToHls")
    assert "state.run.runCompletedEpochMs = Date.now()" in complete
    assert "state.run.runCompletedEpochMs - state.run.clickEpochMs" in complete
    assert '$("#firstCompleteUseMetric").textContent' in complete
    assert complete.index("state.run.runCompletedEpochMs = Date.now()") < complete.index(
        'scheduleBrowserMetricsUpdate("run_completed_media_state")'
    )
    for field in (
        "record.runCompletedEpochMs",
        "record.firstCompleteUseMs",
        "record.avatarUploadToReadyMs",
        "record.audioUploadToReadyMs",
        "record.staticPrepareMs",
        "record.variantPrepareMs",
        "record.cold",
        "record.compileShapeMs",
    ):
        assert field in merge
    for field in (
        "run_completed_epoch_ms",
        "first_complete_use_ms",
        "avatar_upload_to_ready_ms",
        "audio_upload_to_ready_ms",
        "mask_model_prepare_ms",
        "static_prepare_ms",
        "variant_prepare_ms",
        "compile_shape_ms",
    ):
        assert f"{field}:" in post


def test_lifecycle_metrics_have_distinct_live_demo_cards():
    for element_id in (
        "prepMetric",
        "maskPrepareMetric",
        "audioPrepMetric",
        "requestAcceptedMetric",
        "staticPrepareMetric",
        "precomputeMetric",
        "firstCompleteUseMetric",
        "runColdMetric",
        "compileShapeMetric",
    ):
        assert f'id="{element_id}"' in HTML
    assert "first_complete_use_ms · 与视觉 TTFF 分开" in HTML
    assert "formal batch 不混入准备成本" in HTML


def test_hls_failure_keeps_immutable_alignment_but_invalidates_sync_claim():
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    fallback = switch[
        switch.index("function fallbackToCanvas"):
        switch.index("function alignmentAudioIsPlaying")
    ]
    post = _function_source("postBrowserMetrics", "switchToHls")
    assert "state.run.hlsTransportFailed = true" in fallback
    assert "state.run.hlsInitialAlignmentMs = null" not in fallback
    assert "&& !values.hlsTransportFailed" in post
    assert "hls_transport_failed: Boolean(values.hlsTransportFailed)" in post
