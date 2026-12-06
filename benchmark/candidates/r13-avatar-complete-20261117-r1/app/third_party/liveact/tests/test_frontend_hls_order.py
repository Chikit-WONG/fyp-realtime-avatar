from pathlib import Path


SCRIPT = (Path(__file__).parents[1] / "static" / "experiment.js").read_text(encoding="utf-8")


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_hls_waits_for_confirmed_canvas_paint_before_loading():
    switch_source = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    paint_source = _function_source("paintFirstFrame", "decodeImageBlob")

    wait_guard = switch_source.index("if (!state.run.firstFramePainted)")
    hls_load = switch_source.index('$("#stageTransport").textContent = "HLS LOADING"')
    canvas_confirmation = paint_source.index('addEventLog("canvas_paint"')
    hls_flush = paint_source.index("flushPendingHlsAfterFirstPaint()")

    assert wait_guard < hls_load
    assert canvas_confirmation < hls_flush


def test_hls_only_replaces_canvas_after_a_video_frame_is_decoded():
    switch_source = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")

    assert '"loadeddata", "loadedmetadata", "canplay", "progress"' in switch_source
    assert "await alignInitialHlsToAudio(video, isCurrentTransport)" in switch_source
    assert switch_source.index("await alignInitialHlsToAudio") < switch_source.index(
        'video.classList.add("is-visible")'
    )
    assert "MANIFEST_PARSED, startPlayback" in switch_source
    assert "MANIFEST_PARSED, revealVideo" not in switch_source


def test_reset_and_close_discard_hls_from_the_previous_run():
    reset_source = _function_source("resetRunState", "openRunEvents")
    close_source = _function_source("closeRunTransport", "setRunStatus")

    assert "state.run.pendingHlsUrl = null" in reset_source
    assert "state.run.pendingHlsUrl = null" in close_source


def test_hls_callbacks_are_scoped_to_the_current_run_and_url():
    switch_source = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")

    assert "if (state.run.hlsUrl === url) return" in switch_source
    assert "const generation = state.run.generation" in switch_source
    assert "generation === state.run.generation && state.run.hlsUrl === url" in switch_source
    assert switch_source.count("isCurrentTransport()") >= 8
    assert "state.run.hlsAlignmentCleanup = cleanupAlignment" in switch_source
    assert "cleanupAlignment()" in switch_source
