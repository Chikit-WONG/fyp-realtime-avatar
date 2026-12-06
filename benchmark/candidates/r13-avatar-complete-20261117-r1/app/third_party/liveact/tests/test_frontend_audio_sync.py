import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = (ROOT / "static" / "experiment.js").read_text(encoding="utf-8")
HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "experiment.css").read_text(encoding="utf-8")
DEMO = (ROOT / "demo.py").read_text(encoding="utf-8")


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_click_primes_uploaded_audio_before_the_first_network_await():
    run = _function_source("startCurrentRun", "resetRunState")
    assert run.index("primeLiveAudioFromGesture()") < run.index('await fetch("/api/runs"')
    assert "await state.run.audioPrimePromise" not in run
    prime = _function_source("primeLiveAudioFromGesture", "prepareSilentBatchAudio")
    assert "audio.muted = true" in prime
    assert "prime = audio.play()" in prime
    assert "Promise.race([attempt, timeout])" in prime
    assert "AUDIO_PRIME_TIMEOUT_MS" in prime
    assert "audio.muted = !state.run.firstFramePainted" in prime


def test_audio_is_content_addressed_before_click_and_runs_submit_only_its_id():
    selected = _function_source("onAudioSelected", "releaseUploadedAudioUrl")
    run = _function_source("startCurrentRun", "resetRunState")
    readiness = _function_source("updateRunReadiness", "onRunSubmitted")

    assert 'await fetch("/api/audios"' in selected
    assert "record.audio_id" in selected
    assert 'state.audio.status = "ready"' in selected
    assert 'form.append("audio_id", state.audio.id)' in run
    assert 'form.append("audio", audio, audio.name)' not in run
    assert 'form.append("audio_upload_to_ready_ms"' in run
    assert 'state.audio.status === "ready"' in readiness


def test_visual_ttff_uses_the_actual_submit_timestamp_before_run_reset_work():
    submit = _function_source("onRunSubmitted", "deferred")
    run = _function_source("startCurrentRun", "resetRunState")
    assert submit.index("const clickTiming") < submit.index("event.preventDefault()")
    assert "startCurrentRun({ waitForLifecycle: false, clickTiming })" in submit
    assert run.index("const invocationTiming") < run.index("resetRunState()")
    assert "state.run.clickPerfMs = invocationTiming.perfMs" in run


def test_browser_batch_quiesces_previous_hls_before_next_click_timestamp():
    batch = _function_source("startBrowserBatch", "quiesceCompletedBatchTransport")
    quiesce = _function_source("quiesceCompletedBatchTransport", "closeRunTransport")
    run = _function_source("startCurrentRun", "resetRunState")
    hls = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")

    first_quiesce = batch.index("await quiesceCompletedBatchTransport()")
    click_timing = batch.index("const clickTiming =")
    run_start = batch.index("const result = await startCurrentRun")
    completed_quiesce = batch.rindex("await quiesceCompletedBatchTransport()")
    assert first_quiesce < click_timing < run_start < completed_quiesce
    assert batch.count("await quiesceCompletedBatchTransport()") == 2
    assert "clickTiming," in batch
    assert "transportQuiesced: true" in batch

    assert quiesce.index("await state.run.browserMetricsPost") < quiesce.index(
        "closeRunTransport()"
    ) < quiesce.index("await nextPaint()")
    assert "if (transportQuiesced) resetRunState({ transportQuiesced: true });" in run
    assert "else resetRunState();" in run
    assert 'state.run.audioMode === "silent_benchmark"' in hls
    assert 'addEventLog(\n        "hls_skipped"' in hls
    assert hls.index('state.run.audioMode === "silent_benchmark"') < hls.index(
        "state.run.firstFramePainted"
    )


def test_audible_playback_starts_only_after_confirmed_canvas_paint():
    paint = _function_source("paintFirstFrame", "decodeImageBlob")
    assert paint.index('addEventLog("canvas_paint"') < paint.index(
        "requestAudibleAudioAfterFirstPaint()"
    )
    assert 'id="liveAudio"' in HTML
    assert "LiveAct 只驱动画面，不合成声音" in HTML
    binding = _function_source("bindLiveAudioTransport", "setLiveAudioStatus")
    assert "!state.run.firstFramePainted" in binding
    assert 'addEventLog("audio_waiting"' in binding
    assert "audio.pause();\n        audio.currentTime = 0;" in binding
    assert "state.run.running || state.batch.running" in binding
    assert "preview.pause()" in binding


def test_hls_remains_video_only_and_follows_uploaded_audio_clock():
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    sync = _function_source("syncLiveVideoToAudio", "startLiveDriftMonitor")
    assert "syncLiveVideoToAudio({ force: true })" in switch
    assert "video.muted = true" in switch
    assert "audio.currentTime" in sync
    assert "LIVE_DRIFT_HARD_SECONDS" in sync
    assert "'-an', '-c:v', 'libx264'" in DEMO


def test_hls_initial_join_aligns_before_reveal_and_is_not_steady_drift():
    align = _function_source("alignInitialHlsToAudio", "syncLiveVideoToAudio")
    sync = _function_source("syncLiveVideoToAudio", "startLiveDriftMonitor")
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    merge = _function_source("mergeBrowserMediaFields", "queueBrowserMetricsPost")
    post = _function_source("postBrowserMetrics", "switchToHls")

    assert "const initialTarget = seekableAudioTarget(video, initialAudioTime)" in align
    assert "const initialOffsetMs = Math.abs(initialAudioTime - video.currentTime) * 1000" in align
    assert "const synchronizedStartWaitMs = performance.now() - state.run.clickPerfMs" in align
    assert "state.run.hlsInitialAlignmentMs = synchronizedStartWaitMs" in align
    assert "const finalTarget = seekableAudioTarget(video, finalAudioTime)" in align
    assert "finalResidual = Math.abs(finalAudioTime - video.currentTime)" in align
    assert "finalResidual = Math.abs(finalTarget - video.currentTime)" not in align
    assert "state.run.audioPlaybackStartEpochMs === null" in align
    assert "audio.paused" in align
    assert "audio.muted" in align
    assert align.index("await seekHlsVideoOnce(video, target, isCurrentTransport)") < align.index(
        "state.run.hlsInitialAlignmentComplete = true"
    )
    assert "if (isCurrentTransport()) state.run.syncingVideoSeek = false" in align
    assert "audioVideoMaxDriftMs" not in align
    assert "audioVideoHardCorrections" not in align

    assert sync.index(
        "state.run.hlsUrl && !state.run.hlsInitialAlignmentComplete"
    ) < sync.index("const rawDriftMs")
    assert switch.index(
        "await alignInitialHlsToAudio(video, isCurrentTransport)"
    ) < switch.index('video.classList.add("is-visible")')
    assert "if (state.run.hlsInitialAlignmentComplete) syncLiveVideoToAudio" in switch
    assert "record.hlsInitialAlignmentMs = state.run.hlsInitialAlignmentMs" in merge
    assert "hls_initial_alignment_ms: values.hlsInitialAlignmentMs" in post
    assert 'values.audioMode === "uploaded_audio_master"' in post
    assert "alignedUploadedAudio ? values.audioVideoMaxDriftMs : null" in post


def test_hls_uses_a_delayed_common_start_and_retries_buffer_growth_boundedly():
    target = _function_source("seekableAudioTarget", "alignInitialHlsToAudio")
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    request = _function_source("requestAudibleAudioAfterFirstPaint", "onLiveAudioPlaying")

    assert "!video.seekable?.length" in target
    assert "requested < start" in target
    assert "requested > end" in target
    assert "seekableTarget(video, requested)" not in target
    assert "function synchronizedHlsStartTarget" in target
    assert "const target = start + 0.02" in target
    assert "Math.min(4, Math.max(1, duration * 0.5))" in target
    assert "duration - target - 0.04" in target

    assert 'state.run.audioMode === "uploaded_audio_master"' in switch
    assert "state.run.audioPlaybackStartEpochMs !== null" in switch
    assert "!audio.paused" in switch
    assert "!audio.muted" in switch
    assert '["playing", "canplay", "seeked"]' in switch
    for event_name in ("loadeddata", "loadedmetadata", "canplay", "progress", "durationchange"):
        assert f'"{event_name}"' in switch
    assert "HLS_INITIAL_ALIGNMENT_RETRY_MS" in switch
    assert "HLS_PREBUFFER_RETRY_MIN_MS" in switch
    assert "duration * 2000" in switch
    assert "HLS_PLAYBACK_ALIGNMENT_RETRY_WINDOW_MS" in switch
    assert "保留 Canvas 首帧" in switch
    assert "audio.currentTime = synchronizedTarget" in switch
    assert "requiredInitialHlsBufferSeconds(audio, synchronizedTarget)" in switch
    assert "hlsBufferedAheadSeconds(video, synchronizedTarget)" in switch
    attempt = switch[switch.index("async function attemptAlignment"):]
    assert attempt.index("availablePrebuffer + 0.001 < requiredPrebuffer") < attempt.index(
        "await audio.play()"
    )
    assert "await seekHlsVideoOnce(video, synchronizedTarget" in switch
    assert attempt.index("state.run.hlsSynchronizedStartPrepared = true") < attempt.index(
        "await audio.play()"
    )
    assert "startPosition: 0" in switch
    assert "liveMaxLatencyDurationCount: 100000" in switch
    assert "maxLiveSyncPlaybackRate: 1" in switch
    assert "lowLatencyMode: false" in switch
    assert "BUFFER_APPENDED" in switch
    assert switch.index("await alignInitialHlsToAudio") < switch.index(
        'video.classList.add("is-visible")'
    )
    assert "state.run.hlsAlignmentCleanup = cleanupAlignment" in switch
    assert "state.run.audioStartRequested = true" in request
    assert "state.run.hlsAlignmentKick" in request
    assert "audio.play()" not in request
    assert 'id="hlsAlignmentMetric"' in HTML
    assert "真实 A/V 偏差 ≤ 80ms" in HTML
    assert 'id="hlsBufferMetric"' in HTML


def test_hls_alignment_waits_through_generation_stalls_then_kicks_on_completion():
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    complete = _function_source("completeRun", "failRun")
    attempt = switch[switch.index("async function attemptAlignment"):]

    assert "HLS_RUNNING_ALIGNMENT_EXTENSION_MS" in attempt
    assert "if (state.run.running)" in attempt
    assert "hls_alignment_waiting_for_generation" in attempt
    assert attempt.index("if (state.run.running)") < attempt.index(
        "giveUpInitialAlignment()"
    )
    assert "state.run.hlsTransportFailed = true" in switch[
        switch.index("function giveUpInitialAlignment"):
        switch.index("function scheduleAlignment")
    ]
    assert 'scheduleBrowserMetricsUpdate("hls_initial_alignment_failed")' in switch
    assert complete.index("state.run.running = false") < complete.index(
        "state.run.hlsAlignmentKick()"
    )


def test_hls_underflow_pauses_audio_clock_and_recovers_without_user_pause_recursion():
    binding = _function_source("bindLiveAudioTransport", "setLiveAudioStatus")
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    close = _function_source("closeRunTransport", "setRunStatus")

    assert '["waiting", "stalled"]' in switch
    assert "function onVideoBufferStarved" in switch
    assert "state.run.hlsBufferingAudioPause = true" in switch
    starvation = switch[
        switch.index("function onVideoBufferStarved"):
        switch.index("function onBufferRecoverySignal")
    ]
    assert "hlsBufferedAheadSeconds(video, audio.currentTime)" in starvation
    assert "bufferedAhead + 0.001 >= lowWater" in starvation
    assert switch.index("state.run.hlsBufferingAudioPause = true") < switch.index(
        "audio.pause()"
    )
    assert "function recoverBufferedPlayback" in switch
    assert "HLS_RECOVERY_MIN_BUFFER_SECONDS" in switch
    recovery = switch[
        switch.index("async function recoverBufferedPlayback"):
        switch.index("function cleanupAlignment")
    ]
    assert recovery.index("await seekHlsVideoOnce(video, target") < recovery.index(
        "state.run.hlsBufferingAudioPause = false"
    ) < recovery.index("await audio.play()")
    assert "onAlignmentSignal();" in switch
    assert "onBufferRecoverySignal();" in switch
    assert "state.run.hlsBufferRecoveryCleanup = cleanupBufferRecovery" in switch
    assert "state.run.hlsBufferRecoveryKick = onBufferRecoverySignal" in switch

    pause_handler = binding[binding.index('audio.addEventListener("pause"'):]
    assert "if (state.run.hlsBufferingAudioPause)" in pause_handler
    assert pause_handler.index("if (state.run.hlsBufferingAudioPause)") < pause_handler.index(
        'setLiveAudioStatus("paused"'
    )
    assert "state.run.hlsBufferRecoveryKick" in binding
    assert "state.run.hlsBufferRecoveryCleanup" in close


def test_fatal_or_native_hls_error_atomically_falls_back_and_stops_audio():
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    fallback = switch[
        switch.index("function fallbackToCanvas"):
        switch.index("function alignmentAudioIsPlaying")
    ]

    for required in (
        "cleanupAlignment()",
        "cleanupBufferRecovery()",
        "stopLiveDriftMonitor()",
        "state.run.hlsBufferingAudioPause = false",
        "state.run.hlsInitialAlignmentComplete = false",
        "state.run.hlsTransportFailed = true",
        "state.run.hlsSynchronizedStartPrepared = false",
        "state.run.hlsSynchronizedStartTarget = null",
        "state.run.audioAudibleRequested = false",
        "audio.pause()",
        "commandVideoPause(video)",
        'video.classList.remove("is-visible")',
        "state.run.hlsUrl = null",
        'setLiveAudioStatus("paused"',
        'scheduleBrowserMetricsUpdate("hls_transport_failed")',
    ):
        assert required in fallback

    assert fallback.index("state.run.audioAudibleRequested = false") < fallback.index(
        "audio.pause()"
    )
    assert "state.run.hlsInitialAlignmentMs = null" not in fallback
    assert fallback.index("state.run.hlsTransportFailed = true") < fallback.index(
        'scheduleBrowserMetricsUpdate("hls_transport_failed")'
    )
    assert 'fallbackToCanvas(`${data.type}: ${data.details}`, hls)' in switch
    assert 'fallbackToCanvas("原生 HLS 加载失败")' in switch
    assert "hlsInstance.destroy()" in fallback
    assert "if (state.run.hls === hlsInstance) state.run.hls = null" in fallback


def test_silent_batch_skips_hls_before_any_initial_alignment_work():
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    assert switch.index('state.run.audioMode === "silent_benchmark"') < switch.index(
        "state.run.hlsInitialAlignmentComplete = false"
    )


def test_pause_seek_and_drift_controls_use_audio_as_live_master():
    binding = _function_source("bindLiveAudioTransport", "setLiveAudioStatus")
    assert 'audio.addEventListener("pause"' in binding
    assert 'audio.addEventListener("seeking"' in binding
    assert 'video.addEventListener("seeking"' in binding
    monitor = _function_source("startLiveDriftMonitor", "stopLiveDriftMonitor")
    assert "syncLiveVideoToAudio()" in monitor
    assert "LIVE_DRIFT_MONITOR_INTERVAL_MS" in monitor
    assert "hlsBufferedAheadSeconds" in monitor
    assert "state.run.hlsBufferStarvationKick" in monitor
    assert "const LIVE_DRIFT_HARD_SECONDS = 0.18" in SCRIPT
    assert "const LIVE_DRIFT_MONITOR_INTERVAL_MS = 75" in SCRIPT
    assert "const HLS_BUFFER_LOW_WATER_SECONDS = 0.4" in SCRIPT


def test_hls_buffer_gates_use_real_contiguous_buffer_not_seekable_timeline():
    buffered = _function_source("hlsBufferedAheadSeconds", "hlsSeekableAheadSeconds")
    seekable = _function_source("hlsSeekableAheadSeconds", "requiredInitialHlsBufferSeconds")
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")

    assert "video.buffered" in buffered
    assert "video.seekable" not in buffered
    assert "video.seekable" in seekable
    assert "hlsBufferedAheadSeconds(video, synchronizedTarget)" in switch
    assert "hlsBufferedAheadSeconds(video, audio.currentTime)" in switch
    assert "hlsSeekableAheadSeconds(video, synchronizedTarget)" in switch


def test_gallery_has_exactly_one_switchable_audio_master():
    controls = _function_source("bindMatrixControls", "replaceFilterOptions")
    play = _function_source("playMatrixPlayback", "pauseMatrixPlayback")
    master = _function_source("applyMatrixAudioMaster", "bindLiveForm")
    assert "video.muted = !selected" in master
    assert "selectedCount === 0" in master
    assert "button.dataset.audioKey === state.matrix.audioKey" in master
    assert "[master, ...state.galleryVideos.filter" in play
    assert play.index("const master =") < play.index("const attempts =")
    assert 'playMatrixPlayback()' in controls
    assert 'id="matrixAudioStatus"' in HTML


def test_every_video_surface_has_an_explicit_media_driven_play_button():
    helper = _function_source("attachVideoPlayButton", "syncClock")
    init = _function_source("init", "bindTabs")
    specialist = _function_source("createFirstFrameSpecialistArm", "formatSpecialistMs")
    matrix = _function_source("createMatrixCard", "createOverlayImage")

    assert 'button.type = "button"' in helper
    assert 'button.dataset.role = "video-play-toggle"' in helper
    assert 'button.setAttribute("aria-controls", video.id)' in helper
    assert 'button.setAttribute("aria-pressed", String(playing))' in helper
    assert 'button.setAttribute("aria-label", `${action}：${label}`)' in helper
    for event_name in ("play", "playing", "pause", "ended", "emptied"):
        assert f'"{event_name}"' in helper
    for action in ("播放", "暂停", "重播"):
        assert action in helper
    assert helper.index("video.currentTime = 0") < helper.index(
        "const result = onPlay ? onPlay(video) : video.play()"
    )
    assert "await Promise.resolve(result)" in helper

    assert 'attachVideoPlayButton($("#liveVideo")' in init
    assert 'container: $("#outputStage")' in init
    assert 'video.classList.contains("is-visible")' in init
    assert 'playerShell.className = "video-control-shell"' in specialist
    assert "attachVideoPlayButton(player" in specialist
    assert "attachVideoPlayButton(video" in matrix
    assert "playSingleMatrixVideo(video, audioKey)" in matrix
    assert "onPause: () => video.pause()" in matrix

    assert ".video-play-button" in CSS
    assert ".video-play-button:focus-visible" in CSS
    assert "z-index: 8" in CSS
    assert ".video-play-button[hidden]" in CSS
    assert "min-height: 44px" in CSS


def test_matrix_card_buttons_play_only_the_selected_video_and_sound_master():
    card = _function_source("createMatrixCard", "createOverlayImage")
    align = _function_source("alignMatrixTimes", "playSingleMatrixVideo")
    single = _function_source("playSingleMatrixVideo", "playMatrixPlayback")
    sync = _function_source("playMatrixPlayback", "pauseMatrixPlayback")
    pause = _function_source("pauseMatrixPlayback", "disposeMatrixVideos")
    master = _function_source("selectMatrixAudioMaster", "applyMatrixAudioMaster")

    assert "同步全部版本" not in card
    assert "playSingleMatrixVideo(video, audioKey)" in card
    assert "if (!state.matrix.syncPlayback) return" in align
    assert "state.matrix.syncPlayback = false" in single
    assert "selectMatrixAudioMaster(audioKey)" in single
    assert "state.galleryVideos.forEach((other)" in single
    assert "if (other !== video) other.pause()" in single
    assert single.index("other.pause()") < single.index("return video.play()")
    assert "applyMatrixAudioMaster()" in single
    assert "return video.play()" in single
    assert "currentTime" not in single

    assert "state.matrix.syncPlayback = true" in sync
    assert "ordered.map((video) => video.play()" in sync
    assert "return Promise.all(attempts)" in sync
    assert "state.matrix.syncPlayback = false" in pause
    assert "const syncPlayback = state.matrix.syncPlayback" in master
    assert "if (syncPlayback && timelineLeader" in master
    assert "if (syncPlayback && previousPlaying && nextLeader.paused)" in master


def test_each_matrix_video_has_an_independent_draggable_timeline():
    card = _function_source("createMatrixCard", "createMatrixVideoTransport")
    transport = _function_source("createMatrixVideoTransport", "createOverlayImage")

    assert "createMatrixVideoTransport(video, item.variant)" in card
    assert "card.append(head, media, transport, foot)" in card
    assert 'scrubber.type = "range"' in transport
    assert 'scrubber.dataset.role = "matrix-video-timeline"' in transport
    assert 'scrubber.setAttribute("aria-label", `${variant} 视频独立进度`)' in transport
    assert 'scrubber.addEventListener("input", seekOnlyThisVideo)' in transport
    assert 'scrubber.addEventListener("pointerdown"' in transport
    assert 'scrubber.addEventListener("pointermove"' in transport
    assert 'scrubber.addEventListener("change", finishScrubbing)' in transport
    assert 'scrubber.addEventListener("pointerup"' in transport
    assert "scrubber.getBoundingClientRect()" in transport
    assert "event.clientX - bounds.left" in transport
    assert "scrubber.setPointerCapture?.(event.pointerId)" in transport
    assert "scrubber.releasePointerCapture(event.pointerId)" in transport
    assert "if (scrubbing) return" in transport
    assert "window.requestAnimationFrame" in transport
    assert "state.matrix.syncPlayback = false" in transport
    assert "video.currentTime = Math.min(Math.max(nextTime, 0), total)" in transport
    assert "state.galleryVideos" not in transport
    for event_name in ("loadedmetadata", "durationchange", "timeupdate", "seeked", "ended"):
        assert f'"{event_name}"' in transport

    assert ".matrix-video-transport" in CSS
    assert '.matrix-video-transport input[type="range"]' in CSS
    assert '.matrix-video-transport input[type="range"]:focus-visible' in CSS


def test_live_play_button_keeps_uploaded_audio_as_the_master_clock():
    init = _function_source("init", "bindTabs")
    assert 'state.run.audioMode === "uploaded_audio_master"' in init
    assert "state.run.firstFramePainted" in init
    assert "state.run.hlsInitialAlignmentComplete" in init
    assert "state.run.audioAudibleRequested = true" in init
    assert "audio.muted = false" in init
    assert "return audio.play()" in init
    assert "audio.pause()" in init


def test_gallery_disposes_old_media_elements_before_rerendering():
    render = _function_source("renderMatrix", "createMatrixCard")
    dispose = _function_source("disposeMatrixVideos", "selectMatrixAudioMaster")
    assert "disposeMatrixVideos()" in render
    assert 'video.removeAttribute("src")' in dispose
    assert "video.muted = true" in dispose
    assert "video.load()" in dispose


def test_uploaded_audio_object_url_survives_runs_but_is_replaced_and_released():
    selected = _function_source("onAudioSelected", "releaseUploadedAudioUrl")
    released = _function_source("releaseUploadedAudioUrl", "bindLiveAudioTransport")
    assert selected.index("releaseUploadedAudioUrl()") < selected.index("URL.createObjectURL(file)")
    assert 'media.removeAttribute("src")' in released
    assert "const objectUrl = state.audio.objectUrl" in released
    assert "URL.revokeObjectURL(objectUrl)" in released
    assert "state.audio.objectUrl = null" in released
    assert 'window.addEventListener("beforeunload", releaseUploadedAudioUrl' in SCRIPT
    assert 'window.addEventListener("pagehide"' in SCRIPT
    assert "if (!event.persisted) releaseUploadedAudioUrl()" in SCRIPT
    reset = _function_source("resetRunState", "openRunEvents")
    assert "releaseUploadedAudioUrl" not in reset


def test_previous_run_sse_cannot_switch_the_new_run_media_transport():
    events = _function_source("openRunEvents", "handleRunEvent")
    assert "const generation = state.run.generation" in events
    assert "generation !== state.run.generation || source !== state.run.source" in events


def test_run_lifecycle_locks_inputs_and_mask_against_mid_run_audio_replacement():
    lock = _function_source("updateRunFormLocks", "updateRunReadiness")
    assert "state.run.running || state.batch.running" in lock
    for selector in (
        "#avatarFile", "#audioFile", "#variantSelect", "#resolutionSelect",
        "#promptInput", "#seedInput",
    ):
        assert selector in lock
    assert '$("#maskEditor").disabled = locked' in lock
    assert '$("#audioPreview").controls = !locked' in lock
    audio_selected = _function_source("onAudioSelected", "releaseUploadedAudioUrl")
    assert "state.run.running || state.batch.running" in audio_selected


def test_autoplay_rejection_or_stall_falls_back_to_visible_manual_controls():
    prime = _function_source("primeLiveAudioFromGesture", "prepareSilentBatchAudio")
    binding = _function_source("bindLiveAudioTransport", "setLiveAudioStatus")
    switch = _function_source("switchToHls", "flushPendingHlsAfterFirstPaint")
    blocked = _function_source("markLiveAudioBlocked", "commandVideoPause")
    assert 'status: "timeout"' in prime
    assert 'status: "rejected"' in prime
    assert 'setLiveAudioStatus("blocked"' in prime
    assert 'setLiveAudioStatus("blocked"' in blocked
    assert 'audio.addEventListener("error"' in binding
    assert "MediaError" in binding
    assert "await audio.play()" in switch
    assert "markLiveAudioBlocked(error)" in switch
    assert '"CANVAS · AUDIO PLAY"' in switch
    assert "state.run.hlsSynchronizedStartPrepared" in binding
    assert 'id="liveAudio" controls' in HTML


def test_micro_first_frame_is_not_labelled_audio_sensitive():
    assert "first_audio_sensitive_segment_stage(plan)" in DEMO
    assert "1-latent 首帧不计作音频响应" in DEMO
    assert 'id="audioSegmentMetric"' in HTML


def test_final_mp4_maps_uploaded_audio_and_is_hard_validated():
    assert "'-map', '0:v:0', '-map', '1:a:0'" in DEMO
    assert "'-c:a', 'aac'" in DEMO
    assert "validate_final_mp4_audio(final_video_path)" in DEMO
    assert "'av_sync_within_250ms': final_video_media['av_sync_within_250ms']" in DEMO


def test_final_mp4_is_explicitly_capped_to_uploaded_audio_duration():
    duration_sources = set()
    for node in ast.walk(ast.parse(DEMO)):
        if not isinstance(node, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "final_duration_args"
            for target in node.targets
        ):
            continue
        call = node.value
        assert isinstance(call, ast.Call)
        assert isinstance(call.func, ast.Name)
        assert call.func.id == "ffmpeg_audio_duration_limit_args"
        assert len(call.args) == 1
        # Evaluate only the duration expression under uploaded-audio inputs;
        # streaming starts with a placeholder and gets remuxed after completion.
        duration = eval(
            compile(ast.Expression(call.args[0]), "<duration-argument>", "eval"),
            {"__builtins__": {}},
            {"streaming_audio": False, "audio_duration": 17.25,
             "audio_len_sec": 19.5, "placeholder_audio_duration": 2.0},
        )
        assert duration in {17.25, 19.5}
        duration_sources.add(duration)
    assert duration_sources == {17.25, 19.5}

    experiment_start = DEMO.index("save_command = [")
    experiment_end = DEMO.index("if self.rank == 0:", experiment_start)
    experiment_command = DEMO[experiment_start:experiment_end]
    legacy_start = DEMO.index("save_ffmpeg_cmd = [")
    legacy_end = DEMO.index(
        'print(f"[Generate][{task_id}] save_ffmpeg_cmd', legacy_start
    )
    legacy_command = DEMO[legacy_start:legacy_end]

    for command in (experiment_command, legacy_command):
        assert "*final_duration_args" in command
        assert command.index("*final_duration_args") < command.index("'-shortest'")
        assert command.index("*final_duration_args") < command.index("final_video_path")

    hls_start = DEMO.index("hls_command = [")
    hls_end = DEMO.index("save_command = [", hls_start)
    experiment_hls_command = DEMO[hls_start:hls_end]
    assert "'-an'" in experiment_hls_command
    assert "final_duration_args" not in experiment_hls_command
