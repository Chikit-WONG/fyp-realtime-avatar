(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const sleep = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));
  const LIVE_DRIFT_SOFT_SECONDS = 0.08;
  // Keep the pre-correction drift metric honest, while correcting early enough
  // that a single monitor interval cannot normally cross the 250 ms UX limit.
  const LIVE_DRIFT_HARD_SECONDS = 0.18;
  const LIVE_DRIFT_MONITOR_INTERVAL_MS = 75;
  const AUDIO_PRIME_TIMEOUT_MS = 1200;
  const HLS_INITIAL_SEEK_TIMEOUT_MS = 1500;
  const HLS_INITIAL_ALIGNMENT_RETRY_MS = 150;
  const HLS_PREBUFFER_RETRY_MIN_MS = 15000;
  const HLS_RUNNING_ALIGNMENT_EXTENSION_MS = 3000;
  const HLS_PLAYBACK_ALIGNMENT_RETRY_WINDOW_MS = 6000;
  const HLS_BUFFER_LOW_WATER_SECONDS = 0.4;
  const HLS_RECOVERY_MIN_BUFFER_SECONDS = 1;

  const state = {
    gallery: [],
    galleryVideos: [],
    firstFrameSpecialist: {
      payload: null,
      resolution: "256x416",
      audioKey: null,
      media: [],
    },
    audio: {
      objectUrl: null,
      id: null,
      sha256: null,
      status: "empty",
      uploadMs: null,
      uploadToken: 0,
    },
    clock: {
      synced: false,
      offsetMs: null,
      uncertaintyMs: null,
      rttMs: null,
    },
    worker: {
      status: "loading",
      resolution: null,
      worldSize: null,
      error: "",
    },
    avatar: {
      id: null,
      revision: null,
      status: "empty",
      prepStartedAt: null,
      prepMs: null,
      serverPrepareMs: null,
      image: null,
      imageUrl: null,
      alpha: null,
      originalAlpha: null,
      history: [],
      dirty: false,
      tool: "brush",
      brush: "add",
      drawing: false,
      lastPoint: null,
      lassoPoints: [],
      lassoHover: null,
      pollToken: 0,
    },
    preparation: {
      id: null,
      status: "invalid",
      key: null,
      statusUrl: null,
      prepareMs: null,
      staticPrepareMs: null,
      staticOnly: null,
      startedPerfMs: null,
      pollToken: 0,
      message: "",
    },
    run: {
      generation: 0,
      id: null,
      running: false,
      source: null,
      hls: null,
      hlsUrl: null,
      pendingHlsUrl: null,
      clickPerfMs: null,
      clickEpochMs: null,
      acceptedEpochMs: null,
      requestToAcceptedMs: null,
      firstFrameFetchPerfMs: null,
      firstFrameTransport: null,
      firstFrameTransportBytes: null,
      firstFrameTransportMs: null,
      firstFrameInlineBase64Chars: null,
      jpegReceivedEpochMs: null,
      firstFramePaintEpochMs: null,
      firstFramePainted: false,
      eventCount: 0,
      serverEmitEpochMs: null,
      startPerfMs: null,
      startEpochMs: null,
      lifecycle: null,
      browserRecord: null,
      browserMetricsPost: Promise.resolve(),
      audioMode: "idle",
      audioPrimePromise: null,
      audioPrimed: false,
      audioStartRequested: false,
      audioAudibleRequested: false,
      audioPlaybackBlocked: false,
      audioPlaybackStartPerfMs: null,
      audioPlaybackStartEpochMs: null,
      audioSensitiveSegmentEpochMs: null,
      audioSensitiveSegmentReadyMs: null,
      audioSensitiveFirstFrameExcluded: null,
      audioSensitiveClaimScope: null,
      hlsInitialAlignmentMs: null,
      hlsInitialAlignmentComplete: false,
      hlsTransportFailed: false,
      hlsAlignmentFailed: false,
      hlsAlignmentFailureReason: null,
      hlsAlignmentCleanup: null,
      hlsAlignmentKick: null,
      hlsSynchronizedStartPrepared: false,
      hlsSynchronizedStartTarget: null,
      hlsPrebufferRequiredSeconds: null,
      hlsPrebufferAvailableSeconds: null,
      hlsBufferingAudioPause: false,
      hlsBufferRecoveryCleanup: null,
      hlsBufferRecoveryKick: null,
      hlsBufferStarvationKick: null,
      audioVideoMaxDriftMs: 0,
      audioVideoHardCorrections: 0,
      driftTimer: null,
      commandedVideoPlay: false,
      commandedVideoPause: false,
      syncingVideoSeek: false,
      runCompletedPerfMs: null,
      runCompletedEpochMs: null,
      firstCompleteUseMs: null,
      cold: null,
      compileShapeMs: null,
    },
    batch: {
      running: false,
      cancelRequested: false,
      rounds: [],
      summaryUrl: null,
      exportUrl: null,
      clientId: null,
    },
    matrix: {
      seeking: false,
      syncPlayback: false,
      faceZoom: false,
      diffMode: false,
      maskMode: false,
      cohortKey: null,
      sampleId: null,
      resolution: null,
      audioVariant: null,
      audioKey: null,
    },
    journey: {
      resolution: "256×416",
    },
  };

  const variantLabels = {
    R: "原生参考",
    A: "单卡公平基线",
    B: "1 latent",
    C: "2-step",
    D: "1 latent + 2-step",
    E: "真正 1-step",
    F: "在线仅一步",
    G: "背景锁定",
    H: "ROI K/V",
    I: "完整 ROI",
    J: "6×1 / 1-step",
    K: "6×1 / 2-step",
    L: "6×1 / 3-step",
    M: "智能背景锚定",
    N: "智能背景 ROI",
    O: "首帧全图 → 紧凑 ROI",
    P: "首帧全图 → 智能 ROI v2",
    Q: "首帧全图 → 非矩形 token",
  };
  const JOURNEY_VARIANTS = ["R", "A", "B", "C", "D", "E", "F", "G", "H", "I"];
  const FOLLOWUP_VARIANTS = ["J", "K", "L", "M", "N"];
  // O is intentionally reported from a separately rerun same-revision cohort.
  // Keep it out of the frozen J–N follow-up evidence set.
  const TRANSITION_VARIANTS = ["O"];
  const TRANSITION_COHORT_VARIANTS = ["A", "F", "K", "N", "O"];
  // P is a second, independent transition rerun and must never borrow O or
  // the frozen J–N follow-up evidence.
  const TRANSITION_V2_VARIANTS = ["P"];
  const TRANSITION_V2_COHORT_VARIANTS = ["A", "F", "K", "N", "O", "P"];
  // Q has a third fresh clean-revision cohort.  Its P/O rows are comparison
  // controls only and never replace the independently published P/O cards.
  const TRANSITION_V3_VARIANTS = ["Q"];
  const TRANSITION_V3_COHORT_VARIANTS = ["A", "F", "K", "N", "O", "P", "Q"];

  function init() {
    bindTabs();
    bindGalleryControls();
    bindJourneyControls();
    bindFirstFrameSpecialist();
    bindMatrixControls();
    bindLiveForm();
    attachVideoPlayButton($("#liveVideo"), {
      container: $("#outputStage"),
      label: "现场输出视频",
      isAvailable: (video) => video.classList.contains("is-visible"),
      onPlay: (video) => {
        const audio = $("#liveAudio");
        if (
          state.run.audioMode === "uploaded_audio_master"
          && state.run.firstFramePainted
          && state.run.hlsInitialAlignmentComplete
          && (audio.currentSrc || audio.getAttribute("src"))
        ) {
          state.run.audioAudibleRequested = true;
          audio.muted = false;
          if (audio.ended && Number.isFinite(audio.duration)) audio.currentTime = 0;
          return audio.play();
        }
        return video.play();
      },
      onPause: (video) => {
        const audio = $("#liveAudio");
        if (!audio.paused && state.run.audioAudibleRequested) audio.pause();
        else video.pause();
      },
    });
    bindMaskEditor();
    selectInitialTab();
    window.addEventListener("beforeunload", releaseUploadedAudioUrl, { once: true });
    window.addEventListener("pagehide", (event) => {
      if (!event.persisted) releaseUploadedAudioUrl();
    }, { once: true });
    void loadWorkerHealth();
    void syncClock();
    void loadGallery();
  }

  function bindTabs() {
    $$(".tab-button").forEach((button) => {
      button.addEventListener("click", () => activateTab(button.dataset.tab, true));
    });

    $$('[data-go-tab]').forEach((button) => {
      button.addEventListener("click", () => activateTab(button.dataset.goTab, true));
    });

    window.addEventListener("hashchange", selectInitialTab);
  }

  function selectInitialTab() {
    const requested = window.location.hash.replace("#", "");
    activateTab(["journey", "ablation", "live"].includes(requested) ? requested : "journey", false);
  }

  function activateTab(tabId, updateHash) {
    $$(".tab-button").forEach((button) => {
      const active = button.dataset.tab === tabId;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
    });

    $$(".tab-panel").forEach((panel) => {
      const active = panel.id === tabId;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });

    if (updateHash) {
      history.replaceState(null, "", `#${tabId}`);
      window.scrollTo({ top: $(".tabs").offsetTop - 80, behavior: "smooth" });
    }
    if (tabId !== "ablation") pauseMatrixPlayback();
    if (tabId !== "journey") pauseFirstFrameSpecialistPlayback();
    if (tabId !== "live") {
      const liveAudio = $("#liveAudio");
      if (liveAudio && !liveAudio.paused) liveAudio.pause();
    }
  }

  function attachVideoPlayButton(video, {
    container = null,
    label = "视频",
    onPlay = null,
    onPause = null,
    isAvailable = null,
  } = {}) {
    if (!video) return null;
    const host = container || video.parentElement;
    if (!host) return null;
    const existing = host.querySelector(`.video-play-button[data-video-control="${video.dataset.videoControl || ""}"]`);
    if (existing && video.dataset.videoControl) return existing;

    const controlId = video.dataset.videoControl
      || `video-${Math.random().toString(36).slice(2, 10)}`;
    video.dataset.videoControl = controlId;
    if (!video.id) video.id = controlId;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "video-play-button";
    button.dataset.role = "video-play-toggle";
    button.dataset.videoControl = controlId;
    button.setAttribute("aria-controls", video.id);
    button.setAttribute("aria-pressed", "false");
    const icon = document.createElement("span");
    icon.className = "video-play-icon";
    icon.setAttribute("aria-hidden", "true");
    const text = document.createElement("span");
    text.className = "video-play-text";
    button.append(icon, text);

    const update = () => {
      const hasSource = Boolean(video.currentSrc || video.getAttribute("src"));
      const available = hasSource && (!isAvailable || isAvailable(video));
      const playing = available && !video.paused && !video.ended;
      const action = playing ? "暂停" : video.ended ? "重播" : "播放";
      button.hidden = !available;
      button.classList.toggle("is-playing", playing);
      button.setAttribute("aria-pressed", String(playing));
      button.setAttribute("aria-label", `${action}：${label}`);
      button.title = `${action}：${label}`;
      icon.textContent = playing ? "Ⅱ" : video.ended ? "↻" : "▶";
      text.textContent = action;
    };
    ["loadstart", "loadedmetadata", "durationchange", "play", "playing", "pause", "seeked", "ended", "emptied", "error"]
      .forEach((eventName) => video.addEventListener(eventName, update));
    if (isAvailable) {
      new MutationObserver(update).observe(video, {
        attributes: true,
        attributeFilter: ["class", "src"],
      });
    }
    button.addEventListener("click", async () => {
      if (!video.paused && !video.ended) {
        if (onPause) onPause(video);
        else video.pause();
        update();
        return;
      }
      if (video.ended && Number.isFinite(video.duration)) video.currentTime = 0;
      try {
        const result = onPlay ? onPlay(video) : video.play();
        await Promise.resolve(result);
      } catch (error) {
        toast(`${label}暂时无法播放：${error.message}`, "error");
      }
      update();
    });
    host.append(button);
    update();
    return button;
  }

  async function syncClock() {
    const status = $("#clockStatus");
    status.textContent = "正在同步时钟…";
    status.className = "server-pill";
    const samples = [];

    for (let index = 0; index < 3; index += 1) {
      const startEpoch = Date.now();
      const startPerf = performance.now();
      try {
        const response = await fetch("/api/clock", { cache: "no-store" });
        const endPerf = performance.now();
        const endEpoch = Date.now();
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        const serverEpoch = parseServerEpoch(payload, response.headers);
        if (!Number.isFinite(serverEpoch)) throw new Error("响应缺少服务端时间");
        const rtt = endPerf - startPerf;
        samples.push({
          rtt,
          uncertainty: rtt / 2,
          offset: serverEpoch - ((startEpoch + endEpoch) / 2),
        });
      } catch (error) {
        console.warn("时钟同步采样失败", error);
      }
      if (index < 2) await sleep(70);
    }

    if (!samples.length) {
      state.clock = { synced: false, offsetMs: null, uncertaintyMs: null, rttMs: null };
      status.textContent = "时钟同步不可用";
      status.classList.add("is-warning");
      $("#clockUncertainty").textContent = "网络分段不可用";
      return;
    }

    samples.sort((a, b) => a.rtt - b.rtt);
    const best = samples[0];
    state.clock = {
      synced: true,
      offsetMs: best.offset,
      uncertaintyMs: best.uncertainty,
      rttMs: best.rtt,
    };
    status.classList.add(best.uncertainty <= 50 ? "is-synced" : "is-warning");
    status.textContent = best.uncertainty <= 50
      ? `时钟已同步 · ±${formatMs(best.uncertainty, 0)}`
      : `时钟误差较高 · ±${formatMs(best.uncertainty, 0)}`;
    $("#clockUncertainty").textContent = best.uncertainty <= 50
      ? `同步误差 ±${formatMs(best.uncertainty, 0)}`
      : `误差 ±${formatMs(best.uncertainty, 0)}，分段不可用`;
  }

  function parseServerEpoch(payload, headers) {
    const candidates = [
      payload.server_time_ms,
      payload.server_epoch_ms,
      payload.epoch_ms,
      payload.time_ms,
      payload.timestamp_ms,
      payload.now_ms,
      payload.timestamp,
      payload.time,
    ];
    let value = candidates.map(Number).find(Number.isFinite);
    if (Number.isFinite(value) && value < 100000000000) value *= 1000;
    if (Number.isFinite(value)) return value;
    const dateHeader = Date.parse(headers.get("date") || "");
    return Number.isFinite(dateHeader) ? dateHeader : NaN;
  }

  async function loadWorkerHealth() {
    const resolutionNote = $("#resolutionConstraint");
    const variantNote = $("#variantConstraint");
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      const payload = await parseResponse(response);
      const resolution = workerResolutionValue(payload.engine_resolution);
      const worldSize = Number(payload.engine_world_size);
      if (!resolution) throw new Error("health 缺少受支持的 engine_resolution");
      if (![1, 2].includes(worldSize)) throw new Error(`不支持的 engine_world_size=${payload.engine_world_size}`);
      state.worker = { status: "ready", resolution, worldSize, error: "" };
      const scheduleResponse = await fetch("/api/chunk-schedules", { cache: "no-store" });
      const schedules = await parseResponse(scheduleResponse);
      const serviceSchedule = schedules.default_chunk_schedule?.join(",");
      if (["1,5,2", "1,2", "1,2,4"].includes(serviceSchedule)) {
        $("#chunkScheduleSelect").value = serviceSchedule;
      }
      applyWorkerCapabilities();
      resolutionNote.className = "field-note is-ready";
      resolutionNote.textContent = `当前 worker：${normalizeResolution(resolution)} · 切换赛道需重启 worker`;
      variantNote.className = "field-note is-ready";
      variantNote.textContent = worldSize === 2
        ? "双卡参考 worker：仅启用 R；A–Q 需单卡 worker"
        : "单卡 worker：V 支持分块配置；R 需双卡参考 worker";
      invalidatePreparation("Worker 能力已确认，请准备当前配置");
    } catch (error) {
      state.worker = { status: "failed", resolution: null, worldSize: null, error: error.message };
      $$("#resolutionSelect option, #variantSelect option").forEach((option) => { option.disabled = false; });
      resolutionNote.className = "field-note is-error";
      resolutionNote.textContent = "无法读取 worker 分辨率；保留选择，preparation 将被阻止";
      variantNote.className = "field-note is-error";
      variantNote.textContent = "无法读取 GPU 模式；保留选择，preparation 时显示错误";
      updatePreparationUI();
      updateRunReadiness();
      console.warn("Worker health 加载失败", error);
    }
  }

  function workerResolutionValue(value) {
    const numbers = Array.isArray(value)
      ? value.map(Number)
      : String(value ?? "").match(/\d+/g)?.map(Number) || [];
    if (numbers.length < 2) return "";
    if (numbers[0] === 416 && numbers[1] === 720) return "416x720";
    if (numbers[0] === 256 && numbers[1] === 416) return "256x416";
    return "";
  }

  function applyWorkerCapabilities() {
    const resolutionSelect = $("#resolutionSelect");
    $$("option", resolutionSelect).forEach((option) => {
      option.disabled = option.value !== state.worker.resolution;
    });
    resolutionSelect.value = state.worker.resolution;

    const variantSelect = $("#variantSelect");
    $$("option", variantSelect).forEach((option) => {
      const enabled = state.worker.worldSize === 2 ? option.value === "R" : option.value !== "R";
      option.disabled = !enabled;
    });
    const selected = variantSelect.selectedOptions[0];
    if (!selected || selected.disabled) variantSelect.value = state.worker.worldSize === 2 ? "R" : "A";
    updateFirstFrameAudioModeUI();
    updateChunkScheduleUI();
  }

  function workerSupportsCurrentSelection() {
    if (state.worker.status !== "ready") return false;
    const resolutionMatches = $("#resolutionSelect").value === state.worker.resolution;
    const variant = $("#variantSelect").value;
    const worldSizeMatches = state.worker.worldSize === 2 ? variant === "R" : variant !== "R";
    return resolutionMatches && worldSizeMatches;
  }

  function bindGalleryControls() {
    $("#refreshGallery").addEventListener("click", () => void loadGallery());
  }

  function bindJourneyControls() {
    $$("#journeyResolutionSwitch [data-resolution]").forEach((button) => {
      button.addEventListener("click", () => {
        state.journey.resolution = normalizeResolution(button.dataset.resolution);
        updateJourneyResolutionControls();
        updateVariantCards();
      });
    });
    updateJourneyResolutionControls();
  }

  function updateJourneyResolutionControls() {
    $$("#journeyResolutionSwitch [data-resolution]").forEach((button) => {
      const selected = normalizeResolution(button.dataset.resolution) === state.journey.resolution;
      button.classList.toggle("is-active", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
  }

  function bindFirstFrameSpecialist() {
    $("#firstFrameSpecialistResolution").addEventListener("change", (event) => {
      state.firstFrameSpecialist.resolution = event.currentTarget.value;
      state.firstFrameSpecialist.audioKey = null;
      renderFirstFrameSpecialist();
    });
  }

  async function loadGallery() {
    const galleryState = $("#galleryState");
    galleryState.className = "gallery-state is-loading";
    galleryState.textContent = "正在读取实验结果…";

    try {
      const response = await fetch("/api/gallery", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      const rawItems = Array.isArray(payload)
        ? payload
        : firstArray(payload.entries, payload.items, payload.gallery, payload.results, payload.runs, payload.data);
      state.gallery = rawItems.map(normalizeGalleryItem).filter((item) => item.variant);
      state.firstFrameSpecialist.payload = payload.first_frame_specialist || null;
      updateVariantCards();
      updateMatrixFilters();
      renderMatrix();
      renderFirstFrameSpecialist();

      if (state.gallery.length) {
        const sampleCount = new Set(state.gallery.map((item) => item.sampleId)).size;
        const resolutionCount = new Set(state.gallery.map((item) => item.resolution).filter(Boolean)).size;
        galleryState.className = "gallery-state has-data";
        galleryState.textContent = `已载入 ${state.gallery.length} 组真实结果；${sampleCount} 组素材、${resolutionCount} 条分辨率赛道。`;
      } else {
        galleryState.className = "gallery-state";
        galleryState.textContent = "API 已连接，但还没有固定实验结果。";
      }
    } catch (error) {
      state.gallery = [];
      state.firstFrameSpecialist.payload = null;
      updateVariantCards();
      updateMatrixFilters();
      renderMatrix();
      renderFirstFrameSpecialist();
      galleryState.className = "gallery-state is-error";
      galleryState.textContent = "固定实验库暂不可用；现场实跑仍可使用。";
      console.warn("Gallery 加载失败", error);
    }
  }

  function renderFirstFrameSpecialist() {
    const grid = $("#firstFrameSpecialistGrid");
    const status = $("#firstFrameSpecialistStatus");
    const resolutionSelect = $("#firstFrameSpecialistResolution");
    disposeFirstFrameSpecialistMedia();
    grid.replaceChildren();

    const payload = state.firstFrameSpecialist.payload;
    const tracks = Array.isArray(payload?.tracks) ? payload.tracks : [];
    const supported = new Set(tracks.map((track) => String(track.resolution || "")));
    $$('option', resolutionSelect).forEach((option) => {
      option.disabled = !supported.has(option.value);
    });
    const requested = state.firstFrameSpecialist.resolution;
    const track = tracks.find((item) => item.resolution === requested)
      || tracks.find((item) => item.available)
      || tracks[0]
      || null;
    if (track && track.resolution !== requested) {
      state.firstFrameSpecialist.resolution = track.resolution;
    }
    resolutionSelect.value = state.firstFrameSpecialist.resolution;

    if (!track) {
      status.textContent = "专项 report 尚未生成";
      grid.append(createFirstFrameSpecialistEmpty("两个分辨率都没有首帧 context report。"));
      applyFirstFrameSpecialistAudioMaster();
      return;
    }
    const sources = Array.isArray(track.sources) && track.sources.length
      ? track.sources.join(" + ")
      : "无 report";
    const contrast = track.audio_contrast || {};
    const contrastLabel = contrast.strong_contrast_pass === true
      ? "两段 0–500ms 强对照音频已通过"
      : contrast.status === "measured"
        ? "强对照状态待核验"
        : "强对照音频尚未测量";
    status.textContent = track.merge_warning
      ? `${sources} · ${track.merge_warning}`
      : `${sources} · ${contrastLabel}`;

    const modes = Array.isArray(track.modes) ? track.modes : [];
    modes.forEach((mode) => grid.append(createFirstFrameSpecialistCard(mode, track)));
    state.firstFrameSpecialist.media = $$(".first-frame-specialist-player", grid);
    const selected = state.firstFrameSpecialist.media.find(
      (media) => media.dataset.audioKey === state.firstFrameSpecialist.audioKey,
    ) || state.firstFrameSpecialist.media[0] || null;
    state.firstFrameSpecialist.audioKey = selected?.dataset.audioKey || null;
    applyFirstFrameSpecialistAudioMaster();
  }

  function createFirstFrameSpecialistEmpty(message) {
    const card = document.createElement("article");
    card.className = "first-frame-specialist-card is-missing";
    card.dataset.firstFrameSpecialistMode = "unavailable";
    const title = document.createElement("strong");
    title.textContent = "SERVER PIPELINE 专项暂无数据";
    const copy = document.createElement("p");
    copy.textContent = message;
    card.append(title, copy);
    return card;
  }

  function createFirstFrameSpecialistCard(mode, track) {
    const card = document.createElement("article");
    card.className = "first-frame-specialist-card";
    card.dataset.firstFrameSpecialistMode = mode.mode || "unknown";
    card.dataset.metricScope = "server-pipeline-specialist";
    card.dataset.browser600msAcceptance = "false";

    if (!mode.available) {
      card.classList.add("is-missing");
      const modeName = document.createElement("span");
      modeName.className = "first-frame-specialist-mode";
      modeName.textContent = mode.mode || "UNKNOWN MODE";
      const title = document.createElement("h4");
      title.textContent = mode.label || "专项模式";
      const copy = document.createElement("p");
      copy.textContent = mode.reason || "v2 / 旧 report 尚未包含该模式。";
      card.append(modeName, title, copy);
      return card;
    }

    const head = document.createElement("header");
    head.className = "first-frame-specialist-card-head";
    const heading = document.createElement("div");
    const modeName = document.createElement("span");
    modeName.className = "first-frame-specialist-mode";
    modeName.textContent = `${mode.mode} · ${mode.source || "report"}`;
    const title = document.createElement("h4");
    title.textContent = mode.label || mode.mode;
    heading.append(modeName, title);
    const quality = document.createElement("span");
    quality.className = "first-frame-specialist-quality";
    const qualityStatus = mode.quality?.status || "pending";
    quality.classList.toggle("is-fail", qualityStatus === "fail");
    quality.classList.toggle("is-reference", qualityStatus === "reference");
    quality.textContent = mode.quality?.label || "质量待评";
    quality.title = qualityStatus === "review_required"
      ? "自动相似度通过不等于人工唇形/身份检查通过"
      : "专项质量状态";
    head.append(heading, quality);
    card.append(head);

    if (mode.warning) {
      const warning = document.createElement("p");
      warning.className = "first-frame-specialist-warning";
      warning.textContent = mode.warning;
      card.append(warning);
    }

    const arms = document.createElement("div");
    arms.className = "first-frame-specialist-arms";
    (Array.isArray(mode.arms) ? mode.arms : []).forEach((arm) => {
      arms.append(createFirstFrameSpecialistArm(mode, arm, track));
    });
    card.append(arms);

    const foot = document.createElement("footer");
    foot.className = "first-frame-specialist-card-foot";
    const sensitivity = mode.audio_sensitivity || {};
    const sensitiveFrame = sensitivity.first_audio_sensitive_frame_one_based == null
      ? NaN
      : Number(sensitivity.first_audio_sensitive_frame_one_based);
    const sensitiveTime = sensitivity.first_audio_sensitive_time_seconds == null
      ? NaN
      : Number(sensitivity.first_audio_sensitive_time_seconds);
    const sensitive = document.createElement("span");
    const frameLabel = Number.isFinite(sensitiveFrame) && sensitiveFrame > 0
      ? `第 ${sensitiveFrame} 帧${Number.isFinite(sensitiveTime) ? ` / ${sensitiveTime.toFixed(2)}s` : ""}`
      : "未检出";
    sensitive.innerHTML = `首个音频敏感帧<br><strong>${frameLabel}</strong>`;
    const available = document.createElement("span");
    available.innerHTML = `音频敏感画面 server-ready p95<br><strong>${formatSpecialistMs(sensitivity.server_visual_available_p95_ms)}</strong>`;
    const protocol = document.createElement("span");
    const measurementCounts = (mode.arms || []).map((arm) => Number(arm.measurement_count)).filter(Number.isFinite);
    protocol.innerHTML = mode.server_hot_protocol_complete_2_plus_20
      ? "热态协议<br><strong>2 warmup + 20 measured</strong>"
      : `热态协议<br><strong>${measurementCounts.length ? `${Math.min(...measurementCounts)} measured` : "N/A"}（非浏览器验收）</strong>`;
    foot.append(sensitive, available, protocol);
    card.append(foot);
    return card;
  }

  function createFirstFrameSpecialistArm(mode, arm, track) {
    const wrapper = document.createElement("section");
    wrapper.className = "first-frame-specialist-arm";
    const audioKey = `${track.resolution}:${mode.mode}:${arm.audio_key}`;
    const head = document.createElement("div");
    head.className = "first-frame-specialist-arm-head";
    const title = document.createElement("strong");
    title.textContent = arm.audio_key === "audio_b" ? "强对照音频 B" : "强对照音频 A";
    const sha = document.createElement("span");
    sha.textContent = arm.audio_sha256 ? arm.audio_sha256.slice(0, 8) : "SHA N/A";
    head.append(title, sha);

    const media = document.createElement("div");
    media.className = "first-frame-specialist-media";
    if (arm.first_frame_url) {
      const image = document.createElement("img");
      image.src = arm.first_frame_url;
      image.alt = `${mode.label} / ${title.textContent} 首帧 JPEG`;
      image.loading = "lazy";
      media.append(image);
    } else {
      const missing = document.createElement("span");
      missing.textContent = "首帧 N/A";
      media.append(missing);
    }
    let player;
    if (arm.bootstrap_video_url) {
      player = document.createElement("video");
      player.src = arm.bootstrap_video_url;
      player.poster = arm.first_frame_url || "";
      player.playsInline = true;
    } else {
      player = document.createElement("audio");
      player.src = arm.audio_url || "";
    }
    player.className = "first-frame-specialist-player";
    player.controls = true;
    player.preload = "metadata";
    player.muted = true;
    player.dataset.audioKey = audioKey;
    player.dataset.audioLabel = `${mode.mode} / ${title.textContent}`;
    player.addEventListener("play", () => {
      if (state.firstFrameSpecialist.audioKey !== audioKey) {
        player.muted = true;
        return;
      }
      pauseMatrixPlayback();
      $("#audioPreview").pause();
      $("#liveAudio").pause();
      applyFirstFrameSpecialistAudioMaster();
    });
    player.addEventListener("volumechange", () => {
      if (state.firstFrameSpecialist.audioKey !== audioKey && !player.muted) {
        player.muted = true;
      }
    });
    if (arm.bootstrap_video_url) {
      const playerShell = document.createElement("div");
      playerShell.className = "video-control-shell";
      playerShell.append(player);
      media.append(playerShell);
      attachVideoPlayButton(player, {
        container: playerShell,
        label: `${mode.label || mode.mode} / ${title.textContent}`,
        onPlay: () => {
          pauseFirstFrameSpecialistPlayback(player);
          state.firstFrameSpecialist.audioKey = audioKey;
          applyFirstFrameSpecialistAudioMaster();
          pauseMatrixPlayback();
          $("#audioPreview").pause();
          $("#liveAudio").pause();
          return player.play();
        },
      });
    } else {
      media.append(player);
    }

    const metrics = document.createElement("div");
    metrics.className = "first-frame-specialist-metrics";
    [
      ["SERVER VISUAL", arm.metrics?.server_visual_ready?.p95_ms],
      ["WAN", arm.metrics?.wan_stage0?.p95_ms],
      ["VAE 1L", arm.metrics?.vae_first_latent?.p95_ms],
    ].forEach(([label, value]) => {
      const cell = document.createElement("span");
      const metricLabel = document.createElement("small");
      metricLabel.textContent = `${label} p95`;
      const metricValue = document.createElement("strong");
      metricValue.textContent = formatSpecialistMs(value);
      cell.append(metricLabel, metricValue);
      metrics.append(cell);
    });

    const audioMaster = document.createElement("button");
    audioMaster.type = "button";
    audioMaster.className = "first-frame-specialist-audio-master";
    audioMaster.dataset.audioKey = audioKey;
    audioMaster.setAttribute("aria-pressed", "false");
    audioMaster.textContent = "设为声音主播放器并播放";
    audioMaster.addEventListener("click", () => {
      pauseFirstFrameSpecialistPlayback(player);
      state.firstFrameSpecialist.audioKey = audioKey;
      applyFirstFrameSpecialistAudioMaster();
      player.play().catch((error) => toast(`专项音频等待再次点击：${error.message}`, "error"));
    });
    wrapper.append(head, media, metrics, audioMaster);
    return wrapper;
  }

  function formatSpecialistMs(value) {
    if (value === null || value === undefined || value === "") return "N/A";
    const numeric = Number(value);
    return Number.isFinite(numeric) ? formatMs(numeric) : "N/A";
  }

  function applyFirstFrameSpecialistAudioMaster() {
    let selectedCount = 0;
    let selectedLabel = "—";
    state.firstFrameSpecialist.media.forEach((media) => {
      const selected = selectedCount === 0
        && media.dataset.audioKey === state.firstFrameSpecialist.audioKey;
      if (selected) {
        selectedCount += 1;
        selectedLabel = media.dataset.audioLabel || media.dataset.audioKey;
      }
      media.muted = !selected;
    });
    $$(".first-frame-specialist-audio-master").forEach((button) => {
      const selected = button.dataset.audioKey === state.firstFrameSpecialist.audioKey;
      button.setAttribute("aria-pressed", String(selected));
      button.textContent = selected ? "当前声音主播放器" : "设为声音主播放器并播放";
    });
    const status = $("#firstFrameSpecialistAudioStatus");
    if (status) status.textContent = `声音主播放器：${selectedLabel}`;
  }

  function pauseFirstFrameSpecialistPlayback(exceptMedia = null) {
    state.firstFrameSpecialist.media.forEach((media) => {
      if (media !== exceptMedia) media.pause();
    });
  }

  function disposeFirstFrameSpecialistMedia() {
    state.firstFrameSpecialist.media.forEach((media) => {
      media.pause();
      media.muted = true;
      media.removeAttribute("src");
      media.load();
    });
    state.firstFrameSpecialist.media = [];
  }

  function browserTtffEvidence(raw, metrics, variant, resolution) {
    const browserMetric = (
      metrics?.metrics?.browser_ttff
      || metrics?.browser_ttff
      || raw?.browser_ttff
      || {}
    );
    const p95 = firstFinite(
      raw?.browser_ttff_p95_ms,
      metrics?.browser_ttff_p95_ms,
      metrics?.browser?.ttff_p95_ms,
      metrics?.ttff?.browser_p95_ms,
      browserMetric?.summary?.p95,
      browserMetric?.p95_ms,
    );
    const source = firstString(raw?.source);
    const suffix = normalizeResolution(resolution).replace("×", "x");
    const trustedSources = new Set([journeySourceName(variant, resolution)]);
    if (["F", "H"].includes(variant)) {
      trustedSources.add(`benchmark-browser-roi-diagnostic-${suffix}.json`);
    }
    if (TRANSITION_COHORT_VARIANTS.includes(variant)) {
      trustedSources.add(transitionSourceName(resolution));
    }
    if (TRANSITION_V2_COHORT_VARIANTS.includes(variant)) {
      trustedSources.add(transitionV2SourceName(resolution));
    }
    if (TRANSITION_V3_COHORT_VARIANTS.includes(variant)) {
      trustedSources.add(transitionV3SourceName(resolution));
    }
    const trustedFixedSource = trustedSources.has(source);
    const warmupCount = firstFinite(
      raw?.warmup_runs_discarded,
      metrics?.warmup_runs_discarded,
      metrics?.browser_benchmark?.warmup_runs_discarded,
    );
    const measuredCount = firstFinite(
      raw?.measured_run_count,
      metrics?.measured_run_count,
      metrics?.browser_benchmark?.measured_run_count,
    );
    const warmupRunIds = firstArray(
      raw?.warmup_run_ids,
      metrics?.warmup_run_ids,
      metrics?.browser_benchmark?.warmup_run_ids,
    );
    const measuredRunIds = firstArray(
      raw?.run_ids,
      metrics?.run_ids,
      raw?.measured_run_ids,
      metrics?.browser_benchmark?.measured_run_ids,
    );
    const measuredSamples = firstArray(browserMetric?.samples);
    const verifiedTwoPlusTwenty = (
      /^browser-benchmark-[A-Za-z0-9][A-Za-z0-9._-]*\.json$/.test(source)
      && warmupCount === 2
      && measuredCount === 20
      && warmupRunIds.length === 2
      && measuredRunIds.length === 20
      && browserMetric?.status === "ok"
      && browserMetric?.unit === "ms"
      && measuredSamples.length === 20
    );
    return {
      p95,
      formal: Number.isFinite(p95) && (trustedFixedSource || verifiedTwoPlusTwenty),
      sourceKind: trustedFixedSource
        ? "fixed_browser_cohort"
        : verifiedTwoPlusTwenty ? "verified_canvas_2_plus_20" : "unverified",
    };
  }

  function normalizeGalleryItem(raw) {
    const spec = raw.variant_spec || raw.variantSpec || raw.spec || {};
    const metrics = raw.metrics || raw.run_metrics || raw.runMetrics || {};
    const artifacts = raw.artifacts || raw.artifact_manifest || raw.artifactManifest || {};
    const quality = raw.quality || raw.quality_metrics || {};
    const sample = raw.sample && typeof raw.sample === "object" ? raw.sample : {};
    const variant = String(raw.variant || spec.variant || raw.id || "").toUpperCase().match(/R|[A-Q]/)?.[0] || "";
    const resolution = normalizeResolution(raw.resolution || spec.resolution || metrics.resolution);
    const sampleId = firstString(
      raw.sample_id,
      raw.sampleId,
      sample.id,
      raw.avatar_id,
      metrics.mask?.avatar_id,
      metrics.mask_revision?.avatar_id,
      raw.source,
    ) || "未标注素材";
    const sampleLabel = firstString(
      raw.sample_label,
      raw.sampleLabel,
      sample.label,
    ) || `样例 ${sampleId.replace(/^source:/, "").slice(0, 12)}`;
    const browserEvidence = browserTtffEvidence(raw, metrics, variant, resolution);
    // Only click-to-Canvas browser evidence may populate the public TTFF card.
    // A server/Wan/VAE metric with a generic `p95_ms` key must remain N/A.
    const ttff = browserEvidence.formal ? browserEvidence.p95 : null;
    const qualityStatus = normalizeStatus(
      raw.quality_status ?? quality.status ?? quality.passed ?? raw.quality_passed,
    );
    const latencyStatus = Number.isFinite(ttff) ? (ttff <= 600 ? "pass" : "fail") : "pending";
    return {
      raw,
      spec,
      metrics,
      quality,
      artifacts,
      variant,
      resolution,
      sampleId,
      sampleLabel,
      firstFrameAudioMode: firstString(raw.first_frame_audio_mode, metrics.first_frame_audio_mode) || "legacy-muted",
      ttff,
      formalBrowserBenchmark: browserEvidence.formal,
      browserEvidenceKind: browserEvidence.sourceKind,
      latencyStatus: normalizeStatus(raw.latency_status) || latencyStatus,
      qualityStatus,
      videoUrl: firstString(raw.video_url, artifacts.video_url, artifacts.video, artifacts.mp4, raw.mp4_url),
      firstFrameUrl: firstString(raw.first_frame_url, artifacts.first_frame_url, artifacts.first_frame, raw.poster),
      maskUrl: firstString(raw.mask_url, artifacts.mask_url, artifacts.mask),
      diffUrl: firstString(raw.diff_url, artifacts.diff_url, artifacts.diff_image),
      diffScope: firstString(raw.diff_scope),
      runtimeDiagnostics: (
        raw.runtime_diagnostics
        && typeof raw.runtime_diagnostics === "object"
        && !Array.isArray(raw.runtime_diagnostics)
      ) ? raw.runtime_diagnostics : {},
      source: firstString(raw.source),
      generatedAt: firstString(raw.generated_at_utc, raw.completed_at_utc),
    };
  }

  function latestEvidence(items) {
    return [...items].sort((left, right) => {
      const leftTime = Date.parse(left.generatedAt || "") || 0;
      const rightTime = Date.parse(right.generatedAt || "") || 0;
      return rightTime - leftTime;
    })[0] || null;
  }

  function latencyEvidence(variant, resolution, sampleId = null) {
    const exact = state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === resolution
      // The main R-I journey and matrix use the canonical protocol.  The
      // audio-sensitive E modes have their own specialist cards and must not
      // replace the legacy E headline just because they were generated later.
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
      && (!sampleId || item.sampleId === sampleId)
    ));
    if (exact.length) return latestEvidence(exact);
    return sampleId ? latencyEvidence(variant, resolution) : null;
  }

  function qualityEvidence(items) {
    const reviewed = items.filter((item) => ["pass", "fail"].includes(item.qualityStatus));
    return latestEvidence(reviewed) || latestEvidence(items.filter((item) => item.quality?.metrics)) || null;
  }

  function qualityLabel(item, { compact = false } = {}) {
    if (!item) return compact ? "PENDING" : "质量待评";
    const automaticOnly = item.quality?.review_scope === "automatic_only"
      || item.quality?.review_scope === "canonical_resolution_aggregate";
    if (item.qualityStatus === "fail") return compact ? "AUTO FAIL" : "自动质量失败";
    if (item.qualityStatus === "pass") {
      if (automaticOnly) return compact ? "AUTO PASS" : "自动指标通过";
      return compact ? "PASS" : "质量通过";
    }
    return compact ? "PENDING" : "质量待评";
  }

  function journeySourceName(variant, resolution) {
    const suffix = normalizeResolution(resolution).replace("×", "x");
    return variant === "R"
      ? `benchmark-browser-r-${suffix}.json`
      : TRANSITION_VARIANTS.includes(variant)
        ? transitionSourceName(resolution)
        : TRANSITION_V2_VARIANTS.includes(variant)
          ? transitionV2SourceName(resolution)
        : TRANSITION_V3_VARIANTS.includes(variant)
          ? transitionV3SourceName(resolution)
        : FOLLOWUP_VARIANTS.includes(variant)
          ? `benchmark-browser-followup-${suffix}.json`
          : `benchmark-browser-${suffix}.json`;
  }

  function transitionSourceName(resolution) {
    const suffix = normalizeResolution(resolution).replace("×", "x");
    return `benchmark-browser-transition-${suffix}.json`;
  }

  function transitionV2SourceName(resolution) {
    const suffix = normalizeResolution(resolution).replace("×", "x");
    return `benchmark-browser-transition-v2-${suffix}.json`;
  }

  function transitionV3SourceName(resolution) {
    const suffix = normalizeResolution(resolution).replace("×", "x");
    return `benchmark-browser-transition-v3-${suffix}.json`;
  }

  function journeyLatencyEvidence(variant, resolution) {
    const source = journeySourceName(variant, resolution);
    return latestEvidence(state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
    )));
  }

  function transitionLatencyEvidence(variant, resolution) {
    if (!TRANSITION_COHORT_VARIANTS.includes(variant)) return null;
    const source = transitionSourceName(resolution);
    return latestEvidence(state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
    )));
  }

  function transitionV2LatencyEvidence(variant, resolution) {
    if (!TRANSITION_V2_COHORT_VARIANTS.includes(variant)) return null;
    const source = transitionV2SourceName(resolution);
    return latestEvidence(state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
    )));
  }

  function transitionV3LatencyEvidence(variant, resolution) {
    if (!TRANSITION_V3_COHORT_VARIANTS.includes(variant)) return null;
    const source = transitionV3SourceName(resolution);
    return latestEvidence(state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
    )));
  }

  function journeyQualityEvidence(variant, resolution) {
    if (TRANSITION_VARIANTS.includes(variant)) {
      const source = transitionSourceName(resolution);
      return qualityEvidence(state.gallery.filter((item) => (
        item.variant === variant
        && item.resolution === normalizeResolution(resolution)
        && item.source === source
        && item.quality?.source === "canonical-quality-transition.json"
      )));
    }
    if (TRANSITION_V2_VARIANTS.includes(variant)) {
      const source = transitionV2SourceName(resolution);
      return qualityEvidence(state.gallery.filter((item) => (
        item.variant === variant
        && item.resolution === normalizeResolution(resolution)
        && item.source === source
        && item.quality?.source === "canonical-quality-transition-v2.json"
      )));
    }
    if (TRANSITION_V3_VARIANTS.includes(variant)) {
      const source = transitionV3SourceName(resolution);
      return qualityEvidence(state.gallery.filter((item) => (
        item.variant === variant
        && item.resolution === normalizeResolution(resolution)
        && item.source === source
        && item.quality?.source === "canonical-quality-transition-v3.json"
      )));
    }
    if (FOLLOWUP_VARIANTS.includes(variant)) {
      const source = journeySourceName(variant, resolution);
      return qualityEvidence(state.gallery.filter((item) => (
        item.variant === variant
        && item.resolution === normalizeResolution(resolution)
        && item.source === source
        && item.quality?.source === "canonical-quality-followup.json"
      )));
    }
    const source = journeySourceName(variant, resolution);
    const exact = state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
    ));
    return qualityEvidence(exact);
  }

  function diagnosticLatencyEvidence(variant, resolution) {
    const suffix = normalizeResolution(resolution).replace("×", "x");
    const source = `benchmark-browser-roi-diagnostic-${suffix}.json`;
    return latestEvidence(state.gallery.filter((item) => (
      item.variant === variant
      && item.resolution === normalizeResolution(resolution)
      && item.source === source
      && item.firstFrameAudioMode === "legacy-muted"
      && item.formalBrowserBenchmark === true
      && Number.isFinite(item.ttff)
    )));
  }

  function comparisonIdentity(item) {
    const diagnostics = item?.runtimeDiagnostics || {};
    const metrics = item?.metrics || {};
    const spec = item?.spec || {};
    const seed = firstFinite(diagnostics.seed, metrics.seed, item?.raw?.seed);
    const maskRevision = firstFinite(
      diagnostics.mask_revision,
      metrics.mask?.revision,
      metrics.mask_revision?.revision,
      typeof item?.raw?.mask_revision === "number" ? item.raw.mask_revision : null,
      item?.raw?.mask_revision?.revision,
    );
    const gitDirty = firstBoolean(
      diagnostics.git_dirty,
      metrics.metadata?.git_dirty,
      item?.raw?.git_dirty,
    );
    const kvActiveRange = firstBoolean(
      diagnostics.kv_active_range,
      metrics.kv_active_range,
      item?.raw?.kv_active_range,
    );
    return {
      resolution: normalizeResolution(firstString(diagnostics.resolution, item?.resolution)),
      sampleId: firstString(item?.sampleId),
      avatarId: firstString(
        diagnostics.avatar_id,
        metrics.mask?.avatar_id,
        item?.raw?.avatar_id,
      ),
      avatarImageSha256: firstString(
        diagnostics.avatar_image_sha256,
        metrics.mask?.image_sha256,
      ),
      audioSha256: firstString(
        diagnostics.audio_sha256,
        metrics.audio_sha256,
        item?.raw?.audio_sha256,
      ),
      seed: Number.isFinite(seed) ? String(seed) : "",
      prompt: firstString(diagnostics.prompt, metrics.prompt, item?.raw?.prompt),
      maskRevision: Number.isFinite(maskRevision) ? String(maskRevision) : "",
      maskProfile: firstString(
        diagnostics.mask_profile,
        metrics.metadata?.mask_profile,
        metrics.variant?.mask_profile,
        spec.mask_profile,
        item?.raw?.mask_profile,
      ),
      maskModelRevision: firstString(
        diagnostics.mask_model_revision,
        metrics.mask?.model_revision,
        metrics.mask_revision?.model_revision,
        item?.raw?.mask_model_revision,
      ),
      gitRevision: firstString(
        diagnostics.git_revision,
        metrics.metadata?.git_revision,
        item?.raw?.git_revision,
      ),
      modelRevision: firstString(
        diagnostics.liveact_model_revision,
        metrics.metadata?.model_revision,
        item?.raw?.model_revision,
      ),
      gitDirty,
      firstFrameAudioMode: firstString(item?.firstFrameAudioMode),
      browserAudioMode: firstString(
        diagnostics.browser_audio_mode,
        metrics.browser_audio_mode,
        item?.raw?.browser_audio_mode,
      ),
      kvActiveRange: typeof kvActiveRange === "boolean" ? String(kvActiveRange) : "",
      reportCohort: galleryReportCohort(item),
    };
  }

  function galleryReportCohort(item) {
    const source = firstString(item?.source);
    const suffix = normalizeResolution(item?.resolution).replace("×", "x");
    if (source === `benchmark-browser-transition-${suffix}.json`) return "transition";
    if (source === `benchmark-browser-transition-v2-${suffix}.json`) return "transition-v2";
    if (source === `benchmark-browser-transition-v3-${suffix}.json`) return "transition-v3";
    if (source === `benchmark-browser-followup-${suffix}.json`) return "followup";
    if (source === `benchmark-browser-roi-diagnostic-${suffix}.json`) return "roi-diagnostic";
    if (
      source === `benchmark-browser-${suffix}.json`
      || source === `benchmark-browser-r-${suffix}.json`
    ) return "canonical";
    return source ? `source:${source}` : "source:unknown";
  }

  function strictInputMatch(left, right) {
    if (!left || !right) return { ok: false, reason: "缺少基线或候选测试" };
    const leftIdentity = comparisonIdentity(left);
    const rightIdentity = comparisonIdentity(right);
    if (leftIdentity.gitDirty !== false || rightIdentity.gitDirty !== false) {
      const dirty = leftIdentity.gitDirty === true || rightIdentity.gitDirty === true;
      return {
        ok: false,
        reason: dirty
          ? "Git 工作树非 clean，禁止计算加速"
          : "缺少 git_dirty=false provenance，禁止计算加速",
      };
    }
    const fields = [
      ["resolution", "分辨率"],
      ["sampleId", "sample"],
      ["avatarId", "avatar"],
      ["avatarImageSha256", "头像哈希"],
      ["audioSha256", "audio"],
      ["seed", "seed"],
      ["prompt", "prompt"],
      ["maskRevision", "mask revision"],
      ["maskModelRevision", "mask model revision"],
      ["gitRevision", "Git revision"],
      ["modelRevision", "LiveAct model revision"],
      ["firstFrameAudioMode", "首帧音频模式"],
      ["browserAudioMode", "浏览器音频模式"],
      ["kvActiveRange", "KV active-range 模式"],
    ];
    for (const [field, label] of fields) {
      if (!leftIdentity[field] || !rightIdentity[field]) {
        return { ok: false, reason: `缺少 ${label} 身份，禁止计算` };
      }
      if (leftIdentity[field] !== rightIdentity[field]) {
        return { ok: false, reason: `${label} 不一致，禁止跨样例计算` };
      }
    }
    return { ok: true, identity: leftIdentity };
  }

  const MATRIX_COHORT_FIELDS = [
    "avatarImageSha256",
    "audioSha256",
    "seed",
    "prompt",
    "maskRevision",
    "maskModelRevision",
    "modelRevision",
    "firstFrameAudioMode",
  ];

  function comparisonCohortKey(item) {
    const identity = comparisonIdentity(item);
    if (identity.gitDirty !== false) return "";
    if (MATRIX_COHORT_FIELDS.some((field) => !identity[field])) return "";
    return JSON.stringify(MATRIX_COHORT_FIELDS.map((field) => identity[field]));
  }

  function matrixCohortLabel(item, variantCount = null, gitCount = 1) {
    const identity = comparisonIdentity(item);
    const audio = identity.audioSha256 ? identity.audioSha256.slice(0, 8) : "N/A";
    const count = Number.isFinite(variantCount) ? ` · ${variantCount} 个版本` : "";
    const scope = gitCount > 1
      ? `同素材视觉对照 · ${gitCount} 个 Git 批次（不跨批次算加速）`
      : "同素材同 Git 对照";
    return `${item.sampleLabel} · ${scope}${count} · seed ${identity.seed} · audio ${audio} · mask r${identity.maskRevision}`;
  }

  function matrixRepresentativeScore(item) {
    let score = 0;
    if (item.formalBrowserBenchmark && Number.isFinite(item.ttff)) score += 4;
    if (["pass", "fail"].includes(item.qualityStatus)) score += 2;
    if (item.maskUrl || item.diffUrl) score += 1;
    return score;
  }

  function selectMatrixRepresentatives(items) {
    const representatives = new Map();
    items.forEach((item) => {
      const current = representatives.get(item.variant);
      if (!current) {
        representatives.set(item.variant, item);
        return;
      }
      const scoreDelta = matrixRepresentativeScore(item) - matrixRepresentativeScore(current);
      const itemTime = Date.parse(item.generatedAt || "") || 0;
      const currentTime = Date.parse(current.generatedAt || "") || 0;
      if (scoreDelta > 0 || (scoreDelta === 0 && itemTime > currentTime)) {
        representatives.set(item.variant, item);
      }
    });
    const order = Object.keys(variantLabels);
    return Array.from(representatives.values()).sort((left, right) => (
      order.indexOf(left.variant) - order.indexOf(right.variant)
    ));
  }

  function strictSpeedComparison(candidate, baseline) {
    const match = strictInputMatch(candidate, baseline);
    if (!match.ok) return match;
    if (!Number.isFinite(candidate.ttff) || !Number.isFinite(baseline.ttff) || candidate.ttff <= 0) {
      return { ok: false, reason: "TTFF p95 缺失，无法计算" };
    }
    return {
      ok: true,
      identity: match.identity,
      speedRatio: baseline.ttff / candidate.ttff,
      ttffChangePercent: ((baseline.ttff - candidate.ttff) / baseline.ttff) * 100,
    };
  }

  function metricRow(label, value, scope, title = scope) {
    return { label, value, scope, title };
  }

  function comparisonMetricRow(label, comparison) {
    if (!comparison.ok) return metricRow(label, "N/A", comparison.reason);
    const change = comparison.ttffChangePercent;
    const changeText = change >= 0
      ? `TTFF 减少 ${change.toFixed(1)}%`
      : `TTFF 增加 ${Math.abs(change).toFixed(1)}%`;
    return metricRow(
      `${label} ↑`,
      `${comparison.speedRatio.toFixed(2)} 倍 · ${changeText}`,
      "resolution / sample / avatar / audio / seed / prompt 严格一致",
    );
  }

  function directionalSpeedText(comparison) {
    if (!comparison.ok) return "N/A";
    if (comparison.speedRatio >= 1) {
      return `${comparison.speedRatio.toFixed(2)} 倍（快约 ${Math.max(0, comparison.ttffChangePercent).toFixed(0)}%）`;
    }
    const slowerPercent = ((1 / comparison.speedRatio) - 1) * 100;
    return `${comparison.speedRatio.toFixed(2)} 倍（慢约 ${slowerPercent.toFixed(0)}%）`;
  }

  function tokenReductionPercent(item) {
    const compact = firstFinite(item?.runtimeDiagnostics?.tokens_per_latent);
    const full = firstFinite(item?.runtimeDiagnostics?.full_tokens_per_latent);
    if (!Number.isFinite(compact) || !Number.isFinite(full) || full <= 0) return null;
    return Math.max(0, (1 - (compact / full)) * 100);
  }

  function variantSecondaryMetrics(variant, { latencyItem, qualityItem, resolution }) {
    const baselineA = journeyLatencyEvidence("A", resolution);
    const baselineF = journeyLatencyEvidence("F", resolution);
    if (variant === "R") {
      return [metricRow("比较作用域", "双卡参考", "不与单卡 A 直接归因")];
    }
    if (variant === "A") {
      return [metricRow("比较基线", "1.00 倍 · TTFF 减少 0.0%", "同一统一 cohort 的单卡控制组")];
    }
    if (["B", "C", "D", "E"].includes(variant)) {
      return [comparisonMetricRow("相对 A（同素材、同分辨率）", strictSpeedComparison(latencyItem, baselineA))];
    }
    if (variant === "F") {
      const prep = firstFinite(
        latencyItem?.runtimeDiagnostics?.precompute_prepare_ms,
        latencyItem?.metrics?.preparation?.variant_prepare_ms,
      );
      return [
        metricRow(
          "点击前一次性预计算准备",
          Number.isFinite(prep) ? formatMs(prep) : "N/A",
          "代表运行的准备成本；不计入浏览器 TTFF",
        ),
        comparisonMetricRow("相对 A（严格同条件）", strictSpeedComparison(latencyItem, baselineA)),
      ];
    }
    if (variant === "G") {
      const staticDrift = firstFinite(
        qualityItem?.quality?.metrics?.static_background_drift?.mean,
      );
      const aRelativeDifference = firstFinite(
        qualityItem?.quality?.metrics?.outside_roi_drift?.mean,
        qualityItem?.quality?.roi_outside_drift,
        qualityItem?.metrics?.roi_outside_drift,
      );
      const hasStaticReference = Number.isFinite(staticDrift);
      const drift = hasStaticReference ? staticDrift : aRelativeDifference;
      const explanation = hasStaticReference
        ? "相对上传头像的确定背景区域；nMAE=0 表示完全不漂移"
        : "历史报告只比较生成基线 A，并不等价于相对上传背景的漂移";
      return [metricRow(
        hasStaticReference ? "相对上传背景的远背景漂移 ↓" : "相对 A 的 ROI 外差异 ↓",
        Number.isFinite(drift) ? `${drift.toFixed(4)} nMAE` : "N/A",
        explanation,
        explanation,
      )];
    }
    if (variant === "H") {
      const diagnosticH = diagnosticLatencyEvidence("H", resolution);
      const diagnosticF = diagnosticLatencyEvidence("F", resolution);
      const diagnosticComparison = strictSpeedComparison(diagnosticH, diagnosticF);
      const saved = tokenReductionPercent(diagnosticH);
      const canonicalSaved = tokenReductionPercent(latencyItem);
      const canonicalScope = Number.isFinite(canonicalSaved)
        ? `canonical 全图 bucket 节省 ${canonicalSaved.toFixed(1)}%`
        : "canonical 全图 bucket 节省 N/A";
      return [
        metricRow(
          "小 ROI KV/token 减少 ↑",
          Number.isFinite(saved) ? `${saved.toFixed(1)}%` : "N/A",
          `独立小 ROI 诊断；${canonicalScope}`,
        ),
        metricRow(
          "相对 F 端到端速度 ↑",
          directionalSpeedText(diagnosticComparison),
          diagnosticComparison.ok
            ? "同一小 ROI 诊断，严格匹配 resolution / sample / avatar / audio / seed / prompt"
            : diagnosticComparison.reason,
        ),
      ];
    }
    if (variant === "I") {
      const comparison = strictSpeedComparison(latencyItem, baselineF);
      const saved = tokenReductionPercent(latencyItem);
      return [
        comparisonMetricRow("相对 F（严格同条件）", comparison),
        metricRow(
          "同批 ROI/token 减少 ↑",
          Number.isFinite(saved) ? `${saved.toFixed(1)}%` : "N/A",
          Number.isFinite(saved)
            ? "来自统一 cohort 代表运行的 compact/full token"
            : "代表运行缺少 compact/full token，未跨样例拼数",
        ),
      ];
    }
    if (["J", "K", "L"].includes(variant)) {
      const controlCode = { J: "E", K: "D", L: "B" }[variant];
      const control = journeyLatencyEvidence(controlCode, resolution);
      return [
        comparisonMetricRow(
          `相对 ${controlCode}（同 step 的 1+5）`,
          strictSpeedComparison(latencyItem, control),
        ),
        metricRow(
          "首块发布时间线",
          "1 / 5 / 9 / 13 / 17 / 21 帧",
          "六个 1-latent stage；五处新增边界均需质量检查",
        ),
      ];
    }
    if (variant === "M") {
      const baselineG = journeyLatencyEvidence("G", resolution);
      const driftP95 = firstFinite(
        qualityItem?.quality?.metrics?.static_background_drift?.p95,
      );
      return [
        comparisonMetricRow("相对 G（旧背景锚定）", strictSpeedComparison(latencyItem, baselineG)),
        metricRow(
          "相对上传背景的远背景漂移 ↓",
          Number.isFinite(driftP95) ? `${driftP95.toFixed(4)} nMAE` : "N/A",
          "上传头像经同一 cover/crop 后作为静态参考；不是与生成版本 A 比较",
        ),
      ];
    }
    if (variant === "N") {
      const baselineM = journeyLatencyEvidence("M", resolution);
      const saved = tokenReductionPercent(latencyItem);
      const drift = firstFinite(
        qualityItem?.quality?.metrics?.static_background_drift?.mean,
      );
      return [
        comparisonMetricRow("相对 M（同背景 profile）", strictSpeedComparison(latencyItem, baselineM)),
        metricRow(
          "Q/K/V/FFN token 减少 ↑",
          Number.isFinite(saved) ? `${saved.toFixed(1)}%` : "N/A",
          "宽高 bucket 独立选择，可仅裁顶部确定背景行",
        ),
        metricRow(
          "相对上传背景的远背景漂移 ↓",
          Number.isFinite(drift) ? `${drift.toFixed(4)} nMAE` : "N/A",
          "只统计人物 alpha≤0.05 的高置信背景",
        ),
      ];
    }
    if (variant === "O") {
      // N must come from the dedicated A/F/K/N/O transition rerun.  Reusing
      // journeyLatencyEvidence("N") here would silently mix in the frozen J–N
      // follow-up source and invalidate the attribution.
      const transitionN = transitionLatencyEvidence("N", resolution);
      const saved = tokenReductionPercent(latencyItem);
      const transitionP95 = firstFinite(
        latencyItem?.metrics?.metrics?.stage0_cache_transition?.summary?.p95,
      );
      const driftP95 = firstFinite(
        qualityItem?.quality?.metrics?.static_background_drift?.p95,
      );
      return [
        comparisonMetricRow(
          "相对 N（独立 transition 同批）",
          strictSpeedComparison(latencyItem, transitionN),
        ),
        metricRow(
          "stage 1+ Q/K/V/FFN token 减少 ↑",
          Number.isFinite(saved) ? `${saved.toFixed(1)}%` : "N/A",
          "stage 0 保持全图；首帧发布后才迁移到紧凑人物 ROI",
        ),
        metricRow(
          "首帧后 cache 迁移 p95 ↓",
          Number.isFinite(transitionP95) ? formatMs(transitionP95) : "N/A",
          "20 次 measured 的服务端 stage0_cache_transition；不计入视觉 TTFF",
        ),
        metricRow(
          "相对上传背景的远背景漂移 p95 ↓",
          Number.isFinite(driftP95) ? `${driftP95.toFixed(4)} nMAE` : "N/A",
          "独立 canonical-quality-transition；与自动质量门槛同为高置信静态背景 p95",
        ),
      ];
    }
    if (variant === "P") {
      const transitionV2O = transitionV2LatencyEvidence("O", resolution);
      const fullTokens = firstFinite(
        latencyItem?.runtimeDiagnostics?.full_tokens_per_latent,
        latencyItem?.metrics?.counters?.full_tokens_per_latent,
      );
      const stage0Tokens = firstFinite(
        latencyItem?.runtimeDiagnostics?.stage0_tokens_per_latent,
        latencyItem?.metrics?.counters?.stage0_tokens_per_latent,
      );
      const postStageTokens = firstFinite(
        latencyItem?.runtimeDiagnostics?.post_stage0_tokens_per_latent,
        latencyItem?.metrics?.counters?.post_stage0_tokens_per_latent,
      );
      const reductionPpm = firstFinite(
        latencyItem?.runtimeDiagnostics?.post_stage0_token_reduction_ppm,
      );
      const stage0FullFrame = firstBoolean(
        Number.isFinite(fullTokens) && Number.isFinite(stage0Tokens)
          ? stage0Tokens === fullTokens
          : null,
        latencyItem?.metrics?.metadata?.stage_scope_execution?.stage0_roi_mode === "full"
          ? true
          : null,
      );
      const postStageReduction = Number.isFinite(reductionPpm)
        ? reductionPpm / 10000
        : Number.isFinite(fullTokens) && Number.isFinite(postStageTokens) && fullTokens > 0
          ? (1 - (postStageTokens / fullTokens)) * 100
          : tokenReductionPercent(latencyItem);
      const fallbackCount = firstFinite(
        latencyItem?.runtimeDiagnostics?.roi_selector_fallback_count,
      );
      const fullFrameFallback = firstBoolean(
        Number.isFinite(fallbackCount) ? fallbackCount > 0 : null,
        latencyItem?.metrics?.metadata?.stage_scope_execution?.full_frame_mask_fallback,
        latencyItem?.runtimeDiagnostics?.full_frame_mask_fallback,
      );
      const fallbackReason = firstString(
        latencyItem?.runtimeDiagnostics?.roi_selection?.fallback_reason,
        latencyItem?.metrics?.metadata?.roi_selection?.fallback_reason,
        latencyItem?.runtimeDiagnostics?.fallback_reason,
        latencyItem?.metrics?.metadata?.mask_profile_diagnostics?.reason,
      );
      return [
        comparisonMetricRow(
          "相对 O（transition-v2 同批）",
          strictSpeedComparison(latencyItem, transitionV2O),
        ),
        metricRow(
          "stage 0 全图不变",
          stage0FullFrame === null ? "N/A" : stage0FullFrame ? "是" : "否",
          "首帧仍按全图计算与发布；不把后续 ROI 收缩误记到 stage 0",
        ),
        metricRow(
          "post-stage token 减少 ↑",
          Number.isFinite(postStageReduction) ? `${postStageReduction.toFixed(1)}%` : "N/A",
          "只统计 stage 1+ 的紧凑 ROI；与 O/followup 分开计量",
        ),
        metricRow(
          "fallback reason",
          fallbackReason || (fullFrameFallback ? "未记录" : "未触发"),
          fullFrameFallback
            ? "命中全图安全回退时显示原因；未命中则保持“未触发”"
            : "当前代表运行未触发全图安全回退",
        ),
      ];
    }
    if (variant === "Q") {
      const transitionV3P = transitionV3LatencyEvidence("P", resolution);
      const transitionV3O = transitionV3LatencyEvidence("O", resolution);
      const diagnostics = latencyItem?.runtimeDiagnostics || {};
      const indexed = diagnostics.indexed_token_selection
        || latencyItem?.metrics?.metadata?.indexed_token_selection
        || {};
      const fullTokens = firstFinite(
        diagnostics.full_tokens_per_latent,
        indexed.full_tokens_per_latent,
        latencyItem?.metrics?.counters?.full_tokens_per_latent,
      );
      const stage0Tokens = firstFinite(
        diagnostics.stage0_tokens_per_latent,
        latencyItem?.metrics?.counters?.stage0_tokens_per_latent,
      );
      const requiredTokens = firstFinite(
        diagnostics.indexed_required_tokens_per_latent,
        indexed.required_active_tokens_per_latent,
        latencyItem?.metrics?.counters?.indexed_required_tokens_per_latent,
      );
      const bucketTokens = firstFinite(
        diagnostics.post_stage0_tokens_per_latent,
        indexed.active_tokens_per_latent,
        latencyItem?.metrics?.counters?.post_stage0_tokens_per_latent,
      );
      const paddingTokens = firstFinite(
        diagnostics.indexed_bucket_padding_tokens_per_latent,
        indexed.bucket_padding_tokens_per_latent,
        latencyItem?.metrics?.counters?.indexed_bucket_padding_tokens_per_latent,
      );
      const reductionPpm = firstFinite(diagnostics.post_stage0_token_reduction_ppm);
      const postStageReduction = Number.isFinite(reductionPpm)
        ? reductionPpm / 10000
        : Number.isFinite(fullTokens) && Number.isFinite(bucketTokens) && fullTokens > 0
          ? (1 - bucketTokens / fullTokens) * 100
          : null;
      const fallbackCount = firstFinite(diagnostics.roi_selector_fallback_count);
      const fullFrameFallback = firstBoolean(
        Number.isFinite(fallbackCount) ? fallbackCount > 0 : null,
        indexed.fallback,
        latencyItem?.metrics?.metadata?.stage_scope_execution?.full_frame_mask_fallback,
      );
      const fallbackReason = firstString(
        indexed.fallback_reason,
        latencyItem?.metrics?.metadata?.stage_scope_execution?.fallback_reason,
        diagnostics.roi_selection?.fallback_reason,
      );
      const stage0FullFrame = firstBoolean(
        Number.isFinite(fullTokens) && Number.isFinite(stage0Tokens)
          ? stage0Tokens === fullTokens
          : null,
        latencyItem?.metrics?.metadata?.stage_scope_execution?.stage0_roi_mode === "full"
          ? true
          : null,
      );
      const bucketScope = [requiredTokens, bucketTokens, paddingTokens].every(Number.isFinite)
        ? `${requiredTokens} / ${bucketTokens} / ${paddingTokens} token`
        : "N/A";
      return [
        comparisonMetricRow(
          "相对 P（transition-v3 同批）",
          strictSpeedComparison(latencyItem, transitionV3P),
        ),
        comparisonMetricRow(
          "相对 O（transition-v3 同批）",
          strictSpeedComparison(latencyItem, transitionV3O),
        ),
        metricRow(
          "stage 0 全图不变",
          stage0FullFrame === null ? "N/A" : stage0FullFrame ? "是" : "否",
          "首帧仍全图计算；indexed token 仅从 stage 1 开始",
        ),
        metricRow(
          "required / compiled bucket / padding",
          bucketScope,
          "required 覆盖人物与 lock support；padding 只填固定编译 bucket，不扩大合成 alpha",
        ),
        metricRow(
          "post-stage token 减少 ↑",
          Number.isFinite(postStageReduction) ? `${postStageReduction.toFixed(1)}%` : "N/A",
          "只统计 stage 1+ 非矩形 Q/K/V/FFN bucket；不同样例不拼接",
        ),
        metricRow(
          "fallback reason",
          fallbackReason || (fullFrameFallback ? "未记录" : "未触发"),
          fullFrameFallback
            ? "安全门槛不满足时整段回退全图，速度声明失效"
            : "当前代表运行未触发全图安全回退",
        ),
      ];
    }
    return [metricRow("专项指标", "N/A", "没有可靠同条件证据")];
  }

  function renderSecondaryMetrics(container, rows) {
    container.replaceChildren();
    rows.forEach((row) => {
      const item = document.createElement("div");
      item.className = "secondary-metric-row";
      item.title = row.title || row.scope || "";
      const heading = document.createElement("div");
      heading.className = "secondary-metric-heading";
      const label = document.createElement("span");
      label.className = "secondary-metric-label";
      label.textContent = row.label;
      const value = document.createElement("strong");
      value.className = "secondary-metric-value";
      value.textContent = row.value;
      heading.append(label, value);
      const scope = document.createElement("small");
      scope.className = "secondary-metric-scope";
      scope.textContent = row.scope || "";
      item.append(heading, scope);
      container.append(item);
    });
  }

  function updateVariantCards() {
    const resolution = state.journey.resolution;
    $$(".variant-card").forEach((card) => {
      const variant = card.dataset.variant;
      const latencyItem = journeyLatencyEvidence(variant, resolution);
      const qualityItem = journeyQualityEvidence(variant, resolution);
      const resolutionBadge = $(".badge.resolution", card);
      const latencyBadge = $(".badge.latency", card);
      const qualityBadge = $(".badge.quality", card);
      resolutionBadge.textContent = `${resolution} px`;
      setStatusBadge(latencyBadge, latencyItem?.latencyStatus || "pending", Number.isFinite(latencyItem?.ttff)
        ? (latencyItem.ttff <= 600 ? "延迟达标" : "延迟未达标")
        : "延迟待测");
      setStatusBadge(qualityBadge, qualityItem?.qualityStatus || "pending", qualityLabel(qualityItem));
      updateVariantMetrics(card, { latencyItem, qualityItem, resolution });
    });
    updateJourneyCohortStatus();
  }

  function updateJourneyCohortStatus() {
    const status = $("#journeyCohortStatus");
    const resolution = state.journey.resolution;
    const baseline = journeyLatencyEvidence("A", resolution);
    const items = JOURNEY_VARIANTS.map((variant) => journeyLatencyEvidence(variant, resolution));
    const complete = items.filter(Boolean).length;
    const mismatches = items.filter(Boolean).filter((item) => !strictInputMatch(item, baseline).ok);
    if (!baseline) {
      status.textContent = `${resolution} px · 缺少统一 A 基线；相对指标显示 N/A`;
      status.title = "没有找到固定 canonical browser benchmark";
      return;
    }
    const identity = comparisonIdentity(baseline);
    status.textContent = `${resolution} px · 统一 cohort · R–I ${complete}/10 · 2 次预热 + 20 次测量 · seed ${identity.seed || "N/A"}`;
    status.classList.toggle("is-warning", complete !== 10 || mismatches.length > 0);
    status.title = mismatches.length
      ? `${mismatches.length} 张卡身份不一致；其相对指标已禁用`
      : `sample ${identity.sampleId} · avatar ${identity.avatarId} · audio ${identity.audioSha256} · prompt ${identity.prompt}`;
  }

  function resetVariantCard(card) {
    const latency = $(".badge.latency", card);
    const quality = $(".badge.quality", card);
    setStatusBadge(latency, "pending", "延迟待测");
    const fallback = card.dataset.variant === "R" ? "质量参考" : "质量待评";
    setStatusBadge(quality, "pending", fallback);
    $("[data-role='ttff']", card).textContent = "N/A";
    renderSecondaryMetrics($("[data-role='secondary']", card), [
      metricRow("专项指标", "N/A", "当前分辨率没有可靠证据"),
    ]);
  }

  function setStatusBadge(element, status, label) {
    element.classList.remove("unknown", "good", "warn", "bad");
    element.classList.add(status === "pass" ? "good" : status === "fail" ? "bad" : "warn");
    element.textContent = label;
  }

  function updateVariantMetrics(card, evidence) {
    const { latencyItem } = evidence;
    const primary = $("[data-role='ttff']", card);
    primary.textContent = Number.isFinite(latencyItem?.ttff)
      ? formatMs(latencyItem.ttff)
      : "N/A";
    renderSecondaryMetrics(
      $("[data-role='secondary']", card),
      variantSecondaryMetrics(card.dataset.variant, evidence),
    );
  }

  function bindMatrixControls() {
    $("#matrixSampleSelect").addEventListener("change", (event) => {
      state.matrix.cohortKey = event.currentTarget.value || null;
      const selected = state.gallery.find((item) => (
        comparisonCohortKey(item) === state.matrix.cohortKey
      ));
      state.matrix.sampleId = selected?.sampleId || null;
      state.matrix.resolution = null;
      updateMatrixFilters();
      renderMatrix();
    });
    $("#matrixResolutionSelect").addEventListener("change", (event) => {
      state.matrix.resolution = event.currentTarget.value || null;
      renderMatrix();
    });
    $("#syncPlay").addEventListener("click", () => void playMatrixPlayback());
    $("#syncPause").addEventListener("click", pauseMatrixPlayback);
    $("#syncTimeline").addEventListener("pointerdown", () => { state.matrix.seeking = true; });
    $("#syncTimeline").addEventListener("pointerup", () => { state.matrix.seeking = false; });
    $("#syncTimeline").addEventListener("input", seekMatrixVideos);
    bindMatrixToggle("#faceZoom", "faceZoom", "face-zoom");
    bindMatrixToggle("#diffMode", "diffMode", "show-diff");
    bindMatrixToggle("#maskMode", "maskMode", "show-mask");
  }

  function replaceFilterOptions(select, options, selectedValue, emptyLabel) {
    select.replaceChildren();
    if (!options.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = emptyLabel;
      select.append(option);
      select.disabled = true;
      return null;
    }
    options.forEach(({ value, label }) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.append(option);
    });
    const nextValue = options.some((option) => option.value === selectedValue)
      ? selectedValue
      : options[0].value;
    select.value = nextValue;
    select.disabled = options.length < 2;
    return nextValue;
  }

  function updateMatrixFilters() {
    const playable = state.gallery.filter((item) => (
      item.videoUrl && item.resolution && comparisonCohortKey(item)
    ));
    const cohortMap = new Map();
    playable.forEach((item) => {
      const key = comparisonCohortKey(item);
      if (!cohortMap.has(key)) {
        cohortMap.set(key, { item, items: [] });
      }
      cohortMap.get(key).items.push(item);
    });
    const sampleOptions = Array.from(cohortMap, ([value, entry]) => {
      const representatives = selectMatrixRepresentatives(entry.items);
      const latest = latestEvidence(representatives) || entry.item;
      const latestTime = Math.max(...entry.items.map((item) => Date.parse(item.generatedAt || "") || 0));
      const gitCount = new Set(entry.items.map((item) => comparisonIdentity(item).gitRevision).filter(Boolean)).size;
      return {
        value,
        label: matrixCohortLabel(latest, representatives.length, gitCount),
        variantCount: representatives.length,
        latestTime,
      };
    }).sort((left, right) => (
      right.variantCount - left.variantCount
      || right.latestTime - left.latestTime
      || left.label.localeCompare(right.label, "zh-CN")
    ));
    state.matrix.cohortKey = replaceFilterOptions(
      $("#matrixSampleSelect"), sampleOptions, state.matrix.cohortKey, "暂无 clean cohort",
    );
    const selectedCohort = cohortMap.get(state.matrix.cohortKey);
    state.matrix.sampleId = selectedCohort?.item?.sampleId || null;

    const resolutions = [...new Set(
      playable
        .filter((item) => comparisonCohortKey(item) === state.matrix.cohortKey)
        .map((item) => item.resolution),
    )];
    const preferredOrder = ["416×720", "256×416"];
    resolutions.sort((left, right) => {
      const leftIndex = preferredOrder.indexOf(left);
      const rightIndex = preferredOrder.indexOf(right);
      if (leftIndex >= 0 || rightIndex >= 0) {
        return (leftIndex < 0 ? 99 : leftIndex) - (rightIndex < 0 ? 99 : rightIndex);
      }
      return left.localeCompare(right);
    });
    state.matrix.resolution = replaceFilterOptions(
      $("#matrixResolutionSelect"),
      resolutions.map((value) => ({ value, label: value })),
      state.matrix.resolution,
      "暂无分辨率",
    );
  }

  function matrixLatencyEvidence(item) {
    return latestEvidence(state.gallery.filter((candidate) => (
      candidate.variant === item.variant
      && candidate.resolution === item.resolution
      && candidate.firstFrameAudioMode === item.firstFrameAudioMode
      && candidate.formalBrowserBenchmark === true
      && Number.isFinite(candidate.ttff)
      && comparisonCohortKey(candidate) === state.matrix.cohortKey
    )));
  }

  function bindMatrixToggle(selector, stateKey, className) {
    $(selector).addEventListener("click", (event) => {
      state.matrix[stateKey] = !state.matrix[stateKey];
      event.currentTarget.setAttribute("aria-pressed", String(state.matrix[stateKey]));
      $$(".matrix-media").forEach((media) => media.classList.toggle(className, state.matrix[stateKey]));
    });
  }

  function renderMatrix() {
    const grid = $("#matrixGrid");
    const empty = $("#matrixEmpty");
    disposeMatrixVideos();
    grid.replaceChildren();

    const candidates = state.gallery.filter((item) => (
      item.videoUrl
      && item.resolution === state.matrix.resolution
      && comparisonCohortKey(item) === state.matrix.cohortKey
    ));
    const playable = selectMatrixRepresentatives(candidates);
    empty.hidden = playable.length > 0;
    if (!playable.length) {
      $("#matrixGroupStatus").textContent = "当前 clean cohort / 分辨率没有可播放结果";
      $("#matrixEmptyTitle").textContent = "当前分组还没有可比较结果";
      $("#matrixEmptyMessage").textContent = "缺少 avatar/audio 哈希、seed、prompt、clean Git/model 或 mask provenance 的结果不会进入同步时间轴。";
      return;
    }

    const selected = playable[0];
    const identity = comparisonIdentity(selected);
    const gitCount = new Set(candidates.map((item) => comparisonIdentity(item).gitRevision).filter(Boolean)).size;
    const scope = gitCount > 1
      ? `${gitCount} 个 Git 批次 · 仅同步比较画质，禁止跨批次计算相对加速`
      : `git ${identity.gitRevision.slice(0, 8)} · 可做同批对照`;
    $("#matrixGroupStatus").textContent = `${selected.sampleLabel} · ${selected.resolution} · seed ${identity.seed} · ${scope} · ${playable.length} 个版本`;
    $("#matrixEmptyTitle").textContent = "还没有可比较的固定实验";
      $("#matrixEmptyMessage").textContent = "完成至少一个 R–Q 版本后，这里会自动载入视频、mask、差分图和指标。";

    playable.forEach((item, index) => {
      const measuredLatency = matrixLatencyEvidence(item);
      grid.append(createMatrixCard(item, `${item.variant}:${index}`, measuredLatency));
    });
    state.galleryVideos = $$("video", grid);
    const audioSelected = state.galleryVideos.find((video) => video.dataset.audioKey === state.matrix.audioKey)
      || state.galleryVideos.find((video) => video.dataset.variant === state.matrix.audioVariant)
      || state.galleryVideos[0]
      || null;
    state.matrix.audioKey = audioSelected?.dataset.audioKey || null;
    state.matrix.audioVariant = audioSelected?.dataset.variant || null;
    applyMatrixAudioMaster();
    const leader = state.galleryVideos[0];
    if (leader) {
      leader.addEventListener("loadedmetadata", updateMatrixDuration);
      leader.addEventListener("durationchange", updateMatrixDuration);
      leader.addEventListener("timeupdate", updateMatrixTimeline);
      leader.addEventListener("play", alignMatrixTimes);
    }
  }

  function createMatrixCard(item, audioKey, measuredLatency = null) {
    const card = document.createElement("article");
    card.className = "matrix-video-card";

    const head = document.createElement("div");
    head.className = "matrix-video-head";
    const title = document.createElement("strong");
    const audioModeSuffix = item.firstFrameAudioMode !== "legacy-muted"
      ? ` · ${item.firstFrameAudioMode}`
      : "";
    title.textContent = `${item.variant} · ${variantLabels[item.variant] || "实验版本"}${audioModeSuffix}`;
    const res = document.createElement("span");
    res.textContent = item.resolution || "分辨率未记录";
    head.append(title, res);

    const media = document.createElement("div");
    media.className = "matrix-media";
    media.classList.toggle("face-zoom", state.matrix.faceZoom);
    media.classList.toggle("show-diff", state.matrix.diffMode);
    media.classList.toggle("show-mask", state.matrix.maskMode);
    const video = document.createElement("video");
    video.src = item.videoUrl;
    video.preload = "metadata";
    video.playsInline = true;
    video.muted = true;
    video.dataset.variant = item.variant;
    video.dataset.audioKey = audioKey;
    video.poster = item.firstFrameUrl || "";
    media.append(video);
    if (item.diffUrl) {
      const diff = createOverlayImage(item.diffUrl, "diff-image", `${item.variant} 与 A 参考的首帧差分图`);
      diff.title = "首帧 RGB 绝对差分（4× 可视化增益）";
      media.append(diff);
    }
    if (item.maskUrl) media.append(createOverlayImage(item.maskUrl, "mask-image", `${item.variant} mask`));
    attachVideoPlayButton(video, {
      container: media,
      label: `矩阵视频（${item.variant} · ${variantLabels[item.variant] || "实验版本"}）`,
      onPlay: () => {
        return playSingleMatrixVideo(video, audioKey);
      },
      onPause: () => video.pause(),
    });
    const transport = createMatrixVideoTransport(video, item.variant);

    const foot = document.createElement("div");
    foot.className = "matrix-video-foot";
    const metrics = document.createElement("div");
    metrics.className = "matrix-metrics";
    const ttff = document.createElement("span");
    ttff.textContent = "TTFF p95 ";
    ttff.title = "同一 clean cohort 的正式 click→Canvas 浏览器 2+20 基准";
    const ttffValue = document.createElement("strong");
    ttffValue.textContent = Number.isFinite(measuredLatency?.ttff)
      ? formatMs(measuredLatency.ttff)
      : "—";
    ttff.append(ttffValue);
    const quality = document.createElement("span");
    quality.textContent = "QUALITY ";
    const qualityValue = document.createElement("strong");
    qualityValue.textContent = qualityLabel(item, { compact: true });
    qualityValue.title = item.quality?.review_scope === "automatic_and_manual"
      ? "自动指标与人工检查"
      : "canonical 自动指标；人工检查状态单独保留";
    quality.append(qualityValue);
    metrics.append(ttff, quality);
    const audioMaster = document.createElement("button");
    audioMaster.type = "button";
    audioMaster.className = "matrix-audio-master";
    audioMaster.dataset.audioVariant = item.variant;
    audioMaster.dataset.audioKey = audioKey;
    audioMaster.textContent = "设为声音主轨";
    audioMaster.setAttribute("aria-pressed", String(state.matrix.audioKey === audioKey));
    audioMaster.addEventListener("click", () => selectMatrixAudioMaster(audioKey));
    foot.append(metrics, audioMaster);

    card.append(head, media, transport, foot);
    return card;
  }

  function createMatrixVideoTransport(video, variant) {
    const transport = document.createElement("div");
    transport.className = "matrix-video-transport";
    transport.dataset.variant = variant;

    const current = document.createElement("output");
    current.className = "matrix-video-time matrix-video-current";
    current.dataset.role = "matrix-video-current";
    current.textContent = "00:00.00";

    const scrubber = document.createElement("input");
    scrubber.type = "range";
    scrubber.min = "0";
    scrubber.max = "1000";
    scrubber.step = "1";
    scrubber.value = "0";
    scrubber.disabled = true;
    scrubber.dataset.role = "matrix-video-timeline";
    scrubber.dataset.variant = variant;
    scrubber.setAttribute("aria-label", `${variant} 视频独立进度`);

    const duration = document.createElement("output");
    duration.className = "matrix-video-time matrix-video-duration";
    duration.dataset.role = "matrix-video-duration";
    duration.textContent = "--:--";

    const mediaDuration = () => (
      Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0
    );
    let scrubbing = false;
    const update = () => {
      const total = mediaDuration();
      const elapsed = Number.isFinite(video.currentTime) ? video.currentTime : 0;
      duration.textContent = total ? formatTime(total) : "--:--";
      scrubber.disabled = !total;
      if (scrubbing) return;
      current.textContent = formatTime(elapsed);
      scrubber.value = total
        ? String(Math.round((Math.min(elapsed, total) / total) * 1000))
        : "0";
      scrubber.setAttribute(
        "aria-valuetext",
        total ? `${formatTime(elapsed)} / ${formatTime(total)}` : "视频尚未就绪",
      );
    };
    const seekOnlyThisVideo = () => {
      const total = mediaDuration();
      if (!total) return;
      scrubbing = true;
      state.matrix.syncPlayback = false;
      const nextTime = (Number(scrubber.value) / 1000) * total;
      video.currentTime = Math.min(Math.max(nextTime, 0), total);
      current.textContent = formatTime(nextTime);
      scrubber.setAttribute("aria-valuetext", `${formatTime(nextTime)} / ${formatTime(total)}`);
    };
    const finishScrubbing = () => {
      seekOnlyThisVideo();
      window.requestAnimationFrame(() => {
        scrubbing = false;
        update();
      });
    };
    const seekFromPointer = (event) => {
      const bounds = scrubber.getBoundingClientRect();
      if (!bounds.width) return;
      const ratio = Math.min(Math.max((event.clientX - bounds.left) / bounds.width, 0), 1);
      scrubber.value = String(Math.round(ratio * 1000));
      seekOnlyThisVideo();
    };

    scrubber.addEventListener("pointerdown", (event) => {
      scrubbing = true;
      state.matrix.syncPlayback = false;
      scrubber.setPointerCapture?.(event.pointerId);
      seekFromPointer(event);
    });
    scrubber.addEventListener("pointermove", (event) => {
      if (scrubbing) seekFromPointer(event);
    });
    scrubber.addEventListener("input", seekOnlyThisVideo);
    scrubber.addEventListener("change", finishScrubbing);
    scrubber.addEventListener("pointerup", (event) => {
      seekFromPointer(event);
      if (scrubber.hasPointerCapture?.(event.pointerId)) {
        scrubber.releasePointerCapture(event.pointerId);
      }
      finishScrubbing();
    });
    scrubber.addEventListener("pointercancel", finishScrubbing);
    scrubber.addEventListener("blur", () => {
      scrubbing = false;
      update();
    });
    ["loadedmetadata", "durationchange", "timeupdate", "seeked", "ended", "emptied"]
      .forEach((eventName) => video.addEventListener(eventName, update));

    transport.append(current, scrubber, duration);
    update();
    return transport;
  }

  function createOverlayImage(src, className, alt) {
    const image = document.createElement("img");
    image.className = className;
    image.src = src;
    image.alt = alt;
    image.loading = "lazy";
    return image;
  }

  function matrixDuration() {
    const durations = state.galleryVideos.map((video) => video.duration).filter(Number.isFinite);
    return durations.length ? Math.min(...durations) : 0;
  }

  function updateMatrixDuration() {
    $("#timelineDuration").textContent = formatTime(matrixDuration());
  }

  function updateMatrixTimeline(event) {
    if (state.matrix.seeking) return;
    const duration = matrixDuration();
    if (!duration) return;
    alignMatrixTimes();
    $("#syncTimeline").value = String(Math.round((event.currentTarget.currentTime / duration) * 1000));
    $("#timelineTime").textContent = formatTime(event.currentTarget.currentTime);
  }

  function seekMatrixVideos(event) {
    const duration = matrixDuration();
    if (!duration) return;
    const nextTime = (Number(event.currentTarget.value) / 1000) * duration;
    state.galleryVideos.forEach((video) => { video.currentTime = Math.min(nextTime, video.duration || nextTime); });
    $("#timelineTime").textContent = formatTime(nextTime);
  }

  function alignMatrixTimes() {
    if (!state.matrix.syncPlayback) return;
    const leader = state.galleryVideos[0];
    if (!leader) return;
    state.galleryVideos.slice(1).forEach((video) => {
      if (Math.abs(video.currentTime - leader.currentTime) > 0.08) video.currentTime = leader.currentTime;
    });
  }

  function playSingleMatrixVideo(video, audioKey) {
    state.matrix.syncPlayback = false;
    $("#audioPreview").pause();
    $("#liveAudio").pause();
    pauseFirstFrameSpecialistPlayback();
    state.galleryVideos.forEach((other) => {
      if (other !== video) other.pause();
    });
    selectMatrixAudioMaster(audioKey);
    applyMatrixAudioMaster();
    return video.play();
  }

  function playMatrixPlayback(audioKey = null) {
    state.matrix.syncPlayback = true;
    if (audioKey) selectMatrixAudioMaster(audioKey);
    $("#audioPreview").pause();
    $("#liveAudio").pause();
    pauseFirstFrameSpecialistPlayback();
    applyMatrixAudioMaster();
    const master = state.galleryVideos.find(
      (video) => video.dataset.audioKey === state.matrix.audioKey,
    );
    const ordered = master
      ? [master, ...state.galleryVideos.filter((video) => video !== master)]
      : state.galleryVideos;
    if (master?.ended) {
      state.galleryVideos.forEach((video) => { video.currentTime = 0; });
    }
    const attempts = ordered.map((video) => video.play().catch((error) => {
      if (video === master) toast(`声音主轨等待再次点击播放：${error.message}`, "error");
    }));
    return Promise.all(attempts);
  }

  function pauseMatrixPlayback() {
    state.matrix.syncPlayback = false;
    state.galleryVideos.forEach((video) => video.pause());
  }

  function disposeMatrixVideos() {
    state.matrix.syncPlayback = false;
    state.galleryVideos.forEach((video) => {
      video.pause();
      video.muted = true;
      video.removeAttribute("src");
      video.load();
    });
    state.galleryVideos = [];
  }

  function selectMatrixAudioMaster(audioKey) {
    const syncPlayback = state.matrix.syncPlayback;
    const previousPlaying = syncPlayback && state.galleryVideos.some((video) => !video.paused);
    const timelineLeader = state.galleryVideos[0];
    const nextLeader = state.galleryVideos.find((video) => video.dataset.audioKey === audioKey);
    if (!nextLeader) return;
    state.matrix.audioKey = nextLeader.dataset.audioKey;
    state.matrix.audioVariant = nextLeader.dataset.variant;
    if (syncPlayback && timelineLeader && nextLeader && Number.isFinite(timelineLeader.currentTime)) {
      nextLeader.currentTime = timelineLeader.currentTime;
    }
    applyMatrixAudioMaster();
    if (syncPlayback && previousPlaying && nextLeader.paused) nextLeader.play().catch(() => {});
  }

  function applyMatrixAudioMaster() {
    let selectedLabel = "—";
    let selectedCount = 0;
    state.galleryVideos.forEach((video) => {
      const selected = selectedCount === 0 && video.dataset.audioKey === state.matrix.audioKey;
      if (selected) selectedCount += 1;
      video.muted = !selected;
      if (selected) selectedLabel = `${video.dataset.variant} · ${variantLabels[video.dataset.variant] || "实验版本"}`;
    });
    $$(".matrix-audio-master").forEach((button) => {
      const selected = button.dataset.audioKey === state.matrix.audioKey;
      button.setAttribute("aria-pressed", String(selected));
      button.textContent = selected ? "当前声音主轨" : "设为声音主轨";
    });
    const status = $("#matrixAudioStatus");
    if (status) status.textContent = `声音主轨：${selectedLabel}`;
  }

  function bindLiveForm() {
    $("#avatarFile").addEventListener("change", onAvatarSelected);
    $("#audioFile").addEventListener("change", onAudioSelected);
    $("#runForm").addEventListener("submit", onRunSubmitted);
    $("#browserBatchStart").addEventListener("click", () => void startBrowserBatch());
    $("#browserBatchCancel").addEventListener("click", cancelBrowserBatch);
    $("#prepareButton").addEventListener("click", () => void startPreparation());
    $("#variantSelect").addEventListener("change", () => {
      updateFirstFrameAudioModeUI();
      updateChunkScheduleUI();
      invalidatePreparation("实验版本已改变");
    });
    $("#chunkScheduleSelect").addEventListener("change", () => {
      updateChunkScheduleUI();
      invalidatePreparation("生成分块已改变，请为新任务重新准备");
    });
    $("#firstFrameAudioModeSelect").addEventListener("change", () => {
      invalidatePreparation("E 首帧音频专项模式已改变");
    });
    $("#resolutionSelect").addEventListener("change", () => invalidatePreparation("分辨率已改变"));
    $("#promptInput").addEventListener("input", () => invalidatePreparation("提示词已改变"));
    $("#seedInput").addEventListener("input", () => invalidatePreparation("Seed 已改变"));
    bindLiveAudioTransport();
    updateFirstFrameAudioModeUI();
    updateChunkScheduleUI();
    updatePreparationUI();
    updateRunReadiness();
  }

  async function onAvatarSelected(event) {
    if (state.run.running || state.batch.running) {
      toast("当前任务结束后才能更换头像", "error");
      return;
    }
    const file = event.target.files?.[0];
    if (!file) return;
    resetAvatarState();
    $("#avatarFileName").textContent = file.name;

    if (state.avatar.imageUrl) URL.revokeObjectURL(state.avatar.imageUrl);
    state.avatar.imageUrl = URL.createObjectURL(file);
    $("#avatarThumb").src = state.avatar.imageUrl;
    $("#avatarThumb").hidden = false;

    try {
      state.avatar.image = await loadImage(state.avatar.imageUrl);
      initializeMaskCanvas(state.avatar.image, null);
      await uploadAvatar(file);
    } catch (error) {
      state.avatar.status = "failed";
      setAvatarStatus("failed", `头像准备失败：${error.message}`, null);
      updateRunReadiness();
      toast(`头像准备失败：${error.message}`, "error");
    }
  }

  async function onAudioSelected(event) {
    if (state.run.running || state.batch.running) {
      toast("当前任务结束后才能更换音频", "error");
      return;
    }
    const file = event.target.files?.[0];
    if (!file) return;
    releaseUploadedAudioUrl();
    const uploadToken = state.audio.uploadToken;
    state.audio.objectUrl = URL.createObjectURL(file);
    state.audio.status = "uploading";
    $("#audioFileName").textContent = `${file.name} · 上传准备中`;
    $("#audioPrepMetric").textContent = "上传中";
    const preview = $("#audioPreview");
    preview.src = state.audio.objectUrl;
    preview.hidden = false;
    const liveAudio = $("#liveAudio");
    liveAudio.src = state.audio.objectUrl;
    liveAudio.load();
    updateRunReadiness();
    setLiveAudioStatus("preparing", "音频正在上传到推理缓存；该成本不计入视觉 TTFF");

    const started = performance.now();
    try {
      const form = new FormData();
      form.append("audio", file, file.name);
      const response = await fetch("/api/audios", { method: "POST", body: form });
      const payload = await parseResponse(response);
      if (uploadToken !== state.audio.uploadToken) return;
      const record = payload.audio || {};
      if (!record.audio_id) throw new Error("音频准备响应缺少 audio_id");
      state.audio.id = record.audio_id;
      state.audio.sha256 = record.sha256 || record.audio_id;
      state.audio.status = "ready";
      state.audio.uploadMs = performance.now() - started;
      $("#audioFileName").textContent = `${file.name} · 已就绪`;
      $("#audioPrepMetric").textContent = formatMs(state.audio.uploadMs);
      setLiveAudioStatus(
        "ready",
        "音频已在服务端就绪；点击仅提交 audio_id，Canvas 后与 HLS 同步启动",
      );
    } catch (error) {
      if (uploadToken !== state.audio.uploadToken) return;
      state.audio.status = "failed";
      state.audio.id = null;
      state.audio.sha256 = null;
      state.audio.uploadMs = null;
      $("#audioFileName").textContent = `${file.name} · 准备失败`;
      $("#audioPrepMetric").textContent = "失败";
      setLiveAudioStatus("failed", `音频准备失败：${error.message}`);
      toast(`音频准备失败：${error.message}`, "error");
    } finally {
      if (uploadToken === state.audio.uploadToken) updateRunReadiness();
    }
  }

  function releaseUploadedAudioUrl() {
    const preview = $("#audioPreview");
    const liveAudio = $("#liveAudio");
    const objectUrl = state.audio.objectUrl;
    state.audio.objectUrl = null;
    state.audio.uploadToken += 1;
    state.audio.id = null;
    state.audio.sha256 = null;
    state.audio.status = "empty";
    state.audio.uploadMs = null;
    stopLiveAudioTransport({ resetTime: true });
    preview.pause();
    [preview, liveAudio].forEach((media) => {
      media.removeAttribute("src");
      media.load();
    });
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    const metric = $("#audioPrepMetric");
    if (metric) metric.textContent = "—";
  }

  function bindLiveAudioTransport() {
    const audio = $("#liveAudio");
    const video = $("#liveVideo");
    const preview = $("#audioPreview");

    preview.addEventListener("play", () => {
      if (state.run.running || state.batch.running) {
        preview.pause();
        preview.currentTime = 0;
        setLiveAudioStatus("primed", "运行期间请使用主时钟音频控制条");
        addEventLog("audio_waiting", "已阻止独立预览音轨在运行期间播放");
        return;
      }
      if (!audio.paused) audio.pause();
      pauseMatrixPlayback();
      pauseFirstFrameSpecialistPlayback();
    });

    audio.addEventListener("play", () => {
      pauseFirstFrameSpecialistPlayback();
      if (state.run.hlsBufferingAudioPause) {
        audio.pause();
        if (state.run.hlsBufferRecoveryKick) state.run.hlsBufferRecoveryKick();
        setLiveAudioStatus("buffering", "HLS 正在补充缓冲；恢复后自动续播");
        return;
      }
      if (
        state.run.running
        && state.run.audioMode === "uploaded_audio_master"
        && !state.run.firstFramePainted
        && !audio.muted
      ) {
        audio.pause();
        audio.currentTime = 0;
        setLiveAudioStatus("primed", "等待 Canvas 首帧后再播放原声");
        addEventLog("audio_waiting", "已阻止首帧绘制前的有声播放");
        return;
      }
      if (
        state.run.audioMode === "uploaded_audio_master"
        && state.run.firstFramePainted
        && !state.run.hlsSynchronizedStartPrepared
        && !audio.muted
      ) {
        audio.pause();
        audio.currentTime = 0;
        setLiveAudioStatus("waiting", "等待 HLS 起点后同步启动原声");
        addEventLog("audio_waiting", "HLS 尚未准备共同起点；保留 Canvas");
        return;
      }
      if (
        state.run.audioMode === "uploaded_audio_master"
        && state.run.hlsSynchronizedStartPrepared
        && !state.run.hlsInitialAlignmentComplete
        && Number.isFinite(state.run.hlsSynchronizedStartTarget)
        && Math.abs(audio.currentTime - state.run.hlsSynchronizedStartTarget) > 0.01
      ) {
        audio.currentTime = state.run.hlsSynchronizedStartTarget;
      }
      if (state.run.firstFramePainted && !audio.muted) state.run.audioAudibleRequested = true;
    });
    audio.addEventListener("playing", onLiveAudioPlaying);
    audio.addEventListener("error", () => {
      if (!state.audio.objectUrl || (audio.currentSrc && audio.currentSrc !== state.audio.objectUrl)) return;
      const code = audio.error?.code ?? "unknown";
      markLiveAudioBlocked(new Error(`上传音频无法由浏览器解码（MediaError ${code}）`));
    });
    audio.addEventListener("pause", () => {
      stopLiveDriftMonitor();
      if (state.run.hlsBufferingAudioPause) {
        commandVideoPause(video);
        setLiveAudioStatus("buffering", "HLS 缓冲不足；音频主时钟已暂停");
        scheduleBrowserMetricsUpdate("hls_buffering_pause");
        return;
      }
      if (state.run.audioAudibleRequested && !state.run.commandedVideoPause) {
        commandVideoPause(video);
      }
      if (!audio.ended && state.run.audioPlaybackStartEpochMs) {
        setLiveAudioStatus("paused", "原声已暂停");
        scheduleBrowserMetricsUpdate("audio_paused_media_state");
      }
    });
    audio.addEventListener("ended", () => {
      state.run.hlsBufferingAudioPause = false;
      commandVideoPause(video);
      stopLiveDriftMonitor();
      setLiveAudioStatus("ended", "原声播放完成");
      scheduleBrowserMetricsUpdate("audio_playback_ended_media_state");
    });
    audio.addEventListener("waiting", () => {
      commandVideoPause(video);
      if (state.run.audioAudibleRequested) setLiveAudioStatus("buffering", "原声缓冲中…");
    });
    audio.addEventListener("canplay", () => {
      if (state.run.audioAudibleRequested && !audio.paused) syncLiveVideoToAudio({ force: true });
    });
    audio.addEventListener("seeking", () => syncLiveVideoToAudio({ force: true }));
    audio.addEventListener("seeked", () => syncLiveVideoToAudio({ force: true }));
    audio.addEventListener("ratechange", () => {
      if (Number.isFinite(audio.playbackRate)) video.playbackRate = audio.playbackRate;
    });

    video.addEventListener("play", () => {
      if (state.run.hlsBufferingAudioPause) {
        commandVideoPause(video);
        if (state.run.hlsBufferRecoveryKick) state.run.hlsBufferRecoveryKick();
        return;
      }
      if (state.run.commandedVideoPlay) {
        state.run.commandedVideoPlay = false;
        return;
      }
      if (state.run.firstFramePainted && audio.paused && !audio.ended) {
        state.run.audioAudibleRequested = true;
        audio.muted = false;
        audio.play().catch((error) => {
          commandVideoPause(video);
          markLiveAudioBlocked(error);
        });
      }
    });
    video.addEventListener("pause", () => {
      if (state.run.commandedVideoPause) {
        state.run.commandedVideoPause = false;
        return;
      }
      if (!audio.paused && state.run.audioAudibleRequested) audio.pause();
    });
    video.addEventListener("seeking", () => {
      if (state.run.syncingVideoSeek) return;
      if (Number.isFinite(video.currentTime) && Number.isFinite(audio.duration)) {
        audio.currentTime = Math.min(Math.max(video.currentTime, 0), audio.duration);
      }
    });
    video.addEventListener("seeked", () => { state.run.syncingVideoSeek = false; });
  }

  function setLiveAudioStatus(status, message) {
    const strip = $("#liveAudioStrip");
    if (strip) strip.dataset.status = status;
    const label = $("#liveAudioStatus");
    if (label) label.textContent = message;
  }

  function primeLiveAudioFromGesture() {
    const audio = $("#liveAudio");
    const generation = state.run.generation;
    state.run.audioMode = "uploaded_audio_master";
    state.run.audioPrimed = false;
    state.run.audioAudibleRequested = false;
    state.run.audioPlaybackBlocked = false;
    $("#audioPreview").pause();
    audio.pause();
    audio.currentTime = 0;
    audio.muted = true;
    setLiveAudioStatus("priming", "正在用本次点击解锁原声…");

    let prime;
    try {
      prime = audio.play();
    } catch (error) {
      prime = Promise.reject(error);
    }
    const attempt = Promise.resolve(prime).then(
      () => ({ status: "played" }),
      (error) => ({ status: "rejected", error }),
    );
    let timeoutId = null;
    const timeout = new Promise((resolve) => {
      timeoutId = window.setTimeout(
        () => resolve({ status: "timeout", error: new Error("audio prime timed out") }),
        AUDIO_PRIME_TIMEOUT_MS,
      );
    });
    state.run.audioPrimePromise = Promise.race([attempt, timeout]).then((outcome) => {
      if (timeoutId !== null) window.clearTimeout(timeoutId);
      if (generation !== state.run.generation) return false;
      audio.pause();
      audio.currentTime = 0;
      // Keep the transport physically muted until Canvas paint, even when the
      // browser accepted the gesture prime immediately.
      audio.muted = !state.run.firstFramePainted;
      if (outcome.status === "played") {
        state.run.audioPrimed = true;
        setLiveAudioStatus("primed", "原声已解锁，等待 Canvas 与 HLS 共同起点");
        return true;
      }
      state.run.audioPrimed = false;
      state.run.audioPlaybackBlocked = true;
      const detail = outcome.status === "timeout"
        ? "预解锁等待超时"
        : `浏览器未接受预解锁：${outcome.error?.message || "unknown error"}`;
      setLiveAudioStatus("blocked", "自动解锁失败；同步起点就绪后可用下方播放键开启原声");
      addEventLog("audio_unlock", detail, true);
      return false;
    });
  }

  function prepareSilentBatchAudio() {
    stopLiveAudioTransport({ resetTime: true });
    $("#audioPreview").pause();
    state.run.audioMode = "silent_benchmark";
    state.run.audioPrimePromise = Promise.resolve(false);
    setLiveAudioStatus("silent", "正式批跑静音；视觉 TTFF 口径不变");
  }

  function requestAudibleAudioAfterFirstPaint() {
    if (state.run.audioMode !== "uploaded_audio_master" || state.run.audioStartRequested) return;
    state.run.audioStartRequested = true;
    setLiveAudioStatus("waiting", "Canvas 已显示；等待 HLS 起点后同步启动原声");
    addEventLog("audio_waiting", "点击仅完成原声解锁；等待 HLS/audio 共同起点");
    if (state.run.hlsAlignmentKick) state.run.hlsAlignmentKick();
  }

  function onLiveAudioPlaying() {
    const audio = $("#liveAudio");
    if (!state.run.audioAudibleRequested || audio.muted) return;
    $("#audioPreview").pause();
    pauseMatrixPlayback();
    pauseFirstFrameSpecialistPlayback();
    setLiveAudioStatus("playing", "上传原声播放中 · 作为视频主时钟");
    startLiveDriftMonitor();
    syncLiveVideoToAudio({ force: true });
    if (state.run.audioPlaybackStartEpochMs !== null) return;

    state.run.audioPlaybackStartPerfMs = performance.now();
    state.run.audioPlaybackStartEpochMs = Date.now();
    state.run.audioPlaybackBlocked = false;
    const elapsed = state.run.audioPlaybackStartPerfMs - state.run.clickPerfMs;
    $("#audioStartMetric").textContent = formatMs(elapsed);
    addEventLog("audio_playing", `上传原声已开始 · click + ${formatMs(elapsed)}`);
    mergeBrowserMediaFields();
    scheduleBrowserMetricsUpdate("audio_playback_start");
    if (state.run.hlsAlignmentKick) state.run.hlsAlignmentKick();
  }

  function markLiveAudioBlocked(error) {
    state.run.audioPlaybackBlocked = true;
    setLiveAudioStatus("blocked", "有声自动播放受限，请点击播放键");
    addEventLog("audio_blocked", `请手动开启上传原声：${error.message}`, true);
    mergeBrowserMediaFields();
    scheduleBrowserMetricsUpdate("audio_playback_blocked");
  }

  function commandVideoPause(video = $("#liveVideo")) {
    if (video.paused) return;
    state.run.commandedVideoPause = true;
    video.pause();
  }

  function commandVideoPlay(video = $("#liveVideo")) {
    if (!video.paused) return;
    state.run.commandedVideoPlay = true;
    video.play().catch((error) => {
      state.run.commandedVideoPlay = false;
      addEventLog("video_play", `画面播放等待用户操作：${error.message}`, true);
    });
  }

  function seekableTarget(video, requested) {
    if (!video.seekable?.length) return Number.isFinite(video.duration)
      ? Math.min(requested, Math.max(0, video.duration - 0.02))
      : requested;
    for (let index = 0; index < video.seekable.length; index += 1) {
      const start = video.seekable.start(index);
      const end = video.seekable.end(index);
      if (requested >= start && requested <= end) return Math.min(requested, Math.max(start, end - 0.02));
    }
    const last = video.seekable.length - 1;
    return Math.min(Math.max(requested, video.seekable.start(0)), Math.max(0, video.seekable.end(last) - 0.02));
  }

  function seekableAudioTarget(video, requested) {
    if (!Number.isFinite(requested) || requested < 0 || !video.seekable?.length) return null;
    for (let index = 0; index < video.seekable.length; index += 1) {
      const start = video.seekable.start(index);
      const end = video.seekable.end(index);
      if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) continue;
      // The unmodified audio clock must be represented by buffered HLS media.
      // Only the final 20 ms decoder safety margin may be clamped.
      if (requested < start - 0.001 || requested > end + 0.001) continue;
      return Math.min(Math.max(requested, start), Math.max(start, end - 0.02));
    }
    return null;
  }

  function synchronizedHlsStartTarget(video) {
    if (!video.seekable?.length) return null;
    const start = video.seekable.start(0);
    const end = video.seekable.end(0);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return null;
    const target = start + 0.02;
    return target <= end - 0.02 ? target : null;
  }

  function hlsBufferedAheadSeconds(video, target) {
    if (!Number.isFinite(target) || !video.buffered?.length) return 0;
    for (let index = 0; index < video.buffered.length; index += 1) {
      const start = video.buffered.start(index);
      const end = video.buffered.end(index);
      if (target >= start - 0.001 && target <= end + 0.001) {
        return Math.max(0, end - target);
      }
    }
    return 0;
  }

  function hlsSeekableAheadSeconds(video, target) {
    if (!Number.isFinite(target) || !video.seekable?.length) return 0;
    for (let index = 0; index < video.seekable.length; index += 1) {
      const start = video.seekable.start(index);
      const end = video.seekable.end(index);
      if (target >= start - 0.001 && target <= end + 0.001) {
        return Math.max(0, end - target);
      }
    }
    return 0;
  }

  function requiredInitialHlsBufferSeconds(audio, target) {
    const duration = Number(audio.duration);
    const desired = Number.isFinite(duration) && duration > 0
      ? Math.min(4, Math.max(1, duration * 0.5))
      : 4;
    if (!Number.isFinite(duration) || duration <= 0) return desired;
    const playableAfterTarget = Math.max(0.02, duration - target - 0.04);
    return Math.min(desired, playableAfterTarget);
  }

  function seekHlsVideoOnce(video, target, isCurrentTransport) {
    if (Math.abs(target - video.currentTime) <= 0.01) return Promise.resolve(true);
    return new Promise((resolve, reject) => {
      let settled = false;
      let timeoutId = null;
      const cleanup = () => {
        video.removeEventListener("seeked", onSeeked);
        video.removeEventListener("error", onError);
        if (timeoutId !== null) window.clearTimeout(timeoutId);
      };
      const finish = (result, error = null) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (error) reject(error);
        else resolve(result);
      };
      const onSeeked = () => finish(isCurrentTransport());
      const onError = () => finish(false, new Error("HLS 同步启动 seek 失败"));
      video.addEventListener("seeked", onSeeked);
      video.addEventListener("error", onError, { once: true });
      timeoutId = window.setTimeout(() => {
        const residual = Math.abs(target - video.currentTime);
        if (isCurrentTransport() && Number.isFinite(residual) && residual <= LIVE_DRIFT_SOFT_SECONDS) {
          finish(true);
        } else {
          finish(false, new Error("HLS 同步启动 seek 超时"));
        }
      }, HLS_INITIAL_SEEK_TIMEOUT_MS);
      state.run.syncingVideoSeek = true;
      try {
        video.currentTime = target;
      } catch (error) {
        finish(false, error);
      }
    });
  }

  async function alignInitialHlsToAudio(video, isCurrentTransport) {
    const audio = $("#liveAudio");
    if (
      !isCurrentTransport()
      || state.run.audioMode !== "uploaded_audio_master"
      || !state.run.audioAudibleRequested
      || state.run.audioPlaybackStartEpochMs === null
      || audio.paused
      || audio.muted
      || video.readyState < 2
      || !Number.isFinite(audio.currentTime)
      || !Number.isFinite(video.currentTime)
    ) return false;

    const initialAudioTime = audio.currentTime;
    const initialTarget = seekableAudioTarget(video, initialAudioTime);
    if (!Number.isFinite(initialTarget)) return false;
    const initialOffsetMs = Math.abs(initialAudioTime - video.currentTime) * 1000;

    // Audio keeps advancing while the first seek is serviced.  A second pass
    // removes that service time without ever feeding the join offset into the
    // steady-state drift counters.
    let finalResidual;
    try {
      for (let attempt = 0; attempt < 2; attempt += 1) {
        const target = seekableAudioTarget(video, audio.currentTime);
        if (!Number.isFinite(target) || !(await seekHlsVideoOnce(video, target, isCurrentTransport)) || !isCurrentTransport()) {
          return false;
        }
      }
      const finalAudioTime = audio.currentTime;
      const finalTarget = seekableAudioTarget(video, finalAudioTime);
      if (!Number.isFinite(finalTarget)) return false;
      if (
        audio.paused
        || audio.muted
        || !state.run.audioAudibleRequested
        || state.run.audioPlaybackStartEpochMs === null
      ) return false;
      // Do not use the clamped/seekable target as proof of A/V alignment: the
      // actual uploaded-audio master clock is the acceptance criterion.
      finalResidual = Math.abs(finalAudioTime - video.currentTime);
    } finally {
      if (isCurrentTransport()) state.run.syncingVideoSeek = false;
    }
    if (!Number.isFinite(finalResidual) || finalResidual > LIVE_DRIFT_SOFT_SECONDS) {
      throw new Error(`HLS 初始对齐残差过大：${Math.round(finalResidual * 1000)} ms`);
    }

    const synchronizedStartWaitMs = performance.now() - state.run.clickPerfMs;
    if (!Number.isFinite(state.run.hlsInitialAlignmentMs)) {
      state.run.hlsInitialAlignmentMs = synchronizedStartWaitMs;
    }
    $("#hlsAlignmentMetric").textContent = formatMs(synchronizedStartWaitMs);
    state.run.hlsInitialAlignmentComplete = true;
    mergeBrowserMediaFields();
    scheduleBrowserMetricsUpdate("hls_initial_alignment");
    addEventLog(
      "hls_align",
      `同步启动等待 ${formatMs(synchronizedStartWaitMs)}；揭示前真实偏差 ${formatMs(initialOffsetMs)}`,
    );
    return true;
  }

  function syncLiveVideoToAudio({ force = false } = {}) {
    const audio = $("#liveAudio");
    const video = $("#liveVideo");
    if (!state.run.audioAudibleRequested || video.readyState < 2 || !Number.isFinite(audio.currentTime)) return;
    if (state.run.hlsUrl && !state.run.hlsInitialAlignmentComplete) return;
    const target = seekableTarget(video, audio.currentTime);
    const drift = target - video.currentTime;
    const rawDriftMs = Math.abs(audio.currentTime - video.currentTime) * 1000;
    state.run.audioVideoMaxDriftMs = Math.max(state.run.audioVideoMaxDriftMs, rawDriftMs);
    if ((force && Math.abs(drift) > 0.01) || Math.abs(drift) > LIVE_DRIFT_HARD_SECONDS) {
      if (Math.abs(drift) > LIVE_DRIFT_HARD_SECONDS) state.run.audioVideoHardCorrections += 1;
      state.run.syncingVideoSeek = true;
      video.currentTime = target;
      const generation = state.run.generation;
      window.setTimeout(() => {
        if (generation === state.run.generation) state.run.syncingVideoSeek = false;
      }, 750);
    }
    if (Math.abs(drift) > LIVE_DRIFT_SOFT_SECONDS && Math.abs(drift) <= LIVE_DRIFT_HARD_SECONDS) {
      video.playbackRate = audio.playbackRate * (drift > 0 ? 1.04 : 0.96);
    } else {
      video.playbackRate = audio.playbackRate;
    }
    if (audio.paused || audio.ended) commandVideoPause(video);
    else commandVideoPlay(video);
  }

  function startLiveDriftMonitor() {
    if (state.run.driftTimer) return;
    state.run.driftTimer = window.setInterval(
      () => {
        const audio = $("#liveAudio");
        const video = $("#liveVideo");
        if (
          state.run.hlsUrl
          && state.run.hlsInitialAlignmentComplete
          && !state.run.hlsBufferingAudioPause
          && !audio.paused
          && !audio.ended
          && Number.isFinite(audio.currentTime)
          && state.run.hlsBufferStarvationKick
        ) {
          const duration = Number(audio.duration);
          const remaining = Number.isFinite(duration)
            ? Math.max(0, duration - audio.currentTime)
            : HLS_BUFFER_LOW_WATER_SECONDS;
          const required = Math.min(
            HLS_BUFFER_LOW_WATER_SECONDS,
            Math.max(0, remaining - 0.04),
          );
          const bufferedAhead = hlsBufferedAheadSeconds(video, audio.currentTime);
          if (required > 0.02 && bufferedAhead + 0.001 < required) {
            state.run.hlsBufferStarvationKick();
            return;
          }
        }
        syncLiveVideoToAudio();
      },
      LIVE_DRIFT_MONITOR_INTERVAL_MS,
    );
  }

  function stopLiveDriftMonitor() {
    if (!state.run.driftTimer) return;
    window.clearInterval(state.run.driftTimer);
    state.run.driftTimer = null;
  }

  function stopLiveAudioTransport({ resetTime = false } = {}) {
    stopLiveDriftMonitor();
    const audio = $("#liveAudio");
    audio.pause();
    audio.muted = false;
    if (resetTime && Number.isFinite(audio.duration)) audio.currentTime = 0;
  }

  function resetAvatarState() {
    state.avatar.pollToken += 1;
    state.avatar.id = null;
    state.avatar.revision = null;
    state.avatar.status = "uploading";
    state.avatar.prepStartedAt = performance.now();
    state.avatar.prepMs = null;
    state.avatar.serverPrepareMs = null;
    state.avatar.alpha = null;
    state.avatar.originalAlpha = null;
    state.avatar.history = [];
    state.avatar.dirty = false;
    $("#maskEditor").disabled = true;
    $("#maskUndo").disabled = true;
    setAvatarStatus("working", "正在上传头像…", 8);
    invalidatePreparation("头像已改变");
  }

  async function uploadAvatar(file) {
    const form = new FormData();
    form.append("image", file, file.name);
    const response = await fetch("/api/avatars", { method: "POST", body: form });
    const payload = await parseResponse(response);
    const record = avatarRecord(payload);
    state.avatar.id = record.avatar_id || record.id;
    state.avatar.revision = record.mask_revision ?? record.revision ?? record.mask?.revision ?? 0;
    if (!state.avatar.id) throw new Error("响应缺少 avatar_id");

    const statusUrl = firstString(payload.status_url, payload.avatar_url, response.headers.get("location"))
      || `/api/avatars/${encodeURIComponent(state.avatar.id)}`;
    await consumeAvatarPayload(payload, statusUrl);
  }

  async function consumeAvatarPayload(payload, statusUrl) {
    const record = avatarRecord(payload);
    const ready = record.ready === true || ["ready", "completed", "complete", "done"].includes(String(record.status || "").toLowerCase());
    const failed = ["failed", "error"].includes(String(record.status || "").toLowerCase());
    if (failed) throw new Error(record.message || record.error || payload.message || payload.error || "分割失败");
    if (ready && !record.mask_url && !record.mask?.url && statusUrl) {
      const response = await fetch(statusUrl, { cache: "no-store" });
      const detailedPayload = await parseResponse(response);
      await finishAvatarPreparation(detailedPayload);
      return;
    }
    if (ready || record.mask_url || record.mask?.url) {
      await finishAvatarPreparation(payload);
      return;
    }

    setAvatarStatus("working", record.message || payload.message || "正在生成 soft alpha…", firstFinite(record.progress, 35));
    const token = ++state.avatar.pollToken;
    for (let attempt = 0; attempt < 120; attempt += 1) {
      if (token !== state.avatar.pollToken) return;
      await sleep(Math.min(600 + attempt * 80, 1600));
      const response = await fetch(statusUrl, { cache: "no-store" });
      if (response.status === 404 || response.status === 405) {
        if (attempt === 0) throw new Error("服务端未提供头像准备状态接口");
        continue;
      }
      const nextPayload = await parseResponse(response);
      const nextRecord = avatarRecord(nextPayload);
      const nextStatus = String(nextRecord.status || "").toLowerCase();
      if (["failed", "error"].includes(nextStatus)) throw new Error(nextRecord.message || nextRecord.error || nextPayload.message || "分割失败");
      const nextReady = nextRecord.ready === true || ["ready", "completed", "complete", "done"].includes(nextStatus);
      setAvatarStatus("working", nextRecord.message || nextPayload.message || "正在生成 soft alpha…", firstFinite(nextRecord.progress, 45 + attempt / 2));
      if (nextReady || nextRecord.mask_url || nextRecord.mask?.url) {
        await finishAvatarPreparation(nextPayload);
        return;
      }
    }
    throw new Error("头像准备超时");
  }

  async function finishAvatarPreparation(payload) {
    const record = avatarRecord(payload);
    state.avatar.id = record.avatar_id || record.id || state.avatar.id;
    state.avatar.revision = record.mask_revision ?? record.revision ?? record.mask?.revision ?? state.avatar.revision ?? 0;
    const maskUrl = firstString(record.mask_url, record.mask?.url, record.auto_mask_url, record.alpha_url);
    let alpha = null;
    if (maskUrl) {
      try {
        alpha = await loadMaskAlpha(maskUrl, state.avatar.image.naturalWidth, state.avatar.image.naturalHeight);
      } catch (error) {
        console.warn("Mask 图加载失败，使用全图安全回退", error);
      }
    }
    initializeMaskCanvas(state.avatar.image, alpha);
    state.avatar.status = "ready";
    state.avatar.serverPrepareMs = firstFinite(
      record.prep_ms,
      record.preparation_ms,
      record.mask?.prep_ms,
    );
    state.avatar.prepMs = Number.isFinite(state.avatar.prepStartedAt)
      ? performance.now() - state.avatar.prepStartedAt
      : null;
    setAvatarStatus("ready", maskUrl ? "头像与人物 mask 已就绪" : "Mask 不可用，已安全回退为全图", 100);
    $("#maskEditor").disabled = false;
    $("#prepMetric").textContent = formatMs(state.avatar.prepMs);
    $("#maskPrepareMetric").textContent = formatMs(state.avatar.serverPrepareMs);
    invalidatePreparation("头像或 Mask revision 已改变");
  }

  function setAvatarStatus(kind, message, progress) {
    const card = $("#avatarProgress");
    card.classList.remove("is-working", "is-ready", "is-failed");
    if (kind === "working") card.classList.add("is-working");
    if (kind === "ready") card.classList.add("is-ready");
    if (kind === "failed") card.classList.add("is-failed");
    $("#avatarState").textContent = message;
    if (Number.isFinite(progress)) $("#avatarProgressBar").style.width = `${Math.max(0, Math.min(100, progress))}%`;
    const elapsed = state.avatar.prepStartedAt ? performance.now() - state.avatar.prepStartedAt : null;
    $("#avatarPrepTime").textContent = kind === "ready" && Number.isFinite(state.avatar.prepMs)
      ? formatMs(state.avatar.prepMs)
      : Number.isFinite(elapsed) ? formatMs(elapsed, 0) : "—";
  }

  function initializeMaskCanvas(image, alpha) {
    const canvas = $("#maskCanvas");
    canvas.width = image.naturalWidth || image.width;
    canvas.height = image.naturalHeight || image.height;
    const pixelCount = canvas.width * canvas.height;
    state.avatar.alpha = alpha?.length === pixelCount ? alpha : new Uint8ClampedArray(pixelCount).fill(255);
    state.avatar.originalAlpha = state.avatar.alpha.slice();
    state.avatar.history = [];
    state.avatar.dirty = false;
    state.avatar.lassoPoints = [];
    state.avatar.lassoHover = null;
    $("#maskUndo").disabled = true;
    updateLassoControls();
    renderMaskCanvas();
  }

  async function loadMaskAlpha(url, width, height) {
    const image = await loadImage(url, "anonymous");
    const offscreen = document.createElement("canvas");
    offscreen.width = width;
    offscreen.height = height;
    const context = offscreen.getContext("2d", { willReadFrequently: true });
    context.drawImage(image, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height).data;
    let alphaVaries = false;
    for (let index = 3; index < pixels.length; index += Math.max(4, Math.floor(pixels.length / 4096 / 4) * 4)) {
      if (pixels[index] < 250) {
        alphaVaries = true;
        break;
      }
    }
    const alpha = new Uint8ClampedArray(width * height);
    for (let index = 0, pixel = 0; index < pixels.length; index += 4, pixel += 1) {
      alpha[pixel] = alphaVaries
        ? pixels[index + 3]
        : Math.round((pixels[index] * 0.2126) + (pixels[index + 1] * 0.7152) + (pixels[index + 2] * 0.0722));
    }
    return alpha;
  }

  function bindMaskEditor() {
    $$('[data-mask-tool]').forEach((button) => {
      button.addEventListener("click", () => setMaskTool(button.dataset.maskTool));
    });

    $$('[data-brush]').forEach((button) => {
      button.addEventListener("click", () => {
        state.avatar.brush = button.dataset.brush;
        $$('[data-brush]').forEach((candidate) => candidate.classList.toggle("is-active", candidate === button));
        updateMaskHint();
        renderMaskCanvas();
      });
    });

    $("#brushSize").addEventListener("input", (event) => { $("#brushSizeValue").textContent = event.currentTarget.value; });
    $("#lassoApply").addEventListener("click", applyLasso);
    $("#lassoCancel").addEventListener("click", cancelLasso);
    $("#maskUndo").addEventListener("click", undoMask);
    $("#maskReset").addEventListener("click", resetMask);
    $("#maskSave").addEventListener("click", () => void saveMask());

    const canvas = $("#maskCanvas");
    canvas.addEventListener("pointerdown", beginMaskStroke);
    canvas.addEventListener("pointermove", continueMaskStroke);
    canvas.addEventListener("pointerup", endMaskStroke);
    canvas.addEventListener("pointercancel", endMaskStroke);
    canvas.addEventListener("dblclick", (event) => {
      if (state.avatar.tool !== "lasso") return;
      event.preventDefault();
      applyLasso();
    });
    canvas.addEventListener("pointerleave", (event) => {
      if (state.avatar.tool === "lasso") {
        state.avatar.lassoHover = null;
        renderMaskCanvas();
        return;
      }
      if (state.avatar.drawing && event.buttons === 0) endMaskStroke(event);
    });
    updateLassoControls();
    updateMaskHint();
  }

  function setMaskTool(tool) {
    if (!["brush", "lasso"].includes(tool)) return;
    if (state.avatar.tool === "lasso" && tool !== "lasso" && state.avatar.lassoPoints.length) {
      cancelLasso();
    }
    state.avatar.tool = tool;
    state.avatar.drawing = false;
    state.avatar.lastPoint = null;
    $$('[data-mask-tool]').forEach((button) => button.classList.toggle("is-active", button.dataset.maskTool === tool));
    updateLassoControls();
    updateMaskHint();
    renderMaskCanvas();
  }

  function updateMaskHint() {
    const hint = $("#maskHint");
    if (state.avatar.tool === "lasso") {
      hint.textContent = state.avatar.lassoPoints.length
        ? `套索 ${state.avatar.lassoPoints.length} 个点 · 双击或“应用套索”闭合`
        : `逐点绘制套索 · 当前语义：${state.avatar.brush === "add" ? "加人物" : "减背景"}`;
      return;
    }
    hint.textContent = `画笔模式 · 当前语义：${state.avatar.brush === "add" ? "加人物" : "减背景"}`;
  }

  function updateLassoControls() {
    const active = state.avatar.tool === "lasso";
    const count = state.avatar.lassoPoints.length;
    $("#lassoApply").hidden = !active;
    $("#lassoCancel").hidden = !active;
    $("#lassoApply").disabled = !active || count < 3;
    $("#lassoCancel").disabled = !active || count === 0;
    $("#brushSize").disabled = active;
    $("#brushControl").classList.toggle("is-disabled", active);
  }

  function beginMaskStroke(event) {
    if (!state.avatar.alpha || $("#maskEditor").disabled) return;
    if (state.avatar.tool === "lasso") {
      if (event.detail > 1) return;
      const point = canvasPoint(event, event.currentTarget);
      state.avatar.lassoPoints.push(point);
      state.avatar.lassoHover = point;
      updateLassoControls();
      updateMaskHint();
      renderMaskCanvas();
      return;
    }
    state.avatar.history.push(state.avatar.alpha.slice());
    if (state.avatar.history.length > 15) state.avatar.history.shift();
    $("#maskUndo").disabled = false;
    state.avatar.dirty = true;
    invalidatePreparation("Mask 已修改，保存后需重新准备");
    state.avatar.drawing = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = canvasPoint(event, event.currentTarget);
    state.avatar.lastPoint = point;
    paintMaskLine(point, point);
  }

  function continueMaskStroke(event) {
    if (state.avatar.tool === "lasso") {
      if (!state.avatar.lassoPoints.length) return;
      state.avatar.lassoHover = canvasPoint(event, event.currentTarget);
      renderMaskCanvas();
      return;
    }
    if (!state.avatar.drawing) return;
    const point = canvasPoint(event, event.currentTarget);
    paintMaskLine(state.avatar.lastPoint, point);
    state.avatar.lastPoint = point;
  }

  function endMaskStroke(event) {
    if (state.avatar.tool === "lasso") return;
    if (!state.avatar.drawing) return;
    state.avatar.drawing = false;
    state.avatar.lastPoint = null;
    if (event.currentTarget.hasPointerCapture?.(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    renderMaskCanvas();
  }

  function canvasPoint(event, canvas) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function paintMaskLine(from, to) {
    const radiusCss = Number($("#brushSize").value);
    const canvas = $("#maskCanvas");
    const radius = radiusCss * (canvas.width / Math.max(canvas.clientWidth, 1));
    const distance = Math.hypot(to.x - from.x, to.y - from.y);
    const steps = Math.max(1, Math.ceil(distance / Math.max(radius * 0.35, 1)));
    for (let step = 0; step <= steps; step += 1) {
      const amount = step / steps;
      paintMaskCircle(from.x + ((to.x - from.x) * amount), from.y + ((to.y - from.y) * amount), radius);
    }
    renderMaskCanvas();
  }

  function paintMaskCircle(centerX, centerY, radius) {
    const canvas = $("#maskCanvas");
    const alpha = state.avatar.alpha;
    const minX = Math.max(0, Math.floor(centerX - radius));
    const maxX = Math.min(canvas.width - 1, Math.ceil(centerX + radius));
    const minY = Math.max(0, Math.floor(centerY - radius));
    const maxY = Math.min(canvas.height - 1, Math.ceil(centerY + radius));
    const target = state.avatar.brush === "add" ? 255 : 0;
    const softWidth = Math.max(1, radius * 0.3);
    for (let y = minY; y <= maxY; y += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        const distance = Math.hypot(x - centerX, y - centerY);
        if (distance > radius) continue;
        const weight = Math.min(1, (radius - distance) / softWidth);
        const index = y * canvas.width + x;
        alpha[index] = Math.round(alpha[index] + ((target - alpha[index]) * weight));
      }
    }
  }

  function applyLasso() {
    const points = state.avatar.lassoPoints;
    if (points.length < 3) {
      toast("套索至少需要 3 个点", "error");
      return;
    }

    state.avatar.history.push(state.avatar.alpha.slice());
    if (state.avatar.history.length > 15) state.avatar.history.shift();
    $("#maskUndo").disabled = false;

    const canvas = $("#maskCanvas");
    const polygon = document.createElement("canvas");
    polygon.width = canvas.width;
    polygon.height = canvas.height;
    const polygonContext = polygon.getContext("2d", { willReadFrequently: true });
    polygonContext.beginPath();
    polygonContext.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => polygonContext.lineTo(point.x, point.y));
    polygonContext.closePath();
    polygonContext.fillStyle = "#fff";
    polygonContext.fill();
    const polygonAlpha = polygonContext.getImageData(0, 0, polygon.width, polygon.height).data;
    const target = state.avatar.brush === "add" ? 255 : 0;
    for (let pixel = 0, index = 3; pixel < state.avatar.alpha.length; pixel += 1, index += 4) {
      const coverage = polygonAlpha[index] / 255;
      if (!coverage) continue;
      const current = state.avatar.alpha[pixel];
      state.avatar.alpha[pixel] = Math.round(current + ((target - current) * coverage));
    }

    state.avatar.lassoPoints = [];
    state.avatar.lassoHover = null;
    state.avatar.dirty = true;
    updateLassoControls();
    updateMaskHint();
    renderMaskCanvas();
    invalidatePreparation("套索已应用，保存 Mask 后需重新准备");
  }

  function cancelLasso() {
    state.avatar.lassoPoints = [];
    state.avatar.lassoHover = null;
    updateLassoControls();
    updateMaskHint();
    renderMaskCanvas();
  }

  function drawLassoOutline(context) {
    const points = state.avatar.lassoPoints;
    if (!points.length || state.avatar.tool !== "lasso") return;
    const canvas = context.canvas;
    const displayScale = canvas.width / Math.max(canvas.clientWidth, 1);
    context.save();
    context.beginPath();
    context.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => context.lineTo(point.x, point.y));
    if (state.avatar.lassoHover) context.lineTo(state.avatar.lassoHover.x, state.avatar.lassoHover.y);
    if (points.length >= 3) context.lineTo(points[0].x, points[0].y);
    context.setLineDash([7 * displayScale, 5 * displayScale]);
    context.lineWidth = Math.max(1.5, 1.5 * displayScale);
    const outlineColor = state.avatar.brush === "add" ? "#c9ff63" : "#50c8d8";
    context.strokeStyle = outlineColor;
    context.shadowColor = "rgba(0, 0, 0, 0.75)";
    context.shadowBlur = 3 * displayScale;
    context.stroke();
    context.setLineDash([]);
    points.forEach((point, index) => {
      context.beginPath();
      context.arc(point.x, point.y, (index === 0 ? 4 : 3) * displayScale, 0, Math.PI * 2);
      context.fillStyle = index === 0 ? "#ffffff" : outlineColor;
      context.fill();
      context.lineWidth = displayScale;
      context.strokeStyle = "rgba(0, 0, 0, 0.85)";
      context.stroke();
    });
    context.restore();
  }

  function renderMaskCanvas() {
    const canvas = $("#maskCanvas");
    if (!state.avatar.image || !state.avatar.alpha) return;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(state.avatar.image, 0, 0, canvas.width, canvas.height);
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
    let sum = 0;
    for (let pixel = 0, index = 0; pixel < state.avatar.alpha.length; pixel += 1, index += 4) {
      const mask = state.avatar.alpha[pixel] / 255;
      sum += mask;
      const overlay = 0.5 * mask;
      const dim = 0.58 + (0.42 * mask);
      pixels.data[index] = Math.round((pixels.data[index] * dim * (1 - overlay)) + (255 * overlay));
      pixels.data[index + 1] = Math.round(pixels.data[index + 1] * dim * (1 - overlay));
      pixels.data[index + 2] = Math.round(pixels.data[index + 2] * dim * (1 - overlay));
    }
    context.putImageData(pixels, 0, 0);
    drawLassoOutline(context);
    $("#maskCoverage").textContent = `覆盖率 ${((sum / state.avatar.alpha.length) * 100).toFixed(1)}%`;
  }

  function undoMask() {
    if (state.avatar.lassoPoints.length) cancelLasso();
    const previous = state.avatar.history.pop();
    if (!previous) return;
    state.avatar.alpha = previous;
    state.avatar.dirty = true;
    $("#maskUndo").disabled = state.avatar.history.length === 0;
    renderMaskCanvas();
    invalidatePreparation("Mask 已修改，保存后需重新准备");
  }

  function resetMask() {
    if (!state.avatar.originalAlpha) return;
    if (state.avatar.lassoPoints.length) cancelLasso();
    state.avatar.history.push(state.avatar.alpha.slice());
    if (state.avatar.history.length > 15) state.avatar.history.shift();
    state.avatar.alpha = state.avatar.originalAlpha.slice();
    state.avatar.dirty = true;
    $("#maskUndo").disabled = false;
    renderMaskCanvas();
    invalidatePreparation("Mask 已修改，保存后需重新准备");
  }

  async function saveMask(options = {}) {
    if (!state.avatar.id || !state.avatar.alpha) throw new Error("头像尚未准备完成");
    const button = $("#maskSave");
    button.disabled = true;
    button.textContent = "保存中…";
    try {
      const blob = await maskToBlob();
      const form = new FormData();
      form.append("mask", blob, "mask.png");
      form.append("revision", String(state.avatar.revision ?? 0));
      form.append("coverage", String(maskCoverage()));
      const response = await fetch(`/api/avatars/${encodeURIComponent(state.avatar.id)}/mask`, {
        method: "PUT",
        body: form,
      });
      const payload = await parseResponse(response);
      const record = avatarRecord(payload);
      state.avatar.revision = record.mask_revision ?? record.revision ?? record.mask?.revision ?? (Number(state.avatar.revision || 0) + 1);
      state.avatar.originalAlpha = state.avatar.alpha.slice();
      state.avatar.dirty = false;
      if (!options.silent) toast(`Mask revision ${state.avatar.revision} 已保存`, "success");
      invalidatePreparation("Mask revision 已改变");
      return payload;
    } finally {
      button.disabled = false;
      button.textContent = "保存修订";
    }
  }

  function maskToBlob() {
    const source = $("#maskCanvas");
    const output = document.createElement("canvas");
    output.width = source.width;
    output.height = source.height;
    const context = output.getContext("2d");
    const imageData = context.createImageData(output.width, output.height);
    for (let pixel = 0, index = 0; pixel < state.avatar.alpha.length; pixel += 1, index += 4) {
      const value = state.avatar.alpha[pixel];
      imageData.data[index] = value;
      imageData.data[index + 1] = value;
      imageData.data[index + 2] = value;
      imageData.data[index + 3] = 255;
    }
    context.putImageData(imageData, 0, 0);
    return new Promise((resolve, reject) => output.toBlob((blob) => blob ? resolve(blob) : reject(new Error("无法编码 mask")), "image/png"));
  }

  function maskCoverage() {
    if (!state.avatar.alpha?.length) return 0;
    let sum = 0;
    state.avatar.alpha.forEach((value) => { sum += value / 255; });
    return sum / state.avatar.alpha.length;
  }

  function requiresPreparation(variant = $("#variantSelect").value) {
    return [
      "V",
      "R",
      ...JOURNEY_VARIANTS.slice(1),
      ...FOLLOWUP_VARIANTS,
      ...TRANSITION_VARIANTS,
      ...TRANSITION_V2_VARIANTS,
      ...TRANSITION_V3_VARIANTS,
    ].includes(String(variant).toUpperCase());
  }

  function precomputesDenoiseStep(variant = $("#variantSelect").value) {
    if (variant === "V") return selectedChunkSchedule().join(",") === "1,5,2";
    return ["F", "G", "H", "I", "M", "N", "O", "P", "Q"].includes(String(variant).toUpperCase());
  }

  function selectedChunkSchedule() {
    return $("#variantSelect").value === "V"
      ? $("#chunkScheduleSelect").value.split(",").map(Number)
      : null;
  }

  function updateChunkScheduleUI() {
    const select = $("#chunkScheduleSelect");
    const schedule = selectedChunkSchedule();
    select.disabled = !schedule || state.run.running || state.batch.running;
    const note = $("#chunkScheduleNote");
    if (!schedule) {
      note.textContent = "当前实验版本使用原有调度；切换到 V 可以设置每次生成的 latent 数。";
      return;
    }
    const frames = schedule.map((count, index) => index === 0 ? 1 : count * 4);
    note.textContent = `每块新增视频帧：${frames.join(" → ")} → ${frames.at(-1)}…（20 FPS）。首帧先输出，最后一个值持续重复；每块采用 2-step，新配置需独立验证。只对新任务生效。`;
  }

  function selectedFirstFrameAudioMode() {
    return $("#variantSelect").value === "E"
      ? $("#firstFrameAudioModeSelect").value
      : "legacy-muted";
  }

  function updateFirstFrameAudioModeUI() {
    const select = $("#firstFrameAudioModeSelect");
    const note = $("#firstFrameAudioModeNote");
    const eligible = $("#variantSelect").value === "E"
      && (state.worker.status !== "ready" || state.worker.worldSize === 1);
    if (!eligible) select.value = "legacy-muted";
    select.disabled = !eligible || state.run.running || state.batch.running;
    note.className = `field-note ${eligible ? "is-ready" : ""}`.trim();
    note.textContent = eligible
      ? "E / 单卡 micro：可测 legacy、单 context、短 look-ahead 与 audio-KV4 的浏览器 paint TTFF。"
      : "当前版本固定 legacy；T4 完整计算后切 1 仅在独立 server probe 中运行。";
  }

  function currentPreparationKey() {
    return JSON.stringify({
      avatar_id: state.avatar.id,
      mask_revision: Number(state.avatar.revision ?? 0),
      variant: $("#variantSelect").value,
      chunk_schedule: selectedChunkSchedule(),
      resolution: $("#resolutionSelect").value,
      prompt: $("#promptInput").value.trim(),
      seed: Number($("#seedInput").value || 42),
      first_frame_audio_mode: selectedFirstFrameAudioMode(),
    });
  }

  function isCurrentPreparationReady() {
    return state.preparation.status === "ready"
      && state.preparation.key === currentPreparationKey();
  }

  function invalidatePreparation(reason) {
    state.preparation.pollToken += 1;
    state.preparation.id = null;
    state.preparation.statusUrl = null;
    state.preparation.key = null;
    state.preparation.prepareMs = null;
    state.preparation.staticPrepareMs = null;
    state.preparation.staticOnly = null;
    state.preparation.startedPerfMs = null;
    state.preparation.message = reason || "运行配置已改变";
    state.preparation.status = "invalid";
    updatePreparationUI();
    updateRunReadiness();
  }

  function updatePreparationUI() {
    const card = $("#preparationCard");
    const button = $("#prepareButton");
    const title = $("#preparationTitle");
    const message = $("#preparationMessage");
    const time = $("#preparationTime");
    const variant = $("#variantSelect").value;

    if (state.preparation.status === "ready" && state.preparation.key !== currentPreparationKey()) {
      state.preparation.status = "invalid";
      state.preparation.key = null;
      state.preparation.prepareMs = null;
      state.preparation.staticPrepareMs = null;
      state.preparation.staticOnly = null;
      state.preparation.message = "配置已改变，旧准备结果已失效";
    }

    card.dataset.status = state.preparation.status;
    const avatarReady = state.avatar.status === "ready" && Boolean(state.avatar.id);
    const blockedByMask = state.avatar.dirty;
    button.disabled = !avatarReady || blockedByMask || state.preparation.status === "preparing" || state.run.running;

    if (!avatarReady) {
      title.textContent = `${variant} · 等待头像就绪`;
      message.textContent = "头像和 Mask revision 确定后才能准备。";
      button.textContent = "先准备头像";
    } else if (blockedByMask) {
      title.textContent = `${variant} · Mask 尚未保存`;
      message.textContent = "保存新 revision 后，才能生成对应的预计算缓存。";
      button.textContent = "先保存 Mask";
    } else if (state.preparation.status === "preparing") {
      title.textContent = precomputesDenoiseStep(variant)
        ? `${variant} · 正在准备静态条件与第 0 步`
        : `${variant} · 正在准备头像静态条件`;
      message.textContent = state.preparation.message || (precomputesDenoiseStep(variant)
        ? "GPU 正在生成静态条件和可复用的第 0 步结果…"
        : "正在缓存头像 VAE / CLIP / T5，不预计算去噪…");
      button.textContent = "准备中…";
    } else if (state.preparation.status === "ready") {
      title.textContent = variant === "E"
        ? "E · 真正单步（仅静态条件准备，不预计算去噪）"
        : precomputesDenoiseStep(variant)
          ? `${variant} · 静态条件与第 0 步已就绪`
          : `${variant} · 静态条件已就绪`;
      message.textContent = variant === "E"
        ? "真正单步：仅准备静态条件，不预计算任何去噪 forward。"
        : precomputesDenoiseStep(variant)
          ? "点击运行后仅测在线音频相关路径；配置变化会立即失效。"
          : "仅缓存 VAE / CLIP / T5；全部去噪仍计入在线路径。";
      button.textContent = "重新准备";
      button.disabled = state.run.running;
    } else if (state.preparation.status === "failed") {
      title.textContent = `${variant} · 准备失败`;
      message.textContent = state.preparation.message || "请检查服务端事件后重试。";
      button.textContent = "重试准备";
    } else {
      title.textContent = variant === "E"
        ? "E · 真正单步（仅静态条件准备，不预计算去噪）"
        : precomputesDenoiseStep(variant)
          ? `${variant} · 需要静态条件与第 0 步准备`
          : `${variant} · 需要静态条件准备`;
      message.textContent = variant === "E"
        ? "真正单步仅缓存头像 VAE / CLIP / T5，不预计算去噪。"
        : state.preparation.message || "结果绑定版本、分辨率、提示词、Seed 和 Mask revision。";
      button.textContent = precomputesDenoiseStep(variant) ? "准备音频无关步骤" : "准备静态条件";
    }

    if (Number.isFinite(state.preparation.prepareMs)) {
      time.textContent = `prepare_ms ${formatMs(state.preparation.prepareMs)}`;
      $("#precomputeMetric").textContent = formatMs(state.preparation.prepareMs);
      $("#staticPrepareMetric").textContent = formatMs(state.preparation.staticPrepareMs);
    } else if (state.preparation.status === "preparing" && Number.isFinite(state.preparation.startedPerfMs)) {
      time.textContent = `已等待 ${formatMs(performance.now() - state.preparation.startedPerfMs, 0)}`;
      $("#precomputeMetric").textContent = "准备中";
      $("#staticPrepareMetric").textContent = "准备中";
    } else {
      time.textContent = "prepare_ms —";
      $("#precomputeMetric").textContent = "—";
      $("#staticPrepareMetric").textContent = "—";
    }
  }

  async function startPreparation() {
    if (!requiresPreparation()) return;
    if (state.avatar.status !== "ready" || !state.avatar.id) {
      toast("请先等待头像准备完成", "error");
      return;
    }
    if (state.avatar.dirty) {
      toast("请先保存 Mask 修订", "error");
      return;
    }
    if (state.worker.status !== "ready") {
      failPreparationCapability(state.worker.status === "failed"
        ? `无法读取 /api/health：${state.worker.error || "worker 能力未知"}`
        : "正在读取 /api/health，请稍后重试");
      return;
    }
    if (!workerSupportsCurrentSelection()) {
      failPreparationCapability("当前版本或分辨率不属于此 worker；切换赛道需重启 worker");
      return;
    }

    const key = currentPreparationKey();
    const token = ++state.preparation.pollToken;
    state.preparation.id = null;
    state.preparation.key = key;
    state.preparation.status = "preparing";
    state.preparation.prepareMs = null;
    state.preparation.staticPrepareMs = null;
    state.preparation.staticOnly = null;
    state.preparation.startedPerfMs = performance.now();
    state.preparation.message = "正在提交准备任务…";
    updatePreparationUI();
    updateRunReadiness();

    const body = {
      avatar_id: state.avatar.id,
      mask_revision: Number(state.avatar.revision ?? 0),
      variant: $("#variantSelect").value,
      chunk_schedule: selectedChunkSchedule(),
      resolution: $("#resolutionSelect").value,
      prompt: $("#promptInput").value.trim(),
      seed: Number($("#seedInput").value || 42),
      first_frame_audio_mode: selectedFirstFrameAudioMode(),
    };

    try {
      const response = await fetch("/api/preparations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const payload = await parseResponse(response);
      if (token !== state.preparation.pollToken) return;
      const record = preparationRecord(payload);
      state.preparation.id = record.preparation_id || record.id || payload.preparation_id || payload.id;
      if (!state.preparation.id) throw new Error("响应缺少 preparation_id");
      state.preparation.statusUrl = firstString(payload.status_url, record.status_url)
        || `/api/preparations/${encodeURIComponent(state.preparation.id)}`;
      if (finishPreparationIfTerminal(payload, token, key)) return;

      state.preparation.message = record.message || "任务已排队，等待 GPU…";
      updatePreparationUI();
      for (let attempt = 0; attempt < 2400; attempt += 1) {
        await sleep(500);
        if (token !== state.preparation.pollToken) return;
        const statusResponse = await fetch(state.preparation.statusUrl, { cache: "no-store" });
        if (statusResponse.status === 404 && attempt < 600) {
          state.preparation.message = "任务已入队，等待 worker 登记准备状态…";
          updatePreparationUI();
          continue;
        }
        const statusPayload = await parseResponse(statusResponse);
        if (token !== state.preparation.pollToken) return;
        if (finishPreparationIfTerminal(statusPayload, token, key)) return;
        const statusRecord = preparationRecord(statusPayload);
        state.preparation.message = statusRecord.message || `服务端状态：${statusRecord.status || "preparing"}`;
        updatePreparationUI();
      }
      throw new Error("准备任务轮询超时");
    } catch (error) {
      if (token !== state.preparation.pollToken) return;
      state.preparation.status = "failed";
      state.preparation.key = null;
      state.preparation.prepareMs = null;
      state.preparation.staticPrepareMs = null;
      state.preparation.staticOnly = null;
      state.preparation.message = error.message;
      updatePreparationUI();
      updateRunReadiness();
      toast(`预计算失败：${error.message}`, "error");
    }
  }

  function finishPreparationIfTerminal(payload, token, key) {
    const record = preparationRecord(payload);
    const status = String(record.status || payload.status || "").toLowerCase();
    if (["failed", "error"].includes(status)) {
      throw new Error(record.error || record.message || payload.error || payload.message || "预计算失败");
    }
    const ready = record.ready === true || ["ready", "completed", "complete", "done"].includes(status);
    if (!ready) return false;
    if (token !== state.preparation.pollToken || key !== currentPreparationKey()) return true;
    state.preparation.status = "ready";
    state.preparation.key = key;
    state.preparation.staticOnly = record.static_only ?? payload.static_only ?? !precomputesDenoiseStep();
    state.preparation.prepareMs = firstFinite(
      record.prepare_ms,
      record.elapsed_ms,
      record.metrics?.prepare_ms,
      payload.prepare_ms,
    ) ?? (performance.now() - state.preparation.startedPerfMs);
    state.preparation.staticPrepareMs = firstFinite(
      record.static_prepare_ms,
      record.metrics?.static_prepare_ms,
      payload.static_prepare_ms,
    ) ?? (state.preparation.staticOnly ? state.preparation.prepareMs : null);
    state.preparation.message = record.message || "准备结果已缓存";
    updatePreparationUI();
    updateRunReadiness();
    toast(state.preparation.staticOnly
      ? `${$("#variantSelect").value} 的头像静态条件已准备完成`
      : `${$("#variantSelect").value} 的静态条件与第 0 步已准备完成`, "success");
    return true;
  }

  function preparationRecord(payload) {
    return payload?.preparation && typeof payload.preparation === "object"
      ? payload.preparation
      : payload || {};
  }

  function failPreparationCapability(message) {
    state.preparation.pollToken += 1;
    state.preparation.status = "failed";
    state.preparation.key = null;
    state.preparation.prepareMs = null;
    state.preparation.staticPrepareMs = null;
    state.preparation.staticOnly = null;
    state.preparation.message = message;
    updatePreparationUI();
    updateRunReadiness();
    toast(`无法准备：${message}`, "error");
  }

  function updateRunFormLocks() {
    const locked = state.run.running || state.batch.running;
    ["#avatarFile", "#audioFile", "#variantSelect", "#resolutionSelect", "#promptInput", "#seedInput"]
      .forEach((selector) => { $(selector).disabled = locked; });
    updateFirstFrameAudioModeUI();
    updateChunkScheduleUI();
    $("#maskEditor").disabled = locked || state.avatar.status !== "ready" || !state.avatar.id;
    $("#audioPreview").controls = !locked;
    if (locked) $("#prepareButton").disabled = true;
  }

  function updateRunReadiness() {
    updatePreparationUI();
    updateRunFormLocks();
    const audioReady = Boolean(
      $("#audioFile").files?.[0]
      && state.audio.status === "ready"
      && state.audio.id,
    );
    const avatarReady = state.avatar.status === "ready" && Boolean(state.avatar.id);
    const preparationReady = isCurrentPreparationReady();
    const ready = avatarReady && audioReady && preparationReady && !state.run.running && !state.batch.running;
    const button = $("#runButton");
    button.disabled = !ready;
    $("#browserBatchStart").disabled = !ready;
    $("#browserBatchCancel").disabled = !state.batch.running || state.batch.cancelRequested;
    if (state.batch.running) $("#prepareButton").disabled = true;
    let formState = "等待头像";
    let hint = "请先准备头像和音频";
    if (state.batch.running) {
      formState = "正式批跑中";
      hint = "每轮完成 Canvas、指标回传与整段运行后才进入下一轮";
    } else if (state.run.running) {
      formState = "GPU 运行中";
      hint = "串行任务执行中";
    } else if (!avatarReady) {
      formState = "等待头像";
    } else if (state.avatar.dirty) {
      formState = "Mask 未保存";
      hint = "先保存 Mask，再重新准备静态条件";
    } else if (!preparationReady) {
      formState = state.preparation.status === "preparing" ? "正在预计算" : "等待预计算";
      hint = state.preparation.status === "preparing"
        ? "准备完成后即可运行"
        : precomputesDenoiseStep() ? "需先准备静态条件与第 0 步" : "需先准备头像静态条件";
    } else if (!audioReady) {
      formState = "等待音频";
      hint = state.audio.status === "uploading"
        ? "音频正在上传到服务端准备缓存"
        : "请上传并等待用于在线推理的音频就绪";
    } else if (ready) {
      formState = "可以运行";
      hint = "点击后开始浏览器 TTFF 计时";
    }
    $("#formState").textContent = formState;
    $("#runButtonHint").textContent = hint;
  }

  async function onRunSubmitted(event) {
    const clickTiming = { perfMs: performance.now(), epochMs: Date.now() };
    event.preventDefault();
    if (state.run.running || state.batch.running) return;
    try {
      await startCurrentRun({ waitForLifecycle: false, clickTiming });
    } catch (error) {
      if (!state.run.lifecycle) toast(error.message, "error");
    }
  }

  function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((accept, decline) => {
      resolve = accept;
      reject = decline;
    });
    promise.catch(() => {});
    return { promise, resolve, reject, settled: false };
  }

  function settleDeferred(item, kind, value) {
    if (!item || item.settled) return;
    item.settled = true;
    item[kind](value);
  }

  async function startCurrentRun({
    waitForLifecycle,
    batchRound = null,
    clickTiming = null,
    transportQuiesced = false,
  }) {
    const invocationTiming = clickTiming || { perfMs: performance.now(), epochMs: Date.now() };
    if (state.run.running) throw new Error("已有 GPU 任务正在运行");
    const audio = $("#audioFile").files?.[0];
    if (!audio || !state.audio.id || state.audio.status !== "ready"
      || state.avatar.status !== "ready" || !state.avatar.id) {
      throw new Error("请先等待头像与音频准备完成");
    }

    try {
      if (state.avatar.dirty) {
        throw new Error("Mask 有未保存修改；保存并重新 preparation 后再运行");
      }
      if (requiresPreparation() && !isCurrentPreparationReady()) {
        throw new Error("必须先完成与当前配置匹配的 preparation，再开始在线 TTFF 计时");
      }
      pauseMatrixPlayback();
      if (transportQuiesced) resetRunState({ transportQuiesced: true });
      else resetRunState();
      state.run.lifecycle = { completed: deferred(), browserMetrics: deferred() };
      state.run.startPerfMs = performance.now();
      state.run.startEpochMs = Date.now();
      state.run.clickPerfMs = invocationTiming.perfMs;
      state.run.clickEpochMs = invocationTiming.epochMs;
      state.run.batchRound = batchRound;
      state.run.running = true;
      if (batchRound) prepareSilentBatchAudio();
      else primeLiveAudioFromGesture();
      updateRunReadiness();
      setRunStatus("running", "SUBMITTING");
      addEventLog("client", "开始点击 → Canvas 计时");

      const form = new FormData();
      form.append("avatar_id", state.avatar.id);
      form.append("mask_revision", String(state.avatar.revision ?? 0));
      form.append("audio_id", state.audio.id);
      form.append("variant", $("#variantSelect").value);
      if (selectedChunkSchedule()) {
        form.append("chunk_schedule", selectedChunkSchedule().join(","));
      }
      form.append("resolution", $("#resolutionSelect").value);
      form.append("prompt", $("#promptInput").value.trim());
      form.append("seed", $("#seedInput").value || "42");
      form.append("browser_audio_mode", state.run.audioMode);
      form.append("first_frame_audio_mode", selectedFirstFrameAudioMode());
      if (Number.isFinite(state.avatar.prepMs)) {
        form.append("avatar_upload_to_ready_ms", String(state.avatar.prepMs));
      }
      if (Number.isFinite(state.audio.uploadMs)) {
        form.append("audio_upload_to_ready_ms", String(state.audio.uploadMs));
      }
      if (Number.isFinite(state.avatar.serverPrepareMs)) {
        form.append("mask_model_prepare_ms", String(state.avatar.serverPrepareMs));
      }
      if (Number.isFinite(state.preparation.staticPrepareMs)) {
        form.append("static_prepare_ms", String(state.preparation.staticPrepareMs));
      }
      if (Number.isFinite(state.preparation.prepareMs)) {
        form.append("variant_prepare_ms", String(state.preparation.prepareMs));
      }
      if (batchRound) {
        form.append("browser_benchmark_id", state.batch.clientId);
        form.append("browser_benchmark_phase", batchRound.phase);
        form.append("browser_benchmark_index", String(batchRound.index));
      }

      const response = await fetch("/api/runs", { method: "POST", body: form });
      const payload = await parseResponse(response);
      state.run.acceptedEpochMs = Date.now();
      state.run.requestToAcceptedMs = state.run.acceptedEpochMs - state.run.clickEpochMs;
      $("#requestAcceptedMetric").textContent = formatMs(state.run.requestToAcceptedMs);
      state.run.id = payload.run_id || payload.task_id || payload.id || payload.run?.id;
      if (!state.run.id) throw new Error("响应缺少 run_id");
      $("#runIdLabel").textContent = `RUN ${state.run.id}`;
      $("#stageVariant").textContent = $("#variantSelect").value;
      $("#stageResolution").textContent = normalizeResolution($("#resolutionSelect").value);
      setRunStatus("running", String(payload.status || "QUEUED").toUpperCase());
      addEventLog("accepted", payload.message || `任务 ${state.run.id} 已接收`);
      if (payload.chunk_schedule) {
        addEventLog("schedule", `生成配置：${payload.chunk_schedule.join(" → ")} → … latent / 块`);
      }
      openRunEvents(firstString(payload.events_url, payload.event_url) || `/api/runs/${encodeURIComponent(state.run.id)}/events`);

      if (payload.hls_url || payload.stream_url) switchToHls(payload.hls_url || payload.stream_url);
      if (!waitForLifecycle) return { run_id: state.run.id };
      const completed = await state.run.lifecycle.completed.promise;
      const browserRecord = await state.run.lifecycle.browserMetrics.promise;
      return {
        run_id: state.run.id,
        start_perf_ms: state.run.startPerfMs,
        start_epoch_ms: state.run.startEpochMs,
        click_perf_ms: state.run.clickPerfMs,
        click_epoch_ms: state.run.clickEpochMs,
        accepted_epoch_ms: state.run.acceptedEpochMs,
        first_paint_epoch_ms: state.run.firstFramePaintEpochMs,
        browser_ttff_ms: browserRecord.browserTtff,
        first_complete_use_ms: state.run.firstCompleteUseMs,
        completed_event: completed,
      };
    } catch (error) {
      failRun(error.message);
      throw error;
    }
  }

  function resetRunState({ transportQuiesced = false } = {}) {
    if (!transportQuiesced) closeRunTransport();
    state.run.generation += 1;
    state.run.id = null;
    state.run.running = false;
    state.run.clickPerfMs = null;
    state.run.clickEpochMs = null;
    state.run.acceptedEpochMs = null;
    state.run.requestToAcceptedMs = null;
    state.run.firstFrameFetchPerfMs = null;
    state.run.firstFrameTransport = null;
    state.run.firstFrameTransportBytes = null;
    state.run.firstFrameTransportMs = null;
    state.run.firstFrameInlineBase64Chars = null;
    state.run.jpegReceivedEpochMs = null;
    state.run.firstFramePaintEpochMs = null;
    state.run.firstFramePainted = false;
    state.run.pendingHlsUrl = null;
    state.run.hlsUrl = null;
    state.run.eventCount = 0;
    state.run.serverEmitEpochMs = null;
    state.run.startPerfMs = null;
    state.run.startEpochMs = null;
    state.run.lifecycle = null;
    state.run.browserRecord = null;
    state.run.browserMetricsPost = Promise.resolve();
    state.run.audioMode = "idle";
    state.run.audioPrimePromise = null;
    state.run.audioPrimed = false;
    state.run.audioStartRequested = false;
    state.run.audioAudibleRequested = false;
    state.run.audioPlaybackBlocked = false;
    state.run.audioPlaybackStartPerfMs = null;
    state.run.audioPlaybackStartEpochMs = null;
    state.run.audioSensitiveSegmentEpochMs = null;
    state.run.audioSensitiveSegmentReadyMs = null;
    state.run.audioSensitiveFirstFrameExcluded = null;
    state.run.audioSensitiveClaimScope = null;
    state.run.hlsInitialAlignmentMs = null;
    state.run.hlsInitialAlignmentComplete = false;
    state.run.hlsTransportFailed = false;
    state.run.hlsAlignmentFailed = false;
    state.run.hlsAlignmentFailureReason = null;
    state.run.hlsAlignmentCleanup = null;
    state.run.hlsAlignmentKick = null;
    state.run.hlsSynchronizedStartPrepared = false;
    state.run.hlsSynchronizedStartTarget = null;
    state.run.hlsPrebufferRequiredSeconds = null;
    state.run.hlsPrebufferAvailableSeconds = null;
    state.run.hlsBufferingAudioPause = false;
    state.run.hlsBufferRecoveryCleanup = null;
    state.run.hlsBufferRecoveryKick = null;
    state.run.hlsBufferStarvationKick = null;
    state.run.audioVideoMaxDriftMs = 0;
    state.run.audioVideoHardCorrections = 0;
    state.run.commandedVideoPlay = false;
    state.run.commandedVideoPause = false;
    state.run.syncingVideoSeek = false;
    state.run.runCompletedPerfMs = null;
    state.run.runCompletedEpochMs = null;
    state.run.firstCompleteUseMs = null;
    state.run.cold = null;
    state.run.compileShapeMs = null;
    $("#eventCount").textContent = "0 EVENTS";
    $("#eventLog").replaceChildren(createMutedEvent("等待服务端事件…"));
    $("#browserTtff").textContent = "—";
    $("#requestAcceptedMetric").textContent = "—";
    $("#serverTtff").textContent = "—";
    $("#clientSegment").textContent = "—";
    $("#audioStartMetric").textContent = "—";
    $("#hlsAlignmentMetric").textContent = "—";
    $("#hlsBufferMetric").textContent = "—";
    $("#audioSegmentMetric").textContent = "—";
    $("#firstCompleteUseMetric").textContent = "—";
    $("#runColdMetric").textContent = "—";
    $("#compileShapeMetric").textContent = "—";
    $("#stageTransport").textContent = "CANVAS WAITING";
    $("#firstFrameCanvas").classList.remove("is-visible");
    $("#liveVideo").classList.remove("is-visible");
    $("#stagePlaceholder").hidden = false;
    $("#runArtifacts").hidden = true;
    setLiveAudioStatus(state.audio.status === "ready" ? "ready" : "idle", state.audio.status === "ready"
      ? "音频已在服务端就绪；点击仅提交 audio_id，Canvas 后与 HLS 同步启动"
      : "等待运行");
  }

  function openRunEvents(url) {
    const source = new EventSource(url);
    const generation = state.run.generation;
    state.run.source = source;
    const eventNames = [
      "queued", "preparing", "prepared", "first_frame", "first-frame", "chunk",
      "audio_sensitive_segment_ready", "stream_ready", "hls_ready", "metrics",
      "completed", "complete", "done", "failed",
    ];
    const dispatch = (name, event) => {
      if (generation !== state.run.generation || source !== state.run.source) return;
      handleRunEvent(name, event.data);
    };
    source.onmessage = (event) => dispatch("message", event);
    eventNames.forEach((name) => source.addEventListener(name, (event) => dispatch(name, event)));
    source.onopen = () => {
      if (generation === state.run.generation && source === state.run.source) {
        addEventLog("sse", "实时事件通道已连接");
      }
    };
    source.onerror = () => {
      if (
        generation === state.run.generation
        && source === state.run.source
        && source.readyState === EventSource.CLOSED
        && state.run.running
      ) addEventLog("sse", "事件通道已关闭");
    };
  }

  function handleRunEvent(eventName, rawData) {
    let payload = {};
    try {
      payload = rawData ? JSON.parse(rawData) : {};
    } catch (_) {
      payload = { message: rawData };
    }
    if (payload.run_id && state.run.id && payload.run_id !== state.run.id) return;
    const type = String(payload.event || payload.type || payload.stage || eventName).toLowerCase().replaceAll("-", "_");
    addEventLog(type, payload.message || summarizeEventPayload(payload), type === "failed" || type === "error");
    updateRunMetrics(payload.metrics || payload);

    if (["first_frame", "firstframe"].includes(type)) {
      const url = firstString(
        payload.fallback_url,
        payload.url,
        payload.first_frame_url,
        payload.artifacts?.first_frame_url,
      )
        || `/api/runs/${encodeURIComponent(state.run.id)}/first-frame.jpg`;
      void paintFirstFrame(url, payload);
      return;
    }

    if (type === "audio_sensitive_segment_ready") {
      state.run.audioSensitiveSegmentEpochMs = parseEpochCandidate(
        payload.server_epoch_ms,
        payload.server_time_ms,
        payload.timestamp_ms,
      );
      state.run.audioSensitiveSegmentReadyMs = firstFinite(payload.elapsed_ms, payload.ready_ms);
      state.run.audioSensitiveFirstFrameExcluded = Boolean(payload.first_frame_excluded);
      state.run.audioSensitiveClaimScope = firstString(payload.claim_scope)
        || "first_continuous_audio_conditioned_chunk";
      $("#audioSegmentMetric").textContent = formatMs(state.run.audioSensitiveSegmentReadyMs);
      mergeBrowserMediaFields();
      scheduleBrowserMetricsUpdate("audio_sensitive_segment_ready");
      return;
    }

    if (["stream_ready", "hls_ready", "hls"].includes(type)) {
      const url = firstString(payload.hls_url, payload.stream_url, payload.m3u8_url, payload.url);
      if (url) switchToHls(url);
      return;
    }

    if (["completed", "complete", "done", "finished"].includes(type)) {
      completeRun(payload);
      return;
    }

    if (["failed", "error"].includes(type)) failRun(payload.message || payload.error || "任务失败");
  }

  function summarizeEventPayload(payload) {
    const chunk = payload.index ?? payload.chunk_index ?? payload.generated_chunks;
    const total = payload.total_chunks;
    if (chunk !== undefined) {
      const frames = payload.frames !== undefined ? ` · ${payload.frames} 帧` : "";
      const elapsed = Number.isFinite(Number(payload.elapsed_ms)) ? ` · ${formatMs(Number(payload.elapsed_ms))}` : "";
      return `Chunk ${chunk}${total !== undefined ? ` / ${total}` : ""}${frames}${elapsed}`;
    }
    return payload.status ? String(payload.status) : "收到事件";
  }

  function updateRunMetrics(metrics) {
    const serverTtff = firstFinite(metrics.server_ttff_ms, metrics.server_first_frame_ms, metrics.ttff?.server_ms);
    if (Number.isFinite(serverTtff)) $("#serverTtff").textContent = formatMs(serverTtff);
    const prep = firstFinite(metrics.avatar_prep_ms, metrics.prep_ms, metrics.preparation_ms);
    if (Number.isFinite(prep)) $("#prepMetric").textContent = formatMs(prep);
  }

  function inlineJpegBlobFromEvent(payload) {
    const encoded = typeof payload.inline_jpeg_base64 === "string"
      ? payload.inline_jpeg_base64.trim()
      : "";
    if (!encoded) return null;
    const encoding = firstString(payload.inline_jpeg_encoding) || "base64";
    if (encoding.toLowerCase() !== "base64") {
      throw new Error(`首帧内联编码不支持：${encoding}`);
    }
    const mimeType = firstString(payload.inline_jpeg_mime_type) || "image/jpeg";
    if (mimeType.toLowerCase() !== "image/jpeg") {
      throw new Error(`首帧内联 MIME 不支持：${mimeType}`);
    }
    let binary;
    try {
      binary = window.atob(encoded);
    } catch (_) {
      throw new Error("首帧 SSE base64 无效");
    }
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) {
      bytes[index] = binary.charCodeAt(index);
    }
    const declaredBytes = firstFinite(payload.inline_jpeg_bytes, payload.jpeg_bytes);
    if (Number.isFinite(declaredBytes) && declaredBytes !== bytes.byteLength) {
      throw new Error(
        `首帧 SSE 字节数不匹配：声明 ${declaredBytes}，实际 ${bytes.byteLength}`,
      );
    }
    return {
      blob: new Blob([bytes], { type: mimeType }),
      byteLength: bytes.byteLength,
      base64Chars: encoded.length,
    };
  }

  async function paintFirstFrame(url, payload = {}) {
    if (state.run.firstFramePainted) return;
    const generation = state.run.generation;
    const runId = state.run.id;
    const clickPerfMs = state.run.clickPerfMs;
    const clickEpochMs = state.run.clickEpochMs;
    const serverEmitEpochMs = parseEpochCandidate(
      payload.server_emit_epoch_ms,
      payload.emit_epoch_ms,
      payload.server_time_ms,
      payload.timestamp_ms,
      payload.timestamp,
    );
    state.run.serverEmitEpochMs = serverEmitEpochMs;
    state.run.firstFrameFetchPerfMs = performance.now();
    try {
      const transportStarted = performance.now();
      const hasInlineJpeg = (
        typeof payload.inline_jpeg_base64 === "string"
        && payload.inline_jpeg_base64.trim().length > 0
      );
      let blob;
      let jpegReceivedEpochMs;
      let transport;
      let inlineBase64Chars = null;
      if (hasInlineJpeg) {
        $("#stageTransport").textContent = "JPEG SSE INLINE";
        jpegReceivedEpochMs = Date.now();
        const inline = inlineJpegBlobFromEvent(payload);
        blob = inline.blob;
        inlineBase64Chars = inline.base64Chars;
        transport = "sse_inline_base64";
      } else {
        $("#stageTransport").textContent = "JPEG FETCH";
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) throw new Error(`首帧 HTTP ${response.status}`);
        blob = await response.blob();
        jpegReceivedEpochMs = Date.now();
        transport = "url_fetch";
      }
      const transportMs = performance.now() - transportStarted;
      if (generation !== state.run.generation || runId !== state.run.id) return;
      state.run.jpegReceivedEpochMs = jpegReceivedEpochMs;
      state.run.firstFrameTransport = transport;
      state.run.firstFrameTransportBytes = blob.size;
      state.run.firstFrameTransportMs = transportMs;
      state.run.firstFrameInlineBase64Chars = inlineBase64Chars;
      addEventLog(
        "first_frame_transport",
        `${transport === "sse_inline_base64" ? "SSE 内联" : "URL 回退"} · ${blob.size} bytes`,
      );
      const decodeStarted = performance.now();
      const bitmap = await decodeImageBlob(blob);
      const decodedPerf = performance.now();
      if (generation !== state.run.generation || runId !== state.run.id) {
        if (typeof bitmap.close === "function") bitmap.close();
        return;
      }
      const canvas = $("#firstFrameCanvas");
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const context = canvas.getContext("2d", { alpha: false });
      context.drawImage(bitmap, 0, 0);
      if (typeof bitmap.close === "function") bitmap.close();
      canvas.classList.add("is-visible");
      $("#stagePlaceholder").hidden = true;
      $("#stageTransport").textContent = "CANVAS FIRST FRAME";

      await nextPaint();
      if (generation !== state.run.generation || runId !== state.run.id || state.run.firstFramePainted) return;
      state.run.firstFramePainted = true;
      const firstPaintEpochMs = Date.now();
      state.run.firstFramePaintEpochMs = firstPaintEpochMs;
      const paintPerf = performance.now();
      const browserTtff = paintPerf - clickPerfMs;
      const decodeMs = decodedPerf - decodeStarted;
      const paintMs = paintPerf - decodedPerf;
      $("#browserTtff").textContent = formatMs(browserTtff);
      updateClientSegment();
      addEventLog("canvas_paint", `首帧已绘制 · TTFF ${formatMs(browserTtff)}`);
      const browserRecord = {
        runId,
        clickEpochMs,
        jpegReceivedEpochMs,
        firstPaintEpochMs,
        browserTtff,
        requestToAcceptedMs: state.run.requestToAcceptedMs,
        decodeMs,
        paintMs,
        firstFrameTransport: transport,
        firstFrameTransportBytes: blob.size,
        firstFrameTransportMs: transportMs,
        firstFrameInlineBase64Chars: inlineBase64Chars,
      };
      state.run.browserRecord = browserRecord;
      mergeBrowserMediaFields();
      void requestAudibleAudioAfterFirstPaint();
      flushPendingHlsAfterFirstPaint();
      await queueBrowserMetricsPost({ updateExisting: false });
      settleDeferred(state.run.lifecycle?.browserMetrics, "resolve", browserRecord);
    } catch (error) {
      if (generation !== state.run.generation || runId !== state.run.id) return;
      addEventLog("first_frame_error", error.message, true);
      settleDeferred(state.run.lifecycle?.browserMetrics, "reject", error);
      toast(`首帧显示失败：${error.message}`, "error");
    }
  }

  async function decodeImageBlob(blob) {
    if ("createImageBitmap" in window) return window.createImageBitmap(blob);
    const objectUrl = URL.createObjectURL(blob);
    try {
      return await loadImage(objectUrl);
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }

  function nextPaint() {
    return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  }

  function updateClientSegment() {
    if (!Number.isFinite(state.run.serverEmitEpochMs)
      || !Number.isFinite(state.run.jpegReceivedEpochMs)
      || !state.clock.synced
      || state.clock.uncertaintyMs > 50) {
      $("#clientSegment").textContent = "不可用";
      return;
    }
    const serverEmitOnClientClock = state.run.serverEmitEpochMs - state.clock.offsetMs;
    const segment = state.run.jpegReceivedEpochMs - serverEmitOnClientClock;
    $("#clientSegment").textContent = segment >= 0 ? formatMs(segment) : "不可用";
  }

  function mergeBrowserMediaFields() {
    const record = state.run.browserRecord;
    if (!record) return;
    record.audioMode = state.run.audioMode;
    record.audioPrimed = state.run.audioPrimed;
    record.audioPlaybackBlocked = state.run.audioPlaybackBlocked;
    record.audioPlaybackStartEpochMs = state.run.audioPlaybackStartEpochMs;
    record.audioPlaybackStartMs = Number.isFinite(state.run.audioPlaybackStartPerfMs)
      ? state.run.audioPlaybackStartPerfMs - state.run.clickPerfMs
      : null;
    record.audioSensitiveSegmentEpochMs = state.run.audioSensitiveSegmentEpochMs;
    record.audioSensitiveSegmentReadyMs = state.run.audioSensitiveSegmentReadyMs;
    record.audioSensitiveFirstFrameExcluded = state.run.audioSensitiveFirstFrameExcluded;
    record.audioSensitiveClaimScope = state.run.audioSensitiveClaimScope;
    record.hlsInitialAlignmentMs = state.run.hlsInitialAlignmentMs;
    record.hlsTransportFailed = state.run.hlsTransportFailed;
    record.hlsAlignmentFailed = state.run.hlsAlignmentFailed;
    record.hlsAlignmentFailureReason = state.run.hlsAlignmentFailureReason;
    record.hlsPrebufferAvailableSeconds = state.run.hlsPrebufferAvailableSeconds;
    record.hlsPrebufferRequiredSeconds = state.run.hlsPrebufferRequiredSeconds;
    record.audioVideoMaxDriftMs = state.run.audioVideoMaxDriftMs;
    record.audioVideoHardCorrections = state.run.audioVideoHardCorrections;
    record.runCompletedEpochMs = state.run.runCompletedEpochMs;
    record.firstCompleteUseMs = state.run.firstCompleteUseMs;
    record.avatarUploadToReadyMs = state.avatar.prepMs;
    record.audioUploadToReadyMs = state.audio.uploadMs;
    record.maskModelPrepareMs = state.avatar.serverPrepareMs;
    record.staticPrepareMs = state.preparation.staticPrepareMs;
    record.variantPrepareMs = state.preparation.prepareMs;
    record.cold = state.run.cold;
    record.compileShapeMs = state.run.compileShapeMs;
  }

  function queueBrowserMetricsPost({ updateExisting }) {
    mergeBrowserMediaFields();
    const snapshot = { ...state.run.browserRecord };
    const post = state.run.browserMetricsPost.then(() => postBrowserMetrics(snapshot, { updateExisting }));
    state.run.browserMetricsPost = post.catch(() => {});
    return post;
  }

  function scheduleBrowserMetricsUpdate(reason) {
    if (!state.run.id || !state.run.browserRecord) return;
    const generation = state.run.generation;
    void queueBrowserMetricsPost({ updateExisting: true }).then(() => {
      if (generation === state.run.generation) {
        addEventLog("media_metrics", `${reason} 已补充到浏览器指标`);
      }
    }).catch((error) => {
      if (generation === state.run.generation) {
        addEventLog("media_metrics", `补充 ${reason} 失败：${error.message}`, true);
      }
    });
  }

  async function postBrowserMetrics(values, { updateExisting }) {
    const alignedUploadedAudio = values.audioMode === "uploaded_audio_master"
      && Number.isFinite(values.hlsInitialAlignmentMs)
      && !values.hlsTransportFailed;
    const body = {
      sample_id: "primary",
      update_existing: Boolean(updateExisting),
      click_epoch_ms: values.clickEpochMs,
      run_request_to_accepted_ms: values.requestToAcceptedMs,
      jpeg_received_epoch_ms: values.jpegReceivedEpochMs,
      first_paint_epoch_ms: values.firstPaintEpochMs,
      decode_ms: values.decodeMs,
      paint_ms: values.paintMs,
      first_frame_transport: values.firstFrameTransport,
      first_frame_transport_bytes: values.firstFrameTransportBytes,
      first_frame_transport_ms: values.firstFrameTransportMs,
      first_frame_inline_base64_chars: values.firstFrameInlineBase64Chars,
      audio_mode: values.audioMode,
      audio_primed: Boolean(values.audioPrimed),
      audio_playback_blocked: Boolean(values.audioPlaybackBlocked),
      audio_playback_start_epoch_ms: values.audioPlaybackStartEpochMs,
      audio_playback_start_ms: values.audioPlaybackStartMs,
      audio_sensitive_segment_ready_epoch_ms: values.audioSensitiveSegmentEpochMs,
      audio_sensitive_segment_ready_ms: values.audioSensitiveSegmentReadyMs,
      audio_sensitive_first_frame_excluded: values.audioSensitiveFirstFrameExcluded,
      audio_sensitive_claim_scope: values.audioSensitiveClaimScope,
      hls_initial_alignment_ms: values.hlsInitialAlignmentMs,
      hls_transport_failed: Boolean(values.hlsTransportFailed),
      hls_alignment_failed: Boolean(values.hlsAlignmentFailed),
      hls_alignment_failure_reason: values.hlsAlignmentFailureReason,
      hls_prebuffer_available_seconds: values.hlsPrebufferAvailableSeconds,
      hls_prebuffer_required_seconds: values.hlsPrebufferRequiredSeconds,
      audio_video_max_drift_ms: alignedUploadedAudio ? values.audioVideoMaxDriftMs : null,
      audio_video_hard_corrections: alignedUploadedAudio
        ? values.audioVideoHardCorrections
        : null,
      run_completed_epoch_ms: values.runCompletedEpochMs,
      first_complete_use_ms: values.firstCompleteUseMs,
      avatar_upload_to_ready_ms: values.avatarUploadToReadyMs,
      audio_upload_to_ready_ms: values.audioUploadToReadyMs,
      mask_model_prepare_ms: values.maskModelPrepareMs,
      static_prepare_ms: values.staticPrepareMs,
      variant_prepare_ms: values.variantPrepareMs,
      cold: values.cold,
      compile_shape_ms: values.compileShapeMs,
      clock: {
        offset_ms: state.clock.offsetMs,
        rtt_ms: state.clock.rttMs,
        uncertainty_ms: state.clock.uncertaintyMs,
      },
    };
    const response = await fetch(`/api/runs/${encodeURIComponent(values.runId)}/browser-metrics`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      keepalive: true,
    });
    if (!response.ok) throw new Error(`指标回传 HTTP ${response.status}`);
    addEventLog("metrics", updateExisting ? "浏览器媒体指标已更新" : "浏览器 paint 指标已回传");
    return parseResponse(response);
  }

  function switchToHls(url) {
    if (!url) return;
    if (state.run.audioMode === "silent_benchmark") {
      state.run.pendingHlsUrl = null;
      addEventLog(
        "hls_skipped",
        "正式批跑只计时 JPEG→Canvas；客户端 HLS 由现场实跑单独验收",
      );
      return;
    }
    if (!state.run.firstFramePainted) {
      state.run.pendingHlsUrl = url;
      return;
    }
    if (state.run.hlsUrl === url) return;
    if (state.run.hlsAlignmentCleanup) state.run.hlsAlignmentCleanup();
    if (state.run.hlsBufferRecoveryCleanup) state.run.hlsBufferRecoveryCleanup();
    state.run.hlsBufferingAudioPause = false;
    state.run.pendingHlsUrl = null;
    state.run.hlsUrl = url;
    state.run.hlsInitialAlignmentComplete = false;
    state.run.syncingVideoSeek = false;
    const generation = state.run.generation;
    const isCurrentTransport = () => (
      generation === state.run.generation && state.run.hlsUrl === url
    );
    $("#stageTransport").textContent = "HLS LOADING";
    const video = $("#liveVideo");
    const audio = $("#liveAudio");
    video.muted = true;
    commandVideoPause(video);
    if (state.run.hls) {
      state.run.hls.destroy();
      state.run.hls = null;
    }
    video.classList.remove("is-visible");
    video.removeAttribute("src");
    video.load();

    const videoAlignmentEvents = [
      "loadeddata", "loadedmetadata", "canplay", "progress", "durationchange",
    ];
    let alignmentStopped = false;
    let alignmentInFlight = false;
    let alignmentRetryTimer = null;
    let alignmentRetryDeadlinePerfMs = null;
    let playbackAlignmentDeadlinePerfMs = null;
    let lastAlignmentError = null;
    let lastPrebufferReportBucket = -1;
    let prebufferReadyReported = false;
    let runningDeadlineExtensionReported = false;
    let bufferRecoveryStopped = false;
    let bufferRecoveryInFlight = false;
    const recoveryVideoEvents = ["canplay", "progress", "durationchange"];

    function cleanupBufferRecovery() {
      if (bufferRecoveryStopped) return;
      bufferRecoveryStopped = true;
      ["waiting", "stalled"].forEach((eventName) => {
        video.removeEventListener(eventName, onVideoBufferStarved);
      });
      recoveryVideoEvents.forEach((eventName) => {
        video.removeEventListener(eventName, onBufferRecoverySignal);
      });
      if (state.run.hlsBufferRecoveryCleanup === cleanupBufferRecovery) {
        state.run.hlsBufferRecoveryCleanup = null;
      }
      if (state.run.hlsBufferRecoveryKick === onBufferRecoverySignal) {
        state.run.hlsBufferRecoveryKick = null;
      }
      if (state.run.hlsBufferStarvationKick === onVideoBufferStarved) {
        state.run.hlsBufferStarvationKick = null;
      }
    }

    function onVideoBufferStarved() {
      const duration = Number(audio.duration);
      const remaining = Number.isFinite(duration)
        ? Math.max(0, duration - audio.currentTime)
        : HLS_BUFFER_LOW_WATER_SECONDS;
      const lowWater = Math.min(
        HLS_BUFFER_LOW_WATER_SECONDS,
        Math.max(0.02, remaining - 0.04),
      );
      const bufferedAhead = hlsBufferedAheadSeconds(video, audio.currentTime);
      if (
        bufferRecoveryStopped
        || !isCurrentTransport()
        || !state.run.hlsInitialAlignmentComplete
        || state.run.hlsBufferingAudioPause
        || audio.paused
        || audio.ended
        || bufferedAhead + 0.001 >= lowWater
      ) return;
      state.run.hlsBufferingAudioPause = true;
      audio.pause();
      commandVideoPause(video);
      setLiveAudioStatus("buffering", "HLS 缓冲不足；已暂停音频主时钟");
      addEventLog(
        "hls_buffering_pause",
        `真实连续缓冲仅 ${bufferedAhead.toFixed(2)}/${lowWater.toFixed(2)}s；A/V 已共同暂停`,
        true,
      );
    }

    function onBufferRecoverySignal() {
      if (!state.run.hlsBufferingAudioPause || bufferRecoveryInFlight) return;
      void recoverBufferedPlayback();
    }

    async function recoverBufferedPlayback() {
      if (
        bufferRecoveryStopped
        || bufferRecoveryInFlight
        || !isCurrentTransport()
        || !state.run.hlsBufferingAudioPause
      ) return;
      const target = seekableAudioTarget(video, audio.currentTime);
      if (!Number.isFinite(target)) return;
      const available = hlsBufferedAheadSeconds(video, audio.currentTime);
      const duration = Number(audio.duration);
      const remaining = Number.isFinite(duration)
        ? Math.max(0, duration - audio.currentTime)
        : HLS_RECOVERY_MIN_BUFFER_SECONDS;
      const required = Math.min(
        HLS_RECOVERY_MIN_BUFFER_SECONDS,
        Math.max(0.02, remaining - 0.04),
      );
      $("#hlsBufferMetric").textContent = (
        `恢复 ${available.toFixed(2)} / ${required.toFixed(2)} s`
      );
      if (video.readyState < 3 || available + 0.001 < required) return;

      bufferRecoveryInFlight = true;
      try {
        try {
          if (!(await seekHlsVideoOnce(video, target, isCurrentTransport))) return;
        } finally {
          if (isCurrentTransport()) state.run.syncingVideoSeek = false;
        }
        if (
          !isCurrentTransport()
          || Math.abs(audio.currentTime - video.currentTime) > LIVE_DRIFT_SOFT_SECONDS
        ) return;
        state.run.hlsBufferingAudioPause = false;
        commandVideoPlay(video);
        audio.muted = false;
        try {
          await audio.play();
        } catch (error) {
          state.run.hlsBufferingAudioPause = true;
          commandVideoPause(video);
          markLiveAudioBlocked(error);
          return;
        }
        setLiveAudioStatus("playing", "HLS 缓冲已恢复 · 上传原声继续作为主时钟");
        addEventLog(
          "hls_buffering_resume",
          `缓冲恢复 ${available.toFixed(2)}s；真实偏差 ≤ ${LIVE_DRIFT_SOFT_SECONDS * 1000}ms`,
        );
      } catch (error) {
        if (isCurrentTransport()) {
          addEventLog("hls_buffering_error", error.message, true);
        }
      } finally {
        bufferRecoveryInFlight = false;
      }
    }

    ["waiting", "stalled"].forEach((eventName) => {
      video.addEventListener(eventName, onVideoBufferStarved);
    });
    recoveryVideoEvents.forEach((eventName) => {
      video.addEventListener(eventName, onBufferRecoverySignal);
    });
    state.run.hlsBufferRecoveryCleanup = cleanupBufferRecovery;
    state.run.hlsBufferRecoveryKick = onBufferRecoverySignal;
    state.run.hlsBufferStarvationKick = onVideoBufferStarved;

    function cleanupAlignment() {
      if (alignmentStopped) return;
      alignmentStopped = true;
      if (alignmentRetryTimer !== null) window.clearTimeout(alignmentRetryTimer);
      alignmentRetryTimer = null;
      videoAlignmentEvents.forEach((eventName) => {
        video.removeEventListener(eventName, onAlignmentSignal);
      });
      ["playing", "canplay", "seeked"].forEach((eventName) => {
        audio.removeEventListener(eventName, onAlignmentSignal);
      });
      if (state.run.hlsAlignmentCleanup === cleanupAlignment) {
        state.run.hlsAlignmentCleanup = null;
      }
      if (state.run.hlsAlignmentKick === onAlignmentSignal) {
        state.run.hlsAlignmentKick = null;
      }
    }

    function fallbackToCanvas(message, hlsInstance = null) {
      if (!isCurrentTransport()) return;
      cleanupAlignment();
      cleanupBufferRecovery();
      stopLiveDriftMonitor();
      state.run.hlsBufferingAudioPause = false;
      state.run.hlsInitialAlignmentComplete = false;
      // Preserve the immutable historical alignment timestamp, but mark the
      // transport failure so a later metrics update cannot claim live sync.
      state.run.hlsTransportFailed = true;
      state.run.hlsAlignmentFailed = true;
      state.run.hlsAlignmentFailureReason = String(message || "HLS transport failure");
      state.run.hlsSynchronizedStartPrepared = false;
      state.run.hlsSynchronizedStartTarget = null;
      state.run.audioAudibleRequested = false;
      audio.pause();
      commandVideoPause(video);
      video.playbackRate = 1;
      video.classList.remove("is-visible");
      if (hlsInstance) {
        hlsInstance.destroy();
        if (state.run.hls === hlsInstance) state.run.hls = null;
      }
      state.run.hlsUrl = null;
      $("#stageTransport").textContent = "CANVAS FALLBACK";
      $("#hlsAlignmentMetric").textContent = "FAILED";
      setLiveAudioStatus("paused", "HLS 已失败；原声已暂停以避免音画失配");
      addEventLog("hls_error", `${message}；已保留 Canvas 并共同暂停音画`, true);
      scheduleBrowserMetricsUpdate("hls_transport_failed");
    }

    function alignmentAudioIsPlaying() {
      return state.run.audioMode === "uploaded_audio_master"
        && state.run.audioAudibleRequested
        && state.run.audioPlaybackStartEpochMs !== null
        && !audio.paused
        && !audio.muted;
    }

    function giveUpInitialAlignment() {
      if (!isCurrentTransport()) {
        cleanupAlignment();
        return;
      }
      cleanupAlignment();
      cleanupBufferRecovery();
      stopLiveDriftMonitor();
      audio.pause();
      commandVideoPause(video);
      state.run.hlsTransportFailed = true;
      state.run.hlsAlignmentFailed = true;
      state.run.audioAudibleRequested = false;
      state.run.hlsSynchronizedStartPrepared = false;
      state.run.hlsSynchronizedStartTarget = null;
      $("#stageTransport").textContent = "CANVAS · HLS WAIT";
      const detail = lastAlignmentError?.message
        || "HLS 缓冲未在时限内覆盖当前音频时钟";
      state.run.hlsAlignmentFailureReason = detail;
      $("#hlsAlignmentMetric").textContent = "FAILED";
      setLiveAudioStatus("paused", "HLS 初始对齐失败；原声已暂停以避免音画失配");
      addEventLog("hls_align_error", `${detail}；保留 Canvas 首帧并共同暂停音画`, true);
      scheduleBrowserMetricsUpdate("hls_initial_alignment_failed");
    }

    function scheduleAlignment(delayMs = 0) {
      if (
        alignmentStopped
        || alignmentRetryTimer !== null
        || state.run.hlsInitialAlignmentComplete
      ) return;
      if (!isCurrentTransport()) {
        cleanupAlignment();
        return;
      }
      alignmentRetryTimer = window.setTimeout(() => {
        alignmentRetryTimer = null;
        void attemptAlignment();
      }, delayMs);
    }

    function onAlignmentSignal() {
      scheduleAlignment(0);
    }

    async function attemptAlignment() {
      if (alignmentStopped || alignmentInFlight) return;
      if (!isCurrentTransport()) {
        cleanupAlignment();
        return;
      }
      alignmentInFlight = true;
      try {
        if (!state.run.audioStartRequested) return;

        if (!alignmentAudioIsPlaying()) {
          if (state.run.hlsSynchronizedStartPrepared) {
            // An automatic unmuted play was rejected.  Keep the Canvas and all
            // media listeners alive; the visible audio control will emit
            // `playing` and resume this same synchronization transaction.
            return;
          }
          if (alignmentRetryDeadlinePerfMs === null) {
            const duration = Number(audio.duration);
            const prebufferWindowMs = Number.isFinite(duration) && duration > 0
              ? Math.max(HLS_PREBUFFER_RETRY_MIN_MS, duration * 2000)
              : HLS_PREBUFFER_RETRY_MIN_MS;
            alignmentRetryDeadlinePerfMs = performance.now() + prebufferWindowMs;
          }
          if (performance.now() >= alignmentRetryDeadlinePerfMs) {
            if (state.run.running) {
              alignmentRetryDeadlinePerfMs = (
                performance.now() + HLS_RUNNING_ALIGNMENT_EXTENSION_MS
              );
              if (!runningDeadlineExtensionReported) {
                runningDeadlineExtensionReported = true;
                addEventLog(
                  "hls_alignment_waiting_for_generation",
                  "HLS 仍在生成；继续保留 Canvas 并等待足够连续缓冲",
                );
              }
              scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
              return;
            }
            giveUpInitialAlignment();
            return;
          }
          const synchronizedTarget = synchronizedHlsStartTarget(video);
          if (
            !Number.isFinite(synchronizedTarget)
            || audio.readyState < 1
            || (Number.isFinite(audio.duration) && synchronizedTarget >= audio.duration)
          ) {
            scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
            return;
          }
          const requiredPrebuffer = requiredInitialHlsBufferSeconds(audio, synchronizedTarget);
          const availablePrebuffer = hlsBufferedAheadSeconds(video, synchronizedTarget);
          const seekableAhead = hlsSeekableAheadSeconds(video, synchronizedTarget);
          state.run.hlsPrebufferRequiredSeconds = requiredPrebuffer;
          state.run.hlsPrebufferAvailableSeconds = availablePrebuffer;
          $("#hlsBufferMetric").textContent = (
            `${availablePrebuffer.toFixed(2)} / ${requiredPrebuffer.toFixed(2)} s`
          );
          if (availablePrebuffer + 0.001 < requiredPrebuffer) {
            const reportBucket = Math.floor(availablePrebuffer * 2);
            if (reportBucket !== lastPrebufferReportBucket) {
              lastPrebufferReportBucket = reportBucket;
              addEventLog(
                "hls_prebuffer",
                `真实缓冲 ${availablePrebuffer.toFixed(2)}/${requiredPrebuffer.toFixed(2)}s`
                  + `（可 seek ${seekableAhead.toFixed(2)}s）；Canvas 保持可见`,
              );
            }
            scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
            return;
          }
          if (!prebufferReadyReported) {
            prebufferReadyReported = true;
            addEventLog(
              "hls_prebuffer_ready",
              `真实缓冲 ${availablePrebuffer.toFixed(2)}s 已达到 ${requiredPrebuffer.toFixed(2)}s 门槛`,
            );
          }
          if (state.run.audioPrimePromise) await state.run.audioPrimePromise;
          if (!isCurrentTransport()) {
            cleanupAlignment();
            return;
          }

          audio.pause();
          commandVideoPause(video);
          audio.muted = true;
          audio.currentTime = synchronizedTarget;
          try {
            if (!(await seekHlsVideoOnce(video, synchronizedTarget, isCurrentTransport))) {
              scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
              return;
            }
          } finally {
            if (isCurrentTransport()) state.run.syncingVideoSeek = false;
          }
          if (
            !isCurrentTransport()
            || Math.abs(audio.currentTime - video.currentTime) > LIVE_DRIFT_SOFT_SECONDS
          ) {
            scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
            return;
          }

          state.run.hlsSynchronizedStartTarget = synchronizedTarget;
          state.run.hlsSynchronizedStartPrepared = true;
          state.run.audioAudibleRequested = true;
          setLiveAudioStatus(
            "starting",
            `HLS/audio 已置于 ${synchronizedTarget.toFixed(3)}s；正在同步启动`,
          );
          addEventLog(
            "hls_start_ready",
            `共同起点 ${synchronizedTarget.toFixed(3)}s 已就绪；Canvas 继续显示`,
          );
          audio.muted = false;
          commandVideoPlay(video);
          try {
            await audio.play();
          } catch (error) {
            commandVideoPause(video);
            $("#stageTransport").textContent = "CANVAS · AUDIO PLAY";
            markLiveAudioBlocked(error);
            return;
          }
        }

        if (!alignmentAudioIsPlaying()) {
          scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
          return;
        }
        if (playbackAlignmentDeadlinePerfMs === null) {
          playbackAlignmentDeadlinePerfMs = (
            performance.now() + HLS_PLAYBACK_ALIGNMENT_RETRY_WINDOW_MS
          );
        }
        if (performance.now() >= playbackAlignmentDeadlinePerfMs) {
          giveUpInitialAlignment();
          return;
        }
        commandVideoPlay(video);
        const aligned = await alignInitialHlsToAudio(video, isCurrentTransport);
        if (!isCurrentTransport()) {
          cleanupAlignment();
          return;
        }
        if (aligned) {
          cleanupAlignment();
          video.classList.add("is-visible");
          $("#stageTransport").textContent = "HLS LIVE";
          syncLiveVideoToAudio({ force: true });
          addEventLog("hls", "无声 HLS 已对齐并接管 Canvas；画面时钟跟随上传原声");
          return;
        }
      } catch (error) {
        if (isCurrentTransport()) lastAlignmentError = error;
      } finally {
        alignmentInFlight = false;
      }
      if (!alignmentStopped && isCurrentTransport()) {
        scheduleAlignment(HLS_INITIAL_ALIGNMENT_RETRY_MS);
      }
    }

    videoAlignmentEvents.forEach((eventName) => {
      video.addEventListener(eventName, onAlignmentSignal);
    });
    ["playing", "canplay", "seeked"].forEach((eventName) => {
      audio.addEventListener(eventName, onAlignmentSignal);
    });
    state.run.hlsAlignmentCleanup = cleanupAlignment;
    state.run.hlsAlignmentKick = onAlignmentSignal;
    scheduleAlignment(0);

    const startPlayback = () => {
      if (!isCurrentTransport()) return;
      if (state.run.hlsInitialAlignmentComplete) syncLiveVideoToAudio({ force: true });
      else scheduleAlignment(0);
    };

    if (window.Hls?.isSupported()) {
      const hls = new window.Hls({
        startPosition: 0,
        liveSyncDurationCount: 1,
        liveMaxLatencyDurationCount: 100000,
        maxLiveSyncPlaybackRate: 1,
        lowLatencyMode: false,
        manifestLoadingMaxRetry: 8,
        manifestLoadingRetryDelay: 500,
      });
      state.run.hls = hls;
      hls.loadSource(url);
      hls.attachMedia(video);
      hls.on(window.Hls.Events.MANIFEST_PARSED, startPlayback);
      if (window.Hls.Events.BUFFER_APPENDED) {
        hls.on(window.Hls.Events.BUFFER_APPENDED, () => {
          onAlignmentSignal();
          onBufferRecoverySignal();
        });
      }
      hls.on(window.Hls.Events.ERROR, (_event, data) => {
        if (!data.fatal || !isCurrentTransport()) return;
        fallbackToCanvas(`${data.type}: ${data.details}`, hls);
      });
      return;
    }

    if (video.canPlayType("application/vnd.apple.mpegurl")) {
      video.src = url;
      video.addEventListener("loadedmetadata", startPlayback, { once: true });
      video.addEventListener("error", () => {
        if (!isCurrentTransport()) return;
        fallbackToCanvas("原生 HLS 加载失败");
      }, { once: true });
      return;
    }

    cleanupAlignment();
    cleanupBufferRecovery();
    addEventLog("hls_error", "当前浏览器不支持 HLS，首帧 Canvas 仍会保留", true);
  }

  function flushPendingHlsAfterFirstPaint() {
    if (!state.run.firstFramePainted || !state.run.pendingHlsUrl) return;
    const url = state.run.pendingHlsUrl;
    state.run.pendingHlsUrl = null;
    switchToHls(url);
  }

  function completeRun(payload) {
    if (!Number.isFinite(state.run.runCompletedEpochMs)) {
      state.run.runCompletedPerfMs = performance.now();
      state.run.runCompletedEpochMs = Date.now();
      state.run.firstCompleteUseMs = Number.isFinite(state.run.clickEpochMs)
        ? state.run.runCompletedEpochMs - state.run.clickEpochMs
        : null;
    }
    const cold = payload.cold ?? payload.metrics?.cold;
    state.run.cold = typeof cold === "boolean" ? cold : null;
    state.run.compileShapeMs = finiteCompileShapeMap(
      payload.compile_shape_ms ?? payload.metrics?.compile_shape_ms,
    );
    const preparationCosts = payload.preparation_costs || payload.metrics?.preparation_costs || {};
    state.avatar.prepMs = firstFinite(
      preparationCosts.avatar_upload_to_ready_ms,
      state.avatar.prepMs,
    );
    state.avatar.serverPrepareMs = firstFinite(
      preparationCosts.mask_model_prepare_ms,
      state.avatar.serverPrepareMs,
    );
    state.preparation.staticPrepareMs = firstFinite(
      preparationCosts.static_prepare_ms,
      state.preparation.staticPrepareMs,
    );
    state.preparation.prepareMs = firstFinite(
      preparationCosts.variant_prepare_ms,
      state.preparation.prepareMs,
    );
    $("#firstCompleteUseMetric").textContent = formatMs(state.run.firstCompleteUseMs);
    $("#runColdMetric").textContent = state.run.cold === null
      ? "—"
      : state.run.cold ? "COLD" : "HOT";
    $("#compileShapeMetric").textContent = formatCompileShapeMap(state.run.compileShapeMs);
    $("#prepMetric").textContent = formatMs(state.avatar.prepMs);
    $("#maskPrepareMetric").textContent = formatMs(state.avatar.serverPrepareMs);
    $("#staticPrepareMetric").textContent = formatMs(state.preparation.staticPrepareMs);
    $("#precomputeMetric").textContent = formatMs(state.preparation.prepareMs);
    state.run.running = false;
    // A long compile or generation stall may outlive the initial alignment
    // window.  Once the terminal playlist exists, give the still-live
    // transaction an immediate final chance instead of leaving audio silent.
    if (state.run.hlsAlignmentKick) state.run.hlsAlignmentKick();
    mergeBrowserMediaFields();
    scheduleBrowserMetricsUpdate("run_completed_media_state");
    setRunStatus("done", "COMPLETED");
    updateRunReadiness();
    if (state.run.source) {
      state.run.source.close();
      state.run.source = null;
    }
    const videoUrl = firstString(payload.video_url, payload.artifacts?.video_url)
      || `/api/runs/${encodeURIComponent(state.run.id)}/video.mp4`;
    const metricsUrl = firstString(payload.metrics_url, payload.artifacts?.metrics_url)
      || `/api/runs/${encodeURIComponent(state.run.id)}/metrics.json`;
    $("#downloadVideo").href = videoUrl;
    $("#downloadMetrics").href = metricsUrl;
    $("#runArtifacts").hidden = false;
    if (payload.final_video_audio?.present && payload.final_video_audio?.codec === "aac") {
      const sync = payload.final_video_audio.av_sync_within_250ms === true;
      const startDeltaSeconds = firstFinite(payload.final_video_audio.av_start_delta_seconds);
      const durationDeltaSeconds = firstFinite(payload.final_video_audio.av_duration_delta_seconds);
      const startDeltaMs = Number.isFinite(startDeltaSeconds) ? startDeltaSeconds * 1000 : null;
      const durationDeltaMs = Number.isFinite(durationDeltaSeconds) ? durationDeltaSeconds * 1000 : null;
      addEventLog(
        "mp4_audio",
        sync && Number.isFinite(startDeltaMs) && Number.isFinite(durationDeltaMs)
          ? `最终 MP4 已通过 ffprobe：AAC 原声 · 起点差 ${formatMs(startDeltaMs)} · 时长差 ${formatMs(durationDeltaMs)}`
          : "最终 MP4 已通过 ffprobe：包含上传原声 AAC 音轨",
      );
    }
    settleDeferred(state.run.lifecycle?.completed, "resolve", payload);
    if (!state.batch.running) toast("实验完成，产物与指标已就绪", "success");
  }

  function failRun(message) {
    state.run.running = false;
    state.run.generation += 1;
    if (state.run.hlsAlignmentCleanup) state.run.hlsAlignmentCleanup();
    if (state.run.hlsBufferRecoveryCleanup) state.run.hlsBufferRecoveryCleanup();
    setRunStatus("failed", "FAILED");
    updateRunReadiness();
    addEventLog("failed", message, true);
    if (state.run.source) {
      state.run.source.close();
      state.run.source = null;
    }
    stopLiveAudioTransport();
    const error = new Error(message);
    settleDeferred(state.run.lifecycle?.completed, "reject", error);
    settleDeferred(state.run.lifecycle?.browserMetrics, "reject", error);
    toast(`任务失败：${message}`, "error");
  }

  function setBatchFormLocked(locked) {
    if (locked !== (state.batch.running || state.run.running)) {
      console.warn("表单锁状态由当前 run / batch 生命周期决定");
    }
    updateRunFormLocks();
  }

  function updateBatchExport() {
    if (state.batch.exportUrl) URL.revokeObjectURL(state.batch.exportUrl);
    const payload = {
      schema_version: 1,
      exported_at: new Date().toISOString(),
      variant: $("#variantSelect").value,
      first_frame_audio_mode: selectedFirstFrameAudioMode(),
      resolution: $("#resolutionSelect").value,
      seed: Number($("#seedInput").value || 42),
      mask_revision: state.avatar.revision,
      rounds: state.batch.rounds,
      server_summary_url: state.batch.summaryUrl,
    };
    state.batch.exportUrl = URL.createObjectURL(new Blob(
      [JSON.stringify(payload, null, 2)],
      { type: "application/json" },
    ));
    $("#browserBatchExport").href = state.batch.exportUrl;
    $("#browserBatchLinks").hidden = state.batch.rounds.length === 0;
  }

  function cancelBrowserBatch() {
    if (!state.batch.running) return;
    state.batch.cancelRequested = true;
    $("#browserBatchCancel").disabled = true;
    $("#browserBatchStatus").textContent = state.run.running
      ? "已请求取消：当前 GPU 轮次会完整结束，不再启动下一轮"
      : "已请求取消：不会启动下一轮";
  }

  async function startBrowserBatch() {
    if (state.batch.running || state.run.running) return;
    if (!isCurrentPreparationReady() || state.avatar.dirty
      || !$("#audioFile").files?.[0]
      || state.audio.status !== "ready" || !state.audio.id) {
      toast("正式批跑前必须完成头像、音频与当前配置 preparation", "error");
      return;
    }
    state.batch.running = true;
    state.batch.cancelRequested = false;
    state.batch.rounds = [];
    state.batch.summaryUrl = null;
    state.batch.clientId = globalThis.crypto?.randomUUID?.()
      || `browser-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    $("#browserBatchLinks").hidden = true;
    setBatchFormLocked(true);
    updateRunReadiness();

    try {
      // A completed run deliberately keeps its HLS transport available for the
      // interactive demo.  A formal batch must retire that *previous* run
      // before sampling the next synthetic click, otherwise hls.destroy() or
      // video.load() main-thread stalls contaminate the next run's visual TTFF.
      await quiesceCompletedBatchTransport();
      const schedule = [
        ...Array.from({ length: 2 }, (_, index) => ({ phase: "warmup", index })),
        ...Array.from({ length: 20 }, (_, index) => ({ phase: "measured", index })),
      ];
      for (let position = 0; position < schedule.length; position += 1) {
        if (state.batch.cancelRequested) break;
        const round = schedule[position];
        const label = round.phase === "warmup" ? `预热 ${round.index + 1}/2` : `测量 ${round.index + 1}/20`;
        $("#browserBatchStatus").textContent = `${label} · 总进度 ${position + 1}/22 · 等待 Canvas、指标回传和 run 完成`;
        const clickTiming = { perfMs: performance.now(), epochMs: Date.now() };
        const result = await startCurrentRun({
          waitForLifecycle: true,
          batchRound: round,
          clickTiming,
          transportQuiesced: true,
        });
        state.batch.rounds.push({ ...round, ...result });
        updateBatchExport();
        $("#browserBatchStatus").textContent = `${label} 完成 · 正在清理本轮 HLS，清理完成后才计时下一轮`;
        await quiesceCompletedBatchTransport();
      }

      if (state.batch.cancelRequested) {
        $("#browserBatchStatus").textContent = `已取消，共完成 ${state.batch.rounds.length}/22 轮；未杀死当前 GPU 任务`;
        return;
      }
      if (state.batch.rounds.length !== 22) throw new Error("批跑未得到完整 2+20 轮次");
      $("#browserBatchStatus").textContent = "22/22 完成，服务端正在从持久化 artifacts 复核…";
      const response = await fetch("/api/browser-benchmarks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          variant: $("#variantSelect").value,
          first_frame_audio_mode: selectedFirstFrameAudioMode(),
          runs: state.batch.rounds.map(({ run_id, phase, index }) => ({ run_id, phase, index })),
        }),
      });
      const payload = await parseResponse(response);
      state.batch.summaryUrl = payload.summary_url;
      $("#browserBatchSummary").href = payload.summary_url;
      $("#browserBatchLinks").hidden = false;
      updateBatchExport();
      const resolution = normalizeResolution($("#resolutionSelect").value).replace("×", "x");
      const variant = $("#variantSelect").value;
      const cell = payload.summary?.resolutions?.[resolution]?.variants?.[variant];
      const p95 = cell?.metrics?.browser_ttff?.summary?.p95;
      $("#browserBatchStatus").textContent = Number.isFinite(Number(p95))
        ? `服务端验证完成 · ${cell.first_frame_audio_mode || selectedFirstFrameAudioMode()} · measured p95 ${formatMs(Number(p95))} · ${cell.latency_status}`
        : "服务端验证完成，打开 summary 查看结果";
      toast("正式浏览器批跑已通过服务端 artifacts 验证", "success");
    } catch (error) {
      $("#browserBatchStatus").textContent = `批跑失败：${error.message}`;
      updateBatchExport();
      toast(`正式批跑失败：${error.message}`, "error");
    } finally {
      state.batch.running = false;
      setBatchFormLocked(false);
      updateRunReadiness();
    }
  }

  async function quiesceCompletedBatchTransport() {
    // A completed event can schedule one final browser-metrics late upsert.
    // Finish it before the next synthetic click so neither that request nor
    // the previous MediaSource teardown contaminates the next TTFF sample.
    await state.run.browserMetricsPost;
    closeRunTransport();
    // Let MediaSource detach/emptied work run before the next click timestamp.
    // nextPaint is two requestAnimationFrame turns and is never inside a run's
    // click-to-Canvas interval.
    await nextPaint();
  }

  function closeRunTransport() {
    if (state.run.source) state.run.source.close();
    if (state.run.hlsAlignmentCleanup) state.run.hlsAlignmentCleanup();
    if (state.run.hlsBufferRecoveryCleanup) state.run.hlsBufferRecoveryCleanup();
    if (state.run.hls) state.run.hls.destroy();
    state.run.source = null;
    state.run.hls = null;
    state.run.hlsUrl = null;
    state.run.pendingHlsUrl = null;
    stopLiveAudioTransport({ resetTime: true });
    const video = $("#liveVideo");
    video.pause();
    video.removeAttribute("src");
    video.load();
  }

  function setRunStatus(kind, text) {
    const wrapper = $(".stage-status");
    wrapper.classList.remove("is-running", "is-done", "is-failed");
    if (kind === "running") wrapper.classList.add("is-running");
    if (kind === "done") wrapper.classList.add("is-done");
    if (kind === "failed") wrapper.classList.add("is-failed");
    $("#runStatus").textContent = text;
  }

  function addEventLog(type, message, error = false) {
    const log = $("#eventLog");
    if ($(".muted", log)) log.replaceChildren();
    const item = document.createElement("li");
    if (error) item.classList.add("error");
    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false, fractionalSecondDigits: 3 });
    const eventType = document.createElement("span");
    eventType.className = "event-type";
    eventType.textContent = type;
    const eventMessage = document.createElement("span");
    eventMessage.className = "event-message";
    eventMessage.textContent = message || "—";
    item.append(time, eventType, eventMessage);
    log.append(item);
    while (log.children.length > 100) log.firstElementChild.remove();
    log.scrollTop = log.scrollHeight;
    state.run.eventCount += 1;
    $("#eventCount").textContent = `${state.run.eventCount} EVENTS`;
  }

  function createMutedEvent(message) {
    const item = document.createElement("li");
    item.className = "muted";
    item.textContent = message;
    return item;
  }

  async function parseResponse(response) {
    const contentType = response.headers.get("content-type") || "";
    let payload = {};
    if (contentType.includes("application/json")) {
      payload = await response.json();
    } else {
      const text = await response.text();
      payload = text ? { message: text } : {};
    }
    if (!response.ok) throw new Error(payload.message || payload.error || `HTTP ${response.status}`);
    return payload;
  }

  function loadImage(url, crossOrigin = null) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      if (crossOrigin) image.crossOrigin = crossOrigin;
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("图像解码失败"));
      image.src = url;
    });
  }

  function toast(message, kind = "") {
    const item = document.createElement("div");
    item.className = `toast ${kind}`.trim();
    item.textContent = message;
    $("#toastRegion").append(item);
    window.setTimeout(() => item.remove(), 4800);
  }

  function firstArray(...values) {
    return values.find(Array.isArray) || [];
  }

  function avatarRecord(payload) {
    return payload?.avatar && typeof payload.avatar === "object" ? payload.avatar : payload || {};
  }

  function firstFinite(...values) {
    for (const value of values) {
      if (value === null || value === undefined || value === "") continue;
      const number = Number(value);
      if (Number.isFinite(number)) return number;
    }
    return null;
  }

  function firstBoolean(...values) {
    for (const value of values) {
      if (typeof value === "boolean") return value;
    }
    return null;
  }

  function finiteCompileShapeMap(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const result = {};
    Object.entries(value).forEach(([shape, milliseconds]) => {
      const number = Number(milliseconds);
      if (shape && Number.isFinite(number) && number >= 0) result[String(shape)] = number;
    });
    return Object.keys(result).length ? result : null;
  }

  function formatCompileShapeMap(value) {
    const mapping = finiteCompileShapeMap(value);
    if (!mapping) return "—";
    return Object.entries(mapping)
      .sort(([left], [right]) => Number(left) - Number(right))
      .map(([shape, milliseconds]) => `T${shape} ${formatMs(milliseconds, 0)}`)
      .join(" · ");
  }

  function firstString(...values) {
    return values.find((value) => typeof value === "string" && value.trim()) || "";
  }

  function parseEpochCandidate(...values) {
    let value = firstFinite(...values);
    if (!Number.isFinite(value)) return null;
    if (value < 100000000000) value *= 1000;
    return value;
  }

  function normalizeResolution(value) {
    if (!value) return "";
    const text = String(value).replaceAll("*", "×").replaceAll("x", "×").replaceAll("X", "×");
    const match = text.match(/(\d+)\s*×\s*(\d+)/);
    if (!match) return text;
    const first = Number(match[1]);
    const second = Number(match[2]);
    if ((first === 720 && second === 416) || (first === 416 && second === 720)) return "416×720";
    if ((first === 416 && second === 256) || (first === 256 && second === 416)) return "256×416";
    return `${first}×${second}`;
  }

  function normalizeStatus(value) {
    if (value === true) return "pass";
    if (value === false) return "fail";
    const status = String(value ?? "").toLowerCase();
    if (["pass", "passed", "good", "ok", "success", "green"].includes(status)) return "pass";
    if (["fail", "failed", "bad", "reject", "red"].includes(status)) return "fail";
    return "pending";
  }

  function formatMs(value, digits = 1) {
    if (!Number.isFinite(Number(value))) return "—";
    return `${Number(value).toFixed(digits)} ms`;
  }

  function formatTime(seconds) {
    if (!Number.isFinite(seconds)) return "--:--";
    const minutes = Math.floor(seconds / 60);
    const remainder = seconds - (minutes * 60);
    return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(2).padStart(5, "0")}`;
  }

  document.addEventListener("DOMContentLoaded", init);
})();
