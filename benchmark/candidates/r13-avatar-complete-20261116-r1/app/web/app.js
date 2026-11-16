// 浏览器端：采集 16k PCM → WebSocket；接收 TTS PCM → 排队播放；渲染状态机与指标。
(() => {
  const $ = (id) => document.getElementById(id);
  const els = {
    start: $('btnStart'), stop: $('btnStop'), reset: $('btnReset'), send: $('btnSend'), textIn: $('textIn'),
    state: $('state'), reason: $('reason'), vadBar: $('vadBar'), vadVal: $('vadVal'),
    audioEot: $('audioEot'), textEot: $('textEot'), fusedEot: $('fusedEot'),
    speechMs: $('speechMs'), silenceMs: $('silenceMs'),
    partial: $('asrPartial'), transcript: $('transcript'), actions: $('actions'), logs: $('logs'),
    metrics: $('metrics'), comps: $('components'), conn: $('conn'),
    spkLock: $('spkLock'),
    avatarStop: $('btnAvatarStop'),
    avatarPoster: $('avatarPoster'), avatarVideo: $('avatarVideo'), avatarStatus: $('avatarStatus'),
    avatarCanvas: $('avatarCanvas'),
    voiceSel: $('voiceSel'), voicePreview: $('btnVoicePreview'), voiceDel: $('btnVoiceDel'),
    voiceName: $('voiceName'), voicePrompt: $('voicePrompt'), voiceFile: $('voiceFile'),
    voiceRec: $('btnVoiceRec'), voiceClone: $('btnVoiceClone'), voiceStatus: $('voiceStatus'),
  };

  let ws, audioCtx, micStream, workletNode, srcNode;
  let serviceBusy = false;
  let ttsRate = 24000, frameSamples = 1280;
  let lastUserEl = null, lastBotEl = null;   // 翻译字幕挂到最近一条消息下面
  let injecting = false;                     // 示例语音注入中：屏蔽真实麦克风帧
  let playHead = 0, activeSources = new Set(), playbackDoneTimer = null;
  let pcmGeneration = 0, pcmBlocked = false;
  let audioStopSeq = 0, audioMuteUnknown = false, avatarTurnSeq = 0;
  let curAssistantEl = null;
  let avatarHls = null, avatarRunId = null;
  let avatarPlayerGeneration = 0, avatarStartTimer = null, avatarStallTimer = null;
  let avatarDecodeGeneration = 0;
  let avatarVideoHandlers = null, reconnectTimer = null, reconnectDelayMs = 1000;
  let avatarSyncPending = false, avatarSkipSamples = 0;
  // Push transport: JPEG frames arrive over the WebSocket and are drawn on a
  // canvas at (audio clock - epoch) == frame pts.  No HLS, no player buffer.
  let avatarTransport = null, avatarFrames = [], avatarFrameEpoch = null, avatarRaf = null;
  let avatarAudioEndAt = null, avatarClockFloorPts = null;
  let avatarFramesEnded = false, avatarDrawnIndex = -1, avatarMaxLagMs = 0, avatarLagLogged = 0;
  // Persistent run: one pts timeline across turns.  Each turn's audio starts
  // at pts_offset; until its first PCM lands we hold the picture.  Before any
  // turn, pre-roll (idle) frames play against a wall clock.
  let avatarPersistent = false, avatarPendingOffset = 0, avatarLeadSec = 0.08, avatarAwaitingEpoch = false;
  // latest = idle/preroll played at 20fps against a wall clock (not snapped
  // to the newest JPEG); sync = locked to WebAudio; hold = freeze one frame.
  let avatarDisplay = 'latest';
  let avatarIdleWall = null, avatarIdlePts = 0;
  let avatarSkipUntilPts = 0, avatarHoldForIdle = false;
  let avatarLipUntilPts = 0, avatarListenWall = null;
  let avatarSilenceFromPts = 0;
  let avatarSpeechEndPts = 0;
  let avatarSpokenOnce = false;
  let avatarUserTalking = false;
  let avatarIdleRing = [];
  let avatarBlinkUntil = 0;
  let avatarNextBlinkAt = 0;
  let avatarPcmHold = [];
  let lipsFirstLookaheadSec = 0, lipsCleanTurns = 0;
  let avatarTurnMaxLagMs = 0;
  let avatarLipWaitSinceMs = 0, avatarLipWaitSeq = 0, avatarLipWaitPending = false;
  let lipsWaitTimer = null;
  let currentVoice = 'demo_spk';
  let recordedBlob = null;
  let recTimer = null;
  const AVATAR_START_LEAD_SEC = 0.35;
  const PCM_START_MIN_SEC = 0.16;
  const IDLE_FPS = 20;
  const REMOTE_TUNNEL = /\.(trycloudflare\.com|lhr\.life)$/i.test(location.hostname);
  // The GPU emits up to 0.8 s of idle frames in bursts. Keep one full burst
  // of real same-run motion queued before the first visible listening frame.
  const LISTEN_FPS = 20;
  const LISTEN_PRIME_FRAMES = REMOTE_TUNNEL ? 24 : 16;
  const LISTEN_TARGET_BUF = REMOTE_TUNNEL ? 32 : 24;
  const LISTEN_MIN_START = REMOTE_TUNNEL ? 8 : 3;
  const LISTEN_MAX_BUF = REMOTE_TUNNEL ? 48 : 36;
  let avatarListenUnderrun = true;
  const SKIP_FIRST_INDEX = 8; // only persistent idle streams skip their muted warm-up frames
  // The public relay delivers JPEG stages in bursts. Buffer about 1.5 stages
  // there before releasing WebAudio. On LAN, 16 frames (0.80s) already cover
  // the next chunk: measured gaps after that point are about 0.2s, and a
  // steady chunk is about 0.33s. Waiting out 0.95s only holds a ready start.
  // 下面这几条可以被 hello 里的 client 覆盖（服务端 .env 的 LIPS_*）。
  let LIPS_LOOKAHEAD_SEC = REMOTE_TUNNEL ? 1.25 : 0.80;
  // 本轮第一次开声不必先垫满整个 lookahead：LiveAct 出块略慢于实时，
  // 等满缓冲等于白等 0.4-0.6s。播放中一旦看到视频落后就立刻退回满值，
  // 连续两轮跑顺再按 0.15s 往回缩。
  const LIPS_FIRST_RATIO = 0.6;
  let LIPS_FIRST_LOOKAHEAD_SEC = LIPS_LOOKAHEAD_SEC * LIPS_FIRST_RATIO;
  let LIPS_LOOKAHEAD_STALL_MS = 250;
  let LIPS_LOOKAHEAD_CLEAN_MS = 120;
  let LIPS_LOOKAHEAD_DECAY_SEC = 0.15;
  lipsFirstLookaheadSec = LIPS_FIRST_LOOKAHEAD_SEC;
  const LIPS_WAIT_TIMEOUT_MS = REMOTE_TUNNEL ? 3500 : 2800;
  const IDLE_RING_MAX = 32;
  // 根地址默认进入中文版；?lang=hi 进入印地语版。
  // 服务端仍按 ?lang= 选择 ASR/TTS/人设，同一进程、同一数字人。
  const LANG = (new URLSearchParams(location.search).get('lang') || 'zh').trim().toLowerCase();
  const withLang = (url) => (LANG ? url + (url.includes('?') ? '&' : '?') + 'lang=' + encodeURIComponent(LANG) : url);
  const FRAME_MAGIC = 0x41564631;        // "AVF1"
  const FRAME_HEADER_BYTES = 20;
  const FRAME_END_INDEX = 0xFFFFFFFF;

  const log = (msg, cls = '') => {
    const d = document.createElement('div');
    d.className = 'line ' + cls;
    d.textContent = `${new Date().toLocaleTimeString()}  ${msg}`;
    els.logs.prepend(d);
    while (els.logs.children.length > 200) els.logs.lastChild.remove();
  };
  const addAction = (name) => {
    const d = document.createElement('span');
    d.className = 'chip ' + name.toLowerCase();
    d.textContent = name;
    els.actions.prepend(d);
    while (els.actions.children.length > 24) els.actions.lastChild.remove();
  };
  const METRIC_LABELS = {
    speech_end_to_commit_ms: '说完 → COMMIT',
    commit_to_asr_final_ms: 'COMMIT → ASR 定稿',
    commit_to_llm_first_ms: 'COMMIT → LLM 首字',
    commit_to_first_audio_ms: 'COMMIT → TTS 首包',
    speech_end_to_first_audio_ms: '说完 → TTS 首包',
    ttff_ms: '视频流启动 → 首帧（启动时记录）',
    first_frame_ms: '说完 → 首帧',
    first_latent_ms: '启动首块 1-latent（含解码与输出）',
    first_chunk_ms: '说完 → 口型块',
    client_play_wait_ms: '口型块 → 本地出声（浏览器）',
    speech_end_to_lip_play_ms: '说完 → 真正出声（含浏览器缓冲）',
    commit_to_first_chunk_ms: 'COMMIT → 口型块',
    liveact_ms: 'LiveAct（TTS首包 → 口型）',
    speculative_hit: '投机命中',
    audio_source: '音频来源',
    spec_start_to_llm_first_ms: '投机启动 → LLM 首字',
    spec_llm_first_to_sent_ms: '投机 LLM → 可合成',
    spec_sent_to_pcm_ms: '投机可合成 → PCM',
    speech_end_to_spec_start_ms: '说完 → 投机启动',
  };
  const METRIC_HINTS = {
    ttff_ms: '只在视频流启动时测量；连续对话复用同一视频流时，此值是历史启动记录，不是本轮等待时间。',
    first_latent_ms: '只在视频流启动时测量首块。包含模型生成、解码、画面处理及输出等待；连续对话沿用启动记录，不是本轮新测，也不是纯模型计算时间。',
  };
  const fmtP = (p) => (p == null ? '—' : p.toFixed(2));

  // ---------------------------------------------------------------- playback
  function ensureCtx() {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') audioCtx.resume();
  }
  function lipsFrameReady(pts, lookahead = LIPS_LOOKAHEAD_SEC) {
    if (!avatarFrames.length) return false;
    let hasStart = false;
    let coveredUntil = pts;
    for (let i = 0; i < avatarFrames.length; i++) {
      const p = avatarFrames[i].pts;
      const end = p + 1 / IDLE_FPS;
      if (end <= pts + 1e-6) continue;
      if (!hasStart) {
        if (p > pts + 0.06) return false;
        hasStart = true;
      } else if (p > coveredUntil + 0.01) break;
      coveredUntil = Math.max(coveredUntil, end);
      if (coveredUntil + 1e-6 >= pts + lookahead) return true;
    }
    // LiveAct 一块约 0.4s、出块常要 0.6–0.8s。只等首块再开声，播完就会定格。
    return false;
  }

  function avatarClockPts() {
    if (!audioCtx || avatarFrameEpoch == null) return null;
    // During a PCM underrun the picture must stop at the last scheduled
    // sample, before tick can discard any frames belonging to the next PCM.
    const end = !pcmBlocked && avatarAudioEndAt != null
      ? Math.min(audioCtx.currentTime, avatarAudioEndAt) : audioCtx.currentTime;
    return Math.max(avatarClockFloorPts == null ? -Infinity : avatarClockFloorPts,
      end - avatarFrameEpoch);
  }

  function pcmHoldSec() {
    let sec = 0;
    for (let i = 0; i < avatarPcmHold.length; i++) {
      const b = avatarPcmHold[i][0];
      const r = avatarPcmHold[i][1] || 24000;
      sec += (b.byteLength / 2) / r;
    }
    return sec;
  }

  // 服务端 .env 的 LIPS_* 通过 hello 下发；0/缺省 = 用上面的按隧道自动值。
  function applyClientTuning(c) {
    const pos = (v, lo, hi) => (typeof v === 'number' && v > lo && v <= hi ? v : null);
    const full = pos(c.lips_lookahead_sec, 0.05, 5);
    if (full) LIPS_LOOKAHEAD_SEC = full;
    LIPS_FIRST_LOOKAHEAD_SEC = pos(c.lips_first_lookahead_sec, 0.05, LIPS_LOOKAHEAD_SEC)
      || LIPS_LOOKAHEAD_SEC * LIPS_FIRST_RATIO;
    LIPS_LOOKAHEAD_STALL_MS = pos(c.lips_lookahead_stall_ms, 0, 5000) || LIPS_LOOKAHEAD_STALL_MS;
    LIPS_LOOKAHEAD_CLEAN_MS = pos(c.lips_lookahead_clean_ms, 0, 5000) || LIPS_LOOKAHEAD_CLEAN_MS;
    LIPS_LOOKAHEAD_DECAY_SEC = pos(c.lips_lookahead_decay_sec, 0, 5) || LIPS_LOOKAHEAD_DECAY_SEC;
    lipsFirstLookaheadSec = LIPS_FIRST_LOOKAHEAD_SEC;
  }

  function resetAudioGate() {
    pcmBlocked = false;
    audioStopSeq = 0;
    audioMuteUnknown = false;
    avatarTurnSeq = 0;
    avatarPcmHold = [];
    avatarLipWaitSinceMs = 0;
    avatarLipWaitPending = false;
    avatarAwaitingEpoch = false;
    avatarAudioEndAt = null;
    avatarClockFloorPts = null;
    if (lipsWaitTimer) { clearTimeout(lipsWaitTimer); lipsWaitTimer = null; }
  }

  function flushHeldPcm(forceAudioOnly = false) {
    if (!avatarPcmHold.length || pcmBlocked) return;
    if (avatarTransport === 'push' && avatarRunId) {
      if (!avatarAwaitingEpoch && !forceAudioOnly) return;
      if (!forceAudioOnly) {
        const heldSec = pcmHoldSec();
        if (!botDonePending && heldSec + 1e-6 < PCM_START_MIN_SEC) return;
        // A completed short reply needs only its actual audio duration. Every
        // path, including frame callbacks and the timeout, uses this same gate.
        const lookahead = botDonePending
          ? Math.min(lipsFirstLookaheadSec, heldSec) : lipsFirstLookaheadSec;
        if (!lipsFrameReady(avatarPendingOffset, lookahead)) return;
      }
    }
    const held = avatarPcmHold;
    avatarPcmHold = [];
    if (forceAudioOnly) {
      avatarAwaitingEpoch = false;
      avatarDisplay = 'listen';
    }
    if (lipsWaitTimer) { clearTimeout(lipsWaitTimer); lipsWaitTimer = null; }
    for (let i = 0; i < held.length; i++) schedulePCM(held[i][0], held[i][1]);
    if (botDonePending) schedulePlaybackDone();
  }

  function playPCM(buf, sr, force) {
    if (!force && pcmBlocked) return;
    ensureCtx();
    const rate = sr || ttsRate || 24000;
    if (buf.byteLength < 2) return;

    // Hold until the mouth frame at this turn's pts is decoded *and* CosyVoice
    // has sent more than the typical 40 ms first packet.  Starting on that
    // packet leaves a hole before the next 400 ms chunk — audible stutter.
    if (avatarTransport === 'push' && avatarRunId && avatarAwaitingEpoch) {
      avatarPcmHold.push([buf instanceof ArrayBuffer ? buf.slice(0) : buf, rate]);
      flushHeldPcm();
      if (avatarPcmHold.length && !lipsWaitTimer) {
        const gen = pcmGeneration;
        lipsWaitTimer = setTimeout(() => {
          if (gen !== pcmGeneration) return;
          lipsWaitTimer = null;
          flushHeldPcm();
          if (avatarPcmHold.length) {
            log('mouth frames timed out; falling back to audio-only playback', 'warn');
            els.avatarStatus.textContent = '画面暂未恢复，声音继续播放';
            flushHeldPcm(true);
          }
        }, LIPS_WAIT_TIMEOUT_MS);
      }
      return;
    }
    schedulePCM(buf, rate);
  }

  function schedulePCM(buf, sr) {
    const gen = pcmGeneration;
    const rate = sr || ttsRate || 24000;
    let i16 = new Int16Array(buf.byteLength >= 2 ? buf : new ArrayBuffer(0));
    if (i16.length === 0) return;

    // The HLS player may already be part-way into the first segment when the
    // first separately transported PCM packet reaches the browser.  Align to
    // the media element's *actual* clock here; waiting for `playing` alone is
    // insufficient because network delivery and WebAudio scheduling happen
    // afterwards.  Consume the skipped interval across as many PCM packets as
    // necessary so a late HLS live-edge start remains lip-synchronised.
    if (avatarSyncPending && avatarRunId) {
      const schedulingLead = 0.02;
      avatarSkipSamples = Math.max(
        0,
        Math.round((els.avatarVideo.currentTime + schedulingLead) * rate),
      );
      avatarSyncPending = false;
      log(`avatar A/V clock calibrated: skip ${Math.round(avatarSkipSamples / rate * 1000)}ms audio`, 'dim');
    }
    if (avatarSkipSamples > 0 && avatarRunId) {
      const skipped = Math.min(avatarSkipSamples, i16.length);
      avatarSkipSamples -= skipped;
      i16 = i16.subarray(skipped);
      if (i16.length === 0) return;
    }

    // 显式重采样到 AudioContext 原生采样率，避免部分浏览器对非原生 sampleRate 的 createBuffer 处理异常
    const outRate = audioCtx.sampleRate;
    const ratio = rate / outRate;
    const outLen = Math.max(1, Math.floor(i16.length / ratio));
    const f32 = new Float32Array(outLen);
    let sumSq = 0;
    for (let i = 0; i < outLen; i++) {
      const x = i * ratio;
      const j = Math.min(i16.length - 1, Math.floor(x));
      const frac = x - j;
      const a = i16[j] / 32768;
      const b = i16[Math.min(j + 1, i16.length - 1)] / 32768;
      const s = a + (b - a) * frac;
      f32[i] = s;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / outLen);
    if (rms > 0.6) log(`pcm rms=${rms.toFixed(3)} (可能异常)`, 'warn');

    const ab = audioCtx.createBuffer(1, f32.length, outRate);
    ab.getChannelData(0).set(f32);
    const src = audioCtx.createBufferSource();
    src.buffer = ab;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    const pushClock = avatarTransport === 'push' && avatarRunId;
    const previousHead = playHead;
    // Already queued audio can be extended continuously, even when less than
    // 20 ms remains. Only an actual underrun needs a fresh scheduling lead.
    if (pushClock ? playHead <= now : playHead < now + 0.02) playHead = now + 0.02;
    if (pushClock && !avatarAwaitingEpoch && avatarFrameEpoch != null
        && previousHead > 0 && playHead > previousHead) {
      avatarClockFloorPts = previousHead - avatarFrameEpoch;
      avatarFrameEpoch += playHead - previousHead;
    }
    let startedFromHold = false;
    if (avatarTransport === 'push' && avatarRunId && avatarAwaitingEpoch) {
      startedFromHold = true;
      const lead = avatarLeadSec;
      if (playHead < now + lead) playHead = now + lead;
      // media_pts = currentTime - epoch; at playHead this equals pts_offset.
      avatarFrameEpoch = playHead - avatarPendingOffset;
      avatarClockFloorPts = null;
      avatarAwaitingEpoch = false;
      avatarDisplay = 'sync';
      avatarHoldForIdle = false;
      log(`avatar push clock: offset ${Math.round(avatarPendingOffset * 1000)}ms lead ${Math.round(lead * 1000)}ms frames ${avatarFrames.length}`, 'dim');
    } else if (avatarTransport === 'push' && avatarRunId && !avatarPersistent && avatarFrameEpoch === null) {
      if (playHead < now + AVATAR_START_LEAD_SEC) playHead = now + AVATAR_START_LEAD_SEC;
      avatarFrameEpoch = playHead;
      avatarClockFloorPts = null;
      avatarDisplay = 'sync';
      log(`avatar push clock: epoch set, ${avatarFrames.length} frames buffered`, 'dim');
    }
    src._startAt = playHead;
    src.start(playHead);
    if (startedFromHold && avatarLipWaitPending) {
      // 服务器只量到「口型块就绪」，这里补上「本地缓冲等待」，两段才是
      // 用户听到/看到的总延时。
      const waitMs = Math.round(performance.now() - avatarLipWaitSinceMs);
      wsSend({
        type: 'client_timing', turn_seq: avatarLipWaitSeq, lip_wait_ms: waitMs,
        lookahead_ms: Math.round(lipsFirstLookaheadSec * 1000),
      });
      log(`lip wait ${waitMs}ms after avatar_audio_start (lookahead ${Math.round(lipsFirstLookaheadSec * 1000)}ms)`, 'dim');
      avatarLipWaitPending = false;
    }
    playHead += ab.duration;
    if (pushClock && avatarFrameEpoch != null) avatarAudioEndAt = playHead;
    activeSources.add(src);
    // Later TTS packets must not play against idle/latest after a false drain.
    if (avatarTransport === 'push' && avatarRunId && avatarPersistent
        && avatarFrameEpoch != null && avatarDisplay !== 'sync' && !pcmBlocked) {
      avatarDisplay = 'sync';
      avatarSilenceFromPts = 0;
    }
    src.onended = () => {
      if (gen !== pcmGeneration) return;
      activeSources.delete(src);
      schedulePlaybackDone();
    };
    if (botDonePending) schedulePlaybackDone();
  }

  function b64ToBuf(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    // 保证 Int16 对齐：偶数字节
    const n = u8.byteLength - (u8.byteLength % 2);
    return u8.buffer.slice(u8.byteOffset, u8.byteOffset + n);
  }
  function queuedAudioSec() {
    const hold = pcmHoldSec();
    const scheduled = (audioCtx && playHead > 0)
      ? Math.max(0, playHead - audioCtx.currentTime) : 0;
    return hold + scheduled;
  }
  function schedulePlaybackDone() {
    if (playbackDoneTimer) clearTimeout(playbackDoneTimer);
    if (!botDonePending) return;
    // PCM is often held until the mouth frame is decoded.  Do not give up —
    // retry until the queue is actually on the AudioContext clock.
    if (pcmBlocked || avatarPcmHold.length || avatarAwaitingEpoch) {
      playbackDoneTimer = setTimeout(() => schedulePlaybackDone(), 80);
      return;
    }
    const remain = queuedAudioSec();
    if (remain > 0.04 || activeSources.size > 0) {
      playbackDoneTimer = setTimeout(() => schedulePlaybackDone(), remain * 1000 + 40);
      return;
    }
    if (avatarPersistent) {
      avatarAwaitingEpoch = false;
      continueAfterSpeech();
    } else {
      // A per-turn LiveAct run ends with the answer.  Keep animating from the
      // small opening-frame ring instead of freezing on its final JPEG.
      playListenLoop();
    }
    botDonePending = false;
    wsSend({ type: 'playback_done' });
    log('playback done → server', 'dim');
  }
  let botDonePending = false;
  function hardStopAudio(stopSeq) {
    pcmBlocked = true;
    avatarAwaitingEpoch = false;
    avatarPcmHold = [];
    if (stopSeq != null) {
      audioMuteUnknown = false;
      audioStopSeq = Math.max(audioStopSeq, stopSeq);
    } else {
      audioMuteUnknown = true;
      audioStopSeq = Math.max(audioStopSeq, avatarTurnSeq);
    }
    flushPlayback();
  }

  function flushPlayback() {
    pcmGeneration += 1;
    botDonePending = false;
    if (lipsWaitTimer) { clearTimeout(lipsWaitTimer); lipsWaitTimer = null; }
    if (playbackDoneTimer) { clearTimeout(playbackDoneTimer); playbackDoneTimer = null; }
    for (const s of activeSources) { try { s.stop(); } catch (e) {} }
    activeSources.clear();
    playHead = 0;
    avatarSyncPending = false;
    avatarSkipSamples = 0;
    avatarPcmHold = [];
    avatarLipWaitSinceMs = 0;
    avatarLipWaitPending = false;
    avatarAwaitingEpoch = false;
    avatarAudioEndAt = null;
    avatarClockFloorPts = null;
  }

  function stopAvatarPlayer(clearPoster = false) {
    avatarPlayerGeneration += 1;
    avatarDecodeGeneration += 1;
    if (avatarStartTimer) { clearTimeout(avatarStartTimer); avatarStartTimer = null; }
    if (avatarStallTimer) { clearInterval(avatarStallTimer); avatarStallTimer = null; }
    if (avatarVideoHandlers) {
      for (const [name, handler] of Object.entries(avatarVideoHandlers)) {
        els.avatarVideo.removeEventListener(name, handler);
      }
      avatarVideoHandlers = null;
    }
    if (avatarHls) { avatarHls.destroy(); avatarHls = null; }
    els.avatarVideo.pause(); els.avatarVideo.removeAttribute('src'); els.avatarVideo.load();
    if (clearPoster) els.avatarPoster.removeAttribute('src');
    if (avatarRaf) { cancelAnimationFrame(avatarRaf); avatarRaf = null; }
    for (const f of avatarFrames) { try { f.bitmap.close(); } catch (e) {} }
    avatarFrames = []; avatarFrameEpoch = null; avatarFramesEnded = false; avatarDrawnIndex = -1;
    avatarAudioEndAt = null; avatarClockFloorPts = null;
    avatarTransport = null;
    avatarPersistent = false; avatarAwaitingEpoch = false; avatarPendingOffset = 0;
    avatarDisplay = 'latest';
    avatarIdleWall = null; avatarIdlePts = 0;
    avatarSkipUntilPts = 0; avatarHoldForIdle = false;
    avatarLipUntilPts = 0; avatarListenWall = null;
    avatarSilenceFromPts = 0;
    avatarSpeechEndPts = 0;
    avatarSpokenOnce = false;
    avatarUserTalking = false;
    clearIdleRing();
    els.avatarCanvas.style.display = 'none';
    avatarRunId = null;
  }

  function isLiveIdlePts(pts) {
    if (avatarSkipUntilPts > 0 && pts + 1e-3 < avatarSkipUntilPts) return false;
    if (avatarAwaitingEpoch && pts + 1e-3 >= avatarPendingOffset) return false;
    if (avatarDisplay === 'sync' && pts + 1e-3 >= avatarPendingOffset) return false;
    if (avatarLipUntilPts > 0 && pts + 1e-3 < avatarLipUntilPts) return false;
    return true;
  }

  function liveIdleFrame() {
    for (let i = 0; i < avatarFrames.length; i++) {
      if (isLiveIdlePts(avatarFrames[i].pts)) return avatarFrames[i];
    }
    return null;
  }

  function clearIdleRing() {
    for (let i = 0; i < avatarIdleRing.length; i++) {
      try { avatarIdleRing[i].bitmap.close(); } catch (e) {}
    }
    avatarIdleRing = [];
  }

  function dropSpeechFrames() {
    if (avatarPendingOffset <= 0) return;
    const cut = avatarLipUntilPts > avatarPendingOffset ? avatarLipUntilPts : avatarPendingOffset;
    const keep = [];
    for (let i = 0; i < avatarFrames.length; i++) {
      const f = avatarFrames[i];
      // 只丢掉这一轮口型，口型之后的待机帧留下。
      if (f.pts + 1e-3 >= avatarPendingOffset && f.pts + 1e-3 < cut) {
        try { if (f.bitmap) f.bitmap.close(); } catch (e) {}
      } else keep.push(f);
    }
    avatarFrames = keep;
  }

  function rememberIdleFrame(f) {
    if (!f || !f.bitmap || !isLiveIdlePts(f.pts)) return false;
    // Refresh from genuine listening frames on every turn. isLiveIdlePts
    // excludes the speech tail, so no old mouth frame can enter this bridge.
    avatarIdleRing.push({ bitmap: f.bitmap, w: f.w, h: f.h });
    f.bitmap = null;
    while (avatarIdleRing.length > IDLE_RING_MAX) {
      const old = avatarIdleRing.shift();
      try { old.bitmap.close(); } catch (e) {}
    }
    return true;
  }

  function dropNonIdleFrames() {
    const keep = [];
    for (let i = 0; i < avatarFrames.length; i++) {
      const f = avatarFrames[i];
      if (isLiveIdlePts(f.pts)) keep.push(f);
      else { try { if (f.bitmap) f.bitmap.close(); } catch (e) {} }
    }
    avatarFrames = keep;
  }

  function avatarAudioPending() {
    return avatarAwaitingEpoch || avatarPcmHold.length > 0 || activeSources.size > 0
      || (avatarTransport === 'push' && avatarFrameEpoch != null
        && avatarDisplay === 'sync' && !botDonePending);
  }

  function playListenLoop() {
    if (!pcmBlocked && avatarAudioPending()) return;
    avatarSpokenOnce = true;
    avatarUserTalking = false;
    dropSpeechFrames();
    avatarSilenceFromPts = 0;
    avatarAwaitingEpoch = false;
    avatarFrameEpoch = null;
    avatarHoldForIdle = false;
    avatarListenWall = performance.now() / 1000;
    // 已经在待机匀速播就不要重置时钟，否则每次 status 都会顿一下。
    if (avatarDisplay !== 'listen' || avatarIdleWall == null) {
      avatarIdleWall = performance.now() / 1000;
      avatarIdlePts = 0;
    }
    avatarDisplay = 'listen';
    els.avatarStatus.textContent = '数字人待机中';
  }

  function continueAfterSpeech() {
    if (audioCtx && avatarFrameEpoch != null) {
      avatarLipUntilPts = Math.max(
        avatarLipUntilPts,
        avatarClockPts(),
      );
    }
    playListenLoop();
  }

  function showIdleMotion() {
    if (!pcmBlocked && avatarAudioPending()) return;
    if (els.avatarCanvas.style.display === 'block') {
      els.avatarPoster.style.display = 'none';
    }
    if (avatarUserTalking) {
      listenHold();
      return;
    }
    if (avatarDisplay === 'sync' && avatarFrameEpoch !== null && audioCtx) {
      const nowPts = avatarClockPts();
      const cut = avatarSilenceFromPts > 0 ? avatarSilenceFromPts : nowPts;
      avatarLipUntilPts = Math.max(avatarLipUntilPts, cut);
      avatarFrameEpoch = null;
      avatarSilenceFromPts = 0;
      dropNonIdleFrames();
    }
    playListenLoop();
  }

  function freezeAvatarPicture() {
    avatarDisplay = 'hold';
    avatarFrameEpoch = null;
    avatarAwaitingEpoch = false;
  }

  function listenHold() {
    // 用户说话时继续播倾听帧，不要定格成一张静帧。
    avatarUserTalking = true;
    // Speech detection precedes a confirmed barge-in. Keep the current audio
    // clock/gate until INTERRUPT actually stops it, including a PCM underrun.
    if (!pcmBlocked && avatarAudioPending()) return;
    avatarSilenceFromPts = 0;
    avatarAwaitingEpoch = false;
    avatarHoldForIdle = false;
    avatarFrameEpoch = null;
    dropSpeechFrames();
    if (avatarDisplay !== 'listen' || avatarIdleWall == null) {
      avatarIdleWall = performance.now() / 1000;
      avatarIdlePts = 0;
    }
    avatarDisplay = 'listen';
    els.avatarStatus.textContent = '数字人倾听中';
  }

  function parkOnIdle(fields) {
    hardStopAudio(fields && fields.turn_seq != null ? fields.turn_seq : undefined);
    if (fields && fields.idle_from_ms != null && fields.idle_from_ms > 0) {
      avatarSilenceFromPts = fields.idle_from_ms / 1000;
    } else if (avatarSilenceFromPts <= 0 && audioCtx && avatarFrameEpoch != null) {
      avatarSilenceFromPts = avatarClockPts() + 0.80;
    }
    const silenceFrom = avatarSilenceFromPts;
    const t = (audioCtx && avatarFrameEpoch != null)
      ? avatarClockPts()
      : Infinity;
    // Keep the existing epoch so the in-flight chunk can finish.  Do not clip
    // WebAudio; sound is already stopped.  After silenceFrom, listen / ring.
    if (avatarDisplay === 'sync' && avatarFrameEpoch != null && silenceFrom > 0 && t < silenceFrom) {
      els.avatarStatus.textContent = '数字人倾听中';
      return;
    }
    if (silenceFrom > 0) {
      avatarLipUntilPts = Math.max(avatarLipUntilPts, silenceFrom);
    }
    avatarSilenceFromPts = 0;
    if (avatarUserTalking) listenHold();
    else playListenLoop();
    els.avatarStatus.textContent = avatarUserTalking ? '数字人倾听中' : '数字人待机中';
  }

  function maybeResumeIdleAfterSkip() {
    if (avatarDisplay === 'sync') return;
    if (avatarDisplay === 'hold' && avatarUserTalking) return;
    if (avatarDisplay === 'listen') return;
    const live = liveIdleFrame();
    if (!live) return;
    avatarHoldForIdle = false;
    if (avatarDisplay === 'latest' && avatarIdleWall != null && isLiveIdlePts(avatarIdlePts)) return;
    avatarDisplay = 'latest';
    avatarIdlePts = live.pts;
    avatarIdleWall = performance.now() / 1000;
    els.avatarStatus.textContent = '数字人待机中';
  }

  // ------------------------------------------------------- push transport
  function startAvatarPush(runId) {
    avatarTransport = 'push'; avatarRunId = runId;
    avatarFrames = []; avatarFrameEpoch = null; avatarFramesEnded = false; avatarDrawnIndex = -1;
    avatarAudioEndAt = null; avatarClockFloorPts = null;
    avatarMaxLagMs = 0; avatarLagLogged = 0;
    avatarAwaitingEpoch = false;
    avatarDisplay = 'latest';
    avatarIdleWall = null; avatarIdlePts = 0;
    avatarSkipUntilPts = 0; avatarHoldForIdle = false;
    avatarLipUntilPts = 0; avatarListenWall = null;
    avatarSilenceFromPts = 0;
    avatarSpeechEndPts = 0;
    avatarSpokenOnce = false;
    avatarUserTalking = false;
    clearIdleRing();
    els.avatarVideo.style.display = 'none';
    els.avatarCanvas.style.display = 'block';
    els.avatarPoster.style.display = 'none';
    els.avatarPoster.removeAttribute('src');
    const generation = avatarPlayerGeneration;
    const ctx = els.avatarCanvas.getContext('2d');
    const drawBitmap = (bitmap, w, h, key) => {
      if (!bitmap || key === avatarDrawnIndex) return false;
      els.avatarCanvas.style.display = 'block';
      if (els.avatarCanvas.width !== w || els.avatarCanvas.height !== h) {
        els.avatarCanvas.width = w; els.avatarCanvas.height = h;
      }
      ctx.drawImage(bitmap, 0, 0);
      avatarDrawnIndex = key;
      if (els.avatarPoster.style.display !== 'none') {
        els.avatarPoster.style.display = 'none';
        if (avatarDisplay === 'sync') els.avatarStatus.textContent = '音画同步播放中（推流）';
      }
      return true;
    };
    const listenFrameDur = (available) => {
      // Preserve forward-only motion. Thin buffers slow down gently instead
      // of running dry and jumping backwards to a previously displayed frame.
      const n = available;
      if (n <= 12) return 1 / (LISTEN_FPS * 0.75);
      const k = Math.max(-1, Math.min(1, (n - LISTEN_TARGET_BUF) / LISTEN_TARGET_BUF));
      return 1 / (LISTEN_FPS * (1 + 0.08 * k));
    };
    const dropListenHead = () => {
      const old = avatarFrames.shift();
      if (!rememberIdleFrame(old)) {
        try { if (old && old.bitmap) old.bitmap.close(); } catch (e) {}
      }
    };
    const drawListenLive = (idleOnly = false) => {
      const now = performance.now() / 1000;
      if (idleOnly && !avatarAwaitingEpoch && avatarDisplay === 'listen') {
        // A prior turn can leave one lip-tail frame at the queue head. With
        // forward-only listening that frame otherwise blocks every new idle
        // frame behind it for the whole time the user is talking.
        while (avatarFrames.length && !isLiveIdlePts(avatarFrames[0].pts)) {
          const stale = avatarFrames.shift();
          try { if (stale.bitmap) stale.bitmap.close(); } catch (e) {}
        }
      }
      // During the speech gate, keep consuming only the real listening prefix.
      // Speech frames may already be queued, but must remain untouched until
      // their PCM is scheduled against the same epoch.
      let available = avatarFrames.length;
      if (idleOnly) {
        available = 0;
        while (available < avatarFrames.length && isLiveIdlePts(avatarFrames[available].pts)) available++;
      }
      if (!available) {
        avatarListenUnderrun = true;
        avatarIdleWall = now;
        return avatarDrawnIndex >= 0;
      }
      if (!avatarAwaitingEpoch && avatarDisplay === 'listen'
          && avatarDrawnIndex < 0 && available < LISTEN_PRIME_FRAMES) {
        avatarIdleWall = now;
        return false;
      }
      const frame = avatarFrames[0];
      if (frame && frame.bitmap) drawBitmap(frame.bitmap, frame.w, frame.h, frame.index);
      if (available <= 1) {
        // A short hold is less conspicuous than replaying older poses and
        // jumping forward again when the next generated frame arrives.
        avatarListenUnderrun = true;
        avatarIdleWall = now;
        return true;
      }
      if (avatarListenUnderrun) {
        if (available < Math.min(LISTEN_MIN_START, idleOnly ? 2 : LISTEN_MIN_START)) {
          avatarIdleWall = now; return true;
        }
        avatarListenUnderrun = false;
        avatarIdleWall = now;
      }
      if (avatarIdleWall == null) avatarIdleWall = now;
      const dur = listenFrameDur(available);
      if (now - avatarIdleWall < dur) return true;
      // A timer stall must not turn into a visible multi-pose jump.
      let steps = Math.floor((now - avatarIdleWall) / dur);
      steps = Math.max(1, Math.min(steps, 1, available - 1));
      for (let i = 0; i < steps; i++) dropListenHead();
      avatarIdleWall += steps * dur;
      if (now - avatarIdleWall > dur) avatarIdleWall = now;
      // GPU ahead by more than ~1.8 s: skip old idle frames to bound the lag.
      while (!idleOnly && avatarFrames.length > LISTEN_MAX_BUF) dropListenHead();
      const next = avatarFrames[0];
      if (next && next.bitmap) drawBitmap(next.bitmap, next.w, next.h, next.index);
      return true;
    };
    const drawIdleRing = () => {
      // Replaying a recent ring reverses the avatar's pose, then snaps back
      // to the live stream. Keep the last real pose through a delivery gap.
      return drawListenLive(true);
    };
    const tick = () => {
      if (generation !== avatarPlayerGeneration || avatarTransport !== 'push') return;
      avatarRaf = requestAnimationFrame(tick);
      if (!avatarFrames.length && !avatarIdleRing.length) return;
      if (avatarDisplay === 'hold' && avatarDrawnIndex >= 0) return;
      if (avatarAwaitingEpoch) {
        // The gate still needs the speech-start frames. Neither the listen
        // fallback nor the idle wall clock may consume them while buffering.
        if (avatarFrames.length && isLiveIdlePts(avatarFrames[0].pts)) drawListenLive(true);
        return;
      }
      if (avatarDisplay === 'listen') {
        drawIdleRing();
        return;
      }
      if (avatarDisplay === 'sync' && avatarSilenceFromPts > 0 && audioCtx && avatarFrameEpoch != null) {
        // Leave sync only when the *audio clock* has passed the last speech
        // plus one in-flight chunk.  Do not use last.pts (GPU buffer ahead
        // would look "caught up" while the mouth is still on screen).
        const t = avatarClockPts();
        if (t >= avatarSilenceFromPts) {
          avatarLipUntilPts = Math.max(avatarLipUntilPts, avatarSilenceFromPts);
          avatarSilenceFromPts = 0;
          showIdleMotion();
          els.avatarStatus.textContent = '数字人待机中';
        }
      }
      if (avatarDisplay === 'sync' && avatarFrameEpoch !== null && audioCtx) {
        const t = avatarClockPts();
        if (avatarPersistent && t < avatarPendingOffset - 1e-3) {
          // WebAudio starts after its scheduling lead. Keep listening in
          // motion until that exact audio/viseme epoch; do not show lips early.
          if (avatarFrames.length && isLiveIdlePts(avatarFrames[0].pts)) drawListenLive(true);
          return;
        }
        let i = 0;
        while (i + 1 < avatarFrames.length && avatarFrames[i + 1].pts <= t) i++;
        if (i > 0) {
          for (let k = 0; k < i; k++) {
            if (!rememberIdleFrame(avatarFrames[k])) {
              try { if (avatarFrames[k].bitmap) avatarFrames[k].bitmap.close(); } catch (e) {}
            }
          }
          avatarFrames.splice(0, i);
        }
        const frame = avatarFrames[0];
        if (!frame || !frame.bitmap) return;
        if (frame.pts > t + 1e-3) return;
        drawBitmap(frame.bitmap, frame.w, frame.h, frame.index);
        if (avatarSilenceFromPts > 0) return;
        const last = avatarFrames[avatarFrames.length - 1];
        const lagMs = (t - last.pts) * 1000;
        if (!avatarFramesEnded && lagMs > 80) {
          avatarMaxLagMs = Math.max(avatarMaxLagMs, lagMs);
          avatarTurnMaxLagMs = Math.max(avatarTurnMaxLagMs, lagMs);
          if (lagMs >= LIPS_LOOKAHEAD_STALL_MS && lipsFirstLookaheadSec < LIPS_LOOKAHEAD_SEC) {
            lipsFirstLookaheadSec = LIPS_LOOKAHEAD_SEC;
            lipsCleanTurns = 0;
            log(`lip lookahead -> ${Math.round(LIPS_LOOKAHEAD_SEC * 1000)}ms (video lag ${Math.round(lagMs)}ms)`, 'warn');
          }
          if (lagMs - avatarLagLogged > 200) {
            avatarLagLogged = lagMs;
            els.avatarStatus.textContent = `视频落后音频 ${Math.round(lagMs)}ms（等待下一块）`;
          }
        } else if (avatarLagLogged) {
          avatarLagLogged = 0;
          els.avatarStatus.textContent = '音画同步播放中（推流）';
        }
        return;
      }
      const live = liveIdleFrame();
      if (!live && drawIdleRing()) return;
      if (!live) return;
      if (avatarIdleWall == null) {
        avatarIdlePts = live.pts;
        avatarIdleWall = performance.now() / 1000;
      }
      let t = avatarIdlePts + (performance.now() / 1000 - avatarIdleWall);
      if (avatarFrames.length && !isLiveIdlePts(avatarFrames[0].pts)) dropNonIdleFrames();
      if (!avatarFrames.length) {
        drawIdleRing();
        return;
      }
      const last = avatarFrames[avatarFrames.length - 1];
      if (last && t > last.pts + 1e-3) {
        avatarIdlePts = last.pts;
        avatarIdleWall = performance.now() / 1000;
        // LiveAct emits ~0.4 s chunks.  Pinning the last JPEG in the gap
        // is the "became a photo" hitch.  Loop listen-ring instead.
        if (drawIdleRing()) return;
        t = last.pts;
      }
      if (t < avatarFrames[0].pts) t = avatarFrames[0].pts;
      let i = 0;
      while (i + 1 < avatarFrames.length && avatarFrames[i + 1].pts <= t) i++;
      if (i > 0) {
        for (let k = 0; k < i; k++) {
          if (!rememberIdleFrame(avatarFrames[k])) {
            try { if (avatarFrames[k].bitmap) avatarFrames[k].bitmap.close(); } catch (e) {}
          }
        }
        avatarFrames.splice(0, i);
      }
      const frame = avatarFrames[0];
      if (frame && frame.bitmap) drawBitmap(frame.bitmap, frame.w, frame.h, frame.index);
    };
    avatarRaf = requestAnimationFrame(tick);
  }

  function onFrameRecord(buf) {
    if (avatarTransport !== 'push') return;
    const view = new DataView(buf);
    const index = view.getUint32(4), ptsMs = view.getUint32(8);
    const w = view.getUint16(12), h = view.getUint16(14), len = view.getUint32(16);
    if (index === FRAME_END_INDEX) {
      if (!avatarPersistent) {
        avatarFramesEnded = true;
        log(`avatar push: video ended, max lag ${Math.round(avatarMaxLagMs)}ms`, avatarMaxLagMs > 300 ? 'warn' : 'dim');
      }
      return;
    }
    // A persistent idle stream may discard its muted warm-up.  A per-turn
    // 1→2→4 run must keep frames from index 0: otherwise its audio gate can
    // never find pts=0 and starts against an empty video queue.
    if (avatarPersistent && index < SKIP_FIRST_INDEX) return;
    const generation = avatarDecodeGeneration;
    const blob = new Blob([new Uint8Array(buf, FRAME_HEADER_BYTES, len)], { type: 'image/jpeg' });
    createImageBitmap(blob).then((bitmap) => {
      if (generation !== avatarDecodeGeneration || avatarTransport !== 'push') { bitmap.close(); return; }
      const pts = ptsMs / 1000;
      if (avatarSkipUntilPts > 0 && pts + 1e-3 < avatarSkipUntilPts) { bitmap.close(); return; }
      if (!avatarAwaitingEpoch && avatarSkipUntilPts <= 0 && avatarHoldForIdle) { bitmap.close(); return; }
      const frame = { index, pts, w, h, bitmap };
      // Chunks arrive in order; keep sorted anyway in case a decode finishes late.
      let i = avatarFrames.length;
      while (i > 0 && avatarFrames[i - 1].index > index) i--;
      avatarFrames.splice(i, 0, frame);
      // Per-turn runs do not have an infinite idle tail.  Decode a second copy
      // of their gentle opening frames for the listening loop used after the
      // answer and while the next question is being asked.
      if (!avatarPersistent && index < SKIP_FIRST_INDEX) {
        createImageBitmap(blob).then((idleBitmap) => {
          if (generation !== avatarDecodeGeneration || avatarTransport !== 'push') {
            idleBitmap.close(); return;
          }
          avatarIdleRing.push({ index, bitmap: idleBitmap, w, h });
          avatarIdleRing.sort((a, b) => a.index - b.index);
          while (avatarIdleRing.length > SKIP_FIRST_INDEX) {
            const old = avatarIdleRing.pop();
            try { old.bitmap.close(); } catch (e) {}
          }
        }).catch(() => {});
      }
      maybeResumeIdleAfterSkip();
      if (avatarAwaitingEpoch) flushHeldPcm();
    }).catch((e) => log('avatar frame decode failed: ' + e.message, 'warn'));
  }

  function startAvatarHls(url, runId) {
    const video = els.avatarVideo;
    avatarTransport = 'hls';
    video.style.display = ''; els.avatarCanvas.style.display = 'none';
    const generation = ++avatarPlayerGeneration;
    const active = () => generation === avatarPlayerGeneration && avatarRunId === runId;
    // Streaming LiveAct now carries AAC in the HLS itself.  Keep the media
    // element audible so picture and sound advance on exactly one clock.
    video.muted = false;
    let reportedPlaying = false, began = false;
    const reportPlaying = () => {
      if (reportedPlaying || avatarRunId !== runId) return;
      reportedPlaying = true;
      wsSend({ type: 'avatar_play_ready', run_id: runId });
      els.avatarPoster.style.display = 'none';
      els.avatarStatus.textContent = '音画同步播放中';
    };
    const begin = (force = false) => {
      if (!active() || began) return;
      let bufferedAhead = 0;
      if (video.buffered.length) {
        bufferedAhead = Math.max(0, video.buffered.end(video.buffered.length - 1) - video.currentTime);
      }
      // Start after two 250 ms fragments.  Steady LiveAct produces 1.6 s of
      // media in about 1.0--1.3 s, so this small lead is enough without the
      // previous 1.75 s artificial startup delay.
      if (!force && bufferedAhead < 0.45) return;
      began = true;
      video.currentTime = 0;
      video.addEventListener('playing', reportPlaying, { once: true });
      video.play().catch((e) => {
        els.avatarStatus.textContent = '浏览器阻止了有声自动播放，请点击视频继续';
        log('avatar play blocked: ' + e.message, 'warn');
      });
    };
    const onEnded = () => {
      if (!active()) return;
      avatarRunId = null;
      wsSend({ type: 'playback_done' });
      els.avatarStatus.textContent = '本轮数字人播放完成';
    };
    const onWaiting = () => {
      if (!active() || !reportedPlaying) return;
      els.avatarStatus.textContent = '网络抖动，正在补充视频缓冲';
      log('avatar buffer underrun', 'warn');
    };
    const onPlaying = () => {
      if (active() && reportedPlaying) els.avatarStatus.textContent = '音画同步播放中';
    };
    avatarVideoHandlers = { ended: onEnded, waiting: onWaiting, playing: onPlaying };
    for (const [name, handler] of Object.entries(avatarVideoHandlers)) {
      video.addEventListener(name, handler);
    }
    if (window.Hls && window.Hls.isSupported()) {
      avatarHls = new window.Hls({
        startPosition: 0,
        liveSyncDurationCount: 2,
        maxBufferLength: 6,
        maxMaxBufferLength: 10,
        startFragPrefetch: true,
        manifestLoadingTimeOut: 3000,
        manifestLoadingMaxRetry: 4,
        manifestLoadingRetryDelay: 250,
        fragLoadingTimeOut: 5000,
        fragLoadingMaxRetry: 5,
        fragLoadingRetryDelay: 250,
      });
      avatarHls.loadSource(`${url}?v=${encodeURIComponent(runId)}`); avatarHls.attachMedia(video);
      avatarHls.on(window.Hls.Events.BUFFER_APPENDED, () => begin(false));
      avatarHls.on(window.Hls.Events.LEVEL_UPDATED, () => begin(false));
      avatarHls.on(window.Hls.Events.ERROR, (_event, data) => {
        if (!active()) return;
        // `aborted` is emitted when hls.js supersedes an obsolete request.
        // Restarting the loader for it discards useful buffered media and was
        // the source of the repeated play/pause cycle on a jittery tunnel.
        if (!data.fatal && data.details === 'aborted') return;
        log(`avatar hls ${data.details || data.type}${data.fatal ? ' fatal' : ''}`, data.fatal ? 'warn' : 'dim');
        if (!data.fatal) return;
        if (data.type === window.Hls.ErrorTypes.NETWORK_ERROR) avatarHls.startLoad(0);
        else if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR) avatarHls.recoverMediaError();
      });
      // Do not force playback on a single downloaded segment.  The poster is
      // already visible immediately; starting with too little buffered video
      // only turns network jitter into visible freezes.
      avatarStartTimer = setTimeout(() => begin(false), 8000);
    } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
      video.src = `${url}?v=${encodeURIComponent(runId)}`;
      video.addEventListener('canplay', () => begin(true), { once: true });
    } else {
      els.avatarStatus.textContent = '当前浏览器不支持HLS';
    }
    video.onclick = () => video.play().catch(() => {});
  }

  // ------------------------------------------------------------------- ws
  const wsSend = (obj) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); };
  const setBusyControls = (busy) => {
    document.querySelectorAll('button, input, textarea, select').forEach((el) => {
      if (busy) {
        if (!el.hasAttribute('data-before-busy-disabled')) {
          el.setAttribute('data-before-busy-disabled', el.disabled ? '1' : '0');
        }
        el.disabled = true;
      } else if (el.hasAttribute('data-before-busy-disabled')) {
        el.disabled = el.getAttribute('data-before-busy-disabled') === '1';
        el.removeAttribute('data-before-busy-disabled');
      }
    });
  };

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (ws) {
      const old = ws;
      old.onclose = null;
      old.onerror = null;
      old.onmessage = null;
      try { old.close(); } catch (_) {}
    }
    ws = new WebSocket(withLang(`${proto}://${location.host}/ws`));
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      reconnectDelayMs = 1000;
      resetAudioGate();
      ensureCtx();
      els.conn.textContent = '正在确认使用权'; els.conn.className = ''; log('ws connected');
    };
    ws.onclose = () => {
      if (serviceBusy) {
        els.conn.textContent = '当前有人使用'; els.conn.className = 'bad';
        els.avatarStatus.textContent = '当前已有用户正在使用，空闲后会自动连接';
        log('service busy; retrying later', 'warn');
      } else {
      els.conn.textContent = '连接中断'; els.conn.className = 'bad';
      els.avatarStatus.textContent = '服务连接中断，正在自动重连';
      log('ws closed; reconnecting', 'warn');
      }
      if (!reconnectTimer) {
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          reconnectDelayMs = Math.min(reconnectDelayMs * 2, 10000);
          connect();
        }, serviceBusy ? 5000 : reconnectDelayMs);
      }
    };
    ws.onerror = (e) => log('ws error', 'warn');
    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        if (ev.data.byteLength >= FRAME_HEADER_BYTES && new DataView(ev.data).getUint32(0) === FRAME_MAGIC) {
          onFrameRecord(ev.data);
        } else {
          playPCM(ev.data, ttsRate);
        }
        return;
      }
      const m = JSON.parse(ev.data);
      handle(m);
    };
  }

  function setState(s) {
    els.state.textContent = s;
    els.state.className = 'state ' + s.toLowerCase();
  }

  function handle(m) {
    switch (m.type) {
      case 'hello':
        serviceBusy = false;
        setBusyControls(false);
        els.conn.textContent = '已连接'; els.conn.className = 'ok';
        ttsRate = m.tts_sample_rate; frameSamples = m.frame_samples;
        if (m.client) applyClientTuning(m.client);
        resetAudioGate();
        els.comps.textContent = Object.entries(m.components).map(([k, v]) => `${k}: ${v || '—'}`).join('  |  ');
        log(`hello sid=${m.sid} tts=${ttsRate}Hz frame=${frameSamples}`);
        if (els.spkLock) {
          els.spkLock.textContent = m.speaker_lock
            ? (LANG === 'hi' ? 'बोलने वाला लॉक: पहले स्वर का इंतज़ार' : '说话人锁定：等待第一人开口')
            : '';
        }
        if (m.voice && m.voice.spk_id) currentVoice = m.voice.spk_id;
        refreshVoices();
        break;
      case 'speaker_lock':
        if (els.spkLock) {
          if (m.state === 'locked') {
            els.spkLock.textContent = LANG === 'hi' ? 'बोलने वाला लॉक: पहले स्वर' : '说话人锁定：已锁定第一人';
          } else if (m.state === 'ignore') {
            els.spkLock.textContent = LANG === 'hi' ? 'बोलने वाला लॉक: दूसरा स्वर अनदेखा' : '说话人锁定：已忽略其他人';
          } else if (m.state === 'reset') {
            els.spkLock.textContent = LANG === 'hi' ? 'बोलने वाला लॉक: पहले स्वर का इंतज़ार' : '说话人锁定：等待第一人开口';
          }
        }
        log(`speaker_lock ${m.state}${m.sim != null ? ' sim=' + m.sim : ''}`);
        break;
      case 'busy':
        serviceBusy = true;
        stopMic();
        setBusyControls(true);
        els.conn.textContent = '当前有人使用'; els.conn.className = 'bad';
        els.avatarStatus.textContent = m.message || '当前已有用户正在使用，请稍后再试';
        log(m.message || 'service busy', 'warn');
        break;
      case 'replaced':
        serviceBusy = true;
        stopMic();
        setBusyControls(true);
        els.conn.textContent = '连接已让出'; els.conn.className = 'bad';
        els.avatarStatus.textContent = m.message || '空闲超时，已让给下一位用户';
        log(m.message || 'session replaced', 'warn');
        break;
      case 'voice':
        currentVoice = m.spk_id || currentVoice;
        if (els.voiceSel && m.spk_id) els.voiceSel.value = m.spk_id;
        log(`voice ${m.spk_id || ''}`);
        break;
      case 'persona': {
        const ta = $('personaText'), zh = $('personaZhText'), style = $('personaStyle'), st = $('personaStatus');
        if (ta && typeof m.text === 'string') ta.value = m.text;
        if (zh && typeof m.persona_zh === 'string') zh.value = m.persona_zh;
        if (style && m.style) style.value = m.style;
        if (st) st.textContent = LANG === 'hi'
          ? 'व्यक्तित्व लागू हो गया; बातचीत का इतिहास साफ़ कर दिया गया है।'
          : '人设与基础风格已应用，会话历史已清空';
        log('persona updated');
        break;
      }
      case 'state':
        setState(m.state);
        els.reason.textContent = m.reason || '';
        els.vadBar.style.width = `${Math.round(m.vad_prob * 100)}%`;
        els.vadVal.textContent = m.vad_prob.toFixed(2);
        els.audioEot.textContent = fmtP(m.audio_eot);
        els.textEot.textContent = fmtP(m.text_eot);
        els.fusedEot.textContent = fmtP(m.fused_eot);
        els.speechMs.textContent = m.speech_ms;
        els.silenceMs.textContent = m.silence_ms;
        break;
      case 'action':
        addAction(m.name);
        if (m.name === 'USER_SPEECH_START') {
          els.partial.textContent = '';
          listenHold();
        }
        if (m.name === 'INTERRUPT') hardStopAudio(avatarTurnSeq);
        break;
      case 'cut_audio':
        hardStopAudio(m.turn_seq);
        if (avatarPersistent) listenHold();
        else flushPlayback();
        log('cut leftover audio (new turn / barge-in)', 'warn');
        break;
      case 'interrupt':
        hardStopAudio(m.turn_seq);
        if (m.hard) {
          if (avatarPersistent) listenHold();
          else {
            flushPlayback();
            stopAvatarPlayer(false); els.avatarPoster.style.display = 'block';
          }
        } else if (avatarPersistent) listenHold();
        else {
          flushPlayback();
          stopAvatarPlayer(false); els.avatarPoster.style.display = 'block';
        }
        if (curAssistantEl) { curAssistantEl.classList.add('interrupted'); curAssistantEl = null; }
        log('INTERRUPT: audio stopped, in-flight chunk then listen', 'warn');
        break;
      case 'asr_partial':
        els.partial.textContent = m.text;
        break;
      case 'asr_final': {
        els.partial.textContent = '';
        // 空回合（噪声 / 被语种门丢掉的非目标语言）不进对话区，只记日志
        if (!m.text) { log('empty turn ignored', 'dim'); break; }
        const d = document.createElement('div'); d.className = 'msg user'; d.textContent = m.text; d.dataset.src = m.text;
        els.transcript.appendChild(d); els.transcript.scrollTop = els.transcript.scrollHeight;
        lastUserEl = d;
        curAssistantEl = document.createElement('div'); curAssistantEl.className = 'msg bot';
        els.transcript.appendChild(curAssistantEl); lastBotEl = curAssistantEl;
        break;
      }
      case 'llm_delta':
        if (!curAssistantEl) { curAssistantEl = document.createElement('div'); curAssistantEl.className = 'msg bot'; els.transcript.appendChild(curAssistantEl); lastBotEl = curAssistantEl; }
        // 译文 span 要一直留在末尾
        const zhEl = curAssistantEl.querySelector('.zh');
        if (zhEl) curAssistantEl.insertBefore(document.createTextNode(m.text), zhEl); else curAssistantEl.appendChild(document.createTextNode(m.text));
        els.transcript.scrollTop = els.transcript.scrollHeight;
        break;
      case 'translation': {
        const roleClass = m.role === 'user' ? 'user' : 'bot';
        const candidates = Array.from(els.transcript.querySelectorAll(`.msg.${roleClass}`)).reverse();
        const target = candidates.find((el) => el.dataset.src === m.src)
          || (m.role === 'user' ? lastUserEl : (curAssistantEl || lastBotEl));
        if (!target) break;
        let z = target.querySelector('.zh');
        if (!z) { z = document.createElement('span'); z.className = 'zh'; target.appendChild(z); }
        z.textContent = '译：' + m.text;
        els.transcript.scrollTop = els.transcript.scrollHeight;
        break;
      }
      case 'llm_done':
        if (curAssistantEl && typeof m.text === 'string') curAssistantEl.dataset.src = m.text;
        break;
      case 'pcm':
        playPCM(b64ToBuf(m.data), m.sr || ttsRate, !!m.backchannel);
        break;
      case 'avatar_status':
        avatarRunId = m.run_id || avatarRunId;
        if (m.state === 'streaming_audio') {
          // Visemes arrive before avatar_audio_start (playback waits for
          // video > offset).  Mark them as lips now or they enter the listen
          // ring and repeat after the sentence.
          const seq = m.turn_seq || 0;
          if (seq > 0 && avatarTurnSeq > 0 && seq !== avatarTurnSeq) {
            hardStopAudio(avatarTurnSeq);
            avatarSilenceFromPts = 0;
            if (avatarPersistent) showIdleMotion();
          }
          if (m.pts_offset_ms != null) {
            avatarPendingOffset = m.pts_offset_ms / 1000;
            avatarSpeechEndPts = 0;
            avatarSilenceFromPts = 0;
            avatarUserTalking = false;
            avatarHoldForIdle = false;
            avatarAwaitingEpoch = true;
            avatarDisplay = 'latest';
          }
          els.avatarStatus.textContent = 'LiveAct: streaming_audio';
          break;
        }
        if (m.state === 'idle' && m.splice) {
          parkOnIdle(m);
        } else if (m.state === 'warming') {
          els.avatarStatus.textContent = '数字人预热中，请稍候再开口';
        } else if (m.state === 'waiting') {
          els.avatarStatus.textContent = '等待数字人（LiveAct 未就绪）';
        } else if (m.state === 'warm' || m.state === 'idle') {
          showIdleMotion();
          els.avatarStatus.textContent = m.state === 'warm' ? '数字人已预热，待机中' : '数字人待机中';
        } else els.avatarStatus.textContent = `LiveAct: ${m.state}${m.audio_sec ? `  音频${m.audio_sec}s` : ''}`;
        break;
      case 'avatar_first_frame':
        avatarRunId = m.run_id;
        // 每轮独立 run 的 stage-0 是 1-latent 快速首帧。先作为海报立即展示，
        // 首个连续运动帧解码后 drawBitmap 会自动切回 canvas。
        if (m.image_base64) {
          els.avatarPoster.src = `data:image/jpeg;base64,${m.image_base64}`;
          els.avatarCanvas.style.display = 'none';
          els.avatarPoster.style.display = 'block';
          els.avatarStatus.textContent = `首帧已到 ${Math.round(m.ttff_ms || 0)}ms`;
        }
        break;
      case 'avatar_chunk':
        els.avatarStatus.textContent = `chunk ${m.index}  ${m.frames}帧  ${Math.round(m.elapsed_ms || 0)}ms`;
        break;
      case 'avatar_stream_ready':
        if (m.transport === 'push') flushPlayback();
        avatarPersistent = !!m.persistent;
        if (m.transport === 'push' && avatarTransport === 'push' && avatarRaf && avatarDrawnIndex >= 0) {
          // 轮换新 run：留下最后一张，不要闪 isolated 首帧。
          for (const f of avatarFrames) { try { if (f.bitmap) f.bitmap.close(); } catch (e) {} }
          avatarFrames = [];
          avatarDecodeGeneration += 1;
          avatarRunId = m.run_id;
          avatarFrameEpoch = null;
          avatarAudioEndAt = null;
          avatarClockFloorPts = null;
          avatarFramesEnded = false;
          avatarAwaitingEpoch = false;
          avatarHoldForIdle = false;
          avatarSkipUntilPts = 0;
          avatarPendingOffset = 0;
          avatarSilenceFromPts = 0;
          avatarLipUntilPts = 0;
          avatarSpeechEndPts = 0;
          avatarDrawnIndex = -1;
          avatarDisplay = 'listen';
          if (avatarIdleWall == null) avatarIdleWall = performance.now() / 1000;
          els.avatarPoster.style.display = 'none';
          els.avatarPoster.removeAttribute('src');
          els.avatarCanvas.style.display = 'block';
          els.avatarStatus.textContent = '数字人继续生成中';
          break;
        }
        stopAvatarPlayer(false); avatarRunId = m.run_id;
        if (m.transport === 'push') {
          startAvatarPush(m.run_id);
          els.avatarStatus.textContent = m.persistent ? '数字人预热中' : '推流已就绪，等待首个运动块';
        } else {
          startAvatarHls(m.url, m.run_id);
          els.avatarStatus.textContent = '音视频流已就绪，等待首段解码';
        }
        break;
      case 'avatar_audio_start':
        avatarSyncPending = !m.muxed_hls && m.transport !== 'push';
        avatarSkipSamples = 0;
        if (m.transport === 'push') {
          const seq = m.turn_seq || 0;
          if (seq && seq <= audioStopSeq) {
            log(`ignore stale avatar_audio_start seq=${seq} stop=${audioStopSeq}`, 'dim');
            break;
          }
          audioMuteUnknown = false;
          avatarTurnSeq = seq;
          avatarPersistent = !!m.persistent || avatarPersistent;
          avatarPendingOffset = (m.pts_offset_ms || 0) / 1000;
          avatarLeadSec = (m.lead_ms != null ? m.lead_ms : 50) / 1000;
          avatarUserTalking = false;
          avatarHoldForIdle = false;
          avatarSkipUntilPts = 0;
          avatarSilenceFromPts = 0;
          avatarSpeechEndPts = 0;
          pcmBlocked = false;
          if (avatarTurnMaxLagMs > 0) {
            if (avatarTurnMaxLagMs >= LIPS_LOOKAHEAD_STALL_MS) {
              lipsFirstLookaheadSec = LIPS_LOOKAHEAD_SEC;
              lipsCleanTurns = 0;
            } else if (avatarTurnMaxLagMs <= LIPS_LOOKAHEAD_CLEAN_MS) {
              lipsCleanTurns += 1;
              if (lipsCleanTurns >= 2 && lipsFirstLookaheadSec > LIPS_FIRST_LOOKAHEAD_SEC) {
                lipsFirstLookaheadSec = Math.max(
                  LIPS_FIRST_LOOKAHEAD_SEC, lipsFirstLookaheadSec - LIPS_LOOKAHEAD_DECAY_SEC);
                lipsCleanTurns = 0;
                log(`lip lookahead -> ${Math.round(lipsFirstLookaheadSec * 1000)}ms (clean turns)`, 'dim');
              }
            } else {
              lipsCleanTurns = 0;
            }
          }
          avatarTurnMaxLagMs = 0;
          avatarLipWaitSinceMs = performance.now();
          avatarLipWaitSeq = seq || 0;
          avatarLipWaitPending = true;
          // Keep the listening loop on screen until this turn's mouth is decoded.
          avatarAwaitingEpoch = true;
          avatarDisplay = 'latest';
          if (!liveIdleFrame()) avatarIdleWall = null;
          log(`avatar push: audio starts offset=${Math.round(avatarPendingOffset * 1000)}ms frames=${avatarFrames.length}`, 'dim');
        } else if (m.muxed_hls) {
          log('avatar A/V uses one muxed HLS clock', 'dim');
        }
        els.avatarStatus.textContent = m.muxed_hls ? '音画使用同一媒体时钟'
          : m.transport === 'push' ? '音画同步播放中（推流）' : '正在校准口型与音频';
        break;
      case 'avatar_done':
        if (m.persistent) {
          showIdleMotion();
          els.avatarStatus.textContent = m.state === 'completed' ? '数字人待机中' : `LiveAct ${m.state}`;
        } else {
          els.avatarStatus.textContent = `LiveAct ${m.state}`;
        }
        break;
      case 'avatar_stopped':
        if (m.persistent) parkOnIdle(m);
        else {
          flushPlayback();
          stopAvatarPlayer(false); els.avatarPoster.style.display = 'block';
          els.avatarStatus.textContent = '已打断，可立即重新生成';
        }
        break;
      case 'avatar_error':
        els.avatarStatus.textContent = `LiveAct错误: ${m.message}`;
        break;
      case 'avatar_audio_fallback':
        avatarAwaitingEpoch = false;
        avatarDisplay = 'listen';
        if (avatarPcmHold.length) flushHeldPcm(true);
        els.avatarStatus.textContent = m.message || '画面暂未恢复，声音继续播放';
        break;
      case 'bot_speaking':
        break;
      case 'bot_done':
        botDonePending = true;
        flushHeldPcm();
        if (avatarAwaitingEpoch && !avatarPcmHold.length && !activeSources.size) avatarAwaitingEpoch = false;
        // HLS reports completion via the media element's `ended`; the push
        // path has no media element, so the WebAudio queue is the clock.
        if (!avatarRunId || avatarTransport === 'push') schedulePlaybackDone();
        curAssistantEl = null;
        break;
      case 'metrics':
        els.metrics.innerHTML = '<div class="dim" style="margin-bottom:6px">“启动”两项是视频流创建时的记录，连续对话会沿用旧值。</div>' + Object.entries(m).filter(([k]) => k !== 'type')
          .map(([k, v]) => {
            const label = METRIC_LABELS[k] || k;
            const hint = METRIC_HINTS[k] || '';
            return `<div title="${hint}"><span class="k">${label}</span><span class="v">${v == null ? '—' : v}</span></div>`;
          }).join('');
        break;
      case 'log':
        log(m.msg, 'dim');
        break;
    }
  }

  // ------------------------------------------------------------------ mic
  async function startMic() {
    if (serviceBusy) throw new Error('当前已有用户正在使用，请稍后再试');
    ensureCtx();
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false,
    });
    await audioCtx.audioWorklet.addModule('/static/pcm-worklet.js');
    srcNode = audioCtx.createMediaStreamSource(micStream);
    workletNode = new AudioWorkletNode(audioCtx, 'pcm-worklet', { processorOptions: { frameSamples } });
    workletNode.port.onmessage = (e) => { if (ws && ws.readyState === 1 && !injecting) ws.send(e.data); };
    srcNode.connect(workletNode);
    // worklet 不需要输出到扬声器；接到静音增益以保持处理图激活
    const mute = audioCtx.createGain(); mute.gain.value = 0;
    workletNode.connect(mute).connect(audioCtx.destination);
    els.start.disabled = true; els.stop.disabled = false;
    log(`mic started (ctx ${audioCtx.sampleRate}Hz → 16k, AEC on)`);
  }
  function stopMic() {
    if (workletNode) { workletNode.disconnect(); workletNode = null; }
    if (srcNode) { srcNode.disconnect(); srcNode = null; }
    if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
    els.start.disabled = false; els.stop.disabled = true;
  }

  els.start.onclick = async () => {
    try {
      if (!ws || ws.readyState !== 1) { connect(); await new Promise((r) => { ws.addEventListener('open', r, { once: true }); }); }
      await startMic();
    } catch (e) { log('start failed: ' + e.message, 'warn'); }
  };
  els.stop.onclick = () => { stopMic(); log('mic stopped'); };
  els.reset.onclick = () => { flushPlayback(); wsSend({ type: 'reset' }); els.transcript.innerHTML = ''; els.partial.textContent = ''; };

  // ------------------------------------------------- 示例语音（印地语版）
  function parseWav16(buf) {
    // 只处理我们自己生成的 16k / mono / int16 PCM WAV：找 data 块即可
    const dv = new DataView(buf); let off = 12; let sr = 16000;
    while (off + 8 <= buf.byteLength) {
      const id = String.fromCharCode(dv.getUint8(off), dv.getUint8(off + 1), dv.getUint8(off + 2), dv.getUint8(off + 3));
      const size = dv.getUint32(off + 4, true);
      if (id === 'fmt ') sr = dv.getUint32(off + 12, true);
      if (id === 'data') return { sr, pcm: new Int16Array(buf.slice(off + 8, off + 8 + size)) };
      off += 8 + size + (size & 1);
    }
    throw new Error('bad wav');
  }
  function playInt16Local(pcm, sr, gain = 0.7) {
    ensureCtx();
    const ab = audioCtx.createBuffer(1, pcm.length, sr); const ch = ab.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
    const src = audioCtx.createBufferSource(); src.buffer = ab;
    const g = audioCtx.createGain(); g.gain.value = gain; src.connect(g).connect(audioCtx.destination); src.start();
  }
  async function injectSample(item, rowEl) {
    if (injecting || !ws || ws.readyState !== 1) return;
    injecting = true; rowEl.classList.add('playing');
    try {
      const r = await fetch('/static/hi_samples/' + item.file); const { sr, pcm } = parseWav16(await r.arrayBuffer());
      if (sr !== 16000) throw new Error('sample must be 16 kHz');
      // 前 0.4 s / 后 1.2 s 静音，让 VAD 正常判起止；按 80 ms 帧实时发送，和麦克风一致
      const probeRepeat = new URLSearchParams(location.search).has('avdebug')
        ? Math.max(1, Math.min(8, Number(new URLSearchParams(location.search).get('probe_repeat')) || 1))
        : 1;
      const pre = 5, post = 15, speechFrames = Math.ceil(pcm.length / frameSamples);
      const total = pre + speechFrames * probeRepeat + post;
      const silence = new Int16Array(frameSamples);
      playInt16Local(pcm, sr);
      log(`sample -> ${item.hi}`, 'dim');
      const t0 = performance.now();
      for (let k = 0; k < total; k++) {
        if (!ws || ws.readyState !== 1) break;
        let frame;
        if (k < pre || k >= total - post) frame = silence;
        else { const s = ((k - pre) % speechFrames) * frameSamples; frame = new Int16Array(frameSamples); frame.set(pcm.subarray(s, Math.min(pcm.length, s + frameSamples))); }
        ws.send(frame.buffer);
        const due = t0 + (k + 1) * 80; const wait = due - performance.now();
        if (wait > 0) await new Promise((res) => setTimeout(res, wait));
      }
    } catch (e) { log('sample failed: ' + e, 'warn'); }
    finally { injecting = false; rowEl.classList.remove('playing'); }
  }
  async function loadSamples() {
    const panel = $('hiSamplesPanel'); if (!panel || LANG !== 'hi') return;
    try {
      const r = await fetch('/static/hi_samples/index.json', { cache: 'no-store' }); if (!r.ok) return;
      const data = await r.json(); const box = $('hiSamples'); box.innerHTML = '';
      data.items.forEach((item, i) => {
        const row = document.createElement('div'); row.className = 'sample';
        const txt = document.createElement('div'); txt.className = 'txt';
        const expected = [
          item.expected_emo ? `emo=${item.expected_emo}` : '',
          item.expected_act ? `act=${item.expected_act}` : '',
        ].filter(Boolean).join(' · ');
        txt.innerHTML = `<span>${i + 1}. ${item.hi}</span><span class="zh">${item.zh} · ${item.sec}s${expected ? ` · 预期 ${expected}` : ''}</span>`;
        const play = document.createElement('button'); play.textContent = '试听';
        play.onclick = async () => { const rr = await fetch('/static/hi_samples/' + item.file); const w = parseWav16(await rr.arrayBuffer()); playInt16Local(w.pcm, w.sr); };
        const send = document.createElement('button'); send.textContent = '发送';
        send.onclick = () => injectSample(item, row);
        row.append(txt, play, send); box.appendChild(row);
      });
      panel.hidden = false;
      if (serviceBusy) setBusyControls(true);
    } catch (e) { log('samples unavailable: ' + e, 'warn'); }
  }
  loadSamples();
  els.send.onclick = () => {
    const t = els.textIn.value.trim(); if (!t) return;
    if (serviceBusy) { log('当前已有用户正在使用，请稍后再试', 'warn'); return; }
    ensureCtx(); if (!ws || ws.readyState !== 1) connect();
    setTimeout(() => wsSend({ type: 'text', text: t }), ws.readyState === 1 ? 0 : 300);
    els.textIn.value = '';
  };
  els.avatarStop.onclick = () => {
    wsSend({ type: 'avatar_stop' });
    if (avatarPersistent) parkOnIdle();
    else { flushPlayback(); stopAvatarPlayer(false); }
  };
  els.textIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') els.send.onclick(); });

  // ---------------------------------------------------------------- voice clone
  function setVoiceStatus(msg) {
    if (els.voiceStatus) els.voiceStatus.textContent = msg;
  }

  async function refreshVoices(preferId) {
    if (!els.voiceSel) return;
    try {
      const r = await fetch(withLang('/voices'));
      if (!r.ok) throw new Error(await r.text());
      const data = await r.json();
      const speakers = data.speakers || [];
      const prev = preferId || currentVoice || els.voiceSel.value || data.default;
      els.voiceSel.innerHTML = speakers.map((s) => {
        const label = s.id === data.default ? `${s.name}（默认）` : s.name;
        return `<option value="${s.id}">${label}</option>`;
      }).join('');
      const ids = speakers.map((s) => s.id);
      const pick = ids.includes(prev) ? prev : (data.default || ids[0] || '');
      if (pick) {
        els.voiceSel.value = pick;
        if (pick !== currentVoice) {
          currentVoice = pick;
          wsSend({ type: 'set_voice', spk_id: pick });
        }
      }
    } catch (e) {
      setVoiceStatus('音色列表不可用：' + (e.message || e));
    }
  }

  function trimSilence(samples, sampleRate) {
    const hop = Math.max(1, Math.floor(sampleRate * 0.02));
    const thresh = 0.015;
    let first = -1, last = -1;
    for (let i = 0; i + hop <= samples.length; i += hop) {
      let e = 0;
      for (let j = 0; j < hop; j++) e += samples[i + j] * samples[i + j];
      if (Math.sqrt(e / hop) > thresh) {
        if (first < 0) first = i;
        last = i + hop;
      }
    }
    if (first < 0) return samples;
    const pad = Math.floor(sampleRate * 0.12);
    return samples.slice(Math.max(0, first - pad), Math.min(samples.length, last + pad));
  }

  function encodeWav(samples, sampleRate) {
    const n = samples.length;
    const buf = new ArrayBuffer(44 + n * 2);
    const v = new DataView(buf);
    const wstr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    wstr(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); wstr(8, 'WAVE'); wstr(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); wstr(36, 'data');
    v.setUint32(40, n * 2, true);
    let o = 44;
    for (let i = 0; i < n; i++, o += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  async function recordSeconds(sec) {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    proc.onaudioprocess = (e) => { chunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(proc); proc.connect(mute); mute.connect(ctx.destination);
    let left = sec;
    setVoiceStatus(`正在录音… ${left}s，请朗读一句完整的话`);
    recTimer = setInterval(() => {
      left -= 1;
      if (left > 0) setVoiceStatus(`正在录音… ${left}s`);
    }, 1000);
    await new Promise((r) => setTimeout(r, sec * 1000));
    clearInterval(recTimer); recTimer = null;
    proc.disconnect(); src.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const samples = new Float32Array(n);
    let off = 0;
    for (const c of chunks) { samples.set(c, off); off += c.length; }
    const trimmed = trimSilence(samples, ctx.sampleRate);
    const blob = encodeWav(trimmed, ctx.sampleRate);
    await ctx.close();
    return blob;
  }

  if (els.voiceSel) {
    els.voiceSel.onchange = () => {
      const id = els.voiceSel.value;
      if (!id) return;
      currentVoice = id;
      wsSend({ type: 'set_voice', spk_id: id });
      setVoiceStatus('已切换到 ' + els.voiceSel.options[els.voiceSel.selectedIndex].text);
    };
    els.voicePreview.onclick = async () => {
      const id = els.voiceSel.value || currentVoice;
      if (!id) return;
      setVoiceStatus('试听合成中…');
      try {
        ensureCtx();
        const r = await fetch(withLang('/voices/preview'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ spk_id: id }),
        });
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
        const url = URL.createObjectURL(await r.blob());
        const a = new Audio(url);
        a.onended = () => URL.revokeObjectURL(url);
        await a.play();
        setVoiceStatus('试听播放中');
      } catch (e) {
        setVoiceStatus('试听失败：' + (e.message || e));
      }
    };
    els.voiceDel.onclick = async () => {
      const id = els.voiceSel.value;
      const opt = els.voiceSel.options[els.voiceSel.selectedIndex];
      if (!id || (opt && opt.text.includes('默认'))) {
        setVoiceStatus('默认音色不能删');
        return;
      }
      try {
        const r = await fetch(withLang('/voices/' + encodeURIComponent(id)), { method: 'DELETE' });
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
        if (currentVoice === id) {
          currentVoice = 'demo_spk';
          wsSend({ type: 'set_voice', spk_id: 'demo_spk' });
        }
        await refreshVoices();
        setVoiceStatus('已删除 ' + id);
      } catch (e) {
        setVoiceStatus('删除失败：' + (e.message || e));
      }
    };
    els.voiceRec.onclick = async () => {
      try {
        els.voiceRec.disabled = true;
        recordedBlob = await recordSeconds(5);
        setVoiceStatus(`已录 ${ (recordedBlob.size / 1024).toFixed(0) } KB（已裁静音），可点「克隆」`);
      } catch (e) {
        setVoiceStatus('录音失败：' + (e.message || e));
      } finally {
        els.voiceRec.disabled = false;
      }
    };
    els.voiceClone.onclick = async () => {
      const file = (els.voiceFile.files && els.voiceFile.files[0]) || recordedBlob;
      if (!file) {
        setVoiceStatus('请先上传音频或点「录音 5 秒」');
        return;
      }
      const fd = new FormData();
      fd.append('file', file, file.name || 'prompt.wav');
      fd.append('name', (els.voiceName.value || '').trim());
      fd.append('prompt_text', (els.voicePrompt.value || '').trim());
      els.voiceClone.disabled = true;
      setVoiceStatus('正在登记音色（提取声纹）…');
      try {
        const r = await fetch(withLang('/voices'), { method: 'POST', body: fd });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || r.statusText);
        currentVoice = body.id;
        wsSend({ type: 'set_voice', spk_id: body.id });
        await refreshVoices(body.id);
        if (body.prompt_text && !els.voicePrompt.value.trim()) els.voicePrompt.value = body.prompt_text;
        setVoiceStatus(`已克隆「${body.name || body.id}」${body.prompt_text ? '，转写：' + body.prompt_text : ''}。先点试听，再对话`);
        recordedBlob = null;
      } catch (e) {
        setVoiceStatus('克隆失败：' + (e.message || e));
      } finally {
        els.voiceClone.disabled = false;
      }
    };
    refreshVoices();
  }

  // ---------------------------------------------------------------- 对话设置（人设）
  const personaText = $('personaText'), personaZhText = $('personaZhText'), personaStyle = $('personaStyle'), personaApply = $('personaApply'), personaDefault = $('personaDefault'), personaStatus = $('personaStatus');
  let personaDefaultText = '';
  let personaDefaultZh = '';
  let personaDefaultStyle = 'host';
  const showPersonaId = (style) => {
    const el = $('personaId');
    if (el) el.textContent = '人设 id：' + (LANG || 'zh') + '-' + (style || personaDefaultStyle);
  };
  const personaCopy = LANG === 'hi' ? {
    label: 'मूल व्यक्तित्व शैली',
    help: 'मूल शैली हर उत्तर में बनी रहती है; मौजूदा भावना उसके ऊपर स्वाभाविक रूप से जुड़ती है। लागू करने पर बातचीत का इतिहास साफ़ होगा।',
    saved: 'व्यक्तित्व सहेजा गया है; कनेक्ट होने पर लागू होगा।',
    readFail: 'व्यक्तित्व पढ़ने में विफल: ',
    applyFail: 'लागू करने में विफल: ',
  } : {
    label: '基础人物风格',
    help: '基础风格会持续保持，每轮情绪会在其上自然叠加。应用后会清空会话历史。',
    saved: '已保存人设与基础风格（连接后生效）',
    readFail: '读取人设失败：',
    applyFail: '应用失败：',
  };
  const setPersonaStatus = (msg) => { if (personaStatus) personaStatus.textContent = msg; };
  async function loadPersona() {
    if (!personaText) return;
    try {
      const r = await fetch(withLang('/api/persona'));
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      personaDefaultText = d.default || '';
      personaDefaultZh = d.default_zh || '';
      personaDefaultStyle = d.default_style || 'host';
      personaText.value = d.persona || '';
      personaText.maxLength = d.max_chars || 2000;
      const zhWrap = $('personaZhWrap');
      if (zhWrap) zhWrap.hidden = LANG !== 'hi';
      if (personaZhText) {
        personaZhText.value = d.persona_zh || '';
        personaZhText.maxLength = (d.max_chars || 2000) * 2;
      }
      if (personaStyle) {
        personaStyle.replaceChildren();
        for (const item of (d.style_options || [])) {
          const option = document.createElement('option');
          option.value = item.id;
          option.textContent = item.id + ' · ' + item.label;
          personaStyle.appendChild(option);
        }
        personaStyle.value = d.style || personaDefaultStyle;
        showPersonaId(personaStyle.value);
      }
      const label = $('personaStyleLabel');
      if (label) label.textContent = personaCopy.label;
      setPersonaStatus(personaCopy.help);
    } catch (e) { setPersonaStatus(personaCopy.readFail + (e.message || e)); }
  }
  async function applyPersona(text, personaZh, style) {
    if (personaApply) personaApply.disabled = true;
    try {
      if (ws && ws.readyState === 1) {
        wsSend({ type: 'set_persona', text, persona_zh: personaZh, style, persist: true });
      } else {
        const r = await fetch(withLang('/api/persona'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ persona: text, persona_zh: personaZh, style }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || r.statusText);
        personaText.value = body.persona || text;
        if (personaZhText) personaZhText.value = body.persona_zh || personaZh;
        if (personaStyle && body.style) {
          personaStyle.value = body.style;
          showPersonaId(body.style);
        }
        setPersonaStatus(personaCopy.saved);
      }
    } catch (e) { setPersonaStatus(personaCopy.applyFail + (e.message || e)); }
    finally { if (personaApply) personaApply.disabled = false; }
  }
  if (personaApply) personaApply.onclick = () => applyPersona(
    personaText.value,
    personaZhText ? personaZhText.value : '',
    personaStyle ? personaStyle.value : personaDefaultStyle,
  );
  if (personaStyle) personaStyle.addEventListener('change', () => showPersonaId(personaStyle.value));
  if (personaDefault) personaDefault.onclick = () => {
    personaText.value = personaDefaultText;
    if (personaZhText) personaZhText.value = personaDefaultZh;
    if (personaStyle) personaStyle.value = personaDefaultStyle;
    showPersonaId(personaDefaultStyle);
    applyPersona(personaDefaultText, personaDefaultZh, personaDefaultStyle);
  };
  loadPersona();

  // ---------------------------------------------------------------- 形象设置
  const avatarFile = $('avatarFile'), avatarUpload = $('avatarUpload'), avatarThumb = $('avatarThumb'), avatarImgStatus = $('avatarImgStatus');
  const setAvatarImgStatus = (msg) => { if (avatarImgStatus) avatarImgStatus.textContent = msg; };
  async function loadAvatarImage() {
    if (!avatarThumb) return;
    try {
      const r = await fetch('/api/avatar-image');
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      avatarThumb.src = d.preview_url + '?t=' + Date.now();
      setAvatarImgStatus(`当前形象 ${d.avatar_id.slice(0, 8)}…。半身正面照效果最好；切换会重开数字人流，约 5 秒。`);
    } catch (e) { setAvatarImgStatus('读取形象失败：' + (e.message || e)); }
  }
  if (avatarUpload) avatarUpload.onclick = async () => {
    const file = avatarFile && avatarFile.files && avatarFile.files[0];
    if (!file) { setAvatarImgStatus('请先选择一张图片'); return; }
    const fd = new FormData();
    fd.append('image', file, file.name || 'avatar.png');
    avatarUpload.disabled = true;
    setAvatarImgStatus('上传中 → 抠像 → 重开数字人流…');
    try {
      const r = await fetch('/api/avatar-image', { method: 'POST', body: fd });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || r.statusText);
      avatarThumb.src = body.preview_url + '?t=' + Date.now();
      setAvatarImgStatus(body.unchanged ? '这张图就是当前形象' : `已切换形象 ${body.avatar_id.slice(0, 8)}…，数字人正在重新预热`);
      log(`avatar image -> ${body.avatar_id}`);
    } catch (e) { setAvatarImgStatus('切换失败：' + (e.message || e)); }
    finally { avatarUpload.disabled = false; }
  };
  loadAvatarImage();

  if (new URLSearchParams(location.search).has('avdebug')) {
    window.__avatarDebug = () => ({
      display: avatarDisplay, awaiting: avatarAwaitingEpoch,
      userTalking: avatarUserTalking, blocked: pcmBlocked,
      frameCount: avatarFrames.length,
      firstPts: avatarFrames[0]?.pts ?? null,
      lastPts: avatarFrames.at(-1)?.pts ?? null,
      lipUntilPts: avatarLipUntilPts, pendingOffset: avatarPendingOffset,
      skipUntilPts: avatarSkipUntilPts, holdForIdle: avatarHoldForIdle,
      drawnIndex: avatarDrawnIndex, rafActive: avatarRaf != null,
      audioPending: avatarAudioPending(),
      audioState: audioCtx?.state ?? null, audioTime: audioCtx?.currentTime ?? null,
      playHead, frameEpoch: avatarFrameEpoch,
      clockPts: avatarClockPts(), activeSources: activeSources.size,
      heldPcm: avatarPcmHold.length, botDonePending,
      silenceFromPts: avatarSilenceFromPts,
    });
  }

  connect();
})();
