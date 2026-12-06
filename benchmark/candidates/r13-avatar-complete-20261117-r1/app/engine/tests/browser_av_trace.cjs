// Capture the source AVF1 identity stamped into a diagnostic Agora frame.
const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const url = process.env.AV_TRACE_URL;
if (!url) throw new Error('Set AV_TRACE_URL to an authorized preview or share page');

const sourceWidth = Number(process.env.AV_TRACE_SOURCE_WIDTH || 256);
const sourceHeight = Number(process.env.AV_TRACE_SOURCE_HEIGHT || 416);
const durationMs = Number(process.env.AV_TRACE_DURATION_MS || 15000);
const gapLimitMs = Number(process.env.AV_TRACE_GAP_LIMIT_MS || 150);
const selector = process.env.AV_TRACE_VIDEO_SELECTOR || 'video';
const audioWav = process.env.AV_TRACE_AUDIO_WAV;
const audioBase64 = audioWav ? fs.readFileSync(audioWav).toString('base64') : null;

(async () => {
  const args = ['--autoplay-policy=no-user-gesture-required',
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'];
  if (audioWav) args.push(`--use-file-for-fake-audio-capture=${audioWav}`);
  const browser = await chromium.launch({headless: true, args});
  try {
    const context = await browser.newContext({permissions: ['microphone']});
    const page = await context.newPage();
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    await page.addInitScript(({iceAll, audioBase64, audioLeadSec}) => {
      window.__avTracePhase = 'pre_speech';
      window.__avTraceEvents = [];
      if (audioBase64) {
        const nativeGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async constraints => {
          if (!constraints?.audio) return nativeGetUserMedia(constraints);
          const audio = new AudioContext();
          window.__avTraceAudioContext = audio;
          const destination = audio.createMediaStreamDestination();
          const bytes = Uint8Array.from(atob(audioBase64), char => char.charCodeAt(0));
          const decoded = await audio.decodeAudioData(bytes.buffer.slice(0));
          const lead = audioLeadSec;
          const buffer = audio.createBuffer(1, Math.ceil((lead + decoded.duration + 40) * decoded.sampleRate), decoded.sampleRate);
          buffer.copyToChannel(decoded.getChannelData(0), 0, Math.round(lead * decoded.sampleRate));
          const player = audio.createBufferSource();
          player.buffer = buffer;
          player.connect(destination);
          await audio.resume();
          player.start();
          window.__avTraceInput = {startMs: performance.now() + lead * 1000,
            endMs: performance.now() + (lead + decoded.duration) * 1000};
          return destination.stream;
        };
      }
      if (iceAll) {
        const NativePeer = window.RTCPeerConnection;
        window.RTCPeerConnection = class extends NativePeer {
          constructor(config = {}) {
            super({...config, iceTransportPolicy: 'all'});
            window.__avTracePeer = this;
          }
        };
      }
      const NativeWebSocket = window.WebSocket;
      window.WebSocket = class extends NativeWebSocket {
        constructor(...args) {
          super(...args);
          this.addEventListener('message', event => {
            if (typeof event.data !== 'string') return;
            let message;
            try { message = JSON.parse(event.data); } catch { return; }
            const type = message.type;
            const action = type === 'action' ? message.name : null;
            if (action === 'USER_SPEECH_START') window.__avTracePhase = 'user_speech';
            if (action === 'COMMIT' || type === 'asr_final') window.__avTracePhase = 'response_wait';
            if (type === 'bot_speaking') window.__avTracePhase = 'avatar_speech';
            if (type === 'avatar_status' && message.state === 'idle'
                && window.__avTracePhase === 'avatar_speech') window.__avTracePhase = 'post_speech';
            if (action || ['asr_final', 'bot_speaking', 'bot_done', 'avatar_status'].includes(type)) {
              window.__avTraceEvents.push({atMs: performance.now(), type, action,
                state: type === 'avatar_status' ? message.state : null});
            }
          });
        }
      };
    }, {iceAll: process.env.AV_TRACE_ICE_ALL === '1', audioBase64,
      audioLeadSec: Number(process.env.AV_TRACE_AUDIO_LEAD_SEC || 3)});
    await page.goto(url);
    if (process.env.AV_TRACE_START_SELECTOR) {
      await page.locator(process.env.AV_TRACE_START_SELECTOR).click();
    }
    try {
      await page.waitForFunction(selector => {
        const video = document.querySelector(selector);
        return video && video.videoWidth > 0 && video.requestVideoFrameCallback;
      }, selector, {timeout: Number(process.env.AV_TRACE_CONNECT_TIMEOUT_MS || 30000)});
    } catch (error) {
      const state = await page.evaluate(selector => ({
        status: document.querySelector('#status')?.textContent || '',
        peer: window.__avTracePeer?.connectionState || null,
        ice: window.__avTracePeer?.iceConnectionState || null,
        videoWidth: document.querySelector(selector)?.videoWidth || 0,
        pageText: document.body.innerText.slice(0, 180),
        startDisabled: document.querySelector('#start')?.disabled,
        events: window.__avTraceEvents,
        input: window.__avTraceInput,
        audioState: window.__avTraceAudioContext?.state,
      }), selector);
      console.error(JSON.stringify({...state, pageErrors}));
      throw error;
    }
    await page.evaluate(({selector, sourceWidth, sourceHeight}) => {
      const video = document.querySelector(selector);
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext('2d', {willReadFrequently: true});
      window.__avTraceFrames = [];
      const readMarker = () => {
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        let value = 0n;
        for (let bit = 0; bit < 64; bit++) {
          const row = Math.floor(bit / 8), column = bit % 8;
          const x = Math.min(canvas.width - 1, Math.round((column * 4 + 2) * canvas.width / sourceWidth));
          const y = Math.min(canvas.height - 1, Math.round((row * 4 + 2) * canvas.height / sourceHeight));
          const pixel = context.getImageData(x, y, 1, 1).data;
          value = (value << 1n) | BigInt((pixel[0] + pixel[1] + pixel[2]) / 3 >= 128);
        }
        if (Number(value >> 48n) !== 0xA5C3) return null;
        return {runCode: Number((value >> 32n) & 0xFFFFn), index: Number(value & 0xFFFFFFFFn)};
      };
      const observe = (now, metadata) => {
        window.__avTraceFrames.push({atMs: now, rtpTimestamp: metadata.rtpTimestamp ?? null,
          mediaTime: metadata.mediaTime, marker: readMarker(),
          phase: window.__avTracePhase,
          status: document.querySelector('#status')?.textContent || ''});
        video.requestVideoFrameCallback(observe);
      };
      video.requestVideoFrameCallback(observe);
    }, {selector, sourceWidth, sourceHeight});
    await page.waitForTimeout(durationMs);
    const {frames, events, input, audioState} = await page.evaluate(() => ({
      frames: window.__avTraceFrames, events: window.__avTraceEvents,
      input: window.__avTraceInput, audioState: window.__avTraceAudioContext?.state,
    }));
    if (process.env.AV_TRACE_OUTPUT) fs.writeFileSync(process.env.AV_TRACE_OUTPUT, JSON.stringify(frames));
    const seen = new Set();
    let duplicate = 0, unreadable = 0, maxGapMs = 0;
    for (let i = 0; i < frames.length; i++) {
      const frame = frames[i];
      if (i) maxGapMs = Math.max(maxGapMs, frame.atMs - frames[i - 1].atMs);
      if (!frame.marker) { unreadable++; continue; }
      const key = `${frame.marker.runCode}:${frame.marker.index}`;
      if (seen.has(key)) duplicate++;
      seen.add(key);
    }
    const phases = {};
    for (let i = 1; i < frames.length; i++) {
      if (frames[i - 1].phase !== frames[i].phase) continue;
      const name = frames[i].phase;
      phases[name] ||= {frames: 0, maxGapMs: 0};
      phases[name].frames++;
      phases[name].maxGapMs = Math.max(phases[name].maxGapMs,
        Math.round(frames[i].atMs - frames[i - 1].atMs));
    }
    console.log(JSON.stringify({frames: frames.length, unique: seen.size, duplicate, unreadable,
      maxGapMs: Math.round(maxGapMs), phases, events, input, audioState}));
    const missingTurn = process.env.AV_TRACE_REQUIRE_TURN === '1'
      && !['user_speech', 'response_wait', 'avatar_speech', 'post_speech']
        .every(phase => phases[phase]?.frames);
    if (!frames.length || duplicate || unreadable || maxGapMs > gapLimitMs || missingTurn) process.exitCode = 1;
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });
