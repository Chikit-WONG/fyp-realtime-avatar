const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

// Execute the real browser declarations and handlers. Only devices, the DOM,
// timers and JPEG decoding are replaced; no copied playback implementation.
const appPath = path.resolve(__dirname, '../web/app.js');
const source = fs.readFileSync(appPath, 'utf8');
const boundary = source.indexOf('  // ------------------------------------------------------------------ mic');
assert.ok(boundary > 0);
const instrumented = source.slice(0, boundary)
  + '\n globalThis.inspectApp = code => eval(code);\n})();';

function harness() {
  let nextId = 1;
  const timers = new Map(), rafs = new Map(), sources = [], drawings = [], deferred = [];
  const nodes = new Map();
  const makeNode = () => ({
    style: {}, children: [], dataset: {}, classList: { add() {}, remove() {} },
    textContent: '', currentTime: 0, width: 0, height: 0,
    prepend(x) { this.children.unshift(x); }, appendChild() {}, removeAttribute() {},
    pause() {}, load() {}, addEventListener() {}, removeEventListener() {},
    getContext: () => ({ drawImage: bitmap => drawings.push(bitmap) }),
  });
  const audio = {
    currentTime: 0, sampleRate: 24000, state: 'running', destination: {},
    createBuffer(_channels, size, rate) {
      return { duration: size / rate, getChannelData: () => new Float32Array(size) };
    },
    createBufferSource() {
      const s = { connect() {}, start(at) { this.at = at; }, stop() { this.stopped = true; } };
      sources.push(s); return s;
    },
  };
  const context = vm.createContext({
    ArrayBuffer, DataView, Uint8Array, Int16Array, Float32Array, Blob, URLSearchParams,
    window: {}, location: { hostname: 'dh2.0xii.com', search: '?lang=hi' },
    document: {
      getElementById(id) { if (!nodes.has(id)) nodes.set(id, makeNode()); return nodes.get(id); },
      createElement: makeNode,
      querySelectorAll() { return []; },
    },
    fetch: async () => ({ ok: true, json: async () => ({ speakers: [], default: '' }) }),
    performance: { now: () => audio.currentTime * 1000 },
    setTimeout(fn, delay) { const id = nextId++; timers.set(id, { fn, delay }); return id; },
    clearTimeout(id) { timers.delete(id); }, clearInterval() {},
    requestAnimationFrame(fn) { const id = nextId++; rafs.set(id, fn); return id; },
    cancelAnimationFrame(id) { rafs.delete(id); },
    createImageBitmap: async () => {
      const bitmap = { closed: false, close() { this.closed = true; } };
      if (context.pauseDecode) return new Promise(resolve => deferred.push({ resolve, bitmap }));
      return bitmap;
    },
    __audio: audio,
  });
  vm.runInContext(instrumented, context, { filename: appPath });
  const run = context.inspectApp;
  run('audioCtx = __audio; startAvatarPush("run-1"); avatarPersistent = true;');
  // Lives past the instrumented boundary, like the real DOM wiring.
  run('refreshVoices = () => {};');
  const state = () => JSON.parse(run(`JSON.stringify({
    awaiting: avatarAwaitingEpoch, held: pcmHoldSec(), epoch: avatarFrameEpoch,
    head: playHead, clock: avatarClockPts(), display: avatarDisplay,
    pts: avatarFrames.map(f => f.pts), drawn: avatarDrawnIndex,
    generation: avatarPlayerGeneration, decodeGeneration: avatarDecodeGeneration,
    blocked: pcmBlocked, botDone: botDonePending, active: activeSources.size
  })`));
  function handle(message) { context.__message = message; run('handle(__message)'); }
  function begin(offset = 10, seq = 1) {
    handle({ type: 'avatar_status', state: 'streaming_audio', run_id: 'run-1', pts_offset_ms: offset * 1000, turn_seq: seq });
    handle({ type: 'avatar_audio_start', transport: 'push', persistent: true, run_id: 'run-1', pts_offset_ms: offset * 1000, lead_ms: 80, turn_seq: seq });
  }
  function pcm(seconds, force = false) {
    context.__pcm = new ArrayBuffer(Math.round(seconds * 24000) * 2);
    context.__force = force; run('playPCM(__pcm, 24000, __force)');
  }
  async function frame(pts, index = Math.round(pts * 20)) {
    const bytes = new ArrayBuffer(21), v = new DataView(bytes);
    v.setUint32(0, 0x41564631); v.setUint32(4, index); v.setUint32(8, Math.round(pts * 1000));
    v.setUint16(12, 16); v.setUint16(14, 16); v.setUint32(16, 1);
    context.__record = bytes; run('onFrameRecord(__record)');
    await Promise.resolve(); await Promise.resolve();
  }
  async function frames(start, count) { for (let i = 0; i < count; i++) await frame(start + i / 20); }
  function tick() {
    const [id, fn] = rafs.entries().next().value;
    rafs.delete(id); fn();
  }
  function timeout(delay) {
    const match = [...timers].find(([, value]) => value.delay === delay);
    assert.ok(match, `timer ${delay} exists`);
    timers.delete(match[0]); match[1].fn();
  }
  return { run, state, begin, pcm, frame, frames, handle, tick, timeout, audio,
    timers, sources, drawings, context, deferred };
}

const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} ~= ${expected}`);

test('speech gate keeps live listening frames moving without consuming mouth frames', async () => {
  const h = harness();
  await h.frame(1, 20); await h.frame(1.05, 21); await h.frame(1.1, 22);
  h.begin(2);
  await h.frame(2, 40); await h.frame(2.05, 41);
  h.tick();
  assert.equal(h.state().drawn, 20);
  h.audio.currentTime = .08; h.tick();
  assert.equal(h.state().drawn, 21);
  assert.deepEqual(h.state().pts.slice(-2), [2, 2.05]);
  assert.equal(h.state().awaiting, true);
});

test('thin listening buffer holds its last forward pose without replaying old frames', async () => {
  const h = harness();
  await h.frame(1, 20); await h.frame(1.05, 21); await h.frame(1.1, 22);
  h.begin(2);
  await h.frame(2, 40); await h.frame(2.05, 41);
  h.tick();
  h.audio.currentTime = .08; h.tick();
  h.audio.currentTime = .24; h.tick();
  h.audio.currentTime = .30; h.tick();
  assert.equal(h.state().drawn, 22);
  h.audio.currentTime = .60; h.tick();
  assert.equal(h.state().drawn, 22, 'old listening poses are not replayed');
  assert.deepEqual(h.state().pts.slice(-2), [2, 2.05]);
});

test('user listening discards an old lip-tail head and resumes fresh idle frames', async () => {
  const h = harness();
  h.run("avatarDisplay = 'listen'; avatarLipUntilPts = 2; avatarDrawnIndex = 38;");
  await h.frame(1.95, 39); await h.frame(2.05, 41); await h.frame(2.1, 42);
  h.tick();
  assert.equal(h.state().drawn, 41);
  assert.deepEqual(h.state().pts, [2.05, 2.1]);
});

test('old idle frame cannot release 160 ms of held speech', async () => {
  const h = harness(); h.begin(); h.pcm(.16); await h.frame(2.5);
  assert.equal(h.sources.length, 0); assert.equal(h.state().awaiting, true); near(h.state().held, .16);
});

test('first mouth frame alone and a discontinuous future frame cannot bypass lookahead', async () => {
  const h = harness(); h.begin(); h.pcm(.16); await h.frame(10); await h.frame(11);
  assert.equal(h.sources.length, 0); assert.equal(h.run('lipsFrameReady(10)'), false);
});

test('RAF during buffering keeps all speech-start frames when no idle ring exists', async () => {
  const h = harness(); h.begin(); h.pcm(.2); await h.frames(10, 9);
  h.tick(); h.audio.currentTime = .2; h.tick(); h.audio.currentTime = 2; h.tick();
  near(h.state().pts[0], 10); assert.equal(h.state().drawn, -1);
  await h.frames(10.45, 18); assert.equal(h.sources.length, 1); assert.equal(h.state().awaiting, false);
});

test('an old idle frame plus advancing idle wall clock cannot consume speech before the gate opens', async () => {
  const h = harness(); await h.frame(9.5); h.begin(); h.pcm(.2); await h.frames(10, 9);
  h.tick(); h.audio.currentTime = 2; h.tick(); h.audio.currentTime = 5; h.tick();
  assert.equal(h.state().drawn, 190); assert.ok(h.state().pts.includes(10));
  await h.frames(10.45, 10); assert.equal(h.sources.length, 1); assert.equal(h.state().awaiting, false);
});

test('continuous decoded lookahead releases held packets once and preserves PCM duration', async () => {
  const h = harness(); h.begin(); h.pcm(.04); h.pcm(.12); await h.frames(10, 19);
  assert.equal(h.sources.length, 2); near(h.sources[0].at, .08); near(h.sources[1].at, .12);
  near(h.state().head, .24); assert.equal(h.state().awaiting, false); near(h.state().held, 0);
  await h.frame(11); assert.equal(h.sources.length, 2);
});

test('the 80 ms scheduling lead does not display a future mouth frame before the audio starts', async () => {
  const h = harness(); h.begin(); await h.frames(10, 19); h.pcm(.2); h.tick();
  near(h.state().clock, 9.92); assert.equal(h.state().drawn, -1);
  h.audio.currentTime = .08; h.tick(); near(h.state().clock, 10); assert.equal(h.state().drawn, 200);
});

test('ready pictures still wait for 160 ms while PCM is incomplete', async () => {
  const h = harness(); h.begin(); await h.frames(10, 19); h.pcm(.12);
  assert.equal(h.sources.length, 0); h.pcm(.04); assert.equal(h.sources.length, 2);
});

test('mouth-frame timeout releases held speech in audio-only mode', async () => {
  const h = harness(); h.begin(); h.pcm(.2, true); await h.frame(2.5); h.timeout(2800);
  assert.equal(h.sources.length, 1); assert.equal(h.state().awaiting, false);
  assert.equal(h.state().display, 'listen'); near(h.state().held, 0);
  await h.frames(10, 19); assert.equal(h.sources.length, 1);
});

test('server frame failure event immediately releases held speech', () => {
  const h = harness(); h.begin(); h.pcm(.2);
  h.handle({ type: 'avatar_audio_fallback', run_id: 'run-1', message: 'video failed' });
  assert.equal(h.sources.length, 1); assert.equal(h.state().awaiting, false);
  assert.equal(h.state().display, 'listen'); near(h.state().held, 0);
});

test('bot_done releases a complete 120 ms reply only after its own frames cover the tail', async () => {
  const h = harness(); h.begin(); h.pcm(.12); await h.frame(10);
  h.handle({ type: 'bot_done' }); assert.equal(h.sources.length, 0);
  await h.frames(10.05, 2); assert.equal(h.sources.length, 1); near(h.sources[0].buffer.duration, .12);
});

test('bot_done with no PCM does not leave the playback acknowledgement waiting forever', () => {
  const h = harness(); h.begin(); h.handle({ type: 'bot_done' });
  assert.equal(h.state().awaiting, false); assert.equal(h.state().botDone, false);
});

test('terminal avatar status does not discard a pending short reply gate', async () => {
  const h = harness(); h.begin(); h.pcm(.12);
  h.handle({ type: 'avatar_done', persistent: true, state: 'completed', run_id: 'run-1' });
  assert.equal(h.state().awaiting, true); assert.equal(h.sources.length, 0);
  h.handle({ type: 'bot_done' }); await h.frames(10, 3); assert.equal(h.sources.length, 1);
});

test('PCM underrun freezes the actual renderer before future mouth frames are consumed', async () => {
  const h = harness(); h.begin(); await h.frames(10, 30); h.pcm(.2);
  h.audio.currentTime = .8; h.tick();
  near(h.state().clock, 10.2); near(h.state().pts[0], 10.2);
  assert.ok(h.state().pts.includes(10.25));
  h.audio.currentTime = 1.5; h.tick(); near(h.state().clock, 10.2); near(h.state().pts[0], 10.2);
  h.pcm(.3); near(h.sources[1].at, 1.52); near(h.state().clock, 10.2);
  h.tick(); near(h.state().pts[0], 10.2);
  h.audio.currentTime = 1.62; h.tick(); near(h.state().clock, 10.3); near(h.state().pts[0], 10.3);
});

test('continuous packets and a packet arriving 10 ms before the queue ends do not shift the clock', async () => {
  const h = harness(); h.begin(); await h.frames(10, 30); h.pcm(.2);
  const epoch = h.state().epoch;
  h.audio.currentTime = .27; h.pcm(.3); near(h.sources[1].at, .28); near(h.state().epoch, epoch);
  h.audio.currentTime = .4; h.pcm(.1); near(h.sources[2].at, .58); near(h.state().epoch, epoch);
  h.audio.currentTime = .5; near(h.state().clock, 10.42);
});

test('audio completion uses its media endpoint rather than delayed callback wall time', async () => {
  const h = harness(); h.begin(); await h.frames(10, 19); h.pcm(.2);
  h.handle({ type: 'bot_done' }); h.audio.currentTime = 1;
  h.sources[0].onended(); h.run('schedulePlaybackDone()');
  near(h.run('avatarLipUntilPts'), 10.2); assert.equal(h.state().display, 'listen');
  assert.equal(h.state().botDone, false);
});

test('interrupt removes held PCM and its timeout; late old frames cannot restart it', async () => {
  const h = harness(); h.begin(); h.pcm(.2); const timeout = [...h.timers.values()].find(t => t.delay === 2800).fn;
  h.handle({ type: 'interrupt', hard: true, turn_seq: 1 });
  await h.frames(10, 19); timeout();
  assert.equal(h.sources.length, 0); assert.equal(h.state().held, 0); assert.equal(h.state().awaiting, false);
});

test('speech detection before confirmed barge-in cannot bypass or discard held PCM', async () => {
  const h = harness(); h.begin(); h.pcm(.12);
  h.handle({ type: 'action', name: 'USER_SPEECH_START' }); h.pcm(.08);
  assert.equal(h.state().awaiting, true); near(h.state().held, .2); assert.equal(h.sources.length, 0);
  await h.frames(10, 19); assert.equal(h.sources.length, 2); near(h.state().head, .28);
});

test('idle notification during a genuine PCM gap cannot clear the paused clock', async () => {
  const h = harness(); h.begin(); await h.frames(10, 30); h.pcm(.2);
  h.audio.currentTime = .8; h.sources[0].onended();
  assert.equal(h.state().active, 0);
  h.handle({ type: 'avatar_status', state: 'idle', run_id: 'run-1' });
  h.handle({ type: 'action', name: 'USER_SPEECH_START' });
  assert.equal(h.state().display, 'sync'); near(h.state().clock, 10.2);
  h.pcm(.3); h.audio.currentTime = .92; h.tick(); near(h.state().clock, 10.3);
});

test('confirmed interrupt still stops scheduled sources and switches to listening', async () => {
  const h = harness(); h.begin(); await h.frames(10, 19); h.pcm(.2);
  h.handle({ type: 'interrupt', hard: true, turn_seq: 1 });
  assert.equal(h.sources[0].stopped, true); assert.equal(h.state().display, 'listen');
  assert.equal(h.state().epoch, null); assert.equal(h.state().active, 0);
});

test('next turn cannot inherit old held PCM or use the previous turn mouth frames', async () => {
  const h = harness(); h.begin(); h.pcm(.2); h.begin(20, 2); h.pcm(.3);
  await h.frames(10, 19); assert.equal(h.sources.length, 0); near(h.state().held, .3);
  await h.frames(20, 19); assert.equal(h.sources.length, 1); near(h.sources[0].buffer.duration, .3);
});

test('rotation rejects an asynchronous old-run JPEG without stopping the existing render loop', async () => {
  const h = harness(); await h.frames(1, 16); h.tick();
  assert.ok(h.state().drawn >= 0); const generation = h.state().generation;
  h.context.pauseDecode = true; await h.frame(600);
  assert.equal(h.deferred.length, 1);
  h.handle({ type: 'avatar_stream_ready', transport: 'push', persistent: true, run_id: 'run-2' });
  h.deferred[0].resolve(h.deferred[0].bitmap); await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  assert.equal(h.deferred[0].bitmap.closed, true); assert.deepEqual(h.state().pts, []);
  assert.equal(h.state().generation, generation);
  h.context.pauseDecode = false; await h.frames(1, 16); h.tick(); assert.ok(h.state().drawn >= 0);
});

test('a run change before any frame is drawn clears old held PCM and its timer', () => {
  const h = harness(); h.begin(); h.pcm(.2); assert.equal(h.state().drawn, -1);
  h.handle({ type: 'avatar_stream_ready', transport: 'push', persistent: true, run_id: 'run-2' });
  assert.equal(h.state().held, 0); assert.equal(h.state().awaiting, false);
  assert.equal([...h.timers.values()].some(t => t.delay === 2800), false);
});

test('HLS PCM keeps its existing media skip and 20 ms scheduling lead', () => {
  const h = harness(); h.run('avatarTransport="hls"; avatarSyncPending=true; els.avatarVideo.currentTime=.1;');
  h.pcm(.2); assert.equal(h.sources.length, 1); near(h.sources[0].buffer.duration, .08); near(h.sources[0].at, .02);
  h.audio.currentTime = .095; h.pcm(.1); near(h.sources[1].at, .115);
});

test('startup metrics retain their explanatory labels', () => {
  assert.ok(source.includes('连续对话沿用启动记录'));
  assert.ok(source.includes('不是本轮新测'));
});

test('first play opens on the reduced lookahead instead of waiting out the full buffer', async () => {
  const h = harness();
  near(h.run('lipsFirstLookaheadSec'), 0.48);
  h.begin(); h.pcm(.2);
  await h.frames(10, 9);
  assert.equal(h.sources.length, 0, '0.45s of mouth frames still holds');
  await h.frames(10.45, 1);
  assert.equal(h.sources.length, 1, '0.50s releases while the full 0.80s would not');
  assert.equal(h.state().awaiting, false);
  assert.equal(h.run('lipsFrameReady(10, LIPS_LOOKAHEAD_SEC)'), false);
});

test('client reports the lip-buffer wait it added after the server cue', async () => {
  const h = harness();
  h.run("globalThis.__sent = []; ws = { readyState: 1, send: s => __sent.push(JSON.parse(s)) };");
  h.audio.currentTime = 1;
  h.begin(10, 7);
  h.audio.currentTime = 1.35;
  h.pcm(.2);
  await h.frames(10, 10);
  const sent = JSON.parse(h.run('JSON.stringify(__sent)'));
  assert.equal(sent.length, 1);
  assert.deepEqual(sent[0], {
    type: 'client_timing', turn_seq: 7, lip_wait_ms: 350, lookahead_ms: 480,
  });
});

test('hello client tuning from the server overrides the built-in lookahead', async () => {
  const h = harness();
  near(h.run('LIPS_LOOKAHEAD_SEC'), 0.80, 'LAN default before hello');
  h.handle({ type: 'hello', sid: 's1', tts_sample_rate: 24000, frame_samples: 1280,
    components: {}, voice: {}, client: {
      lips_lookahead_sec: 1.0, lips_first_lookahead_sec: 0.25,
      lips_lookahead_stall_ms: 300, lips_lookahead_clean_ms: 90,
      lips_lookahead_decay_sec: 0.2,
    } });
  near(h.run('LIPS_LOOKAHEAD_SEC'), 1.0);
  near(h.run('LIPS_FIRST_LOOKAHEAD_SEC'), 0.25);
  near(h.run('lipsFirstLookaheadSec'), 0.25);
  assert.equal(h.run('LIPS_LOOKAHEAD_STALL_MS'), 300);
  assert.equal(h.run('LIPS_LOOKAHEAD_CLEAN_MS'), 90);
  near(h.run('LIPS_LOOKAHEAD_DECAY_SEC'), 0.2);
});

test('hello zeros keep the built-in lookahead', async () => {
  const h = harness();
  h.handle({ type: 'hello', sid: 's1', tts_sample_rate: 24000, frame_samples: 1280,
    components: {}, voice: {}, client: {
      lips_lookahead_sec: 0, lips_first_lookahead_sec: 0,
      lips_lookahead_stall_ms: 0, lips_lookahead_clean_ms: 0, lips_lookahead_decay_sec: 0,
    } });
  near(h.run('LIPS_LOOKAHEAD_SEC'), 0.80);
  near(h.run('lipsFirstLookaheadSec'), 0.48);
  assert.equal(h.run('LIPS_LOOKAHEAD_STALL_MS'), 250);
});

test('a stalled turn puts the full lookahead back for the next turn', async () => {
  const h = harness();
  h.begin(10, 1); h.pcm(.2);
  await h.frames(10, 19);
  assert.equal(h.sources.length, 1);
  h.pcm(2);                       // 音频排到 2.28s，画面还停在 10.90s
  h.audio.currentTime = 2.0;
  h.tick();
  assert.ok(h.run('avatarTurnMaxLagMs') >= 250);
  near(h.run('lipsFirstLookaheadSec'), 0.80, 'stall restores the full lookahead');

  // Turn 1's audio is already playing; the next turn must not add another
  // source until the mouth buffer reaches the restored full lookahead.
  const playing = h.sources.length;
  h.begin(20, 2); h.pcm(.2);
  await h.frames(20, 10);
  assert.equal(h.sources.length, playing, '0.50s no longer releases');
  await h.frames(20.5, 7);        // continuous with the previous batch
  assert.equal(h.sources.length, playing + 1);
});
