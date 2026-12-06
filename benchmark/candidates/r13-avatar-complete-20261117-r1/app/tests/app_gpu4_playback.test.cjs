const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

// Execute the real browser declarations and handlers. Only devices, the DOM,
// timers and JPEG decoding are replaced; no copied playback implementation.
const appPath = path.resolve(__dirname, '../web/app-gpu4.js');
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
    },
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
  const state = () => JSON.parse(run(`JSON.stringify({
    awaiting: avatarAwaitingEpoch, held: pcmHoldSec(), epoch: avatarFrameEpoch,
    head: playHead, clock: avatarFrameEpoch == null ? null : audioCtx.currentTime - avatarFrameEpoch, display: avatarDisplay,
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

test('GPU4 playback keeps the listening loop visible while mouth frames buffer', () => {
  const h = harness();
  h.begin();
  assert.equal(h.state().awaiting, true);
  assert.equal(h.state().display, 'listen');
});

test('GPU4 playback releases held speech when the server reports frame failure', () => {
  const h = harness();
  h.begin(); h.pcm(.2);
  assert.equal(h.sources.length, 0);
  assert.ok(h.state().held > 0);
  h.handle({ type: 'avatar_audio_fallback', run_id: 'run-1', message: 'video failed' });
  assert.equal(h.state().held, 0);
  assert.equal(h.state().awaiting, false);
  assert.equal(h.sources.length, 1);
  assert.equal(h.run('els.avatarStatus.textContent'), 'video failed');
});

test('GPU4 playback keeps rendering new frames after a persistent run rotates', async () => {
  const h = harness();
  await h.frames(1, 8); h.tick();
  assert.ok(h.state().drawn >= 0);
  const drawingsBeforeRotation = h.drawings.length;
  const generation = h.state().generation;
  h.context.pauseDecode = true; await h.frame(600);
  h.handle({ type: 'avatar_stream_ready', transport: 'push', persistent: true, run_id: 'run-2' });
  h.deferred[0].resolve(h.deferred[0].bitmap);
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  assert.equal(h.deferred[0].bitmap.closed, true);
  assert.equal(h.state().generation, generation);
  h.context.pauseDecode = false;
  await h.frames(1, 8); h.tick();
  assert.ok(h.drawings.length > drawingsBeforeRotation);
});
