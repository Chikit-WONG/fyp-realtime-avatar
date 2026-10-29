// Measure frames actually painted by the Roadmap canvas in a real Chrome page.
// Start Chrome with --remote-debugging-port=9222, then run this with Node 20+.
const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9222';
const pageUrl = process.env.PROBE_URL || 'http://127.0.0.1:8100/?lang=hi&avdebug=1';
const seconds = Number(process.env.PROBE_SECONDS || 30);
const sendSample = process.env.PROBE_SAMPLE === '1';
const sampleIndex = Number(process.env.PROBE_SAMPLE_INDEX || 2);
const bargeAtMs = Number(process.env.PROBE_BARGE_AT_MS || 0);
const targets = await (await fetch(`${endpoint}/json/list`)).json();
const target = targets.find(item => item.type === 'page');
if (!target) throw new Error('Chrome has no debuggable page');

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve, { once: true });
  ws.addEventListener('error', reject, { once: true });
});
let nextId = 1;
const pending = new Map();
ws.addEventListener('message', event => {
  const payload = JSON.parse(event.data);
  if (!payload.id || !pending.has(payload.id)) return;
  const { resolve, reject } = pending.get(payload.id);
  pending.delete(payload.id);
  if (payload.error) reject(new Error(JSON.stringify(payload.error)));
  else resolve(payload.result);
});
function send(method, params = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

await send('Page.enable');
await send('Runtime.enable');
await send('Page.addScriptToEvaluateOnNewDocument', { source: `
  window.__avatarPaints = [];
  window.__avatarStates = [];
  setInterval(() => {
    if (window.__avatarDebug) window.__avatarStates.push({ t: performance.now(), ...window.__avatarDebug() });
  }, 100);
  const originalDrawImage = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (...args) {
    if (this.canvas && this.canvas.id === 'avatarCanvas') {
      window.__avatarPaints.push(performance.now());
    }
    return originalDrawImage.apply(this, args);
  };
` });
await send('Page.navigate', { url: pageUrl });
async function clickSample() {
  const location = await send('Runtime.evaluate', {
    expression: `(() => { const button = document.querySelector('#hiSamples .sample:nth-child(${sampleIndex}) button:nth-of-type(2)');
      if (!button) return null; button.scrollIntoView({block: 'center'});
      const rect = button.getBoundingClientRect();
      return {x: rect.left + rect.width / 2, y: rect.top + rect.height / 2}; })()`,
    returnByValue: true,
  });
  const point = location.result.value;
  if (!point) throw new Error('Hindi sample send button not available');
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', ...point, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...point, button: 'left', clickCount: 1 });
}
if (sendSample) {
  await new Promise(resolve => setTimeout(resolve, 5000));
  await clickSample();
  if (bargeAtMs > 5000) {
    await new Promise(resolve => setTimeout(resolve, bargeAtMs - 5000));
    await clickSample();
  }
}
await new Promise(resolve => setTimeout(resolve,
  Math.max(0, seconds * 1000 - (sendSample ? Math.max(5000, bargeAtMs) : 0))));
const result = await send('Runtime.evaluate', {
  expression: `JSON.stringify({paints: window.__avatarPaints || [], states: window.__avatarStates || [],
    now: performance.now(), visibility: document.visibilityState,
    avatarDebug: window.__avatarDebug?.(),
    status: document.getElementById('avatarStatus')?.textContent,
    canvasVisible: document.getElementById('avatarCanvas')?.style.display,
    recentLog: document.getElementById('log')?.textContent?.slice(-600)})`,
  returnByValue: true,
});
const value = JSON.parse(result.result.value);
const gaps = value.paints.slice(1).map((time, index) => time - value.paints[index]);
gaps.sort((a, b) => a - b);
const compactState = state => state && ({
  t: state.t, display: state.display, awaiting: state.awaiting,
  userTalking: state.userTalking, frameCount: state.frameCount,
  firstPts: state.firstPts, lastPts: state.lastPts,
  audioState: state.audioState, clockPts: state.clockPts,
});
const topGaps = value.paints.slice(1).map((time, index) => ({
  startMs: value.paints[index], endMs: time, durationMs: time - value.paints[index],
})).sort((a, b) => b.durationMs - a.durationMs).slice(0, 5).map(gap => ({
  ...gap,
  before: compactState(value.states.findLast(state => state.t <= gap.startMs)),
  after: compactState(value.states.find(state => state.t >= gap.endMs)),
}));
const talkingGaps = value.paints.slice(1).map((time, index) => ({
  startMs: value.paints[index], endMs: time, durationMs: time - value.paints[index],
})).filter(gap => {
  const before = value.states.findLast(state => state.t <= gap.startMs);
  const after = value.states.find(state => state.t >= gap.endMs);
  // A gap that merely ends at barge-in was not all spent with the user
  // talking. Keep it in topGaps, but don't label it a talking-only freeze.
  return before?.userTalking && after?.userTalking;
});
const syncMargins = value.states.filter(state => state.display === 'sync'
  && state.lastPts != null && state.clockPts != null)
  .map(state => (state.lastPts - state.clockPts) * 1000);
const firstAwaiting = value.states.find(state => state.awaiting);
const report = {
  pageUrl, seconds, sendSample, status: value.status, canvasVisible: value.canvasVisible,
  paintedFrames: value.paints.length,
  firstPaintMs: value.paints[0] ?? null,
  lastPaintMs: value.paints.at(-1) ?? null,
  tailNoPaintMs: value.paints.length ? value.now - value.paints.at(-1) : null,
  visibility: value.visibility, avatarDebug: value.avatarDebug, recentLog: value.recentLog,
  paintedSpanSec: value.paints.length > 1
    ? (value.paints.at(-1) - value.paints[0]) / 1000 : 0,
  gapP95Ms: gaps.length ? gaps[Math.min(gaps.length - 1, Math.floor(.95 * gaps.length))] : null,
  gapMaxMs: gaps.at(-1) ?? null,
  topGaps: topGaps.filter(gap => gap.durationMs > 150),
  gapsOver200Ms: gaps.filter(gap => gap > 200).length,
  gapsOver500Ms: gaps.filter(gap => gap > 500).length,
  talkingGapMaxMs: talkingGaps.length ? Math.max(...talkingGaps.map(gap => gap.durationMs)) : null,
  talkingGapsOver200Ms: talkingGaps.filter(gap => gap.durationMs > 200).length,
  phaseSamples: Object.fromEntries(['listen', 'latest', 'sync', 'hold'].map(phase => [
    phase, value.states.filter(state => state.display === phase).length,
  ])),
  userTalkingSamples: value.states.filter(state => state.userTalking).length,
  firstAwaiting: compactState(firstAwaiting),
  minSyncVideoMarginMs: syncMargins.length ? Math.min(...syncMargins) : null,
};
console.log(JSON.stringify(report, null, 2));
await send('Page.navigate', { url: 'about:blank' });
ws.close();
