// Browser-side WebRTC receive probe for the dh5 digital-human demo.
//
// Measures what a real browser actually presents, which server-side probes
// cannot see: inbound RTP loss/jitter, jitter-buffer delay, freeze counters,
// the selected ICE candidate type, and the presented-frame interval from
// requestVideoFrameCallback.
//
// Requires playwright-core plus a cached Chromium:
//   npm i playwright-core && npx playwright install chromium
//
//   node engine/tests/browser_probe.mjs <url> <seconds> <ice:auto|relay|all> [out.json]
//
// MAP_HOST=<ip> pins the hostname to an address, bypassing DNS (useful when a
// local proxy hijacks resolution). VOICE_WAV and CHROME_PATH override the
// defaults below. A run against the loopback/LAN address measures the server
// and renderer alone; a run through the public address adds the real WAN.
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const [, , urlArg = "https://dh5.0xii.com/", secArg = "40", iceArg = "auto", outArg = ""] =
  process.argv;
const seconds = Number(secArg);
const CHROME =
  process.env.CHROME_PATH ||
  `${process.env.HOME}/.cache/ms-playwright/chromium-1161/chrome-linux/chrome`;
const VOICE =
  process.env.VOICE_WAV || path.join(here, "..", "assets", "voice.wav");

const browser = await chromium.launch({
  executablePath: CHROME,
  headless: true,
  args: [
    "--no-sandbox",
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${VOICE}`,
    "--autoplay-policy=no-user-gesture-required",
    "--ignore-certificate-errors",
    ...(process.env.MAP_HOST
      ? [`--host-resolver-rules=MAP dh5.0xii.com ${process.env.MAP_HOST}`]
      : []),
  ],
});
const context = await browser.newContext({
  permissions: ["microphone"],
  ignoreHTTPSErrors: true,
});
const page = await context.newPage();
const consoleLines = [];
page.on("console", (m) => consoleLines.push(`${m.type()}: ${m.text()}`.slice(0, 300)));
page.on("pageerror", (e) => consoleLines.push(`pageerror: ${String(e).slice(0, 300)}`));
page.on("websocket", (ws) => {
  if (ws.url().includes("/ws")) consoleLines.push(`ws open ${ws.url()}`);
});

await page.addInitScript(
  ([ice]) => {
    window.__forceIce = ice === "auto" ? null : ice;
    const Orig = window.RTCPeerConnection;
    window.__pcs = [];
    window.RTCPeerConnection = class extends Orig {
      constructor(config = {}) {
        const cfg = { ...config };
        if (window.__forceIce) cfg.iceTransportPolicy = window.__forceIce;
        super(cfg);
        window.__pcs.push(this);
      }
    };
    window.RTCPeerConnection.prototype = Orig.prototype;
    window.__vf = [];
    const hook = setInterval(() => {
      const v = document.querySelector("#avatar");
      if (!v || !v.srcObject || v.__hooked) return;
      v.__hooked = true;
      clearInterval(hook);
      const cb = (now) => {
        window.__vf.push(now);
        v.requestVideoFrameCallback(cb);
      };
      v.requestVideoFrameCallback(cb);
    }, 250);
  },
  [iceArg],
);

const result = {
  url: urlArg,
  ice: iceArg,
  connectionState: null,
  connectedAt: null,
  video: null,
  audio: null,
  candidate: null,
  frames: null,
  console: consoleLines,
};

try {
  await page.goto(urlArg, { waitUntil: "domcontentloaded", timeout: 30000 });
  await page.click("#start", { timeout: 15000 });
  const t0 = Date.now();
  await page.waitForFunction(
    () => window.__pcs?.[0]?.connectionState === "connected",
    null,
    { timeout: 45000 },
  );
  result.connectedAt = (Date.now() - t0) / 1000;

  const snap = async () =>
    page.evaluate(async () => {
      const pc = window.__pcs[0];
      const byId = {};
      (await pc.getStats()).forEach((r) => (byId[r.id] = r));
      const out = { video: {}, audio: {}, candidate: {}, state: pc.connectionState };
      for (const r of Object.values(byId)) {
        if (r.type === "inbound-rtp" && r.kind === "video") out.video = r;
        if (r.type === "inbound-rtp" && r.kind === "audio") out.audio = r;
        if (r.type === "candidate-pair" && r.selected) {
          const l = byId[r.localCandidateId] || {};
          const rem = byId[r.remoteCandidateId] || {};
          out.candidate = {
            local: `${l.candidateType}/${l.protocol}`,
            remote: `${rem.candidateType}/${rem.protocol}`,
            currentRoundTripTime: r.currentRoundTripTime,
            availableOutgoingBitrate: r.availableOutgoingBitrate,
          };
        }
      }
      return out;
    });

  await page.waitForTimeout(Math.max(0, seconds * 1000 - (Date.now() - t0)));
  const end = await snap();
  result.connectionState = end.state;
  result.candidate = end.candidate;
  const pick = (r, keys) => Object.fromEntries(keys.map((k) => [k, r[k] ?? null]));
  const vkeys = ["packetsReceived","packetsLost","jitter","framesDecoded","framesDropped",
    "framesReceived","freezeCount","totalFreezesDuration","jitterBufferDelay",
    "jitterBufferEmittedCount","nackCount","pliCount","bytesReceived","frameWidth","frameHeight"];
  const akeys = ["packetsReceived","packetsLost","jitter","jitterBufferDelay",
    "jitterBufferEmittedCount","concealedSamples","totalAudioEnergy","bytesReceived"];
  result.video = { ...pick(end.video, vkeys), fps: end.video.framesPerSecond ?? null };
  result.audio = pick(end.audio, akeys);
  result.videoJitterBufferMs =
    end.video.jitterBufferEmittedCount > 0
      ? Math.round((end.video.jitterBufferDelay / end.video.jitterBufferEmittedCount) * 1000)
      : null;

  const present = await page.evaluate(() => {
    const f = window.__vf;
    if (f.length < 3) return { count: f.length };
    const gaps = [];
    for (let i = 1; i < f.length; i++) gaps.push({ ms: f[i] - f[i - 1], at: (f[i - 1] - f[0]) / 1000 });
    const sorted = gaps.map((g) => g.ms).sort((a, b) => a - b);
    const q = (p) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
    return {
      count: f.length,
      spanSec: (f[f.length - 1] - f[0]) / 1000,
      presentedFps: (f.length - 1) / ((f[f.length - 1] - f[0]) / 1000),
      p50ms: q(0.5), p95ms: q(0.95), p99ms: q(0.99), maxMs: sorted[sorted.length - 1],
      gapsOver100ms: gaps.filter((g) => g.ms > 100).length,
      gapsOver200ms: gaps.filter((g) => g.ms > 200).length,
      worst: gaps.sort((a, b) => b.ms - a.ms).slice(0, 6),
    };
  });
  result.frames = present;
} catch (err) {
  result.error = String(err).slice(0, 500);
} finally {
  result.console = consoleLines.slice(-25);
  const text = JSON.stringify(result, null, 2);
  console.log(text);
  if (outArg) fs.writeFileSync(outArg, text);
  await browser.close();
}
