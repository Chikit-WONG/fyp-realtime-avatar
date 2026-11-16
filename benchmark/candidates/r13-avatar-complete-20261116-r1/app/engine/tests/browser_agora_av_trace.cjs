// Read diagnostic AVF1 identities from the real Agora subscriber video.
const fs = require('node:fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const credentials = JSON.parse(fs.readFileSync(process.env.AV_TRACE_AGORA_CREDENTIALS, 'utf8'));
const sdkUrl = process.env.AGORA_SDK_URL || 'https://cdn.jsdelivr.net/npm/agora-rtc-sdk-ng@4.20.0/AgoraRTC_N-production.js';
const durationMs = Number(process.env.AV_TRACE_DURATION_MS || 25000);
const sourceWidth = Number(process.env.AV_TRACE_SOURCE_WIDTH || 512);
const sourceHeight = Number(process.env.AV_TRACE_SOURCE_HEIGHT || 832);

(async () => {
  const browser = await chromium.launch({headless: true, args: ['--autoplay-policy=no-user-gesture-required']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:18080/');
    await page.addScriptTag(process.env.AGORA_SDK_PATH
      ? {path: process.env.AGORA_SDK_PATH} : {url: sdkUrl});
    await page.evaluate(async credentials => {
      const stage = document.createElement('div');
      stage.id = 'av-lab-agora-stage';
      document.body.append(stage);
      window.__agoraEvents = [];
      const client = window.AgoraRTC.createClient({mode: 'live', codec: 'vp8'});
      window.__agoraClient = client;
      const subscribed = new Set();
      const subscribe = async (user, mediaType) => {
        if (mediaType !== 'video') return;
        const key = `${user.uid}:video`;
        if (subscribed.has(key)) return;
        subscribed.add(key);
        try {
          await client.subscribe(user, 'video');
          user.videoTrack.play(stage);
          window.__agoraEvents.push({type: 'subscribed', atMs: performance.now()});
        } catch (error) {
          subscribed.delete(key);
          window.__agoraEvents.push({type: 'subscribe-error', message: error.message});
        }
      };
      client.on('user-joined', user => window.__agoraEvents.push({type: 'joined', uid: String(user.uid)}));
      client.on('user-published', subscribe);
      await client.join(credentials.app_id, credentials.channel,
        credentials.viewer_token, Number(credentials.viewer_uid));
      await Promise.all(client.remoteUsers.filter(user => user.hasVideo)
        .map(user => subscribe(user, 'video')));
      window.__agoraSubscribeTimer = setInterval(() => {
        for (const user of client.remoteUsers) if (user.hasVideo) void subscribe(user, 'video');
      }, 500);
    }, credentials);
    try {
      await page.waitForFunction(() => {
        const video = document.querySelector('#av-lab-agora-stage video');
        return video && video.videoWidth > 0 && video.requestVideoFrameCallback;
      }, null, {timeout: 30000});
    } catch (error) {
      const state = await page.evaluate(() => ({
        events: window.__agoraEvents,
        users: window.__agoraClient?.remoteUsers.map(user => ({uid: String(user.uid), hasVideo: user.hasVideo})),
        videos: [...document.querySelectorAll('#av-lab-agora-stage video')].map(video => video.videoWidth),
      }));
      console.error(JSON.stringify({...state, pageErrors: errors}));
      throw error;
    }
    await page.evaluate(({sourceWidth, sourceHeight}) => {
      const video = document.querySelector('#av-lab-agora-stage video');
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext('2d', {willReadFrequently: true});
      window.__agoraFrames = [];
      const observe = (atMs, metadata) => {
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        let value = 0n;
        for (let bit = 0; bit < 64; bit++) {
          const row = Math.floor(bit / 8), column = bit % 8;
          const x = Math.min(canvas.width - 1, Math.round((column * 4 + 2) * canvas.width / sourceWidth));
          const y = Math.min(canvas.height - 1, Math.round((row * 4 + 2) * canvas.height / sourceHeight));
          const pixel = context.getImageData(x, y, 1, 1).data;
          value = (value << 1n) | BigInt((pixel[0] + pixel[1] + pixel[2]) / 3 >= 128);
        }
        const marker = Number(value >> 48n) === 0xA5C3
          ? {runCode: Number((value >> 32n) & 0xFFFFn), index: Number(value & 0xFFFFFFFFn)}
          : null;
        window.__agoraFrames.push({atMs, marker,
          rtpTimestamp: metadata.rtpTimestamp ?? null});
        video.requestVideoFrameCallback(observe);
      };
      video.requestVideoFrameCallback(observe);
    }, {sourceWidth, sourceHeight});
    await page.waitForTimeout(durationMs);
    const result = await page.evaluate(() => ({
      frames: window.__agoraFrames, events: window.__agoraEvents,
      size: [document.querySelector('#av-lab-agora-stage video')?.videoWidth,
        document.querySelector('#av-lab-agora-stage video')?.videoHeight],
    }));
    if (process.env.AV_TRACE_OUTPUT) fs.writeFileSync(process.env.AV_TRACE_OUTPUT, JSON.stringify(result.frames));
    const keys = result.frames.map(frame => frame.marker && `${frame.marker.runCode}:${frame.marker.index}`);
    const gaps = result.frames.slice(1).map((frame, index) => frame.atMs - result.frames[index].atMs);
    console.log(JSON.stringify({frames: result.frames.length, unique: new Set(keys.filter(Boolean)).size,
      duplicate: keys.filter(Boolean).length - new Set(keys.filter(Boolean)).size,
      unreadable: keys.filter(key => !key).length,
      maxGapMs: Math.round(Math.max(0, ...gaps)), size: result.size, events: result.events,
      pageErrors: errors}));
    await page.evaluate(() => window.__agoraClient.leave());
    if (!result.frames.length || keys.some(key => !key) || errors.length) process.exitCode = 1;
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });
