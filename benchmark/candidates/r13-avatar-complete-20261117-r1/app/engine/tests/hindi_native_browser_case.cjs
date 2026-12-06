// Collect one Hindi benchmark case through the platform's Native WebRTC preview.
// Usage: NATIVE_PREVIEW_URL=... SERVER_API_KEY=... NODE_PATH=... node hindi_native_browser_case.cjs case-id audio.wav output.json
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const [caseID, wavPath, outputPath] = process.argv.slice(2);
if (!caseID || !wavPath || !outputPath) throw new Error('case ID, WAV and output path required');
if (!process.env.SERVER_API_KEY) throw new Error('SERVER_API_KEY required');
const url = process.env.NATIVE_PREVIEW_URL;
if (!url || !/\/preview\/?$/.test(url)) throw new Error('NATIVE_PREVIEW_URL must end in /preview');
const server = process.env.BENCHMARK_SERVER;
if (!server) throw new Error('BENCHMARK_SERVER required');
const imageID = process.env.BENCHMARK_IMAGE_ID;
const voiceID = process.env.BENCHMARK_VOICE_ID || process.env.BENCHMARK_HINDI_VOICE_ID;
if (!imageID || !voiceID) throw new Error('BENCHMARK_IMAGE_ID and BENCHMARK_VOICE_ID required');
if (process.env.BENCHMARK_SPEAKER_LOCK_VERIFIED !== '1')
  throw new Error('verify active engine SPEAKER_LOCK=1, then set BENCHMARK_SPEAKER_LOCK_VERIFIED=1');
const wavFiles = wavPath.endsWith('.json') ? JSON.parse(fs.readFileSync(wavPath, 'utf8')) : [wavPath];
if (!Array.isArray(wavFiles) || wavFiles.length === 0) throw new Error('audio list must contain WAV paths');
const audioBase64 = wavFiles.map(file => fs.readFileSync(file).toString('base64'));
const evidence = {
  case_id: caseID,
  server,
  mode: {language:process.env.BENCHMARK_LANGUAGE || 'hi', transport:'native', session:'platform', receiver:'browser', input:'natural_microphone', speaker_verification:true},
  speaker_verification_evidence:'active engine SPEAKER_LOCK=1 checked before run',
  browser_connected:false,
  avf1_index_trace_complete:false,
  measurements:{first_audio_ms:null, first_video_ms:null, end_of_speech_to_first_audio_ms:null,
    audio_stalls:null, video_stalls:null, duplicate_avf1_frames:null},
  limitations:['AVF1 source index is not exposed to the browser; video reply onset cannot be identified from idle frames.'],
};

(async () => {
  const browser = await chromium.launch({headless:true,
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {}),
    args:['--autoplay-policy=no-user-gesture-required','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream']});
  const page = await browser.newPage({permissions:['microphone']});
  const pageErrors = [];
  page.on('pageerror', error => pageErrors.push(error.message));
  let sessionID;
  try {
    await page.addInitScript(() => {
      const NativePeer = window.RTCPeerConnection;
      window.RTCPeerConnection = class extends NativePeer {
        constructor(config = {}) {
          super({...config, iceTransportPolicy:'all'});
          window.__benchmarkPeer = this;
        }
        get iceGatheringState() {
          return this.localDescription?.sdp?.includes('a=candidate:')
            ? 'complete' : super.iceGatheringState;
        }
      };
    });
    await page.route('**/v1/runtime', async route => {
      const response = await route.fetch();
      const runtime = await response.json();
      if (runtime.rtc_provider !== 'native') throw new Error('platform is not in Native RTC mode');
      await route.fulfill({response, json:{...runtime, image_id:imageID, voice_id:voiceID}});
    });
    page.on('response', async response => {
      if (response.request().method() === 'POST' && response.url().endsWith('/v1/realtime/sessions')) {
        try { sessionID = (await response.json()).id; } catch {}
      }
    });
    await page.goto(url);
    await page.fill('#key', process.env.SERVER_API_KEY);
    await page.fill('#persona', process.env.HINDI_PERSONA || 'तुम एक मिलनसार हिंदी बोलने वाली महिला हो। संक्षेप में और स्वाभाविक ढंग से जवाब दो।');
    await page.click('#start');
    await page.waitForFunction(() => {
      const status = document.querySelector('#status').textContent;
      return status.includes('已连接') || /超时|失败|错误|已下线/.test(status);
    }, null, {timeout:60000});
    if (!(await page.textContent('#status')).includes('已连接'))
      throw new Error(await page.textContent('#status'));
    await page.waitForFunction(() => document.querySelector('#video').videoWidth > 0, null, {timeout:90000});
    const init = await page.evaluate(({sourceWidth, sourceHeight, syncStatsEnabled, syncPcmEnabled}) => {
      const video = document.querySelector('#video');
      const audioTrack = video.srcObject?.getAudioTracks()[0];
      const sender = peer?.getSenders().find(item => item.track?.kind === 'audio');
      if (!audioTrack || !sender) throw new Error('Native audio sender or receiver missing');
      window.__benchmark = {events:[], frames:[], audio:[], syncStats:[], syncPcm:[], sender, connectedAt:performance.now(),
        previousContent:null};
      signal.addEventListener('message', message => {
        const event = JSON.parse(message.data);
        if (['asr_final','llm_done','bot_speaking','bot_done','avatar_status','action','metrics'].includes(event.type))
          window.__benchmark.events.push({at:performance.now(), type:event.type,
            text:event.text || '', name:event.name || null,
            speech_end_to_commit_ms:event.speech_end_to_commit_ms ?? null});
        if (syncPcmEnabled && event.type === 'bot_speaking' && window.__benchmark.syncPcm.length < 4)
          window.__benchmark.syncPcm.push({startedAtMs:performance.now(), sampleRate:context.sampleRate,
            sampleCount:0, maxRms:0, blocks:[]});
      });
      const frame = (now, metadata) => {
        let marker = null;
        const canvas = window.__benchmark.canvas;
        const context = canvas.getContext('2d', {willReadFrequently:true});
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        let value = 0n;
        for (let bit = 0; bit < 64; bit++) {
          const row = Math.floor(bit / 8), column = bit % 8;
          const x = Math.min(canvas.width - 1, Math.round((column * 4 + 2) * canvas.width / sourceWidth));
          const y = Math.min(canvas.height - 1, Math.round((row * 4 + 2) * canvas.height / sourceHeight));
          const pixel = context.getImageData(x, y, 1, 1).data;
          value = (value << 1n) | BigInt((pixel[0] + pixel[1] + pixel[2]) / 3 >= 128);
        }
        if (Number(value >> 48n) === 0xA5C3)
          marker = {runCode:Number((value >> 32n) & 0xFFFFn), index:Number(value & 0xFFFFFFFFn)};
        // Exclude the whole left strip containing the diagnostic watermark.
        const content = window.__benchmark.contentCanvas;
        const contentContext = content.getContext('2d', {willReadFrequently:true});
        const watermarkStrip = Math.min(canvas.width - 1, Math.ceil(32 * canvas.width / sourceWidth));
        contentContext.drawImage(canvas, watermarkStrip, 0,
          canvas.width - watermarkStrip, canvas.height,
          0, 0, content.width, content.height);
        const pixels = contentContext.getImageData(0, 0, content.width, content.height).data;
        let contentDiffMean = null;
        if (window.__benchmark.previousContent) {
          let difference = 0;
          for (let i = 0; i < pixels.length; i += 4)
            for (let channel = 0; channel < 3; channel++)
              difference += Math.abs(pixels[i + channel] - window.__benchmark.previousContent[i + channel]);
          contentDiffMean = difference / (content.width * content.height * 3);
        }
        window.__benchmark.previousContent = new Uint8ClampedArray(pixels);
        window.__benchmark.frames.push({atMs:now, mediaTime:metadata.mediaTime,
          rtpTimestamp:metadata.rtpTimestamp ?? null, marker,
          expectedDisplayTime:metadata.expectedDisplayTime ?? null,
          presentationTime:metadata.presentationTime ?? null,
          presentedFrames:metadata.presentedFrames ?? null, contentDiffMean});
        video.requestVideoFrameCallback(frame);
      };
      window.__benchmark.canvas = document.createElement('canvas');
      window.__benchmark.canvas.width = video.videoWidth;
      window.__benchmark.canvas.height = video.videoHeight;
      window.__benchmark.contentCanvas = document.createElement('canvas');
      window.__benchmark.contentCanvas.width = 24;
      window.__benchmark.contentCanvas.height = 36;
      video.requestVideoFrameCallback(frame);
      const context = new AudioContext();
      const input = context.createMediaStreamSource(new MediaStream([audioTrack]));
      const processor = context.createScriptProcessor(2048, 1, 1);
      input.connect(processor);
      const silentOutput = context.createGain();
      silentOutput.gain.value = 0;
      processor.connect(silentOutput);
      silentOutput.connect(context.destination);
      processor.onaudioprocess = event => {
        const samples = event.inputBuffer.getChannelData(0);
        const at = performance.now();
        let power = 0;
        for (const sample of samples) power += sample * sample;
        window.__benchmark.audio.push({at, rms:Math.sqrt(power / samples.length)});
        const clip = syncPcmEnabled ? window.__benchmark.syncPcm.at(-1) : null;
        if (clip && clip.sampleCount < clip.sampleRate * 4) {
          clip.maxRms = Math.max(clip.maxRms, Math.sqrt(power / samples.length));
          const length = Math.min(samples.length, clip.sampleRate * 4 - clip.sampleCount);
          const bytes = new Uint8Array(length * 2);
          for (let i = 0; i < length; i++) {
            const value = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32767)));
            bytes[i * 2] = value & 255;
            bytes[i * 2 + 1] = (value >> 8) & 255;
          }
          const outputClock = context.getOutputTimestamp();
          clip.blocks.push({callbackAtMs:at, playbackTimeSec:event.playbackTime,
            outputClock:{contextTime:outputClock.contextTime, performanceTime:outputClock.performanceTime},
            samples:length, pcmS16LeBase64:btoa(String.fromCharCode(...bytes))});
          clip.sampleCount += length;
        }
      };
      window.__benchmark.context = context;
      if (syncStatsEnabled) window.__benchmark.syncStatsTimer = setInterval(async () => {
        if (window.__benchmark.syncStatsBusy) return;
        window.__benchmark.syncStatsBusy = true;
        try {
          const streams = [...(await peer.getStats()).values()].filter(item => item.type === 'inbound-rtp');
          window.__benchmark.syncStats.push({at:performance.now(), streams:streams.map(item => ({
            kind:item.kind, timestamp:item.timestamp,
            estimatedPlayoutTimestamp:item.estimatedPlayoutTimestamp ?? null,
            jitterBufferDelay:item.jitterBufferDelay ?? null,
            jitterBufferEmittedCount:item.jitterBufferEmittedCount ?? null,
          }))});
        } finally {
          window.__benchmark.syncStatsBusy = false;
        }
      }, 100);
      return {senderTrack:sender.track.label, receiverTrack:audioTrack.label};
    }, {sourceWidth:Number(process.env.BENCHMARK_AV_SOURCE_WIDTH || 512),
        sourceHeight:Number(process.env.BENCHMARK_AV_SOURCE_HEIGHT || 832),
        syncStatsEnabled:process.env.BENCHMARK_SYNC_STATS === '1',
        syncPcmEnabled:process.env.BENCHMARK_SYNC_PCM === '1'});
    evidence.browser_connected = true;
    evidence.ice_gather_shortcut = true;
    evidence.avatar = {image_id:imageID, voice_id:voiceID};
    evidence.tracks = init;
    await page.waitForTimeout(2000);
    evidence.turns = [];
    for (let index = 0; index < audioBase64.length; index++) {
    const previousEvents = await page.evaluate(() => window.__benchmark.events.length);
    const concealmentBefore = await page.evaluate(async () => {
      const audio = [...(await peer.getStats()).values()]
        .find(item => item.type === 'inbound-rtp' && item.kind === 'audio');
      return audio?.concealmentEvents ?? null;
    });
    const timing = await page.evaluate(async base64 => {
      const bytes = Uint8Array.from(atob(base64), char => char.charCodeAt(0));
      const decoded = await window.__benchmark.context.decodeAudioData(bytes.buffer);
      const samples = decoded.getChannelData(0);
      let peak = 0;
      for (const value of samples) peak = Math.max(peak, Math.abs(value));
      const threshold = Math.max(0.008, peak * 0.03);
      let last = 0;
      for (let i = 0; i < samples.length; i++) if (Math.abs(samples[i]) >= threshold) last = i;
      window.__benchmark.noise?.stop();
      const source = window.__benchmark.context.createBufferSource();
      const stream = window.__benchmark.context.createMediaStreamDestination();
      const noiseBuffer = window.__benchmark.context.createBuffer(1, window.__benchmark.context.sampleRate,
        window.__benchmark.context.sampleRate);
      const noiseSamples = noiseBuffer.getChannelData(0);
      let seed = 1;
      for (let i = 0; i < noiseSamples.length; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        noiseSamples[i] = ((seed / 0xFFFFFFFF) * 2 - 1) * 0.003;
      }
      const noise = window.__benchmark.context.createBufferSource();
      noise.buffer = noiseBuffer;
      noise.loop = true;
      noise.connect(stream);
      noise.start();
      source.buffer = decoded;
      source.connect(stream);
      await window.__benchmark.sender.replaceTrack(stream.stream.getAudioTracks()[0]);
      await window.__benchmark.context.resume();
      const start = performance.now() + 200;
      window.__benchmark.inputStartAt = start;
      window.__benchmark.speechEndAt = start + last / decoded.sampleRate * 1000;
      source.start(window.__benchmark.context.currentTime + 0.2);
      source.onended = () => { window.__benchmark.inputEndedAt = performance.now(); };
      window.__benchmark.source = source;
      window.__benchmark.noise = noise;
      return {start, speechEnd:window.__benchmark.speechEndAt, durationMs:decoded.duration * 1000};
    }, audioBase64[index]);
    try {
      await page.waitForFunction(({previousEvents}) => window.__benchmark.events.slice(previousEvents).some(event => event.type === 'asr_final'), {previousEvents}, {timeout:Math.max(20000, timing.durationMs + 10000)});
      await page.waitForFunction(({previousEvents}) => window.__benchmark.events.slice(previousEvents).some(event => event.type === 'bot_done'), {previousEvents}, {timeout:45000});
      await page.waitForFunction(({previousEvents, speechEnd}) => {
        const speaking = window.__benchmark.events.slice(previousEvents).find(event => event.type === 'bot_speaking')?.at;
        if (!speaking) return false;
        let quiet = 0;
        for (const sample of window.__benchmark.audio) {
          if (sample.at < speechEnd) continue;
          if (sample.at >= speaking && sample.rms >= 0.01 && quiet >= 3) return true;
          quiet = sample.rms < 0.01 ? quiet + 1 : 0;
        }
        return false;
      }, {previousEvents, speechEnd:timing.speechEnd}, {timeout:12000});
      const turn = await page.evaluate(({previousEvents, timing}) => {
        const events = window.__benchmark.events.slice(previousEvents);
        const botSpeakingAt = events.find(event => event.type === 'bot_speaking')?.at;
        const commitAt = events.find(event => event.type === 'action' && event.name === 'COMMIT')?.at;
        const serverCommitMs = events.filter(event => event.type === 'metrics' &&
          event.speech_end_to_commit_ms !== null).at(-1)?.speech_end_to_commit_ms ?? null;
        const cutoff = Math.max(timing.speechEnd, botSpeakingAt ?? Infinity);
        const audio = window.__benchmark.audio;
        let firstAudio = null;
        let quietSamples = 0;
        for (const sample of audio) {
          if (sample.at < timing.speechEnd) continue;
          if (sample.at >= cutoff && sample.rms >= 0.01 && quietSamples >= 3) {
            firstAudio = sample;
            break;
          }
          quietSamples = sample.rms < 0.01 ? quietSamples + 1 : 0;
        }
        return {input:timing, events, audioEvidence:{botSpeakingAt,
          precedingQuietSamples:quietSamples, threshold:0.01}, measurements:{
          first_audio_ms:firstAudio ? Math.round(firstAudio.at - timing.start) : null,
          end_of_speech_to_first_audio_ms:firstAudio ? Math.round(firstAudio.at - timing.speechEnd) : null,
          browser_speech_end_to_commit_ms:commitAt === undefined ? null : Math.round(commitAt - timing.speechEnd),
          server_speech_end_to_commit_ms:serverCommitMs,
        }};
      }, {previousEvents, timing});
      evidence.turns.push(turn);
      if (!turn.audioEvidence.botSpeakingAt || turn.measurements.first_audio_ms === null)
        throw new Error(`turn ${index + 1}: bot_speaking or quiet-bounded first audio missing`);
      await page.waitForFunction(() => {
        const audio = window.__benchmark.audio;
        const recent = audio.slice(-12);
        return recent.length === 12 && performance.now() - recent.at(-1).at < 150
          && recent.every(sample => sample.rms < 0.01);
      }, null, {timeout:30000});
      turn.audioPlayback = await page.evaluate(({firstAt, botSpeakingAt}) => {
        const samples = window.__benchmark.audio.filter(sample => sample.at >= botSpeakingAt);
        const active = samples.filter(sample => sample.at >= firstAt && sample.rms >= 0.01);
        return {firstAt, lastActiveAt:active.at(-1)?.at ?? null,
          quietAt:samples.at(-1)?.at ?? null, samples};
      }, {firstAt:timing.speechEnd + turn.measurements.end_of_speech_to_first_audio_ms,
          botSpeakingAt:turn.audioEvidence.botSpeakingAt});
      const concealmentAfter = await page.evaluate(async () => {
        const audio = [...(await peer.getStats()).values()]
          .find(item => item.type === 'inbound-rtp' && item.kind === 'audio');
        return audio?.concealmentEvents ?? null;
      });
      turn.measurements.audio_stalls = concealmentBefore !== null && concealmentAfter !== null
        ? Math.max(0, concealmentAfter - concealmentBefore) : null;
    } catch (error) {
      if (evidence.turns.length === index) {
        const events = await page.evaluate(previous => window.__benchmark.events.slice(previous), previousEvents).catch(() => []);
        evidence.turns.push({input:timing, events, status:'failed', error:error.message});
      }
      throw new Error(`turn ${index + 1}: ${error.message}`);
    }
    }
    const captured = await page.evaluate(async () => {
      const data = window.__benchmark;
      const stats = [...(await peer.getStats()).values()]
        .filter(item => item.type === 'inbound-rtp')
        .map(item => ({kind:item.kind, packetsReceived:item.packetsReceived, packetsLost:item.packetsLost,
          framesDecoded:item.framesDecoded, freezeCount:item.freezeCount, totalAudioEnergy:item.totalAudioEnergy,
          concealedSamples:item.concealedSamples}));
      if (data.syncStatsTimer) clearInterval(data.syncStatsTimer);
      return {events:data.events, frames:data.frames, audio:data.audio, syncStats:data.syncStats,
        inputStartAt:data.inputStartAt, speechEndAt:data.speechEndAt, stats};
    });
    evidence.events = captured.events;
    evidence.browser = {frames:captured.frames, stats:captured.stats, syncStats:captured.syncStats};
    const measured = evidence.turns.filter(turn => turn.measurements.end_of_speech_to_first_audio_ms !== null);
    if (measured.length) {
      const first = measured[0].measurements;
      evidence.measurements.first_audio_ms = first.first_audio_ms;
      evidence.measurements.end_of_speech_to_first_audio_ms = first.end_of_speech_to_first_audio_ms;
    }
    evidence.status = 'recorded';
  } catch (error) {
    evidence.status = 'failed';
    evidence.error = error.message;
    evidence.preview_status = await page.textContent('#status').catch(() => null);
    evidence.preview_events = await page.textContent('#events').catch(() => null);
    evidence.page_errors = pageErrors;
    evidence.rtc_state = await page.evaluate(() => !window.__benchmarkPeer ? null : ({
      connection:window.__benchmarkPeer.connectionState, ice:window.__benchmarkPeer.iceConnectionState,
      gathering:window.__benchmarkPeer.iceGatheringState, local:!!window.__benchmarkPeer.localDescription,
      candidateCount:(window.__benchmarkPeer.localDescription?.sdp?.match(/a=candidate:/g) || []).length,
    })).catch(() => null);
    evidence.media_state = await page.evaluate(() => {
      const video = document.querySelector('#video');
      return {readyState:video?.readyState, videoWidth:video?.videoWidth,
        tracks:video?.srcObject?.getTracks().map(track => ({kind:track.kind, readyState:track.readyState,
          muted:track.muted})) || []};
    }).catch(() => null);
    evidence.audio_state = await page.evaluate(() => !window.__benchmark ? null : ({
      samples:window.__benchmark.audio.length,
      maxRms:window.__benchmark.audio.reduce((maximum, sample) => Math.max(maximum, sample.rms), 0),
      events:window.__benchmark.events.map(event => event.type),
      contextState:window.__benchmark.context.state,
      senderTrack:window.__benchmark.sender.track && {
        readyState:window.__benchmark.sender.track.readyState,
        enabled:window.__benchmark.sender.track.enabled,
        muted:window.__benchmark.sender.track.muted,
      },
      inputEndedAt:window.__benchmark.inputEndedAt ?? null,
    })).catch(() => null);
    evidence.outbound_stats = await page.evaluate(async () => !window.__benchmarkPeer ? [] :
      [...(await window.__benchmarkPeer.getStats()).values()]
        .filter(item => item.type === 'outbound-rtp' && item.kind === 'audio')
        .map(item => ({packetsSent:item.packetsSent, bytesSent:item.bytesSent,
          totalAudioEnergy:item.totalAudioEnergy}))).catch(() => []);
  } finally {
    if (process.env.BENCHMARK_SYNC_PCM === '1') {
      try {
        const clips = await page.evaluate(() => window.__benchmark?.syncPcm ?? null);
        if (!clips?.length || clips.every(clip => clip.sampleCount === 0))
          throw new Error('No receiver PCM samples captured after bot_speaking');
        if (clips.every(clip => clip.maxRms < 0.01))
          throw new Error('Receiver PCM capture contains no detected speech');
        const pcmPath = `${outputPath}.receiver-pcm.json`;
        fs.mkdirSync(path.dirname(pcmPath), {recursive:true});
        fs.writeFileSync(pcmPath, JSON.stringify({format:'s16le', channels:1,
          scope:'receiver MediaStreamTrack through Web Audio; not physical speaker output', clips}) + '\n');
        evidence.sync_pcm_capture = {status:'captured', path:pcmPath,
          clips:clips.length, samples:clips.reduce((sum, clip) => sum + clip.sampleCount, 0),
          av_sync_status:'not_verified'};
      } catch (error) {
        evidence.sync_pcm_capture = {status:'failed', reason:error.message,
          av_sync_status:'not_verified'};
      }
    }
    if (sessionID) {
      const base = url.replace(/\/preview\/?$/, '');
      const deleted = await page.request.delete(`${base}/v1/realtime/sessions/${sessionID}`, {
        headers:{Authorization:`Bearer ${process.env.SERVER_API_KEY}`}
      }).then(response => response.ok()).catch(() => false);
      evidence.platform_session_deleted = deleted;
      if (!deleted) {
        evidence.status = 'failed';
        evidence.error = [evidence.error, 'platform session deletion failed'].filter(Boolean).join('; ');
      }
    }
    await browser.close();
    fs.mkdirSync(path.dirname(outputPath), {recursive:true});
    fs.writeFileSync(outputPath, JSON.stringify(evidence, null, 2) + '\n');
    console.log(`${caseID}: ${evidence.status}`);
    if (evidence.status === 'failed') process.exitCode = 1;
  }
})().catch(error => {console.error(error.message); process.exitCode = 1;});
