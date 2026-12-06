"""真实 Chromium 麦克风回放与语义反馈回归；输出放在忽略的 artifacts。"""
from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import suppress
import json
from pathlib import Path

from playwright.async_api import async_playwright


BOOT = r"""async ({url, lang, wav}) => {
  window.probe = {events: [], frames: [], audio: [], input: null};
  const ac = new AudioContext();
  await ac.resume();
  const dest = ac.createMediaStreamDestination();
  const pc = new RTCPeerConnection({iceServers: []});
  window.probePeer = pc;
  pc.addTrack(dest.stream.getAudioTracks()[0], dest.stream);
  pc.addTransceiver('video', {direction: 'recvonly'});
  const video = document.querySelector('video') || document.body.appendChild(document.createElement('video'));
  video.autoplay = true; video.muted = true;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', {willReadFrequently:true});
  pc.ontrack = async e => {
    if (e.track.kind === 'video') {
      video.srcObject = new MediaStream([e.track]);
      await video.play();
      const observe = (at, meta) => {
        canvas.width = video.videoWidth; canvas.height = video.videoHeight;
        ctx.drawImage(video, 0, 0);
        let bits = 0n;
        for (let i = 0; i < 64; i++) {
          const p = ctx.getImageData(Math.min(canvas.width-1,Math.round((i%8*4+2)*canvas.width/512)),
            Math.min(canvas.height-1,Math.round((Math.floor(i/8)*4+2)*canvas.height/832)),1,1).data;
          bits = bits<<1n | BigInt((p[0]+p[1]+p[2])/3 >= 128);
        }
        const marker = Number(bits>>48n) === 0xA5C3
          ? {runCode:Number(bits>>32n&65535n),index:Number(bits&4294967295n)} : null;
        window.probe.frames.push({atMs:at,rtpTimestamp:meta.rtpTimestamp,marker});
        video.requestVideoFrameCallback(observe);
      };
      video.requestVideoFrameCallback(observe);
    } else {
      const remote = new MediaStream([e.track]);
      const element = document.body.appendChild(document.createElement('audio'));
      element.srcObject = remote; element.autoplay = true;
      await element.play();
      const source = ac.createMediaStreamSource(remote);
      const recorder = ac.createScriptProcessor(1024, 1, 1);
      const mute = ac.createGain(); mute.gain.value = 0;
      source.connect(recorder); recorder.connect(mute); mute.connect(ac.destination);
      recorder.onaudioprocess = e => {
        const data = e.inputBuffer.getChannelData(0);
        let sum = 0, peak = 0;
        for (const x of data) {sum += x*x; peak = Math.max(peak,Math.abs(x));}
        window.probe.audio.push({atMs:performance.now(),rms:Math.sqrt(sum/data.length),peak});
      };
      window.probeRecorder = {source,recorder,mute,element};
    }
  };
  const ws = new WebSocket(url.replace(/^http/,'ws') + '/ws?lang=' + lang);
  window.probeSocket = ws;
  ws.onmessage = async e => {
    if (typeof e.data !== 'string') return;
    const m = JSON.parse(e.data);
    if (m.type === 'answer') await pc.setRemoteDescription({type:'answer',sdp:m.sdp});
    if (['action','asr_partial','asr_final','llm_done','listener_decision','listener_feedback',
         'feedback_done','bot_speaking','bot_done','metrics','command.error','busy'].includes(m.type)) {
      window.probe.events.push({atMs:performance.now(),...m});
    }
  };
  await new Promise((resolve,reject) => {ws.onopen=resolve;ws.onerror=reject;});
  await pc.setLocalDescription(await pc.createOffer());
  await ws.send(JSON.stringify({type:'offer',sdp:pc.localDescription.sdp}));
  const deadline = performance.now() + 30000;
  while (pc.connectionState !== 'connected' || video.videoWidth === 0) {
    if (performance.now() > deadline) throw new Error('media connection timeout');
    await new Promise(r=>setTimeout(r,100));
  }
  await new Promise(r=>setTimeout(r,1500));
  const bytes = Uint8Array.from(atob(wav), c=>c.charCodeAt(0));
  const buffer = await ac.decodeAudioData(bytes.buffer);
  // Keep microphone packets flowing through trailing silence, like a real mic.
  const padded = ac.createBuffer(1, buffer.length + buffer.sampleRate*40, buffer.sampleRate);
  padded.copyToChannel(buffer.getChannelData(0),0);
  const player = ac.createBufferSource(); player.buffer=padded;player.connect(dest);
  window.probe.input = {startMs:performance.now(),durationMs:buffer.duration*1000};
  setTimeout(() => {window.probe.input.endMs=performance.now();}, buffer.duration*1000);
  player.start();
  return buffer.duration;
}"""


async def run(args):
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=args.chrome, headless=True,
            args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        page = await browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            await page.goto(args.url)
            duration = await page.evaluate(BOOT, dict(url=args.url,lang=args.lang,
                wav=base64.b64encode(args.wav.read_bytes()).decode()))
            await page.wait_for_timeout((duration + args.tail) * 1000)
            result = await page.evaluate("window.probe")
            result["rtc"] = await page.evaluate("""async () => ({
              transceivers: window.probePeer.getTransceivers().map(t=>({direction:t.currentDirection,kind:t.receiver.track.kind,muted:t.receiver.track.muted})),
              inbound: [...(await window.probePeer.getStats()).values()].filter(s=>s.type==='inbound-rtp').map(s=>({kind:s.kind,bytes:s.bytesReceived,packets:s.packetsReceived,totalAudioEnergy:s.totalAudioEnergy}))
            })""")
            result["page_errors"] = errors
            result["case"] = args.wav.name
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False))
            events = result["events"]
            frames = result["frames"]
            keys = [(f["marker"]["runCode"], f["marker"]["index"]) for f in frames if f["marker"]]
            summary = dict(case=args.wav.name, frames=len(frames),
                unreadable=len(frames)-len(keys), duplicate=len(keys)-len(set(keys)),
                max_gap_ms=round(max((b["atMs"]-a["atMs"] for a,b in zip(frames,frames[1:])),default=0)),
                finals=[e["text"] for e in events if e["type"]=="asr_final"],
                final_after_input_ms=[round(e["atMs"]-result["input"]["endMs"])
                                      for e in events if e["type"]=="asr_final"],
                replies=[e["text"] for e in events if e["type"]=="llm_done"],
                decisions=[{k:e.get(k) for k in ("decision","text","action","ms")} for e in events if e["type"]=="listener_decision"],
                feedback=[e["text"] for e in events if e["type"]=="listener_feedback"],
                peak=max((a["peak"] for a in result["audio"]),default=0),
                errors=errors+[e for e in events if e["type"] in {"command.error","busy"}])
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            return int(not summary["finals"] or not summary["replies"] or summary["errors"]
                       or not frames or summary["peak"] < .001 or summary["duplicate"]
                       or summary["unreadable"]
                       or any(offset < 0 for offset in summary["final_after_input_ms"]))
        finally:
            with suppress(Exception):
                await page.evaluate("window.probeSocket?.close(); window.probePeer?.close()")
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--lang", choices=["zh","hi"], default="zh")
    parser.add_argument("--tail", type=float, default=18)
    parser.add_argument("--chrome", default="/opt/google/chrome/chrome")
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(asyncio.run(run(parser.parse_args())))
