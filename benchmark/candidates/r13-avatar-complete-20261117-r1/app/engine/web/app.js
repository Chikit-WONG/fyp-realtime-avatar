import {createVoicePicker} from "./voice-picker.js?v=voice1";
import {createImagePicker} from "./image-picker.js?v=avatarvoice1";
const avatar = document.querySelector("#avatar");
const poster = document.querySelector("#poster");
const status = document.querySelector("#status");
const subtitle = document.querySelector("#subtitle");
const startButton = document.querySelector("#start");
const endButton = document.querySelector("#end");

let socket;
let peer;
let stream;
let generation = 0;
let reply = "";
let callReady = false;
let micMuted = false;
let voiceReady = false;
let imageReady = false;
let voiceLocked = false;
let imageLocked = false;
const setupPanel = document.querySelector("#setup-panel");
function updateStart() {
  if (!callReady) startButton.disabled = voiceLocked || imageLocked || !voiceReady || !imageReady;
}
const voicePicker = createVoicePicker({
  panel: document.querySelector("#voice-panel"), select: document.querySelector("#voice-select"),
  preview: document.querySelector("#voice-preview"), retry: document.querySelector("#voice-retry"),
  hint: document.querySelector("#voice-hint"), audio: document.querySelector("#voice-audio"),
  onReady(ready, locked) {
    voiceReady = ready;
    voiceLocked = locked;
    updateStart();
  },
});
const imagePicker = createImagePicker({
  panel: document.querySelector("#image-panel"), select: document.querySelector("#image-select"),
  preview: document.querySelector("#image-preview"), retry: document.querySelector("#image-retry"),
  hint: document.querySelector("#image-hint"), file: document.querySelector("#image-file"),
  name: document.querySelector("#image-name"), key: document.querySelector("#image-key"),
  upload: document.querySelector("#image-upload"), uploadHint: document.querySelector("#image-upload-hint"),
  onReady(ready, locked) { imageReady = ready; imageLocked = locked; updateStart(); },
  onSelect(_row, url) { if (!callReady && !socket) poster.src = url; },
});
voicePicker.load();
imagePicker.load();

function setStatus(text, live = false) {
  status.textContent = text;
  status.hidden = !text;
  status.classList.toggle("live", live);
}

function setMicMuted(muted) {
  micMuted = muted;
  stream?.getAudioTracks().forEach((track) => {
    track.enabled = !muted;
  });
  if (!callReady) {
    startButton.textContent = "开始对话";
    startButton.classList.remove("live", "muted");
    startButton.setAttribute("aria-pressed", "false");
    return;
  }
  startButton.textContent = muted ? "取消静音" : "静音";
  startButton.classList.add("live");
  startButton.classList.toggle("muted", muted);
  startButton.setAttribute("aria-pressed", muted ? "true" : "false");
}

function showInCallButton() {
  callReady = true;
  startButton.disabled = false;
  setMicMuted(micMuted);
}

function showIdleButton() {
  callReady = false;
  updateStart();
  setMicMuted(false);
}

function sdpHasRelay(connection) {
  return Boolean(connection.localDescription?.sdp?.includes(" typ relay "));
}

async function gatheringComplete(connection, timeoutMs = 8000) {
  if (connection.iceGatheringState === "complete" || sdpHasRelay(connection)) return;
  await new Promise((resolve) => {
    const finish = () => {
      clearTimeout(timer);
      connection.removeEventListener("icegatheringstatechange", check);
      connection.removeEventListener("icecandidate", check);
      connection.removeEventListener("signalingstatechange", check);
      resolve();
    };
    const check = () => {
      if (
        connection.iceGatheringState === "complete" ||
        connection.signalingState === "closed" ||
        sdpHasRelay(connection)
      ) finish();
    };
    const timer = setTimeout(finish, timeoutMs);
    connection.addEventListener("icegatheringstatechange", check);
    connection.addEventListener("icecandidate", check);
    connection.addEventListener("signalingstatechange", check);
  });
}

async function start() {
  const attempt = ++generation;
  startButton.disabled = true;
  endButton.disabled = false;
  subtitle.textContent = "";
  reply = "";
  setStatus("正在连接…");
  try {
    const voiceQuery = await voicePicker.prepareCall();
    if (attempt !== generation) return;
    const imageQuery = await imagePicker.prepareCall();
    if (attempt !== generation) return;
    for (const [key, value] of imageQuery) voiceQuery.set(key, value);
    setupPanel.open = false;
    const microphone = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}, video: false});
    if (attempt !== generation) {
      microphone.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = microphone;
    setStatus("正在准备所选形象…");
    let connection;
    const remote = new MediaStream();
    avatar.srcObject = remote;
    const preparePeer = (iceServers) => {
      const hasTurn = iceServers.some((server) => String(server.urls).includes("turn:"));
      connection = new RTCPeerConnection({
        iceServers,
        iceTransportPolicy: hasTurn ? "relay" : "all",
      });
      peer = connection;
      stream.getAudioTracks().forEach((track) => peer.addTrack(track, stream));
      peer.addTransceiver("video", {direction: "recvonly"});
      peer.ontrack = ({track}) => {
        if (attempt !== generation) return;
        remote.addTrack(track);
        poster.hidden = true;
        avatar.play().catch(() => {});
      };
      peer.onconnectionstatechange = () => {
        if (attempt !== generation) return;
        if (connection.connectionState === "connected") {
          setStatus("正在聆听", true);
          showInCallButton();
        }
        if (connection.connectionState === "failed") {
          subtitle.textContent = "通话建立失败，请重试";
          stop();
        } else if (connection.connectionState === "closed") stop();
        else if (connection.connectionState === "disconnected") setStatus("连接中断，正在恢复…");
        else if (connection.connectionState === "connecting") setStatus("正在建立通话…");
      };
    };
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const signaling = new WebSocket(`${scheme}://${location.host}/ws?${voiceQuery}`);
    socket = signaling;
    const frameMaps = new Set();
    let presentedRtp;
    let lastFeedback = 0;
    const reportPlayback = () => {
      if (presentedRtp === undefined || !frameMaps.has(presentedRtp) ||
          performance.now() - lastFeedback < 100 || signaling.readyState !== WebSocket.OPEN) return;
      signaling.send(JSON.stringify({type: "video_playback", rtp_timestamp: presentedRtp}));
      lastFeedback = performance.now();
    };
    if (avatar.requestVideoFrameCallback) {
      const presented = (_now, metadata) => {
        if (attempt !== generation) return;
        presentedRtp = metadata.rtpTimestamp;
        reportPlayback();
        avatar.requestVideoFrameCallback(presented);
      };
      avatar.requestVideoFrameCallback(presented);
    }
    signaling.onmessage = async ({data}) => {
      if (attempt !== generation) return;
      try {
        const message = JSON.parse(data);
        if (message.type === "video_frame_map") {
          frameMaps.add(message.rtp_timestamp);
          if (frameMaps.size > 512) frameMaps.delete(frameMaps.values().next().value);
          reportPlayback();
          return;
        }
        if (message.type === "preparing") {
          setStatus(message.message || "正在准备所选形象…");
        } else if (message.type === "hello") {
          preparePeer(message.ice_servers || []);
          await connection.setLocalDescription(await connection.createOffer());
          await gatheringComplete(connection);
          if (attempt !== generation) return;
          const policy = connection.getConfiguration().iceTransportPolicy;
          if (policy === "relay" && !sdpHasRelay(connection)) {
            throw new Error("无法分配中继，请稍后重试");
          }
          signaling.send(JSON.stringify({type: "offer", sdp: connection.localDescription.sdp}));
        } else if (message.type === "answer") {
          await connection.setRemoteDescription({type: "answer", sdp: message.sdp});
        } else if (message.type === "busy" || message.type === "error") {
          subtitle.textContent = message.message;
          stop();
        } else if (message.type === "asr_partial" || message.type === "asr_final") {
          reply = "";
          subtitle.textContent = message.text || "";
          setStatus(message.type === "asr_final" ? "正在思考" : "正在聆听", true);
        } else if (message.type === "llm_delta" || message.type === "llm_done") {
          reply = message.type === "llm_delta" ? reply + (message.text || "") : (message.text || reply);
          subtitle.textContent = reply;
          setStatus("数字人回复中", true);
        } else if (message.type === "bot_done") {
          setStatus("正在聆听", true);
        }
      } catch (error) {
        if (attempt !== generation) return;
        subtitle.textContent = error.message || "连接失败，请重试";
        stop();
      }
    };
    await new Promise((resolve, reject) => {
      signaling.onopen = resolve;
      signaling.onclose = () => {
        reject(new Error("连接已关闭"));
        if (attempt === generation) stop();
      };
      signaling.onerror = () => {
        reject(new Error("WebSocket connection failed"));
        if (attempt === generation) stop();
      };
    });
    if (attempt !== generation) return;
    endButton.disabled = false;
  } catch (error) {
    if (attempt !== generation) return;
    subtitle.textContent = error.message || "无法启动麦克风";
    stop();
  }
}

function stop() {
  ++generation;
  const previousSocket = socket;
  const previousPeer = peer;
  const previousStream = stream;
  socket = peer = stream = undefined;
  previousSocket?.close();
  previousPeer?.close();
  previousStream?.getTracks().forEach((track) => track.stop());
  avatar.srcObject = null;
  poster.hidden = false;
  endButton.disabled = true;
  showIdleButton();
  voicePicker.release();
  imagePicker.release();
  setupPanel.open = true;
  setStatus("");
}

function blurOnPointerUp(button) {
  button.addEventListener("pointerup", () => button.blur());
}

startButton.addEventListener("click", () => {
  if (callReady) setMicMuted(!micMuted);
  else start();
});
endButton.addEventListener("click", stop);
blurOnPointerUp(startButton);
blurOnPointerUp(endButton);
window.addEventListener("pagehide", stop);
