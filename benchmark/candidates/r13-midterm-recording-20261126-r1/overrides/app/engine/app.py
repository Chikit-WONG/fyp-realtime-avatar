"""FastAPI WebRTC gateway for the existing digital-human session."""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import re
import secrets
import time
import uuid
import weakref
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from anyio import CancelScope
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from server.config import CONFIG
from . import turn_endpoint

turn_endpoint.install()

from server.session import Session as RoadmapSession
import server.main as existing
from server.asr import whisper_asr

from . import (
    asr_diagnostics,
    agent_control,
    avatar_actions,
    avatar_scene,
    av_prewarm,
    av_trace,
    draft_gate,
    host_prompt,
    hindi_indicconformer_rnnt,
    idle_ahead,
    idle_pacing,
    kv_anchor,
    liveact_feed,
    listen_prefetch,
    listen_style,
    listening_feedback,
    motion,
    opening,
    playback_lifecycle,
    platform_assets,
    public_voices,
    public_images,
    platform_info,
    roadmap_compat,
    scripted_message,
    speaker_filter,
    spec_open,
    tts_emotion,
    tts_delivery,
    tts_phrasing,
)
from .av_handoff import DeferredSession
from .agora_publisher import AUDIO_CUSHION_MS, VIDEO_FPS, AgoraPublisher, AgoraTarget, PublishRunner, pump_remote_audio
from .trtc_publisher import TrtcPublisher, TrtcTarget
from .fanout import Fanout
from .playback_feedback import NativePlaybackFeedback
from .session_lifecycle import wrap_session as reliable_session, finish_cleanup, cleanup_step
from .media import (MIC_READY_FRAMES, AvatarVideoTrack, PcmAudioTrack, SessionTransport,
                    consume_microphone)

# Roadmap main predates two PR #1 changes; see roadmap_compat for the details.
roadmap_compat.apply_avatar_start_lead()
roadmap_compat.apply_liveact_cancel()
host_prompt.install()
hindi_indicconformer_rnnt.install(whisper_asr)
scripted_message.install()
# Opt-in experiment; a no-op unless DH_LIVEACT_IDLE_AHEAD_SEC is set.
idle_ahead.install()
idle_pacing.install()
kv_anchor.install()
# Opt-in experiment; a no-op unless DH_LIVEACT_BURST_KEEP_REAL_MIN is set.
liveact_feed.install()
# Listening presence: a still rest pose plus occasional one-shot micro-behaviours.
listen_style.install()
# Generate the listening tail as soon as all real speech has entered WAN/VAE;
# playback completion remains the presentation/director-floor transition.
listen_prefetch.install()
# Speaking pose plus reply-aware listening reactions; needs the rest pose above.
motion.install()
playback_lifecycle.install()
avatar_actions.install()
avatar_scene.install()
# Reply emotion: VoxCPM2 style control, once per reply, on the cold first fragment.
tts_emotion.install()
tts_delivery.install()
tts_phrasing.install()
speaker_filter.install()
asr_diagnostics.install()
from . import playback_rewind, response_timing
playback_rewind.install()
response_timing.install()
# Keep one utterance from paying for several speculative LLM+TTS drafts; each
# one is a GPU-1 burst that slows the renderer down (engine/draft_gate.py).
draft_gate.install()
# Opt-in experiment; a no-op unless DH_SPEC_OPEN_TURN is set.
if spec_open.enabled():
    if os.environ.get("DH_AV_DEFER_TURN") == "1":
        # `log` is bound further down this module.
        logging.getLogger("engine").warning(
            "DH_SPEC_OPEN_TURN wins over DH_AV_DEFER_TURN; the deferred-turn "
            "wrapper is not installed while the speculative opening is on"
        )
    Session = spec_open.SpecOpenSession
elif os.environ.get("DH_AV_DEFER_TURN") == "1":
    Session = DeferredSession
else:
    Session = RoadmapSession

if listening_feedback.enabled():
    Session = listening_feedback.wrap_session(Session)
Session = reliable_session(Session)
Session = opening.wrap_session(Session)
Session = agent_control.wrap_session(Session)

log = logging.getLogger("engine")
ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ASSETS = ROOT / "assets"
POSTER = ASSETS / "official_neutral.png"
_lease = asyncio.Lock()
_active_sid: str | None = None
_peers: set[RTCPeerConnection] = set()
_active_media: dict = {}
# The socket of the session that holds the lease, so an operator can force it to
# let go: the platform ends its own records but a client that vanished (a killed
# browser, a crashed tab) leaves the lease held with nothing to close.
_active_ws = None
_active_task: asyncio.Task | None = None
_current_image = "img_native_default"
_current_image_revision: str | None = None
# A voice-message frame is 80 ms of 16 kHz mono int16 (2560 bytes); the cap only
# has to reject a packet that is not one frame, and the platform never batches.
MAX_AUDIO_FRAME_CHARS = 8_192


def localize_sdp(sdp: str) -> str:
    """Rewrite the public EIP to the NIC that DNAT actually lands on."""
    public = os.getenv("DH_PUBLIC_IP", "").strip()
    internal = os.getenv("DH_INTERNAL_IP", "").strip()
    if public and internal:
        return sdp.replace(public, internal)
    return sdp


def advertise_sdp(sdp: str) -> str:
    """Publish the public EIP only on TURN relay candidates.

    Host/srflx ports are random and not DNAT'd. Rewriting them to the EIP
    makes the browser send media at un-forwarded UDP ports, so ICE stays
    in connecting forever (「正在建立通话…」).
    """
    public = os.getenv("DH_PUBLIC_IP", "").strip()
    internal = os.getenv("DH_INTERNAL_IP", "").strip()
    if not public or not internal:
        return sdp
    rewritten = []
    for line in sdp.splitlines(keepends=True):
        if " typ relay " in line:
            rewritten.append(line.replace(internal, public))
        else:
            rewritten.append(line)
    return "".join(rewritten)


def pin_ice_host_addresses() -> None:
    """Gather host candidates only on the forwarded NIC, not docker bridges."""
    host = os.getenv("DH_INTERNAL_IP", "").strip()
    if not host:
        return
    import aioice.ice as ice
    ice.get_host_addresses = lambda use_ipv4, use_ipv6: [host] if use_ipv4 else []


def ice_servers() -> tuple[list[RTCIceServer], list[dict]]:
    stun_urls = [url.strip() for url in os.getenv(
        "DH_STUN_URL", "stun:stun.l.google.com:19302",
    ).split(",") if url.strip()]
    turn_urls = [url.strip() for url in os.getenv("DH_TURN_URL", "").split(",") if url.strip()]
    username = os.getenv("DH_TURN_USERNAME", "")
    credential = os.getenv("DH_TURN_CREDENTIAL", "")
    rtc = []
    browser = []
    if stun_urls:
        rtc.append(RTCIceServer(urls=stun_urls))
        browser.append({"urls": stun_urls})
    if turn_urls:
        # The engine is co-located with coturn on DH_INTERNAL_IP, so the
        # browser's TURN relay can reach host candidates there. Do not put
        # TURN on the engine: relay ports 60001-60004 are scarce, and the
        # previous TCP allocate stalled createAnswer.
        browser.append({"urls": turn_urls, "username": username, "credential": credential})
    return rtc, browser


def seed_avatar_settings(state_dir: Path = Path("/state"), app_dir: Path | None = None) -> None:
    """Let the persisted avatar win over the checkout's tracked template.

    Roadmap reads `<app>/avatar_settings.json` at startup but writes wherever
    `AVATAR_SETTINGS_PATH` points, which this gateway redirects into the state
    volume so a restart resumes the avatar the platform last applied. Upstream
    bd56d3a also started tracking that file with the demo's own avatar id, which
    would otherwise shadow both the state file and `LIVEACT_AVATAR_ID` on every
    start, so the state copy is mirrored back before the model loads.
    """
    state_file = state_dir / "avatar_settings.json"
    if not state_file.is_file():
        return
    existing.AVATAR_SETTINGS_PATH = state_file
    target = (app_dir or Path(existing.__file__).resolve().parents[1]) / "avatar_settings.json"
    try:
        target.write_bytes(state_file.read_bytes())
    except OSError as exc:
        log.warning("avatar settings seed failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pin_ice_host_addresses()
    # The startup avatar prepare talks to the LiveAct worker, which can stall on a
    # stuck preparation: the worker keeps answering 200 while never turning ready.
    # Blocking startup on that left the gateway unable to accept connections at all,
    # so the wait is bounded and the gateway starts degraded instead — the health
    # endpoint answers and the first session surfaces the real error.
    startup_prepare_timeout = float(os.getenv("DH_STARTUP_PREPARE_TIMEOUT_SECONDS", "180"))

    async def initialize_avatar():
        if existing.COMPONENTS is not None and existing.COMPONENTS.avatar is not None:
            with POSTER.open("rb") as source:
                await existing.upload_avatar_image(UploadFile(file=source, filename="avatar.jpeg"))

    async def initialize_avatar_bounded():
        try:
            await asyncio.wait_for(initialize_avatar(), timeout=startup_prepare_timeout)
        except (asyncio.TimeoutError, TimeoutError):
            log.error(
                "startup avatar prepare exceeded %.0fs; serving without a prepared avatar",
                startup_prepare_timeout,
            )
        except Exception as exc:  # noqa: BLE001 - the worker must not block startup
            log.error("startup avatar prepare failed: %s; serving without a prepared avatar", exc)

    if Path("/state").is_dir():
        seed_avatar_settings()
    async with existing.lifespan(app, **roadmap_compat.lifespan_kwargs(initialize_avatar_bounded)):
        if existing.COMPONENTS is not None:
            av_prewarm.prewarm_llm_resources(existing.COMPONENTS)
        requested = {lang.strip() for lang in CONFIG.models.extra_langs.split(",") if lang.strip()}
        missing = requested - set(platform_info.available_languages())
        if missing:
            raise RuntimeError("required language profiles unavailable: " + ",".join(sorted(missing)))
        # Voices are cloned once, at upload; when the TTS backend mode changed
        # (DH_TTS_EMOTION) re-clone them before any session can use them.
        try:
            await platform_assets.reconcile_voice_backends()
        except Exception as exc:  # noqa: BLE001 - a voice must not block startup
            log.warning("voice backend reconcile failed: %s", exc)
        try:
            await roadmap_compat.wait_for_parked_video(
                existing.COMPONENTS,
                timeout=float(os.environ.get("DH_AV_STARTUP_WARM_TIMEOUT_SECONDS", "180")),
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            # A slow or occupied LiveAct worker must not make the gateway restart
            # forever; the first session can warm the parked run on demand.
            log.error("parked LiveAct warmup timed out; serving in degraded mode: %s", exc)
        if os.getenv("DH_WARM_REPLY_PREFIX") == "1":
            await asyncio.wait_for(av_prewarm.warm_reply_prefix(existing.COMPONENTS, CONFIG.models), timeout=60)
        try:
            yield
        finally:
            await asyncio.gather(*(peer.close() for peer in tuple(_peers)), return_exceptions=True)
            _peers.clear()


app = FastAPI(title="Digital Human WebRTC Demo", lifespan=lifespan)
app.include_router(platform_assets.router)
app.include_router(public_voices.router)
app.include_router(public_images.router)
app.include_router(platform_info.router)


def authorized(authorization: str) -> bool:
    key = os.getenv("DH_INTERNAL_API_KEY", "")
    return bool(key) and secrets.compare_digest(authorization.encode(), ("Bearer " + key).encode())


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/assets/avatar.jpeg")
async def poster():
    return FileResponse(POSTER, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/healthz")
async def health():
    return {"ok": True, "active": _active_sid is not None}


@app.post("/internal/release")
async def release_session(request: Request):
    """Force the session that holds the lease to end and let go of it."""
    if not authorized(request.headers.get("authorization", "")):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    global _active_ws
    websocket = _active_ws
    task = _active_task
    sid = _active_sid
    if websocket is None:
        return {"ok": True, "released": False, "reason": "no active session"}
    log.info("force release requested sid=%s", sid)
    try:
        await websocket.close(code=1000, reason="released by platform")
    except Exception:
        log.exception("force release failed sid=%s", sid)
    if task is not None and not task.done():
        task.cancel()
    return {"ok": True, "released": True, "session_id": sid}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await serve_websocket(websocket, internal=False)


@app.websocket("/internal/ws")
async def internal_websocket_endpoint(websocket: WebSocket):
    if not authorized(websocket.headers.get("authorization", "")):
        await websocket.close(code=1008)
        return
    await serve_websocket(websocket, internal=True)


@app.websocket("/internal/agent/ws")
async def agent_websocket_endpoint(websocket: WebSocket):
    if not agent_control.authorized(websocket.headers.get("authorization", "")):
        await websocket.close(code=1008)
        return
    sid = (websocket.query_params.get("session_id") or "").strip()
    try:
        after = int(websocket.query_params.get("after", "0"))
    except ValueError:
        await websocket.close(code=1008, reason="invalid replay cursor")
        return
    await agent_control.serve(websocket, sid, max(0, after), starting=_active_sid == sid)


def agora_target_from_query(query) -> AgoraTarget | None:
    """Read the channel the platform allocated for this session, if any.

    The platform pushes the avatar into an Agora channel instead of handing it
    to a browser peer when its RTC provider is Agora; there is no SDP offer in
    that case, only these credentials.
    """
    if (query.get("publish") or "").strip().lower() != "agora":
        return None
    target = AgoraTarget(
        app_id=(query.get("agora_app_id") or "").strip(),
        channel_id=(query.get("agora_channel") or "").strip(),
        token=(query.get("agora_token") or "").strip(),
        uid=(query.get("agora_uid") or "").strip(),
    )
    if not target.configured:
        raise ValueError("agora publish requires app_id, channel, token and uid")
    return target


def trtc_target_from_query(query) -> TrtcTarget | None:
    """Read the TRTC room the platform allocated for this session, if any.

    Same contract as the Agora target above: when the platform's RTC provider is
    TRTC it pushes the avatar into a room instead of handing it to a browser
    peer, and the only payload is these credentials.
    """
    return TrtcTarget.from_query(query)


def validate_internal_packet(packet: object) -> dict:
    if not isinstance(packet, dict):
        raise ValueError("command must be an object")
    kind = packet.get("type")
    if kind not in {"offer", "text", "avatar_stop", "reset", "set_persona", "set_voice", "avatar_test", "avatar_action", "avatar_target", "avatar_relocate", "avatar_relocation_status", "audio", "audio_end"}:
        raise ValueError("unsupported command")
    command_id = packet.get("command_id")
    if kind != "offer" or command_id is not None:
        if not isinstance(command_id, str) or not command_id.strip() or len(command_id) > 128:
            raise ValueError("command_id must be a nonempty string of at most 128 characters")
    fields = {"type", "command_id"}
    if kind in {"avatar_target", "avatar_relocate", "avatar_relocation_status"}:
        fields.update({"avatar_target": {"target_id", "description"},
                       "avatar_relocate": {"target_id", "transition"},
                       "avatar_relocation_status": {"relocation_id"}}[kind])
        avatar_scene.validate(packet)
    if kind == "avatar_action":
        fields.add("action")
        from server.llm.control import ACTIONS
        if not isinstance(packet.get("action"), str) or packet["action"] not in ACTIONS or packet["action"] == "none":
            raise ValueError("unknown action")
        if packet["action"] == "custom":
            fields.add("description")
            description = packet.get("description")
            if (not isinstance(description, str)
                    or avatar_actions.resolve_motion(json.dumps(description))[0] != "custom"):
                raise ValueError("invalid action description")
    if kind == "offer":
        fields.add("sdp")
        sdp = packet.get("sdp")
        if not isinstance(sdp, str) or not sdp.strip() or len(sdp) > 65536:
            raise ValueError("sdp must be a nonempty string of at most 65536 characters")
    if kind in {"text", "avatar_test", "set_persona"}:
        fields.add("text")
        value = packet.get("text")
        if not isinstance(value, str) or not value.strip() or len(value) > 8192:
            raise ValueError("text must be a nonempty string of at most 8192 characters")
    if kind == "audio":
        # One frame of an injected voice message: base64 int16 LE, 16 kHz mono,
        # exactly like the microphone frames the session already consumes.
        fields.add("pcm")
        value = packet.get("pcm")
        if not isinstance(value, str) or not value or len(value) > MAX_AUDIO_FRAME_CHARS:
            raise ValueError("pcm must be a nonempty base64 frame")
        # `scripted` marks the frames of a ready-made clip the console is playing
        # in, so its pauses do not split one message into several turns.
        fields.add("scripted")
        if "scripted" in packet and not isinstance(packet["scripted"], bool):
            raise ValueError("scripted must be a boolean")
    if kind == "set_persona":
        fields.add("persist")
        if packet.get("persist") is not False:
            raise ValueError("set_persona requires persist=false")
    if kind == "set_voice":
        fields.add("spk_id")
        if not platform_assets.registered_speaker(packet.get("spk_id")):
            raise ValueError("unknown speaker")
    if set(packet) - fields:
        raise ValueError("unexpected command fields")
    return packet


async def feed_user_audio(session, encoded: str, *, scripted: bool = False) -> None:
    """Feed one injected voice-message frame into the session's audio path.

    This is the same entry point a live microphone track reaches, so the message
    is recognised, judged for turn end and translated exactly like speech. The
    caller paces the frames in real time; the engine never buffers a whole
    message, because the turn detector works on the arrival cadence.

    `scripted` marks the frames of a ready-made clip the console is playing in
    (see `scripted_message`): they hold the floor so the clip's own pauses do not
    split one message into several turns. The caller leaves padding silence
    unmarked, then sends audio_end to commit the single turn.
    """
    try:
        pcm = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("pcm must be base64") from exc
    if not pcm or len(pcm) % 2:
        raise ValueError("pcm must be a nonempty int16 frame")
    if scripted:
        await scripted_message.feed(session, pcm)
        return
    await session.on_audio(pcm)


async def cancel_direct_speech(session) -> None:
    # Persistent LiveAct sessions do not cancel the separate direct-speech task upstream.
    task = getattr(session, "_avatar_task", None)
    if task is None:
        return
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if getattr(session, "_avatar_task", None) is task:
        session._avatar_task = None


def websocket_closed(websocket):
    return any(getattr(websocket, field, None) == WebSocketState.DISCONNECTED
               for field in ("application_state", "client_state"))


def ensure_websocket_open(websocket):
    if websocket_closed(websocket):
        raise WebSocketDisconnect(code=1000)


async def wait_connection_preparation(websocket, prepare):
    """Watch disconnects while preparing, retaining early negotiation messages."""
    pending = []
    task = asyncio.create_task(prepare())
    incoming = asyncio.create_task(websocket.receive_text())
    try:
        while True:
            done, _ = await asyncio.wait((task, incoming), return_when=asyncio.FIRST_COMPLETED)
            if incoming in done:
                pending.append(incoming.result())
                if len(pending) > 32:
                    raise ValueError("too many commands during avatar preparation")
                incoming = asyncio.create_task(websocket.receive_text())
            if task in done:
                await task
                return pending
    finally:
        incoming.cancel()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, incoming, return_exceptions=True)


# Platform session ids look like "ses_..."; the engine's agent control
# channel is keyed by this id, so the platform must send its own id on the
# internal connection. Public callers keep the generated short id.
PLATFORM_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


def session_id_for(websocket: WebSocket, *, internal: bool) -> str | None:
    """Return the session id to use, or None when an explicit id is invalid.

    The platform dials `/internal/ws?session_id=<platform session id>` so that
    `dh-agent` can address the same session through `/internal/agent/ws`.
    Public connections never adopt a query id.
    """
    raw = websocket.query_params.get("session_id") if internal else None
    if raw is None:
        return uuid.uuid4().hex[:8]
    sid = raw.strip()
    return sid if PLATFORM_SESSION_ID.fullmatch(sid) else None


async def serve_websocket(websocket: WebSocket, *, internal: bool):
    global _active_sid, _active_ws, _active_task, _current_image, _current_image_revision
    sid = session_id_for(websocket, internal=internal)
    if sid is None:
        await websocket.close(code=1008, reason="invalid session id")
        return
    await websocket.accept()
    public_choice = None
    public_image_choice = None
    if not internal:
        try:
            public_choice = await asyncio.to_thread(public_voices.select_query, websocket.query_params)
            public_image_choice = await asyncio.to_thread(public_images.select_query, websocket.query_params)
        except HTTPException as exc:
            await websocket.send_json({"type": "error", "message": str(exc.detail)})
            await websocket.close(code=1008, reason="selection unavailable")
            return
    async with _lease:
        if _active_sid is not None:
            await websocket.send_json({"type": "busy", "message": "当前数字人正在使用，请稍后重试。"})
            await websocket.close(code=1013, reason="busy")
            return
        _active_sid = sid
        _active_ws = websocket
        _active_task = asyncio.current_task()

    peer = None
    session = None
    transport = None
    microphone_tasks: set[asyncio.Task] = set()
    packet = None
    audio_fanout = video_fanout = None
    observers = set()
    publisher = None
    publisher_runner = None
    provider: str | None = None
    publish_error: str | None = None
    playback_feedback = None
    greeting_claimed = False
    preparation_started = False
    trace_task = asyncio.create_task(av_trace.watch_event_loop()) if av_trace.enabled() else None
    try:
        image_id = websocket.query_params.get("image_id", "img_native_default") if internal else public_image_choice["image_id"]
        voice_id = websocket.query_params.get("voice_id", "voice_native_default") if internal else public_choice["voice_id"]
        language = platform_info.validate_language(websocket.query_params.get("lang", "zh"))
        selected_voice = platform_assets.resolve_voice(voice_id, language) if internal else public_choice["speaker"]
        selected_poster = None
        async def prepare():
            nonlocal selected_poster
            global _current_image, _current_image_revision
            if not internal:
                # Revalidate after acquiring the session lease. Uploads use the
                # same lease and cannot mutate an active conversation's catalog.
                await asyncio.to_thread(public_images.select, image_id, public_image_choice["revision"])
                await asyncio.to_thread(public_voices.select, voice_id, language, public_choice["revision"])
                await websocket.send_json({"type": "preparing", "message": "正在准备所选形象，请稍候…"})
            changed = (_current_image != image_id or
                       (not internal and _current_image_revision != public_image_choice["revision"]))
            if changed:
                # apply_image mutates the worker before warmup is confirmed.
                # Failure or cancellation cannot leave the old cache trusted.
                _current_image = None
                _current_image_revision = None
                selected_poster = await platform_assets.apply_image(image_id)
            else:
                selected_poster = POSTER if image_id == "img_native_default" else platform_assets.asset_path(image_id, "img", ".png")
            async def preparing(message):
                log.info("[%s] avatar preparing run=%s", sid, message.get("run_id"))
            await platform_assets.wait_image_ready(existing.COMPONENTS, preparing)
            # Do not publish an image switch before its run is actually warm.
            # An unsuccessful switch leaves identity unknown, not falsely old.
            if changed:
                _current_image = image_id
                _current_image_revision = None if internal else public_image_choice["revision"]
        async def bounded_prepare():
            await asyncio.wait_for(prepare(), float(os.getenv("DH_AVATAR_READY_TIMEOUT_SECONDS", "150")))
        # Worker run creation precedes native-shot compilation. Do not attach
        # a speaking session until its unique bootstrap frames are available.
        try:
            # Platform preparation requires hello to be the first packet.
            # Its UI already represents the session as preparing until then.
            preparation_started = True
            early_messages = await wait_connection_preparation(websocket, bounded_prepare)
        except (asyncio.TimeoutError, RuntimeError, HTTPException):
            await websocket.send_json({"type": "error", "message": "形象准备失败，请重试。"})
            await websocket.close(code=1011, reason="avatar preparation failed")
            return
        rtc_ice_servers, browser_ice_servers = ice_servers()
        peer = RTCPeerConnection(RTCConfiguration(iceServers=rtc_ice_servers))
        _peers.add(peer)
        audio = PcmAudioTrack()
        video = AvatarVideoTrack(selected_poster, clock=lambda: audio.position, audio=audio)
        audio_fanout, video_fanout = Fanout(audio), Fanout(video)
        peer.addTrack(audio_fanout.subscribe())
        video_sender = peer.addTrack(video_fanout.subscribe())
        _active_media.update(sid=sid, audio=audio_fanout, video=video_fanout, observers=observers, internal=internal)

        # The viewer's picture starts on a black screen while the LiveAct run
        # warms up, so do not listen to them until frames have actually been
        # sent. Frames that arrive before that are dropped, not queued.
        def mic_gate() -> bool:
            limit = MIC_READY_FRAMES
            return limit <= 0 or video._pts >= limit

        # Agora/TRTC sessions have no browser peer: the avatar is published into
        # the channel or room the platform allocated for it.
        target = None
        if internal:
            target = agora_target_from_query(websocket.query_params)
            if target is not None:
                provider = "agora"
            else:
                target = trtc_target_from_query(websocket.query_params)
                if target is not None:
                    provider = "trtc"
        if target is not None:
            try:
                if provider == "agora":
                    publisher = AgoraPublisher(target, logger=log)
                else:
                    publisher = TrtcPublisher(target, logger=log)
                # Joining the channel blocks on the native SDK, so keep it off
                # the event loop.
                await asyncio.to_thread(publisher.start)

                async def publish_failed(error):
                    log.error("[%s] media publishing failed: %s", sid, error)
                    with suppress(RuntimeError, WebSocketDisconnect):
                        await websocket.close(code=1011, reason="media publishing failed")
                # Retain a bounded delay line of unique pictures while the
                # matching audio traverses the publisher's startup cushion.
                video_queue = max(2, (AUDIO_CUSHION_MS * VIDEO_FPS + 999) // 1000 + 2)
                publisher_runner = PublishRunner(publisher, audio_fanout.subscribe(), video_fanout.subscribe(queue_size=video_queue), logger=log,
                                                 on_failure=publish_failed)
            except Exception as exc:  # noqa: BLE001 - report why the channel stayed empty
                log.exception("[%s] %s publish failed", sid, provider)
                if publisher is not None:
                    with suppress(Exception):
                        await asyncio.to_thread(publisher.close)
                if isinstance(packet, dict):
                    await websocket.send_json({"type": "command.error", "command_id": packet.get("command_id"), "message": f"{provider} publish failed: {exc}"})
                publisher = None
                publisher_runner = None
                with suppress(RuntimeError, WebSocketDisconnect):
                    await websocket.close(code=1011, reason=f"{provider} publish failed")
                return
            channel = target.channel_id if provider == "agora" else target.room_id
            log.info("[%s] published to %s channel %s", sid, provider, channel)

        @peer.on("track")
        def on_track(track):
            if track.kind != "audio" or session is None:
                return
            log.info("[%s] microphone track attached", sid)
            task = asyncio.create_task(consume_microphone(
                track, session, frame_samples=CONFIG.audio.frame_samples,
                on_frame=audio_fanout.microphone, gate=mic_gate,
            ))
            microphone_tasks.add(task)

            def finished(completed):
                microphone_tasks.discard(completed)
                if not completed.cancelled() and completed.exception() is not None:
                    log.warning("[%s] microphone ended: %s", sid, completed.exception())

            task.add_done_callback(finished)

        @peer.on("connectionstatechange")
        async def on_connectionstatechange():
            if peer.connectionState in {"failed", "closed"}:
                with suppress(RuntimeError, WebSocketDisconnect):
                    await websocket.close()

        assert existing.COMPONENTS is not None
        transport = SessionTransport(websocket, audio, video, ice_servers=browser_ice_servers,
                                     media_lead_sec=.1 if publisher is None else None,
                                     interruption_only=True)
        transport._response_sid = sid
        transport._opening_rewind_disabled = bool(
            internal and websocket.query_params.get("opening_rewind") == "0")
        transport._head_audio_disabled = bool(
            internal and websocket.query_params.get("head_audio") == "0")
        transport._idle_interrupt_disabled = bool(
            internal and websocket.query_params.get("idle_interrupt") == "0")
        transport._interrupt_restart_disabled = bool(
            internal and websocket.query_params.get("interrupt_restart") == "0")
        if transport.idle_pacer is not None:
            transport.idle_pacer._measured_opening_disabled = bool(
                internal and websocket.query_params.get("measured_opening") == "0")
            transport.idle_pacer.listen_budget.disabled = bool(
                internal and websocket.query_params.get("adaptive_listen") == "0")
            transport.idle_pacer.listen_budget.proof_disabled = bool(
                internal and websocket.query_params.get("idle_proof") == "0")
            transport.idle_pacer.listen_budget.decoder_deadline_disabled = bool(
                internal and websocket.query_params.get("decoder_deadline") == "0")
            transport.idle_pacer.listen_budget.interrupt_window_disabled = bool(
                internal and websocket.query_params.get("interrupt_window") == "0")
        session = Session(transport, CONFIG, existing.COMPONENTS, sid, **({"lang": language} if language != CONFIG.models.lang else {}))
        transport._response_session = weakref.ref(session)
        session.spk_id = selected_voice
        if not internal:
            log.info("[%s] public voice=%s revision=%s", sid, voice_id, public_choice["revision"])
        # Time context is request-local: the platform forwards the configured
        # host timezone and, when known, the viewer's browser timezone.
        if internal:
            session._dh_host_timezone = agent_control.resolve_host_timezone(
                websocket.query_params.get("host_timezone"), language)
            session._dh_client_timezone = agent_control.optional_timezone(
                websocket.query_params.get("client_timezone"))
        else:
            session._dh_host_timezone = agent_control.resolve_timezone(None)
            session._dh_client_timezone = None
        # Turning the user's pauses into one small listening reaction.
        motion.attach(session)
        # Playback now happens here, so the session learns a turn finished from
        # the audio track draining instead of from a browser report.
        transport.control = session.on_control
        # What the viewer says arrives on the engine's own Agora/TRTC
        # connection; the session consumes it exactly like a browser microphone
        # track.
        if publisher is not None:
            microphone_tasks.add(asyncio.create_task(pump_remote_audio(
                publisher, session, frame_samples=CONFIG.audio.frame_samples, logger=log,
                gate=mic_gate,
            )))
        # ReliableSession.hello waits for the actual attachment, not just the
        # upstream fire-and-forget task. Continue watching disconnects and keep
        # commands received after hello until attachment finishes.
        early_messages += await wait_connection_preparation(websocket, session.hello)
        if publisher_runner is not None:
            publisher_runner.start()
        greeted = False
        while True:
            greeting_claimed = False
            raw = early_messages.pop(0) if early_messages else await websocket.receive_text()
            # Presentation feedback is telemetry, not a session command. It
            # only acknowledges an RTP timestamp actually sent by this peer.
            if playback_feedback is not None and len(raw) < 256:
                try:
                    feedback = json.loads(raw)
                except json.JSONDecodeError:
                    feedback = None
                if isinstance(feedback, dict) and feedback.get("type") == "video_playback":
                    playback_feedback.acknowledge(feedback.get("rtp_timestamp"))
                    continue
            if internal:
                packet = None
                try:
                    if len(raw) > 70000:
                        raise ValueError("command too large")
                    packet = json.loads(raw)
                    validate_internal_packet(packet)
                    if packet.get("type") == "set_voice":
                        is_hindi = packet["spk_id"] in {"hf_alpha", platform_assets.hindi_speaker()}
                        if is_hindi != (language == "hi"):
                            raise ValueError("voice language does not match session")
                except (ValueError, TypeError, HTTPException):
                    command_id = packet.get("command_id") if isinstance(packet, dict) else None
                    await websocket.send_json({
                        "type": "command.error",
                        "command_id": command_id if isinstance(command_id, str) and len(command_id) <= 128 else None,
                        "message": "invalid command",
                    })
                    continue
            else:
                packet = json.loads(raw)
            if not isinstance(packet, dict):
                continue
            if packet.get("type") == "offer":
                if peer.remoteDescription is not None:
                    if internal:
                        await websocket.send_json({"type": "command.error", "command_id": packet.get("command_id"), "message": "offer already applied"})
                    continue
                if publisher is not None:
                    if internal:
                        await websocket.send_json({"type": "command.error", "command_id": packet.get("command_id"), "message": f"{provider} session does not accept an offer"})
                    continue
                await peer.setRemoteDescription(RTCSessionDescription(
                    sdp=localize_sdp(packet["sdp"]), type="offer",
                ))
                # SDP BUNDLE can replace the video's DTLS transport with the
                # audio transport. Install feedback on the negotiated one.
                if transport.idle_pacer is not None:
                    playback_feedback = NativePlaybackFeedback(video_sender, video, websocket, transport.idle_pacer)
                await peer.setLocalDescription(await peer.createAnswer())
                answer = advertise_sdp(peer.localDescription.sdp)
                log.info(
                    "[%s] answer host=%s relay=%s",
                    sid,
                    " typ host" in peer.localDescription.sdp,
                    " typ relay " in answer,
                )
                await websocket.send_json({"type": "answer", "sdp": answer})
            elif internal:
                try:
                    if packet["type"] == "avatar_test":
                        greeting_claimed = opening.claim_greeting(sid, packet["command_id"])
                    if packet["type"] == "avatar_test" and not greeting_claimed:
                        log.info("[%s] duplicate opening ignored: %s", sid, packet["command_id"])
                        await websocket.send_json({
                            "type": "command.accepted",
                            "command_id": packet["command_id"],
                        })
                        continue
                    if packet["type"] == "audio":
                        await feed_user_audio(session, packet["pcm"], scripted=packet.get("scripted") is True)
                    elif packet["type"] == "audio_end":
                        await scripted_message.finish(session)
                    elif packet["type"] in {"avatar_target", "avatar_relocate", "avatar_relocation_status"}:
                        ensure_websocket_open(websocket)
                        live = getattr(session, "_avatar_live", None)
                        if not session._owns_live(live):
                            raise ValueError("avatar is not owned by session")
                        result = await avatar_scene.command(getattr(live, "live", live), packet)
                        await websocket.send_json(result)
                    elif packet["type"] == "avatar_action":
                        ensure_websocket_open(websocket)
                        live = getattr(session, "_avatar_live", None)
                        if not session._owns_live(live):
                            raise ValueError("avatar is not owned by session")
                        if packet["action"] == "custom":
                            await avatar_actions.perform(getattr(live, "live", live), "custom", packet["description"])
                        else:
                            await avatar_actions.perform(getattr(live, "live", live), packet["action"])
                    else:
                        if (packet["type"] == "avatar_test" and not greeted
                                and publisher is not None):
                            greeted = True
                            await wait_for_viewer(publisher)
                        if packet["type"] in {"avatar_stop", "reset", "set_persona", "text"}:
                            await cancel_direct_speech(session)
                        ensure_websocket_open(websocket)
                        if packet["type"] in {"avatar_stop", "reset", "set_persona", "set_voice", "avatar_test"}:
                            live = getattr(session, "_avatar_live", None)
                            await avatar_actions.cancel(getattr(live, "live", live))
                            ensure_websocket_open(websocket)
                        restart_scene = False
                        if packet["type"] == "reset":
                            live = getattr(session, "_avatar_live", None)
                            raw_live = getattr(live, "live", live)
                            if raw_live and getattr(raw_live, "_dh_scene", None):
                                await raw_live.close()
                                restart_scene = True
                        await session.on_control(packet)
                        if restart_scene:
                            fresh_live = session._live_avatar()
                            if fresh_live is not None:
                                await session._start_live_avatar(fresh_live)
                    ensure_websocket_open(websocket)
                except WebSocketDisconnect:
                    if greeting_claimed:
                        opening.release_pending_greeting(session, packet["command_id"])
                    raise
                except Exception as exc:
                    if greeting_claimed:
                        opening.release_pending_greeting(session, packet["command_id"])
                    log.exception("[%s] internal command failed", sid)
                    scene_command = packet["type"] in {"avatar_target", "avatar_relocate", "avatar_relocation_status"}
                    message = str(exc) if scene_command and isinstance(exc, ValueError) else "command failed"
                    await websocket.send_json({"type": "command.error", "command_id": packet["command_id"], "message": message})
                    continue
                await websocket.send_json({"type": "command.accepted", "command_id": packet["command_id"]})
            elif packet.get("type") in {"avatar_stop", "playback_done", "reset"}:
                if packet["type"] in {"avatar_stop", "reset"}:
                    live = getattr(session, "_avatar_live", None)
                    await avatar_actions.cancel(getattr(live, "live", live))
                await session.on_control(packet)
    except WebSocketDisconnect:
        pass
    except Exception:
        if websocket_closed(websocket):
            log.info("[%s] session ended during command", sid)
        else:
            log.exception("[%s] WebRTC session failed", sid)
        with suppress(RuntimeError, WebSocketDisconnect):
            if internal and isinstance(packet, dict):
                await websocket.send_json({"type": "command.error", "command_id": packet.get("command_id"), "message": "session failed"})
            else:
                await websocket.send_json({"type": "error", "message": "连接失败，请重试。"})
    finally:
        if greeting_claimed and isinstance(packet, dict):
            # Also cover cancellation while waiting for a viewer or dispatch.
            opening.release_pending_greeting(session, packet["command_id"])
        async def teardown():
            global _current_image, _current_image_revision
            if preparation_started and session is None:
                # Disconnect, cancellation or peer setup failure can happen
                # after apply_image starts a worker but before a Session owns it.
                _current_image = None
                _current_image_revision = None
                live = getattr(existing.COMPONENTS, "avatar_live", None)
                if live is not None and not getattr(live, "_closed", False):
                    async def cancel_preparation():
                        async with live._lock:
                            if not getattr(live, "_closed", False):
                                await live.finish(force_cancel=True)
                    await cleanup_step("avatar preparation", lambda: asyncio.wait_for(cancel_preparation(), 10))
            if playback_feedback is not None:
                await cleanup_step("playback feedback", playback_feedback.close)
            if trace_task is not None:
                trace_task.cancel()
                await asyncio.gather(trace_task, return_exceptions=True)
            if publisher_runner is not None:
                await cleanup_step(f"{provider} runner", publisher_runner.close)
            if publisher is not None:
                await cleanup_step(f"{provider} publisher", lambda: asyncio.to_thread(publisher.close))
            if transport is not None:
                await cleanup_step("transport", transport.close)
            tasks = tuple(microphone_tasks)
            for task in tasks:
                task.cancel()
            _active_media.clear()
            for observer_socket in tuple(observers):
                await cleanup_step("observer", lambda: observer_socket.close(code=1000, reason="session ended"))
            for fanout in (audio_fanout, video_fanout):
                if fanout is not None:
                    await cleanup_step("fanout", fanout.close)
            await asyncio.gather(*tasks, return_exceptions=True)
            if session is not None:
                await cleanup_step("motion", lambda: motion.detach(session))
                if internal:
                    await cleanup_step("direct speech", lambda: cancel_direct_speech(session))
                await cleanup_step("session", session.close)
            if peer is not None:
                await cleanup_step("peer", peer.close)
            _peers.discard(peer)

        # Cover every cleanup step, including feedback, with lease release.
        try:
            await finish_cleanup(teardown())
        finally:
            async with _lease:
                if _active_sid == sid:
                    _active_sid = None
                    _active_ws = None
                    _active_task = None
            with suppress(RuntimeError, WebSocketDisconnect):
                await websocket.close()


app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")


# The platform speaks the opening line as soon as the control socket is
# initialised, which on a phone is seconds before the viewer has joined and
# subscribed. Waiting for the channel to show another participant keeps the
# greeting intact for whoever is actually watching, and costs a desktop only
# the few hundred milliseconds its join takes.
def _viewer_wait_sec() -> float:
    """Parse the viewer wait without letting a typo stop the container."""
    raw = (os.environ.get("DH_GREETING_VIEWER_WAIT_SEC") or "").strip()
    if not raw:
        return 5.0
    try:
        value = float(raw)
    except ValueError:
        log.warning("DH_GREETING_VIEWER_WAIT_SEC=%r is not a number; using 5.0", raw)
        return 5.0
    return value if value > 0 else 0.0


GREETING_VIEWER_WAIT_SEC = _viewer_wait_sec()


async def wait_for_viewer(publisher, budget: float | None = None) -> float:
    """Block until somebody is in the channel (or the budget runs out)."""
    if publisher is None:
        return 0.0
    limit = GREETING_VIEWER_WAIT_SEC if budget is None else budget
    if limit <= 0:
        return 0.0
    started = time.monotonic()
    while time.monotonic() - started < limit:
        if publisher.has_viewer():
            break
        await asyncio.sleep(0.05)
    waited = time.monotonic() - started
    log.info("greeting waits %.2fs for a viewer (present=%s)", waited, publisher.has_viewer())
    return waited


def validate_observer_offer(packet):
    from aiortc.sdp import SessionDescription
    if not isinstance(packet, dict) or set(packet) != {"type", "sdp"} or packet["type"] != "offer":
        raise ValueError("observer accepts only one offer")
    sdp = packet["sdp"]
    if not isinstance(sdp, str) or not sdp or len(sdp) > 65536:
        raise ValueError("invalid SDP")
    description = SessionDescription.parse(sdp)
    if not description.media or any(m.kind not in {"audio", "video"} or m.direction != "recvonly" for m in description.media):
        raise ValueError("observer must receive audio/video only")
    if len(description.media) > 2 or len({m.kind for m in description.media}) != len(description.media):
        raise ValueError("duplicate observer media")
    return sdp


@app.websocket("/internal/observe/{sid}")
async def observe(websocket: WebSocket, sid: str):
    if not authorized(websocket.headers.get("authorization", "")):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    media = dict(_active_media)
    if media.get("sid") != sid or not media.get("internal"):
        await websocket.close(code=1008, reason="session unavailable")
        return
    if len(media["observers"]) >= 4:
        await websocket.close(code=1013, reason="observer limit")
        return
    rtc, browser_ice = ice_servers()
    peer = RTCPeerConnection(RTCConfiguration(iceServers=rtc))
    _peers.add(peer)
    media["observers"].add(websocket)
    subscriptions = []

    @peer.on("connectionstatechange")
    async def state_changed():
        if peer.connectionState in {"failed", "closed"}:
            with suppress(RuntimeError, WebSocketDisconnect):
                await websocket.close()

    try:
        await websocket.send_json({"type": "hello", "sid": sid, "ice_servers": browser_ice, "observer": True})
        while True:
            raw = await websocket.receive_text()
            try:
                if len(raw) > 70000 or peer.remoteDescription is not None:
                    raise ValueError("observer accepts one offer")
                sdp = validate_observer_offer(json.loads(raw))
                await peer.setRemoteDescription(RTCSessionDescription(sdp=localize_sdp(sdp), type="offer"))
                for transceiver in peer.getTransceivers():
                    subscription = media[transceiver.kind].subscribe(microphone=transceiver.kind == "audio")
                    subscriptions.append(subscription)
                    peer.addTrack(subscription)
                await peer.setLocalDescription(await peer.createAnswer())
                await websocket.send_json({"type": "answer", "sdp": advertise_sdp(peer.localDescription.sdp)})
            except (ValueError, TypeError, KeyError, AssertionError):
                await websocket.send_json({"type": "command.error", "message": "observer accepts receive-only offer"})
                await websocket.close(code=1008)
                return
    except WebSocketDisconnect:
        pass
    finally:
        with CancelScope(shield=True):
            media["observers"].discard(websocket)
            for subscription in subscriptions:
                subscription.stop()
            await peer.close()
            _peers.discard(peer)
