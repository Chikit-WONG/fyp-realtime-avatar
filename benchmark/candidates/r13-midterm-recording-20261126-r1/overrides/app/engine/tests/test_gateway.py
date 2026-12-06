from contextlib import asynccontextmanager
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import asyncio
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient

import engine.app as gateway

class FixtureLLM:
    async def stream(self, messages):
        assert messages and messages[0]['role'] == 'system'
        yield '好'


DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy"
TOPOLOGY_KEYS = (
    "DH_PUBLIC_IP",
    "DH_INTERNAL_IP",
    "DH_TURN_HOST",
    "DH_TURN_TRANSPORT",
    "DH_TURN_LISTEN_PORT",
    "DH_TURN_RELAY_MIN_PORT",
    "DH_TURN_RELAY_MAX_PORT",
    "DH_TURN_REALM",
    "DH_TURN_URL",
    "DH_ICE_TRANSPORT_POLICY",
)


@pytest.mark.parametrize("action,extra", [("heart", {}), ("custom", {"description": "Tilts the head gently."})])
def test_internal_action_dispatch_ack_and_failure_keep_session_alive(client, monkeypatch, action, extra):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    live = SimpleNamespace()
    monkeypatch.setattr(gateway.Session, "_avatar_live", live, raising=False)
    monkeypatch.setattr(gateway.Session, "_owns_live", lambda self, item: item is live, raising=False)
    perform = AsyncMock()
    monkeypatch.setattr(gateway.avatar_actions, "perform", perform)
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        assert socket.receive_json()["type"] == "hello"
        socket.send_json({"type": "avatar_action", "command_id": "heart-1", "action": action, **extra})
        assert socket.receive_json() == {"type": "command.accepted", "command_id": "heart-1"}
        perform.assert_awaited_once_with(live, action, *extra.values())
        perform.side_effect = RuntimeError("worker unavailable")
        socket.send_json({"type": "avatar_action", "command_id": "heart-2", "action": action, **extra})
        assert socket.receive_json()["type"] == "command.error"
        socket.send_json({"type": "text", "command_id": "text-1", "text": "hello"})
        assert socket.receive_json()["type"] == "control_received"
        assert socket.receive_json()["type"] == "command.accepted"


def _parse_env(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def _parse_turnserver(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


@pytest.fixture
def client(monkeypatch):
    frames: list[bytes] = []

    @asynccontextmanager
    async def model_lifespan(app, *, initialize_avatar=None):
        monkeypatch.setattr(gateway.existing, "COMPONENTS", SimpleNamespace(avatar=None, llm=FixtureLLM()))
        await initialize_avatar()
        yield

    class Session:
        def __init__(self, transport, config, components, sid):
            self.transport = transport

        async def hello(self):
            await self.transport.send_text('{"type":"hello"}')

        async def on_control(self, packet):
            await self.transport.send_text('{"type":"control_received"}')

        async def on_audio(self, data):
            frames.append(data)

        async def close(self):
            pass

    monkeypatch.setattr(gateway.existing, "lifespan", model_lifespan)
    monkeypatch.setattr(gateway, "Session", Session)
    monkeypatch.setenv("DH_STUN_URL", "")
    import threading

    async def tracked_app(scope, receive, send):
        try:
            await gateway.app(scope, receive, send)
        finally:
            completed = scope.get("cpu_test_asgi_completed")
            if completed is not None:
                completed.set()

    class CompletedSocket:
        def __init__(self, socket):
            self.socket = socket
            self.completed = threading.Event()
            socket.scope["cpu_test_asgi_completed"] = self.completed

        def __enter__(self):
            return self.socket.__enter__()

        def __exit__(self, exc_type, exc_value, traceback):
            from anyio import ClosedResourceError, BrokenResourceError
            if not self.completed.is_set():
                try:
                    self.socket.close()
                except (ClosedResourceError, BrokenResourceError):
                    # A force-release may already have closed the test stream.
                    assert self.completed.wait(5), "closed stream without ASGI cleanup"
            finished = self.completed.wait(5)
            try:
                result = self.socket.__exit__(exc_type, exc_value, traceback)
            except CancelledError:
                # AnyIO's portal handle remains alive after the ASGI call
                # returns. Only accept its context-exit cancellation after
                # the actual application has finished all of its cleanup.
                assert finished, "ASGI cleanup did not complete before cancellation"
                return False
            assert finished, "ASGI cleanup did not complete before context exit"
            return result

    class CompletedClient(TestClient):
        def websocket_connect(self, *args, **kwargs):
            return CompletedSocket(super().websocket_connect(*args, **kwargs))

    with CompletedClient(tracked_app) as instance:
        instance.audio_frames = frames
        yield instance
    assert gateway._active_sid is None
    assert not gateway._peers


def test_state_avatar_settings_win_over_the_checkout_template(tmp_path, monkeypatch):
    """The platform's persisted avatar must survive the tracked upstream file.

    Upstream bd56d3a tracks `avatar_settings.json` with the demo's avatar id and
    Roadmap reads it from the application root at startup, while this gateway
    writes the switches into /state. Without the mirror the checkout's template
    would win on every container start.
    """
    state, app = tmp_path / "state", tmp_path / "app"
    state.mkdir()
    app.mkdir()
    monkeypatch.setattr(gateway.existing, "AVATAR_SETTINGS_PATH", tmp_path / "unset.json")
    (app / "avatar_settings.json").write_text('{"avatar_id": "2237862afeccc2e56497740d", "mask_revision": 0}')
    gateway.seed_avatar_settings(state, app)
    # Nothing persisted yet: the checkout's own file is left alone.
    assert json.loads((app / "avatar_settings.json").read_text())["avatar_id"] == "2237862afeccc2e56497740d"
    assert gateway.existing.AVATAR_SETTINGS_PATH == tmp_path / "unset.json"
    (state / "avatar_settings.json").write_text('{"avatar_id": "1234567890ab", "mask_revision": 3}')
    gateway.seed_avatar_settings(state, app)
    assert json.loads((app / "avatar_settings.json").read_text()) == {"avatar_id": "1234567890ab", "mask_revision": 3}
    assert gateway.existing.AVATAR_SETTINGS_PATH == state / "avatar_settings.json"


def test_startup_survives_a_stuck_avatar_prepare(monkeypatch):
    """A stalled LiveAct preparation must not block the gateway from starting.

    The worker keeps answering 200 while the preparation never turns ready; an
    unbounded wait left the gateway unable to accept any connection (healthz
    timed out) and needed a manual restart. Startup is bounded now, so the
    process serves degraded instead of hanging.
    """
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    @asynccontextmanager
    async def hanging_lifespan(app, *, initialize_avatar=None):
        monkeypatch.setattr(gateway.existing, "COMPONENTS", SimpleNamespace(avatar=None, llm=FixtureLLM()))
        try:
            await initialize_avatar()
            yield
        except BaseException:
            raise

    async def never_returns():
        await asyncio.sleep(3600)

    monkeypatch.setattr(gateway.existing, "lifespan", hanging_lifespan)
    monkeypatch.setattr(gateway.platform_assets, "apply_image", lambda image_id: never_returns())
    monkeypatch.setenv("DH_STARTUP_PREPARE_TIMEOUT_SECONDS", "1")
    monkeypatch.setattr(gateway.existing, "upload_avatar_image", lambda *args, **kwargs: never_returns())
    monkeypatch.setattr(gateway.existing, "COMPONENTS", SimpleNamespace(avatar=object()))

    started = time.monotonic()
    with TestClient(gateway.app) as instance:
        elapsed = time.monotonic() - started
        assert instance.get("/healthz").json()["ok"] is True
    assert elapsed < 10, f"startup still waited on the stuck preparation ({elapsed:.1f}s)"


def test_force_release_ends_the_session_holding_the_lease(client, monkeypatch):
    """An authorized release closes the holder's socket; nothing else does it.

    A client that vanishes leaves the lease held with no session the platform can
    close, so the next prepare is refused as busy. The endpoint closes the socket
    of the session that holds the lease, which runs its own teardown.
    """
    class FakeSocket:
        def __init__(self):
            self.closed = None

        async def close(self, code=None, reason=None):
            self.closed = (code, reason)

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "release-key")
    # Nothing is running: the endpoint reports that instead of failing.
    assert client.post("/internal/release").status_code == 401
    empty = client.post("/internal/release", headers={"Authorization": "Bearer release-key"})
    assert empty.status_code == 200
    assert empty.json() == {"ok": True, "released": False, "reason": "no active session"}

    socket = FakeSocket()
    monkeypatch.setattr(gateway, "_active_sid", "sid-under-test")
    monkeypatch.setattr(gateway, "_active_ws", socket)
    released = client.post("/internal/release", headers={"Authorization": "Bearer release-key"})
    assert released.status_code == 200
    assert released.json() == {"ok": True, "released": True, "session_id": "sid-under-test"}
    assert socket.closed is not None, "the endpoint did not close the session socket"
    monkeypatch.setattr(gateway, "_active_sid", None)
    monkeypatch.setattr(gateway, "_active_ws", None)


def test_force_release_actually_frees_an_idle_websocket_session(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "release-key")
    try:
        with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer release-key"}) as socket:
            assert socket.receive_json()["type"] == "hello"
            assert client.get("/healthz").json()["active"]
            released = client.post("/internal/release", headers={"Authorization": "Bearer release-key"})
            assert released.status_code == 200
            deadline = time.monotonic() + 2
            while client.get("/healthz").json()["active"] and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not client.get("/healthz").json()["active"], "release left the engine lease occupied"
    except CancelledError:
        # TestClient propagates cancellation of the server WebSocket task.
        pass


def test_liveact_cancel_finishes_the_streaming_run(monkeypatch):
    from server.avatar.liveact_client import LiveActClient
    from engine import roadmap_compat

    calls = []

    async def finish_audio(self, run_id):
        calls.append(run_id)

    monkeypatch.setattr(LiveActClient, "finish_audio", finish_audio)
    roadmap_compat.apply_liveact_cancel()
    asyncio.run(LiveActClient.cancel(object.__new__(LiveActClient), "run-under-test"))
    assert calls == ["run-under-test"]


def test_health_and_audio_only_controls(client):
    assert client.get("/healthz").json() == {"ok": True, "active": False}
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        hello = socket.receive_json()
        assert hello["type"] == "hello"
        assert hello["ice_servers"] == []
        assert client.get("/healthz").json()["active"]
        socket.send_json({"type": "text", "text": "must not reach the session"})
        socket.send_json({"type": "avatar_stop"})
        assert socket.receive_json()["type"] == "control_received"


def test_invalid_offer_releases_session_for_reconnect(client):
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()["type"] == "hello"
        socket.send_json({"type": "offer", "sdp": 123})
        assert socket.receive_json()["type"] == "error"
        assert socket.receive()["type"] == "websocket.close"
    assert client.get("/healthz").json()["active"] is False
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()["type"] == "hello"


def test_busy_session_does_not_replace_current_lease(client):
    with client.websocket_connect("/ws") as first:
        assert first.receive_json()['type'] == 'preparing'
        assert first.receive_json()["type"] == "hello"
        with client.websocket_connect("/ws") as second:
            assert second.receive_json()["type"] == "busy"
        assert client.get("/healthz").json()["active"]
        first.send_json({"type": "avatar_stop"})
        assert first.receive_json()["type"] == "control_received"


def test_offer_sdp_rewrites_public_turn_address_to_the_host_nic(monkeypatch):
    monkeypatch.setenv("DH_PUBLIC_IP", "124.222.5.200")
    monkeypatch.setenv("DH_INTERNAL_IP", "172.17.0.6")
    sdp = "a=candidate:1 1 udp 16777215 124.222.5.200 7882 typ relay raddr 1.2.3.4 rport 9"
    localized = gateway.localize_sdp(sdp)
    assert "172.17.0.6" in localized
    assert "124.222.5.200" not in localized


def test_answer_sdp_keeps_host_candidates_on_the_internal_nic(monkeypatch):
    monkeypatch.setenv("DH_PUBLIC_IP", "124.222.5.200")
    monkeypatch.setenv("DH_INTERNAL_IP", "172.17.0.6")
    sdp = "a=candidate:1 1 udp 2130706431 172.17.0.6 40000 typ host"
    advertised = gateway.advertise_sdp(sdp)
    assert "172.17.0.6" in advertised
    assert "124.222.5.200" not in advertised


def test_answer_sdp_advertises_relay_candidates_on_the_public_eip(monkeypatch):
    monkeypatch.setenv("DH_PUBLIC_IP", "124.222.5.200")
    monkeypatch.setenv("DH_INTERNAL_IP", "172.17.0.6")
    sdp = "a=candidate:1 1 udp 16777215 172.17.0.6 60001 typ relay raddr 172.17.0.6 rport 9"
    advertised = gateway.advertise_sdp(sdp)
    assert "124.222.5.200 60001 typ relay" in advertised
    assert "172.17.0.6" not in advertised


def test_ice_host_addresses_are_pinned_to_the_forwarded_nic(monkeypatch):
    import aioice.ice as ice
    monkeypatch.setenv("DH_INTERNAL_IP", "172.17.0.6")
    original = ice.get_host_addresses
    gateway.pin_ice_host_addresses()
    try:
        assert ice.get_host_addresses(True, False) == ["172.17.0.6"]
        assert ice.get_host_addresses(False, True) == []
    finally:
        ice.get_host_addresses = original


def test_turn_is_only_published_to_the_browser(monkeypatch):
    monkeypatch.setenv("DH_STUN_URL", "stun:example:19302")
    monkeypatch.setenv("DH_TURN_URL", "turn:example:60000?transport=udp,turn:example:7881?transport=tcp")
    monkeypatch.setenv("DH_TURN_USERNAME", "user")
    monkeypatch.setenv("DH_TURN_CREDENTIAL", "secret")
    rtc, browser = gateway.ice_servers()
    assert "stun:example:19302" in rtc[0].urls
    assert all("turn:" not in str(server.urls) for server in rtc)
    assert browser[-1]["urls"] == [
        "turn:example:60000?transport=udp",
        "turn:example:7881?transport=tcp",
    ]


def test_network_topology_files_agree():
    network = _parse_env(DEPLOY_DIR / "network.env")
    example = _parse_env(DEPLOY_DIR / ".env.example")
    turn = _parse_turnserver(DEPLOY_DIR / "turnserver.conf")
    for key in TOPOLOGY_KEYS:
        assert network[key] == example[key]
        assert network[key], key
    assert turn["listening-port"] == network["DH_TURN_LISTEN_PORT"]
    assert turn["listening-ip"] == network["DH_INTERNAL_IP"]
    assert turn["relay-ip"] == network["DH_INTERNAL_IP"]
    assert turn["external-ip"] == f"{network['DH_PUBLIC_IP']}/{network['DH_INTERNAL_IP']}"
    assert turn["min-port"] == network["DH_TURN_RELAY_MIN_PORT"]
    assert turn["max-port"] == network["DH_TURN_RELAY_MAX_PORT"]
    assert turn["realm"] == network["DH_TURN_REALM"]
    assert network["DH_TURN_URL"] == (
        f"turn:{network['DH_TURN_HOST']}:{network['DH_TURN_LISTEN_PORT']}"
        f"?transport={network['DH_TURN_TRANSPORT']}"
    )
    assert network["DH_ICE_TRANSPORT_POLICY"] == "relay"
    conf = (DEPLOY_DIR / "turnserver.conf").read_text()
    assert "lt-cred-mech" in conf
    # The comment above documents `user=`; only an active line is a leak.
    assert not any(line.startswith("user=") for line in conf.splitlines())
    assert "allowed-peer-ip=172.17.0.6" in conf
    assert "allowed-peer-ip=124.222.5.200" in conf


def test_compose_matches_gpu2_serving_flags():
    text = (DEPLOY_DIR / "compose.split.yaml").read_text()
    # "0" is the live reference's setting: restarting the run each turn darkened
    # the picture for the first seconds of every reply.
    assert 'LIVEACT_RESTART_EACH_TURN: "0"' in text
    assert 'LIVEACT_BG_LOCK: "1"' in text
    # Chinese runs FireRedASR-AED-L with no second pass (0.10.0), and the turn
    # text score comes from the matching FireRed EOT model.
    assert "ASR_IMPL: firered" in text
    assert "ASR_FINAL_MODEL: \"\"" in text
    assert "FIRERED_ASR_ROOT: /data/models/sources/FireRedASR" in text
    assert "TEXT_EOT_IMPL: firered" in text
    assert "DH_LLM_PYTHON: /mnt/datadisk0/roadmap-ref2-migration-20260914/RoadmapDemo/.venv-vllm/bin/python" in text
    assert "LIVEACT_CHUNK_SCHEDULE: ${LIVEACT_CHUNK_SCHEDULE:-1,2}" in text
    assert "LIVEACT_CHUNK_SCHEDULE=1,2" in (DEPLOY_DIR / ".env.example").read_text()
    assert "/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro" in text


@pytest.mark.parametrize("configured,authorization", [(None, None), ("secret", None), ("secret", "Bearer wrong")])
def test_internal_authentication_rejects_before_accept(client, monkeypatch, configured, authorization):
    from starlette.websockets import WebSocketDisconnect

    if configured is None:
        monkeypatch.delenv("DH_INTERNAL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("DH_INTERNAL_API_KEY", configured)
    headers = {"Authorization": authorization} if authorization else {}
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect("/internal/ws", headers=headers):
            pass
    assert error.value.code == 1008
    assert not client.get("/healthz").json()["active"]


def _agent_bound_session():
    """Fake Roadmap session wrapped like the gateway wraps the real one."""
    from engine import agent_control

    class FakeSession:
        def __init__(self, transport, config, components, sid, **kwargs):
            self.transport = transport
            self.sid = sid
            self.history = []
            self._turn_seq = 0
            self._collecting = False
            self._reply_task = None
            self._open_playback_id = 0
            self._avatar_live = None
            self.metrics = SimpleNamespace(turn_seq=0)

        async def hello(self):
            await self.transport.send_text(json.dumps({"type": "hello", "sid": self.sid}))

        async def on_control(self, packet):
            await self.transport.send_text('{"type":"control_received"}')

        async def on_audio(self, data):
            pass

        async def close(self):
            pass

    return agent_control.wrap_session(FakeSession)


def test_internal_adopts_platform_session_id_for_agent_binding(client, monkeypatch):
    from engine import agent_control

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setenv("DH_AGENT_API_KEY", "agent-secret")
    monkeypatch.setattr(gateway, "Session", _agent_bound_session())
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws?session_id=ses_platform_1", headers=headers) as socket:
        hello = socket.receive_json()
        assert hello["sid"] == "ses_platform_1"
        binding = agent_control.current("ses_platform_1")
        assert binding is not None
        assert binding.session.sid == "ses_platform_1"
        # The real dh-agent handshake must resolve the same binding the
        # platform main connection registered.
        with client.websocket_connect("/internal/agent/ws?session_id=ses_platform_1",
                                      headers={"Authorization": "Bearer agent-secret"}) as agent:
            agent_hello = agent.receive_json()
            assert agent_hello["type"] == "agent.hello"
            assert agent_hello["session_id"] == "ses_platform_1"
            assert agent_hello["epoch"] == binding.epoch
            assert agent_hello["turn_seq"] == 0
    assert agent_control.current("ses_platform_1") is None
    assert not client.get("/healthz").json()["active"]


def test_session_id_falls_back_when_absent_and_public_ignores_it(client, monkeypatch):
    from engine import agent_control

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway, "Session", _agent_bound_session())
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws", headers=headers) as socket:
        internal_sid = socket.receive_json()["sid"]
        assert len(internal_sid) == 8
        assert agent_control.current(internal_sid) is not None
    with client.websocket_connect("/ws?session_id=ses_public_1") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        public_sid = socket.receive_json()["sid"]
        assert public_sid != "ses_public_1"
        assert len(public_sid) == 8


def test_agent_connection_is_retryable_while_platform_session_starts(client, monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("DH_AGENT_API_KEY", "agent-secret")
    monkeypatch.setattr(gateway, "_active_sid", "ses_starting")
    try:
        with pytest.raises(WebSocketDisconnect) as error:
            with client.websocket_connect(
                "/internal/agent/ws?session_id=ses_starting",
                headers={"Authorization": "Bearer agent-secret"},
            ):
                pass
    finally:
        monkeypatch.setattr(gateway, "_active_sid", None)
    assert error.value.code == 1013


@pytest.mark.parametrize("value", ["bad id", "", "a" * 129, "ses/../../x"])
def test_internal_rejects_invalid_explicit_session_id(client, monkeypatch, value):
    from urllib.parse import quote

    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect(f"/internal/ws?session_id={quote(value, safe='')}", headers=headers):
            pass
    assert error.value.code == 1008
    assert not client.get("/healthz").json()["active"]


def test_internal_commands_and_shared_lease(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        assert socket.receive_json()["type"] == "hello"
        with client.websocket_connect("/ws") as other:
            assert other.receive_json()["type"] == "busy"
        for packet in [
            {"type": "set_persona", "text": "Host persona", "persist": False},
            {"type": "set_voice", "spk_id": "demo_spk"},
            {"type": "text", "text": "Hello"},
            {"type": "avatar_test", "text": "Speak this"},
            {"type": "avatar_stop"},
            {"type": "reset"},
        ]:
            packet["command_id"] = packet["type"]
            socket.send_json(packet)
            assert socket.receive_json()["type"] == "control_received"
            assert socket.receive_json() == {"type": "command.accepted", "command_id": packet["type"]}


@pytest.mark.parametrize("packet", [
    [], {"type": "text", "text": "missing id"},
    {"type": "text", "text": 123},
    {"type": "text", "text": "x" * 8193},
    {"type": "set_persona", "text": "persona", "persist": True},
    {"type": "set_persona", "text": "persona"},
    {"type": "set_voice", "spk_id": "unknown"},
    {"type": "playback_done"}, {"type": "avatar_stop", "unexpected": True},
    {"type": "offer", "sdp": 123}, {"type": []},
])
def test_internal_rejects_invalid_commands_without_losing_lease(client, monkeypatch, packet):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    if isinstance(packet, dict) and packet.get("text") != "missing id":
        packet = {**packet, "command_id": "invalid"}
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        socket.send_json(packet)
        assert socket.receive_json()["type"] == "command.error"
        socket.send_text("{broken json")
        assert socket.receive_json()["type"] == "command.error"
        socket.send_json({"type": "reset", "command_id": "valid"})
        assert socket.receive_json()["type"] == "control_received"
        assert socket.receive_json()["type"] == "command.accepted"


def test_internal_cannot_replace_native_lease(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    with client.websocket_connect("/ws") as native:
        assert native.receive_json()['type'] == 'preparing'
        native.receive_json()
        with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as internal:
            assert internal.receive_json()["type"] == "busy"
        native.send_json({"type": "reset"})
        assert native.receive_json()["type"] == "control_received"


def test_internal_control_failure_is_correlated(client, monkeypatch):
    async def fail(self, packet):
        raise RuntimeError("private failure")

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway.Session, "on_control", fail)
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        socket.send_json({"type": "reset", "command_id": "failure"})
        assert socket.receive_json() == {"type": "command.error", "command_id": "failure", "message": "command failed"}


def test_duplicate_greeting_command_is_accepted_but_executed_once(client, monkeypatch):
    from engine import opening

    calls = []

    class Session:
        def __init__(self, transport, config, components, sid):
            self.transport = transport
            self.sid = sid

        async def hello(self):
            await self.transport.send_text('{"type":"hello"}')

        async def on_control(self, packet):
            calls.append(packet)
            await self.transport.send_text('{"type":"control_received"}')

        async def close(self):
            pass

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway, "Session", Session)
    opening._seen.clear()
    packet = {
        "type": "avatar_test",
        "command_id": "greeting-idempotent",
        "text": "欢迎来到直播间",
    }
    with client.websocket_connect(
        "/internal/ws?session_id=ses_greeting",
        headers={"Authorization": "Bearer secret"},
    ) as socket:
        assert socket.receive_json()["type"] == "hello"
        socket.send_json(packet)
        assert socket.receive_json()["type"] == "control_received"
        assert socket.receive_json()["type"] == "command.accepted"
        socket.send_json(packet)
        assert socket.receive_json() == {
            "type": "command.accepted",
            "command_id": "greeting-idempotent",
        }
    assert calls == [packet]


@pytest.mark.parametrize("command", [
    {"type": "avatar_stop"}, {"type": "reset"},
    {"type": "set_persona", "text": "new persona", "persist": False},
    {"type": "text", "text": "new question"}, None,
])
def test_internal_cancels_direct_speech_before_control_or_close(client, monkeypatch, command):
    import asyncio

    state = {"cancelled": False, "closed": False}

    async def direct_speech():
        try:
            await asyncio.Event().wait()
            state["late_audio"] = True
        finally:
            state["cancelled"] = True

    async def on_control(self, packet):
        if packet["type"] == "avatar_test":
            self._avatar_task = asyncio.create_task(direct_speech())
            await asyncio.sleep(0)
        else:
            assert state["cancelled"]
            assert self._avatar_task is None

    async def close(self):
        assert state["cancelled"]
        assert self._avatar_task is None
        state["closed"] = True

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway.Session, "on_control", on_control)
    monkeypatch.setattr(gateway.Session, "close", close)
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        socket.send_json({"type": "avatar_test", "text": "speech", "command_id": "speech"})
        assert socket.receive_json()["type"] == "command.accepted"
        if command is not None:
            socket.send_json({**command, "command_id": "cancel"})
            assert socket.receive_json() == {"type": "command.accepted", "command_id": "cancel"}
            assert state["cancelled"]
    assert state["closed"]
    assert "late_audio" not in state


def test_internal_asset_auth_validation_and_lease(client, monkeypatch, tmp_path):
    import io
    from PIL import Image
    monkeypatch.setenv("DH_PLATFORM_ASSETS", str(tmp_path))
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    image = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(image, format="PNG")
    raw = image.getvalue()
    url = "/internal/images/img_example"
    headers = {"Authorization": "Bearer secret"}
    assert client.post(url, files={"image": ("a.png", raw)}).status_code == 401
    assert client.post(url, headers=headers, files={"image": ("a.png", b"invalid")}).status_code == 400
    assert client.post(url, headers=headers, files={"image": ("a.png", raw)}).status_code == 200
    assert client.post(url, headers=headers, files={"image": ("a.png", raw)}).status_code == 200
    Image.new("RGB", (8, 8), "blue").save(image := io.BytesIO(), format="PNG")
    assert client.post(url, headers=headers, files={"image": ("a.png", image.getvalue())}).status_code == 409
    with client.websocket_connect("/internal/ws", headers=headers) as socket:
        socket.receive_json()
        assert client.post(url, headers=headers, files={"image": ("a.png", raw)}).status_code == 409
        socket.send_json({"type": "set_avatar", "image_id": "../escape", "command_id": "bad"})
        assert socket.receive_json()["type"] == "command.error"
        socket.send_json({"type": "set_voice", "spk_id": "unregistered", "command_id": "bad"})
        assert socket.receive_json()["type"] == "command.error"


def test_voice_upload_enforces_reference_length_and_persists(client, monkeypatch, tmp_path):
    import io
    import wave
    monkeypatch.setenv("DH_PLATFORM_ASSETS", str(tmp_path))
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    calls = []

    async def clone(raw, voice_id, name, prompt_text, lang="zh", duration=0.0):
        calls.append(raw)
        return {"id": "spk_cloned", "prompt_text": "sample"}

    monkeypatch.setattr(gateway.platform_assets, "clone_voice", clone)

    def sample(seconds):
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x01\x00" * int(seconds * 16000))
        return output.getvalue()

    url = "/internal/voices/voice_test"
    # The platform's upload contract is 5-30 s of mono 16 kHz PCM16 (the 4 s
    # limit belongs to the *shipped* default reference, see check_voice_ref.py).
    assert client.post(url, headers=headers, files={"audio": ("a.wav", sample(4.01))}).status_code == 400
    assert client.post(url, headers=headers, files={"audio": ("a.wav", sample(31))}).status_code == 400
    raw = sample(6)
    result = client.post(url, headers=headers, files={"audio": ("a.wav", raw)})
    assert result.status_code == 200
    assert result.json()["spk_id"] == "spk_cloned"
    assert client.post(url, headers=headers, files={"audio": ("a.wav", raw)}).status_code == 200
    assert len(calls) == 1
    # A replay with the same voice id keeps the ready copy instead of rejecting
    # it or overwriting the reviewed reference (the stable id is the idempotency
    # key; platform workers lazily replay their stored source file).
    replay = client.post(url, headers=headers, files={"audio": ("a.wav", raw)}, data={"name": "changed"})
    assert replay.status_code == 200 and replay.json()["spk_id"] == "spk_cloned"
    assert len(calls) == 1
    with client.websocket_connect("/internal/ws", headers=headers) as socket:
        socket.receive_json()
        socket.send_json({"type": "set_voice", "spk_id": "spk_cloned", "command_id": "voice"})
        assert socket.receive_json()["type"] == "control_received"
        assert socket.receive_json()["type"] == "command.accepted"
        assert client.post(url + "/preview", headers=headers, json={"text": "hello"}).status_code == 409


class _CloneTTS:
    """Cloning-capable TTS backend, shaped like the CosyVoice/Chatterbox client."""

    def __init__(self, speaker):
        self.speaker = speaker
        self.clones = []

    async def clone(self, audio, filename="prompt.wav", prompt_text="", name="", spk_id=""):
        self.clones.append({"audio": audio, "prompt_text": prompt_text, "name": name, "spk_id": spk_id})
        return {"id": self.speaker, "prompt_text": prompt_text}


def _hindi_wav(seconds=2.0):
    import io
    import wave
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x00" * int(seconds * 16000))
    return output.getvalue()


def _with_hindi_profile(monkeypatch):
    """Make the deployment advertise a Hindi profile (Chatterbox backend)."""
    monkeypatch.setattr(gateway.existing.COMPONENTS, "langs", {"hi": object()}, raising=False)
    monkeypatch.setattr(gateway.existing, "_models_for",
                        lambda lang: SimpleNamespace(tts_impl="chatterbox" if lang == "hi" else "cosyvoice"))


def test_hindi_voice_upload_clones_on_the_hindi_backend(client, monkeypatch, tmp_path):
    """Hindi voice cloning is supported and must not touch the Chinese backend.

    Chatterbox conditions on the reference audio alone, so no transcript may be
    demanded (the CosyVoice path recovers it with ASR); and because both clients
    expose /clone, a wrong backend would answer happily and store a speaker id
    the Hindi host can never speak with.
    """
    monkeypatch.setenv("DH_PLATFORM_ASSETS", str(tmp_path))
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    _with_hindi_profile(monkeypatch)
    hindi, chinese = _CloneTTS("spk_hi_cloned"), _CloneTTS("spk_zh_cloned")
    monkeypatch.setattr(gateway.existing, "_tts_for", lambda lang: hindi if lang == "hi" else chinese)
    monkeypatch.setattr(gateway.existing, "_prepare_prompt", lambda raw: (raw, 2.0))
    transcribed = []
    monkeypatch.setattr(gateway.existing, "_transcribe_prompt", lambda raw: transcribed.append(raw) or "बोला गया")
    headers = {"Authorization": "Bearer secret"}
    result = client.post("/internal/voices/voice_hi_demo", headers=headers, files={"audio": ("a.wav", _hindi_wav(6.0))}, data={"name": "印地语音色", "lang": "hi"})
    assert result.status_code == 200
    assert result.json()["spk_id"] == "spk_hi_cloned"
    assert result.json()["lang"] == "hi"
    assert chinese.clones == []
    assert len(hindi.clones) == 1 and hindi.clones[0]["prompt_text"] == ""
    assert transcribed == []
    # The stored asset keeps its language: the audition and the session both read
    # it from there instead of guessing from the id.
    assert gateway.platform_assets.voice_language("voice_hi_demo") == "hi"
    assert gateway.platform_assets.resolve_voice("voice_hi_demo", "hi") == "spk_hi_cloned"
    with pytest.raises(gateway.HTTPException):
        gateway.platform_assets.resolve_voice("voice_hi_demo", "zh")
    info = client.get("/internal/info", headers=headers).json()
    assert info["capabilities"]["voice_clone_languages"] == ["hi", "zh"]


def test_cloned_hindi_voice_previews_on_the_hindi_backend(client, monkeypatch, tmp_path):
    monkeypatch.setenv("DH_PLATFORM_ASSETS", str(tmp_path))
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    _with_hindi_profile(monkeypatch)
    (tmp_path / "voice_hi_demo.json").write_text(json.dumps(
        {"voice_id": "voice_hi_demo", "spk_id": "spk_hi_cloned", "lang": "hi", "status": "ready"}))
    calls = []

    async def preview(req, lang=None):
        from fastapi.responses import Response
        calls.append({"spk_id": req.spk_id, "lang": lang})
        return Response(b"wav", media_type="audio/wav")

    monkeypatch.setattr(gateway.existing, "preview_voice", preview)
    headers = {"Authorization": "Bearer secret"}
    assert client.post("/internal/voices/voice_hi_demo/preview", json={"text": "नमस्ते"}, headers=headers).status_code == 200
    assert calls == [{"spk_id": "spk_hi_cloned", "lang": "hi"}]
    # The built-in Hindi voice keeps working through the same route.
    calls.clear()
    assert client.post("/internal/voices/voice_native_hi/preview", json={"text": "नमस्ते"}, headers=headers).status_code == 200
    assert calls == [{"spk_id": gateway.platform_assets.hindi_speaker(), "lang": "hi"}]


def test_observer_auth_and_command_rejection(client, monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/internal/observe/no-session"):
            pass
    with client.websocket_connect("/internal/ws", headers=headers) as owner:
        owner.receive_json()
        sid = gateway._active_sid
        with client.websocket_connect(f"/internal/observe/{sid}", headers=headers) as observer:
            assert observer.receive_json()["observer"] is True
            observer.send_json({"type": "text", "text": "forbidden"})
            assert observer.receive_json()["type"] == "command.error"
            assert observer.receive()["code"] == 1008
        owner.send_json({"type": "avatar_stop", "command_id": "still-alive"})
        assert owner.receive_json()["type"] == "control_received"
        assert owner.receive_json()["type"] == "command.accepted"


def test_observer_real_rtc_receives_same_session_media(client, monkeypatch):
    import asyncio
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}

    # The fixture has no LiveAct worker. Supply fresh AVF1 records rather than
    # expecting the media track to replay its poster while negotiating RTC.
    import io
    from PIL import Image
    from server.avatar.liveact_client import FRAME_HEADER, FRAME_MAGIC

    original_hello = gateway.Session.hello

    async def hello(self):
        await original_hello(self)

        async def video_source():
            index = 0
            while True:
                image = io.BytesIO()
                Image.new("RGB", (32, 48), (index % 256, index // 256, 80)).save(image, "JPEG")
                jpeg = image.getvalue()
                await self.transport.send_bytes(
                    FRAME_HEADER.pack(FRAME_MAGIC, index, index * 50, 32, 48, len(jpeg)) + jpeg
                )
                index += 1
                await asyncio.sleep(0.05)

        self.video_source = asyncio.create_task(video_source())

    async def close(self):
        self.video_source.cancel()
        await asyncio.gather(self.video_source, return_exceptions=True)

    monkeypatch.setattr(gateway.Session, "hello", hello)
    monkeypatch.setattr(gateway.Session, "close", close)

    import numpy as np
    from fractions import Fraction
    from aiortc import AudioStreamTrack
    from av import AudioFrame

    class Microphone(AudioStreamTrack):
        def __init__(self):
            super().__init__()
            self.pts = 0

        async def recv(self):
            await asyncio.sleep(0.02)
            samples = np.sin((np.arange(960) + self.pts) * 2 * np.pi * 600 / 48000) * 8000
            frame = AudioFrame.from_ndarray(samples.astype(np.int16).reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = 48000
            frame.pts, frame.time_base = self.pts, Fraction(1, 48000)
            self.pts += 960
            return frame

    async def on_audio(self, pcm):
        pass
    monkeypatch.setattr(gateway.Session, "on_audio", on_audio, raising=False)

    async def negotiate(socket, microphone=False):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        tracks = {}
        peer.on("track", lambda track: tracks.update({track.kind: track}))
        if microphone:
            peer.addTrack(Microphone())
        else:
            peer.addTransceiver("audio", direction="recvonly")
        peer.addTransceiver("video", direction="recvonly")
        await peer.setLocalDescription(await peer.createOffer())
        socket.send_json({"type": "offer", "sdp": peer.localDescription.sdp})
        answer = await asyncio.to_thread(socket.receive_json)
        assert answer["type"] == "answer"
        await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))
        return peer, tracks

    async def run(owner, observer):
        primary, primary_tracks = await negotiate(owner, microphone=True)
        secondary, secondary_tracks = await negotiate(observer)
        try:
            frames = await asyncio.wait_for(asyncio.gather(*[
                track.recv() for tracks in (primary_tracks, secondary_tracks) for track in tracks.values()
            ]), 10)
            assert len(frames) == 4
            assert all(frame.pts is not None for frame in frames)
            assert gateway._active_media["audio"].task is not None
            assert len(gateway._active_media["audio"].subscribers) == 2
            async def magnitude(track):
                maximum = 0
                for _ in range(10):
                    frame = await track.recv()
                    maximum = max(maximum, float(np.abs(frame.to_ndarray().astype(np.int32)).mean()))
                return maximum
            owner_volume, observer_volume = await asyncio.wait_for(asyncio.gather(
                magnitude(primary_tracks["audio"]), magnitude(secondary_tracks["audio"]),
            ), 10)
            assert owner_volume < 10
            assert observer_volume > 100
        finally:
            await secondary.close()
            await primary.close()

    async def wait_observer_closed():
        async def empty():
            while gateway._active_media.get("observers"):
                await asyncio.sleep(.01)
        await asyncio.wait_for(empty(), 5)

    async def wait_owner_closed():
        async def released():
            while gateway._active_sid is not None:
                await asyncio.sleep(.01)
        await asyncio.wait_for(released(), 5)
        assert gateway._active_sid is None
        assert not gateway._active_media
        assert not gateway._peers

    with client.websocket_connect("/internal/ws", headers=headers) as owner:
        owner.receive_json()
        with client.websocket_connect(f"/internal/observe/{gateway._active_sid}", headers=headers) as observer:
            observer.receive_json()
            asyncio.run(run(owner, observer))
            # TestClient cancels its server task on context exit. Deliver a
            # real disconnect and await cleanup before that harness action.
            observer.close()
            client.portal.call(wait_observer_closed)
        owner.close()
        client.portal.call(wait_owner_closed)


def test_query_selects_assets_before_hello_and_restores_default(client, monkeypatch, tmp_path):
    from PIL import Image
    monkeypatch.setenv("DH_PLATFORM_ASSETS", str(tmp_path))
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway, "_current_image", "img_native_default")
    Image.new("RGB", (8, 8), "red").save(tmp_path / "img_selected.png")
    (tmp_path / "voice_selected.json").write_text(json.dumps({"spk_id": "spk_selected"}))
    selected = []

    async def apply(image_id):
        selected.append(image_id)
        return gateway.POSTER if image_id == "img_native_default" else tmp_path / "img_selected.png"

    async def hello(self):
        await self.transport.send_text(json.dumps({"type": "hello", "speaker": self.spk_id, "image": selected[-1]}))

    monkeypatch.setattr(gateway.platform_assets, "apply_image", apply)
    monkeypatch.setattr(gateway.Session, "hello", hello)
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws?image_id=img_selected&voice_id=voice_selected", headers=headers) as socket:
        assert socket.receive_json()["speaker"] == "spk_selected"
        assert selected == ["img_selected"]
    with client.websocket_connect("/internal/ws", headers=headers) as socket:
        hello = socket.receive_json()
        assert hello["speaker"] == "demo_spk"
        assert hello["image"] == "img_native_default"
    assert selected == ["img_selected", "img_native_default"]


def test_observer_rejects_microphone_sdp(client, monkeypatch):
    import asyncio
    from aiortc import RTCConfiguration, RTCPeerConnection
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}

    async def offer():
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            peer.addTransceiver("audio", direction="sendrecv")
            await peer.setLocalDescription(await peer.createOffer())
            return peer.localDescription.sdp
        finally:
            await peer.close()

    sdp = asyncio.run(offer())
    with client.websocket_connect("/internal/ws", headers=headers) as owner:
        owner.receive_json()
        with client.websocket_connect(f"/internal/observe/{gateway._active_sid}", headers=headers) as observer:
            observer.receive_json()
            observer.send_json({"type": "offer", "sdp": sdp})
            assert observer.receive_json()["type"] == "command.error"
            assert observer.receive()["code"] == 1008


def test_owner_disconnect_closes_observer(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws", headers=headers) as owner:
        owner.receive_json()
        with client.websocket_connect(f"/internal/observe/{gateway._active_sid}", headers=headers) as observer:
            observer.receive_json()
            owner.close()
            assert observer.receive()["code"] == 1000


def test_default_voice_preview(client, monkeypatch):
    from fastapi.responses import Response
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    async def preview(req, lang=None):
        assert lang == "zh"
        assert req.spk_id == "demo_spk"
        return Response(b"wav", media_type="audio/wav")
    monkeypatch.setattr(gateway.existing, "preview_voice", preview)
    response = client.post("/internal/voices/voice_native_default/preview", json={"text": "hello"}, headers={"Authorization": "Bearer secret"})
    assert response.status_code == 200
    assert response.content == b"wav"


class _SpeechTTS:
    """Minimal CosyVoice-shaped backend for the speech route."""

    sample_rate = 16000

    def __init__(self):
        self.calls = []

    async def synth(self, text, preempt=False, spk_id=None):
        self.calls.append({"text": text, "preempt": preempt, "spk_id": spk_id})
        yield b"\x01\x00" * 8


def test_speech_synthesis_uses_the_builtin_voice_without_preempting(client, monkeypatch):
    tts = _SpeechTTS()
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway.existing, "_tts_for", lambda lang: tts if lang == "zh" else None)
    headers = {"Authorization": "Bearer secret"}
    response = client.post("/internal/speech", json={"text": "hello there", "lang": "zh"}, headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")
    # Never preempt: the host may be speaking right now, and a preempting
    # request would cancel the sentence it is in the middle of.
    assert tts.calls == [{"text": "hello there", "preempt": False, "spk_id": "demo_spk"}]
    assert client.post("/internal/speech", json={"text": "hello"}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/internal/speech", json={"text": "  "}, headers=headers).status_code == 400
    assert client.post("/internal/speech", json={"text": "x" * 1001}, headers=headers).status_code == 400
    assert client.post("/internal/speech", json={"text": "hello", "voice_id": "v"}, headers=headers).status_code == 400
    # A language the deployment does not serve is refused, not silently answered
    # in Chinese.
    assert client.post("/internal/speech", json={"text": "hello", "lang": "hi"}, headers=headers).status_code == 503


def test_speech_synthesis_is_allowed_while_a_session_holds_the_lease(client, monkeypatch):
    tts = _SpeechTTS()
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway.existing, "_tts_for", lambda lang: tts)
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws", headers=headers) as socket:
        assert socket.receive_json()["type"] == "hello"
        assert client.get("/healthz").json()["active"]
        # The voice audition refuses here; the console's message composer must not.
        assert client.post("/internal/voices/voice_native_default/preview", json={"text": "hi"}, headers=headers).status_code == 409
        assert client.post("/internal/speech", json={"text": "hi"}, headers=headers).status_code == 200


def test_internal_audio_marks_scripted_frames(client, monkeypatch):
    """The console's marker reaches the session as a scripted frame."""
    import base64
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    calls: list[tuple[bytes, bool]] = []
    forwarded = gateway.feed_user_audio

    async def record(session, encoded, *, scripted=False):
        calls.append((base64.b64decode(encoded), scripted))
        return await forwarded(session, encoded, scripted=scripted)

    monkeypatch.setattr(gateway, "feed_user_audio", record)
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        for index, scripted in enumerate((True, False)):
            socket.send_json({
                "type": "audio", "command_id": f"frame-{index}",
                "pcm": base64.b64encode(b"\x00\x01" * 4).decode(), "scripted": scripted,
            })
            assert socket.receive_json() == {"type": "command.accepted", "command_id": f"frame-{index}"}
    assert calls == [(b"\x00\x01" * 4, True), (b"\x00\x01" * 4, False)]
    assert client.audio_frames == [b"\x00\x01" * 4, b"\x00\x01" * 4]


def test_one_scripted_clip_is_one_turn(monkeypatch):
    """A marked clip holds its pauses and audio_end commits the whole message."""
    from server.config import CONFIG
    from server.turn.state_machine import Action, OpenTurn

    from engine import scripted_message

    scripted_message.install()
    frame_ms = CONFIG.audio.frame_ms
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    # (frames, vad, marked): the pause belongs to the clip, the padding does not.
    plan = ((8, 1.0, True), (3, 0.0, True), (8, 1.0, True), (3, 0.0, False))

    def run(*, scripted: bool) -> tuple[list, bool, float]:
        turn = OpenTurn(CONFIG.turn, frame_ms)
        session = SimpleNamespace(
            turn=turn, _dh_scripted_until=0.0, _dh_scripted_turn=False,
            _dh_trusted=False, _dh_trusted_token=None, _dh_scripted_held=None,
            _collecting=True,
        )
        scripted_message._open_turn(session)
        actions: list = []
        pause_silence = 0.0
        for index, (frames, vad, marked) in enumerate(plan):
            session._dh_scripted_until = time.monotonic() + 5.0 if scripted and marked else 0.0
            for _ in range(frames):
                clock["ms"] += frame_ms
                emitted = turn.on_frame(vad)
                actions += emitted
                if Action.REQUEST_EOT_CHECK in emitted:
                    # Stands in for the session's Smart Turn check.
                    turn.evidence.audio_eot = 0.98
            if index == 1:
                pause_silence = turn.silence_ms
        held = session._dh_scripted_turn
        if scripted:
            async def dispatch(action):
                actions.append(action)
            session._dispatch = dispatch
            assert asyncio.run(scripted_message.finish(session))
        return actions, held, pause_silence

    _, _, live_pause = run(scripted=False)
    marked, trusted, marked_pause = run(scripted=True)
    assert live_pause > 0
    assert marked_pause == 0
    assert marked.count(Action.COMMIT) == 1
    assert Action.INTERRUPT not in marked
    assert trusted is True


def test_a_later_scripted_message_holds_the_floor_too(monkeypatch):
    """Every message of a session holds the floor, not just the first one.

    The session builds a new `OpenTurn` whenever a turn ends, so the second
    ready-made clip of a session arrives on a turn the shim had never wrapped:
    wrapping once per session left that message unprotected and the clip was cut
    into fragments again, each answered on its own.
    """
    from server.config import CONFIG
    from server.turn.state_machine import Action, OpenTurn

    from engine import scripted_message

    scripted_message.install()
    frame_ms = CONFIG.audio.frame_ms
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    first = OpenTurn(CONFIG.turn, frame_ms)
    session = SimpleNamespace(
        turn=first, _dh_scripted_until=0.0, _dh_scripted_turn=False,
        _dh_trusted=False, _dh_trusted_token=None, _dh_scripted_held=None,
    )
    scripted_message._open_turn(session)
    assert session._dh_scripted_held is first
    # The first message committed and the session moved on to another turn.
    second = OpenTurn(CONFIG.turn, frame_ms)
    session.turn = second
    scripted_message._open_turn(session)
    assert session._dh_scripted_held is second, "the new turn was left unwrapped"
    session._dh_scripted_until = time.monotonic() + 5.0
    actions: list = []
    for frames, vad in ((8, 1.0), (3, 0.0), (8, 1.0)):
        for _ in range(frames):
            clock["ms"] += frame_ms
            emitted = second.on_frame(vad)
            actions += emitted
            if Action.REQUEST_EOT_CHECK in emitted:
                turn_evidence = second.evidence
                turn_evidence.audio_eot = 0.98
    assert actions.count(Action.COMMIT) == 0


def test_scripted_transcript_keeps_a_long_hindi_sentence():
    """Both live and scripted Hindi keep a coherent long sentence."""
    from server.asr import whisper_asr

    from engine import scripted_message

    scripted_message.install()
    # The shipped hi_15 sample: sixteen words averaging two visible characters.
    sentence = "किसी ने मेरे छोटे भाई को जान बूज कर बहुत बुरा कहा। यह गलत है ना।"
    assert whisper_asr._clean(sentence) == sentence
    session = SimpleNamespace(_dh_trusted=False, _dh_trusted_token=None)
    scripted_message.set_trusted(session, True)
    try:
        assert whisper_asr._clean(sentence) == sentence
    finally:
        scripted_message.set_trusted(session, False)
    assert whisper_asr._clean(sentence) == sentence


def test_scripted_transcription_accepts_context_prompt(monkeypatch):
    from server.asr import whisper_asr

    from engine import scripted_message

    scripted_message.install()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(whisper_asr, "_MODEL", None)
    assert whisper_asr._transcribe_sync([], "hi", prompt="previous words") == ""


def test_internal_audio_frames_reach_the_session_audio_path(client, monkeypatch):
    import base64
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    frames = [bytes(range(0, 32)), b"\x00\x01" * 4]
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        for index, frame in enumerate(frames):
            socket.send_json({"type": "audio", "command_id": f"audio-{index}", "pcm": base64.b64encode(frame).decode()})
            assert socket.receive_json() == {"type": "command.accepted", "command_id": f"audio-{index}"}
        # The session keeps the lease: an injected frame is conversation input,
        # not a control command that replaces it.
        assert client.get("/healthz").json()["active"]
    assert client.audio_frames == frames


@pytest.mark.parametrize("packet", [
    {"type": "audio"},
    {"type": "audio", "pcm": ""},
    {"type": "audio", "pcm": "not base64!"},
    {"type": "audio", "pcm": "AAAA", "text": "extra"},
    {"type": "audio", "pcm": "A" * 8193},
    {"type": "audio", "pcm": "AAAA", "scripted": "yes"},
])
def test_internal_audio_rejects_malformed_frames(client, monkeypatch, packet):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        socket.receive_json()
        socket.send_json({**packet, "command_id": "audio-bad"})
        assert socket.receive_json()["type"] == "command.error"
        # Three bytes is valid base64 but not a whole int16 frame.
        if packet.get("pcm") != "AAAA":
            socket.send_json({"type": "audio", "command_id": "audio-odd", "pcm": "AQID"})
            assert socket.receive_json()["type"] == "command.error"
        socket.send_json({"type": "reset", "command_id": "still-alive"})
        assert socket.receive_json()["type"] == "control_received"
        assert socket.receive_json()["type"] == "command.accepted"
    assert client.audio_frames == []


@pytest.mark.asyncio
async def test_clone_uses_stable_bounded_speaker_id_for_crash_retry(monkeypatch):
    ids = []
    class TTS:
        async def clone(self, audio, **kwargs):
            ids.append(kwargs["spk_id"])
            return {"id": kwargs["spk_id"]}
    tts = TTS()
    monkeypatch.setattr(gateway.existing, "COMPONENTS", SimpleNamespace(tts=tts))
    monkeypatch.setattr(gateway.existing, "_tts_for", lambda lang: tts)
    monkeypatch.setattr(gateway.existing, "_prepare_prompt", lambda raw: (raw, 2.0))
    monkeypatch.setattr(gateway.platform_info, "validate_language", lambda language: language)
    voice_id = "voice_" + "a" * 80
    first = await gateway.platform_assets.clone_voice(b"audio", voice_id, "sample", "spoken words")
    second = await gateway.platform_assets.clone_voice(b"audio", voice_id, "sample", "spoken words")
    assert first == second
    assert ids[0] == ids[1]
    assert len(ids[0]) <= 64


def test_runtime_info_and_samples_require_auth(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setenv("DH_ENGINE_VERSION", "test-version")
    headers = {"Authorization": "Bearer secret"}
    assert client.get("/internal/info").status_code == 401
    response = client.get("/internal/info", headers=headers).json()
    assert response["version"] == "test-version"
    assert response["capabilities"]["languages"] == ["zh"]
    assert "secret" not in str(response)
    assert client.get("/internal/samples?lang=hi").status_code == 401
    items = client.get("/internal/samples?lang=hi", headers=headers).json()["samples"]
    # The whole reference sample set ships with the engine: 16 Hindi clips, each
    # with the Chinese line so an operator who cannot read Devanagari can choose.
    assert len(items) == 16
    assert [item["id"] for item in items] == [f"hi_{index:02d}" for index in range(1, 17)]
    assert all(item["language"] == "hi" and item["translation"] and item["duration_seconds"] > 1 for item in items)
    assert items[0]["text"].startswith("नमस्ते")
    assert items[0]["translation"] == "你好！你是谁？"
    audio = client.get("/internal/samples/hi_01.wav", headers=headers)
    assert audio.status_code == 200 and audio.content.startswith(b"RIFF")
    assert client.get("/internal/samples/hi_16.wav", headers=headers).status_code == 200
    assert client.get("/internal/samples/not_real.wav", headers=headers).status_code == 404
    assert client.get("/internal/samples?lang=xx", headers=headers).status_code == 400


def test_language_selection_does_not_fallback(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    with client.websocket_connect("/internal/ws?lang=hi", headers=headers) as socket:
        assert socket.receive_json()["type"] == "error"
        assert socket.receive()["type"] == "websocket.close"
    assert gateway._active_sid is None
    from fastapi import HTTPException
    with pytest.raises(HTTPException):
        gateway.platform_assets.resolve_voice("voice_native_hi", "zh")
    # The built-in Hindi voice follows the deployed backend (HI_TTS_SPK_ID),
    # so the Kokoro-era speaker name is not baked into the resolver.
    assert gateway.platform_assets.resolve_voice("voice_native_hi", "hi") == gateway.platform_assets.hindi_speaker()


def test_hindi_voice_matches_the_deployed_tts_backend(monkeypatch):
    """The built-in Hindi voice must be one the deployed backend advertises.

    The GPU2 stack serves Hindi through Chatterbox, whose /tts rejects any other
    speaker with 404. A Kokoro-era name therefore produced text replies with no
    audio and no lip movement; this guards the mapping on both sides.
    """
    import importlib

    from fastapi import HTTPException

    # Default deployment: the Chatterbox speaker from the GPU2 profile.
    monkeypatch.delenv("HI_TTS_SPK_ID", raising=False)
    assert gateway.platform_assets.hindi_speaker() == "spk_hindi_video_783e"
    assert gateway.platform_assets.resolve_voice("voice_native_hi", "hi") == "spk_hindi_video_783e"
    assert gateway.platform_assets.registered_speaker("spk_hindi_video_783e")

    # A deployment that runs another backend (for example Kokoro) must be honoured,
    # so the mapping follows configuration instead of a hard-coded name.
    monkeypatch.setenv("HI_TTS_SPK_ID", "hf_alpha")
    importlib.reload(gateway.platform_assets)
    try:
        assert gateway.platform_assets.resolve_voice("voice_native_hi", "hi") == "hf_alpha"
        # Chinese must never borrow the Hindi speaker.
        assert gateway.platform_assets.resolve_voice("voice_native_default", "zh") == "demo_spk"
        with pytest.raises(HTTPException):
            gateway.platform_assets.resolve_voice("voice_native_hi", "zh")
    finally:
        monkeypatch.delenv("HI_TTS_SPK_ID", raising=False)
        importlib.reload(gateway.platform_assets)


def test_chinese_native_voice_uses_the_deployed_voxcpm_speaker(monkeypatch):
    monkeypatch.setenv("TTS_SPK_ID", "spk_bcec238c7c9543fe")
    assert gateway.platform_assets.resolve_voice("voice_native_default", "zh") == "spk_bcec238c7c9543fe"
    assert gateway.platform_assets.registered_speaker("spk_bcec238c7c9543fe")


def test_hindi_session_uses_language_and_default_speaker(client, monkeypatch):
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway.existing.COMPONENTS, "langs", {"hi": object()}, raising=False)
    original = gateway.Session
    class HindiSession(original):
        def __init__(self, transport, config, components, sid, lang=None):
            assert lang == "hi"
            super().__init__(transport, config, components, sid)
        async def hello(self):
            assert self.spk_id == gateway.platform_assets.hindi_speaker()
            await super().hello()
    monkeypatch.setattr(gateway, "Session", HindiSession)
    with client.websocket_connect("/internal/ws?lang=hi&voice_id=voice_native_hi", headers={"Authorization": "Bearer secret"}) as socket:
        assert socket.receive_json()["type"] == "hello"


def test_preempted_socket_cannot_start_a_delayed_command():
    from starlette.websockets import WebSocketState, WebSocketDisconnect
    socket = SimpleNamespace(application_state=WebSocketState.DISCONNECTED,
                             client_state=WebSocketState.CONNECTED)
    with pytest.raises(WebSocketDisconnect): gateway.ensure_websocket_open(socket)


def test_feedback_cleanup_failure_still_releases_session_lease(client, monkeypatch):
    class Peer:
        def __init__(self, *args): self.localDescription = self.remoteDescription = None
        def addTrack(self, track): return SimpleNamespace()
        def on(self, name): return lambda handler: handler
        async def setRemoteDescription(self, description): pass
        async def createAnswer(self): return SimpleNamespace(sdp="v=0\r\n", type="answer")
        async def setLocalDescription(self, description): self.localDescription = description
        async def close(self): pass
    class BrokenFeedback:
        def __init__(self, *args): pass
        async def close(self): raise RuntimeError("feedback teardown failed")
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setattr(gateway, "RTCPeerConnection", Peer)
    monkeypatch.setattr(gateway, "NativePlaybackFeedback", BrokenFeedback)
    try:
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()['type'] == 'preparing'
            assert socket.receive_json()["type"] == "hello"
            socket.send_json({"type": "offer", "sdp": "v=0\r\n"})
            assert socket.receive_json()["type"] == "answer"
    except CancelledError:
        pass  # TestClient can cancel its server task during context exit.
    for _ in range(100):
        if not client.get("/healthz").json()["active"]: break
        time.sleep(.01)
    assert not client.get("/healthz").json()["active"]


@pytest.mark.parametrize("kind", ["reset", "avatar_stop"])
def test_native_control_cancels_current_gesture(client, monkeypatch, kind):
    from unittest.mock import AsyncMock

    live = SimpleNamespace()
    monkeypatch.setattr(gateway.Session, "_avatar_live", live, raising=False)
    cancel = AsyncMock()
    monkeypatch.setattr(gateway.avatar_actions, "cancel", cancel)
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()["type"] == "hello"
        socket.send_json({"type": kind})
        assert socket.receive_json()["type"] == "control_received"
        cancel.assert_awaited_once_with(live)


@pytest.mark.parametrize("kind,extra", [
    ("avatar_target", {"target_id": "window", "description": "Seated by the window."}),
    ("avatar_relocate", {"target_id": "window", "transition": {"description": "Move back.", "duration_ms": 2400}}),
    ("avatar_relocation_status", {"relocation_id": "move-1"}),
])
def test_scene_commands_reuse_platform_session_authorization(client, monkeypatch, kind, extra):
    from unittest.mock import AsyncMock
    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    live = SimpleNamespace()
    monkeypatch.setattr(gateway.Session, "_avatar_live", live, raising=False)
    monkeypatch.setattr(gateway.Session, "_owns_live", lambda self, item: item is live, raising=False)
    execute = AsyncMock(return_value={"type": "avatar.relocation", "status": "moving"})
    monkeypatch.setattr(gateway.avatar_scene, "command", execute)
    with client.websocket_connect("/internal/ws", headers={"Authorization": "Bearer secret"}) as socket:
        assert socket.receive_json()["type"] == "hello"
        packet = {"type": kind, "command_id": "move-1", **extra}
        socket.send_json(packet)
        assert socket.receive_json() == {"type": "avatar.relocation", "status": "moving"}
        assert socket.receive_json() == {"type": "command.accepted", "command_id": "move-1"}
        execute.assert_awaited_once_with(live, packet)
        socket.send_json({**packet, "unrecognized": True})
        assert socket.receive_json()["type"] == "command.error"


def test_scene_reset_starts_a_fresh_live_run(client, monkeypatch):
    from unittest.mock import AsyncMock
    monkeypatch.setenv('DH_INTERNAL_API_KEY', 'secret')
    raw = SimpleNamespace(_dh_scene=object(), close=AsyncMock())
    fresh = SimpleNamespace()
    monkeypatch.setattr(gateway.Session, '_avatar_live', raw, raising=False)
    monkeypatch.setattr(gateway.Session, '_live_avatar', lambda self: fresh, raising=False)
    start = AsyncMock()
    monkeypatch.setattr(gateway.Session, '_start_live_avatar', start, raising=False)
    monkeypatch.setattr(gateway.avatar_actions, 'cancel', AsyncMock())
    with client.websocket_connect('/internal/ws', headers={'Authorization':'Bearer secret'}) as socket:
        socket.receive_json()
        socket.send_json({'type':'reset','command_id':'reset-scene'})
        assert socket.receive_json()['type']=='control_received'
        assert socket.receive_json()=={'type':'command.accepted','command_id':'reset-scene'}
        raw.close.assert_awaited_once()
        start.assert_awaited_once_with(fresh)


def test_avatar_preparation_precedes_hello(client, monkeypatch):
    order = []

    async def ready(components, notify):
        order.append("preparing")
        await notify({"type": "avatar_status", "state": "warming"})
        await asyncio.sleep(.01)
        order.append("ready")

    async def hello(self):
        assert order == ["preparing", "ready"]
        await self.transport.send_text(json.dumps({"type": "hello"}))

    monkeypatch.setattr(gateway.platform_assets, "wait_image_ready", ready)
    monkeypatch.setattr(gateway.Session, "hello", hello)
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()["type"] == "hello"


@pytest.mark.parametrize('fail', [False, True, 'disconnect'])
def test_agora_media_pumps_wait_for_real_session_attachment(client, monkeypatch, fail):
    from unittest.mock import AsyncMock
    order = []
    class Publisher:
        def __init__(self, *args, **kwargs): pass
        def start(self): order.append('sdk')
        def close(self): order.append('close')
    class Runner:
        def __init__(self, *args, **kwargs): pass
        def start(self):
            assert 'attached' in order
            order.append('pumps')
        async def close(self): pass
    async def hello(self):
        await self.transport.send_text('{"type":"hello"}')
        if fail == 'disconnect':
            await asyncio.Event().wait()
        await asyncio.sleep(.02)
        if fail:
            raise RuntimeError('attachment failed')
        order.append('attached')
    async def microphone(*args, **kwargs): await asyncio.Event().wait()
    monkeypatch.setenv('DH_INTERNAL_API_KEY', 'secret')
    monkeypatch.setattr(gateway.Session, 'hello', hello)
    monkeypatch.setattr(gateway, 'AgoraPublisher', Publisher)
    monkeypatch.setattr(gateway, 'PublishRunner', Runner)
    monkeypatch.setattr(gateway, 'pump_remote_audio', microphone)
    monkeypatch.setattr(gateway.avatar_actions, 'cancel', AsyncMock())
    with client.websocket_connect('/internal/ws?publish=agora&agora_app_id=a&agora_channel=c&agora_token=t&agora_uid=1',
            headers={'Authorization':'Bearer secret'}) as socket:
        assert socket.receive_json()['type'] == 'hello'
        if fail == 'disconnect':
            pass
        elif fail:
            socket.send_json({'type':'reset','command_id':'early-command'})
            assert socket.receive_json()['type'] == 'error'
        else:
            socket.send_json({'type':'reset','command_id':'early-command'})
            assert socket.receive_json()['type'] == 'control_received'
            assert socket.receive_json()['type'] == 'command.accepted'
    assert ('pumps' in order) is not fail
    assert order[-1] == 'close'


def test_failed_agora_start_closes_sdk_and_releases_gateway_lease(client, monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    closed = []
    class Publisher:
        def __init__(self, *args, **kwargs): pass
        def start(self): raise RuntimeError('Agora publish failed audio=-7 video=0')
        def close(self): closed.append(True)
    monkeypatch.setenv('DH_INTERNAL_API_KEY', 'secret')
    monkeypatch.setattr(gateway, 'AgoraPublisher', Publisher)
    with client.websocket_connect('/internal/ws?publish=agora&agora_app_id=a&agora_channel=c&agora_token=t&agora_uid=1',
            headers={'Authorization':'Bearer secret'}) as socket:
        with pytest.raises(WebSocketDisconnect) as error:
            socket.receive_json()
        assert error.value.code == 1011
    assert closed == [True]
    assert gateway._active_sid is None
    with client.websocket_connect('/ws') as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()['type'] == 'hello'


def test_avatar_preparation_failure_never_starts_session(client, monkeypatch):
    async def fail(components, notify):
        raise asyncio.TimeoutError()

    async def hello(self):
        pytest.fail("session started before avatar was ready")

    monkeypatch.setattr(gateway.platform_assets, "wait_image_ready", fail)
    monkeypatch.setattr(gateway.Session, "hello", hello)
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()['type'] == 'preparing'
        assert socket.receive_json()["type"] == "error"


def test_failed_avatar_preparation_does_not_commit_image_cache(client, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("DH_INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(gateway, "_current_image", "img_old")
    monkeypatch.setattr(
        gateway.platform_assets, "apply_image",
        AsyncMock(return_value=Path("/tmp/new-avatar.png")))

    async def fail(components, notify):
        raise asyncio.TimeoutError()

    monkeypatch.setattr(gateway.platform_assets, "wait_image_ready", fail)
    with client.websocket_connect(
        "/internal/ws?image_id=img_new",
        headers={"Authorization": "Bearer secret"},
    ) as socket:
        assert socket.receive_json()["type"] == "error"
    assert gateway._current_image is None
    applied = []
    async def apply(image):
        applied.append(image)
        return gateway.POSTER
    monkeypatch.setattr(gateway.platform_assets, 'apply_image', apply)
    monkeypatch.setattr(gateway.platform_assets, 'wait_image_ready', AsyncMock())
    with client.websocket_connect('/internal/ws?image_id=img_old',
            headers={'Authorization':'Bearer secret'}) as socket:
        assert socket.receive_json()['type'] == 'hello'
    assert applied == ['img_old']
    assert gateway._current_image == 'img_old'


def test_failed_greeting_dispatch_allows_same_command_retry(client, monkeypatch):
    from engine import opening
    from unittest.mock import AsyncMock
    opening._seen.clear()
    calls = []
    async def control(self, packet):
        calls.append(packet)
        if len(calls) == 1:
            raise RuntimeError('dispatch failed')
    monkeypatch.setenv('DH_INTERNAL_API_KEY', 'secret')
    monkeypatch.setattr(gateway.Session, 'on_control', control)
    monkeypatch.setattr(gateway.Session, 'sid', 'ses_greeting_retry', raising=False)
    monkeypatch.setattr(gateway.avatar_actions, 'cancel', AsyncMock())
    packet = dict(type='avatar_test', command_id='retry', text='你好')
    with client.websocket_connect('/internal/ws?session_id=ses_greeting_retry',
            headers={'Authorization':'Bearer secret'}) as socket:
        assert socket.receive_json()['type'] == 'hello'
        socket.send_json(packet)
        assert socket.receive_json()['type'] == 'command.error'
        socket.send_json(packet)
        assert socket.receive_json()['type'] == 'command.accepted'
    assert len(calls) == 2


def test_cancelled_avatar_switch_invalidates_cache_and_next_host_reapplies(client, monkeypatch):
    import threading
    from unittest.mock import AsyncMock
    entered = threading.Event()
    cancelled = []
    async def apply(image):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(image)
    monkeypatch.setenv('DH_INTERNAL_API_KEY', 'secret')
    monkeypatch.setattr(gateway, '_current_image', 'img_old')
    monkeypatch.setattr(gateway.platform_assets, 'apply_image', apply)
    with client.websocket_connect('/internal/ws?image_id=img_new',
            headers={'Authorization':'Bearer secret'}):
        assert entered.wait(1)
    assert cancelled == ['img_new']
    assert gateway._current_image is None
    applied = AsyncMock(return_value=gateway.POSTER)
    monkeypatch.setattr(gateway.platform_assets, 'apply_image', applied)
    monkeypatch.setattr(gateway.platform_assets, 'wait_image_ready', AsyncMock())
    with client.websocket_connect('/internal/ws?image_id=img_old',
            headers={'Authorization':'Bearer secret'}) as socket:
        assert socket.receive_json()['type'] == 'hello'
    applied.assert_awaited_once_with('img_old')
