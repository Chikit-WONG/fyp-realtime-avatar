"""Unit tests for the restricted external-director control plane.

The protocol core talks to a fake websocket and a fake Roadmap session; the
real integration points are exercised against this side of the seam so the
tests stay offline.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from engine import agent_control


class _Metrics:
    """Stand-in for Roadmap's TurnMetrics: a fresh per-turn metrics object."""

    def __init__(self, turn_seq=0, t_llm_first=0.0):
        self.turn_seq = turn_seq
        self.t_llm_first = t_llm_first


class BaseSession:
    """Minimal stand-in for Roadmap's Session, shared by all directed tests."""

    def __init__(self, sid="session-1"):
        self.sid = sid
        self.lang = "zh"
        self.history = [{"role": "system", "content": "persona"}]
        self._turn_seq = 4
        self._collecting = False
        self._reply_task = None
        self._open_playback_id = 0
        self._avatar_live = None
        self._closed = False
        self.metrics = _Metrics(turn_seq=4)
        self.comps = SimpleNamespace(llm=SimpleNamespace(temperature=0.0))
        self.sent = []
        self.replies = []
        self.reply_gate = None
        self.dispatched = []
        self.cancelled_reasons = []

    def _owns_live(self, live):
        return live is not None and not getattr(live, "_closed", False)

    def _reply_messages(self, text):
        return self.history + [{"role": "user", "content": text}]

    async def send_json(self, value):
        self.sent.append(value)

    async def close(self):
        pass

    async def _run_reply(self, text, spec):
        # Mirror Roadmap: the user text lands in history before the LLM request
        # context is assembled, so a proactive sentinel must be filtered there.
        self.history.append({"role": "user", "content": text})
        messages = self._reply_messages(text)
        self.replies.append({"text": text, "messages": messages})
        if self.reply_gate is not None:
            await self.reply_gate.wait()
        self.history.append({"role": "assistant", "content": "hello"})

    async def _dispatch(self, action):
        self.dispatched.append(action)

    async def _cancel_reply(self, reason):
        self.cancelled_reasons.append(reason)
        task, self._reply_task = self._reply_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


DirectedSession = agent_control.wrap_session(BaseSession)


@pytest.fixture(autouse=True)
def _isolate_agent_sessions():
    agent_control._sessions.clear()
    yield
    agent_control._sessions.clear()


_DISCONNECT = object()


class FakeWebSocket:
    def __init__(self, messages=(), *, hold=False):
        self.incoming = asyncio.Queue()
        for message in messages:
            self.incoming.put_nowait(message)
        if not hold:
            self.incoming.put_nowait(_DISCONNECT)
        self.sent = []
        self.accepted = False
        self.closed = None

    async def accept(self):
        self.accepted = True

    async def send_json(self, value):
        self.sent.append(value)

    async def receive_text(self):
        item = await self.incoming.get()
        if item is _DISCONNECT:
            raise agent_control.WebSocketDisconnect(1000)
        return item

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)
        self.incoming.put_nowait(_DISCONNECT)

    def push(self, message):
        self.incoming.put_nowait(message)


def _now_ms():
    return time.time_ns() // 1_000_000


def _command(session, type_="agent.action", **overrides):
    value = {
        "type": type_,
        "command_id": "cmd-1",
        "session_id": session.sid,
        "epoch": session._agent.epoch,
        "turn_seq": session._turn_seq,
        "expires_at_ms": _now_ms() + 5_000,
    }
    if type_ == "agent.action":
        value["action"] = "warm_smile"
    else:
        value["intent"] = "quiet_companion"
    value.update(overrides)
    return json.dumps(value)


async def _wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def _settle(session, timeout=2.0):
    await _wait_until(
        lambda: session._agent.proactive_task is None
        and session._agent.pending_prompt is None,
        timeout,
    )
    await asyncio.sleep(0.01)


async def _serve_once(session, messages, after=0):
    ws = FakeWebSocket(messages)
    await asyncio.wait_for(agent_control.serve(ws, session.sid, after), 2)
    await _settle(session)
    return ws


def _results(ws):
    return [item for item in ws.sent if item.get("type") == "agent.command_result"]


def _kept_history(session):
    """History without the volatile assistant line the fake reply appends."""
    return [
        message
        for message in session.history
        if not (message.get("role") == "assistant" and message.get("content") == "hello")
    ]


def test_reply_messages_adds_chinese_asr_hint_without_changing_history():
    session = DirectedSession("asr-hint")
    text = "这个礼物箱是这个吗这个礼物箱是这个吗这个礼物箱是这个吗"
    messages = session._reply_messages(text)
    assert session.history[0] == {"role": "system", "content": "persona"}
    assert "本轮转写有相邻重复片段" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": text}

    session.lang = "hi"
    # The Hindi path now uses the same context-repair policy and the script-
    # independent repetition detector instead of silently trusting ASR.
    assert "本轮转写有相邻重复片段" in session._reply_messages(text)[0]["content"]


def test_neutral_ack_model_view_keeps_raw_history_and_explicit_emotion():
    session = DirectedSession('ack-model-view')
    raw = '哼我懂你的意思了'
    session.history.append({'role': 'user', 'content': raw})
    messages = session._reply_messages(raw)
    assert messages[-1]['content'] == '我懂你的意思了'
    assert session.history[-1]['content'] == raw
    assert session.history[0]['content'] == 'persona'
    angry = '哼，我真的生气了，刚才那句话让我不舒服'
    assert session._reply_messages(angry)[-1]['content'] == angry


def test_reply_messages_adds_hindi_context_repair_hint():
    session = DirectedSession("hindi-asr-hint")
    session.lang = "hi"
    messages = session._reply_messages("मुझे बैंक का ओटीपी भेजना है")
    content = messages[0]["content"]
    assert "homophone" in content
    assert "高风险" in content
    assert session.history == [{"role": "system", "content": "persona"}]




def test_sampled_llm_resamples_repeated_lines():
    import asyncio
    from types import SimpleNamespace

    class Completions:
        def __init__(self, contents):
            self.contents = list(contents)
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            content = self.contents[min(len(self.calls) - 1, len(self.contents) - 1)]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    class FakeLLM:
        def __init__(self, contents):
            self.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions(contents)))
            self.model = "fake"
            self.max_tokens = 16

    async def run():
        repeated = "重庆火锅确实狠，你是点那种特辣的吗？"
        fresh = "窗外云飘得慢，我正想泡杯茶。"
        base = FakeLLM([repeated, fresh])
        wrapper = agent_control._SampledLLM(base, avoid=[repeated])
        output = "".join([chunk async for chunk in wrapper.stream([{"role": "system", "content": "persona"}])])
        assert output == fresh
        calls = base.client.chat.completions.calls
        assert len(calls) == 2
        assert calls[0]["stream"] is False
        assert calls[0]["temperature"] >= 0.8 and "seed" in calls[0]
        assert "previous attempt repeated" in calls[1]["messages"][0]["content"].lower()

        single = FakeLLM([fresh])
        wrapper = agent_control._SampledLLM(single, avoid=[repeated])
        output = "".join([chunk async for chunk in wrapper.stream([{"role": "system", "content": "persona"}])])
        assert output == fresh
        assert len(single.client.chat.completions.calls) == 1

    asyncio.run(run())




def test_sampled_llm_rejects_user_anchor_and_long_phrases():
    import asyncio
    from types import SimpleNamespace

    class Completions:
        def __init__(self, contents):
            self.contents = list(contents)
            self.calls = 0

        async def create(self, **kwargs):
            content = self.contents[min(self.calls, len(self.contents) - 1)]
            self.calls += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    class FakeLLM:
        def __init__(self, contents):
            self.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions(contents)))
            self.model = "fake"
            self.max_tokens = 16

    async def run():
        user = "我今天去吃了重庆火锅，特别辣。"
        anchored = "重庆火锅确实狠，那你后来喝什么了？"
        original = "我也刚收拾完屋子，准备泡杯茶歇一会儿。"
        base = FakeLLM([anchored, original])
        wrapper = agent_control._SampledLLM(base, avoid=[], user_anchor=user)
        output = "".join([chunk async for chunk in wrapper.stream([{"role": "system", "content": "persona"}])])
        assert output == original
        assert base.client.chat.completions.calls == 2

        long_phrase = "重庆火锅确实狠，那你后来喝什么压压惊了吗？"
        repeated = "重庆火锅确实狠，那你后来喝什么压压惊了吗？要是我的话，估计得点冰豆奶。"
        base = FakeLLM([repeated, original])
        wrapper = agent_control._SampledLLM(base, avoid=[long_phrase])
        output = "".join([chunk async for chunk in wrapper.stream([{"role": "system", "content": "persona"}])])
        assert output == original
        assert base.client.chat.completions.calls == 2

    asyncio.run(run())


# --------------------------------------------------------------- existing units


def test_dynamic_time_is_request_local(monkeypatch):
    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "Asia/Kolkata")
    session = DirectedSession()
    messages = session._reply_messages("hi")
    assert "Host local time:" in messages[0]["content"]
    assert "Asia/Kolkata" in messages[0]["content"]
    assert session.history == [{"role": "system", "content": "persona"}]


def test_time_context_without_a_configured_timezone_has_no_host_clock(monkeypatch):
    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "Not/AZone")
    assert agent_control._time_context() == ""
    monkeypatch.delenv("DH_LOCAL_TIMEZONE", raising=False)
    assert agent_control._time_context() == ""

def test_host_timezone_uses_china_for_chinese_default():
    zh = agent_control.resolve_host_timezone("Asia/Kolkata", "zh")
    hi = agent_control.resolve_host_timezone("Asia/Kolkata", "hi")
    explicit = agent_control.resolve_host_timezone("America/New_York", "zh")
    assert zh.key == "Asia/Shanghai"
    assert hi.key == "Asia/Kolkata"
    assert explicit.key == "America/New_York"


def test_time_context_does_not_invent_a_timezone_without_tzdata(monkeypatch):
    """A broken zone database must omit the clock, not guess a fixed offset."""
    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "Asia/Kolkata")

    from zoneinfo import ZoneInfoNotFoundError

    class NoZoneInfo:
        def __new__(cls, key):
            raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(agent_control, "ZoneInfo", NoZoneInfo)
    assert agent_control._time_context() == ""


def test_host_timezone_comes_from_the_parameter(monkeypatch):
    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "Asia/Kolkata")
    context = agent_control._time_context()
    assert "Host local time:" in context
    assert "Asia/Kolkata" in context

    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "America/New_York")
    context = agent_control._time_context()
    assert "America/New_York" in context


def test_clock_text_keeps_the_exact_minute():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("Asia/Shanghai")
    moment = datetime(2026, 10, 20, 18, 24, 45, tzinfo=zone)
    text = agent_control._clock_text(zone, "Viewer local time", moment)
    assert "18:24" in text
    assert "18:20" not in text


def test_time_context_answers_with_the_viewer_clock_first():
    from types import SimpleNamespace

    session = SimpleNamespace(
        _dh_host_timezone=agent_control.resolve_timezone("Asia/Shanghai"),
        _dh_client_timezone=agent_control.optional_timezone("Europe/London"),
    )
    context = agent_control._time_context(session)
    assert context.index("Viewer local time") < context.index("Host local time")
    assert "Viewer local time:" in context
    assert "Europe/London" in context
    assert "Asia/Shanghai" in context
    assert "answer with the viewer's local time and timezone first" in context.lower()


def test_chinese_default_does_not_guess_when_tzdata_is_missing(monkeypatch):
    from zoneinfo import ZoneInfoNotFoundError

    class NoZoneInfo:
        def __new__(cls, key):
            raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(agent_control, "ZoneInfo", NoZoneInfo)
    assert agent_control.resolve_host_timezone("Asia/Kolkata", "zh") is None


def test_command_validation_requires_epoch_turn_and_allowlist():
    session = DirectedSession("validate")
    command = {
        "type": "agent.proactive_intent", "command_id": "one",
        "session_id": session.sid, "epoch": session._agent.epoch,
        "turn_seq": 4, "expires_at_ms": int(time.time() * 1000) + 1000,
        "intent": "self_disclosure", "intimacy": "warm",
    }
    assert agent_control.validate_command(command, session._agent) is command
    with pytest.raises(ValueError, match="unknown intent"):
        agent_control.validate_command({**command, "intent": "hang_up"}, session._agent)
    with pytest.raises(ValueError, match="session mismatch"):
        agent_control.validate_command({**command, "epoch": "old"}, session._agent)


def test_trace_validation_is_bounded_and_bound_to_session():
    session = DirectedSession("trace")
    value = {
        "type": "agent.trace", "session_id": session.sid,
        "epoch": session._agent.epoch, "trace": {"stage": "gentle_probe"},
    }
    assert agent_control.validate_trace(value, session._agent) is value
    with pytest.raises(ValueError, match="session mismatch"):
        agent_control.validate_trace({**value, "epoch": "old"}, session._agent)
    with pytest.raises(ValueError, match="too large"):
        agent_control.validate_trace({**value, "trace": {"text": "x" * 17000}}, session._agent)


def test_floor_and_idempotency():
    session = DirectedSession("floor")
    assert session._agent.floor_reason(3) == "stale_turn"
    assert session._agent.floor_reason(4) is None
    session._collecting = True
    assert session._agent.floor_reason(4) == "user_speaking"
    assert session._agent.action_reason(4) == "user_speaking"
    assert session._agent.remember("a")
    assert not session._agent.remember("a")


def test_short_and_long_user_speech_keep_ordinary_listening():
    session = DirectedSession("short-speech")
    session._collecting = True
    session.turn = SimpleNamespace(turn_speech_ms=1800)
    assert session._agent.action_reason(4) == "user_speaking"
    session.turn.turn_speech_ms = 2600
    assert session._agent.action_reason(4) == "user_speaking"


def test_user_speech_transition_blocks_visual_feedback_before_state_catches_up():
    session = DirectedSession("speech-transition")
    session.turn = SimpleNamespace(state=SimpleNamespace(value="speaking"))
    session._collecting = True
    assert session._agent.action_reason(4) == "user_speaking"
    session._collecting = False
    assert session._agent.action_reason(4) == "floor_busy"


def test_floor_waits_for_listening_prompt_and_reply_settle():
    session = DirectedSession("floor-visual-lock")
    target = SimpleNamespace(_closed=False, _dh_listen_cue_hold=True)
    session._avatar_live = target
    assert session._agent.floor_reason(4) == "visual_busy"
    # A proactive line may preempt an idle listening cue. The action-only path
    # still waits, and a reply tail remains a hard speech lock.
    assert session._agent.proactive_reason(4) is None
    assert target._dh_listen_cue_hold is False

    target._dh_reply_tail_turn = object()
    assert session._agent.floor_reason(4) == "visual_busy"
    assert session._agent.proactive_reason(4) == "visual_busy"


def test_proactive_can_consume_pending_speech_action_but_not_skip_release():
    session = DirectedSession("pending-speech-action")
    target = SimpleNamespace(_closed=False, _pending_action="a gentle speaking gesture")
    session._avatar_live = target
    assert session._agent.floor_reason(4) == "visual_busy"
    assert session._agent.action_reason(4) == "visual_busy"
    assert session._agent.proactive_reason(4) is None
    assert target._pending_action == "a gentle speaking gesture"
    target._dh_release_hold = True
    assert session._agent.proactive_reason(4) == "visual_busy"
    target._dh_release_hold = False
    target._dh_reply_tail_turn = object()
    assert session._agent.proactive_reason(4) == "visual_busy"


def test_proactive_pending_action_does_not_bypass_executing_gesture(monkeypatch):
    session = DirectedSession("active-speech-action")
    target = SimpleNamespace(_closed=False, _pending_action="pending gesture")
    session._avatar_live = target
    monkeypatch.setattr(agent_control.avatar_actions, "active", lambda live: True)
    assert session._agent.proactive_reason(4) == "visual_busy"


def test_visual_diagnostics_identify_finite_plan_without_exposing_prompt(monkeypatch):
    session = DirectedSession("visual-diagnostics")
    session._avatar_live = SimpleNamespace(_pending_action="private prompt")
    monkeypatch.setattr(agent_control.avatar_scene, "cue_busy", lambda live: True)
    diagnostic = session._agent.visual_diagnostics()
    assert diagnostic["finite_plan"] is True
    assert diagnostic["pending_action"] is True
    assert diagnostic["release"] is False
    assert all(isinstance(value, bool) for value in diagnostic.values())
    assert "private prompt" not in json.dumps(diagnostic)


def test_proactive_cancels_a_pending_listening_cue():
    async def run():
        session = DirectedSession("floor-cancel-listen")
        listen = asyncio.create_task(asyncio.sleep(60))
        target = SimpleNamespace(_closed=False, _dh_listen_task=listen)
        session._avatar_live = target
        assert session._agent.proactive_reason(4) is None
        assert target._dh_listen_task is None
        await asyncio.gather(listen, return_exceptions=True)
        assert listen.cancelled()

    asyncio.run(run())


def test_proactive_does_not_cut_an_in_flight_listening_hand_release():
    async def run():
        session = DirectedSession("floor-keep-listen-hand-release")
        listen = asyncio.create_task(asyncio.sleep(60))
        target = SimpleNamespace(
            sid=session.sid, run_id="hand-release-run",
            _closed=False,
            _dh_listen_task=listen,
            _dh_listen_cue_hold=True,
            _dh_listen_hand_action=agent_control.listen_style.CHEEK_CUE,
        )
        session._avatar_live = target
        try:
            assert session._agent.proactive_reason(4) == "visual_busy"
            assert target._dh_listen_task is listen
            assert not listen.done()
            assert target._dh_listen_cue_hold is True
        finally:
            listen.cancel()
            await asyncio.gather(listen, return_exceptions=True)

    asyncio.run(run())


def test_agent_actions_are_rejected_during_reply_or_relocation():
    async def run():
        session = DirectedSession("action-admission")
        task = asyncio.create_task(asyncio.sleep(60))
        session._reply_task = task
        assert session._agent.action_reason(4) == "reply_busy"
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        session._reply_task = None
        session._avatar_live = SimpleNamespace(_closed=False)
        original = agent_control.avatar_scene.busy
        agent_control.avatar_scene.busy = lambda live: True
        try:
            assert session._agent.action_reason(4) == "visual_busy"
        finally:
            agent_control.avatar_scene.busy = original
    asyncio.run(run())


@pytest.mark.asyncio
async def test_agent_actions_wait_for_listening_cues_and_pause_reactions():
    session = DirectedSession("action-visual-locks")
    target = SimpleNamespace(_closed=False, _dh_listen_cue_hold=True)
    session._avatar_live = target
    assert session._agent.action_reason(4) == "visual_busy"

    target._dh_listen_cue_hold = False
    pause = asyncio.create_task(asyncio.sleep(60))
    target._dh_pause_task = pause
    try:
        assert session._agent.action_reason(4) == "visual_busy"
    finally:
        pause.cancel()
        await asyncio.gather(pause, return_exceptions=True)

    listen = asyncio.create_task(asyncio.sleep(60))
    target._dh_pause_task = None
    target._dh_listen_task = listen
    try:
        assert session._agent.action_reason(4) == "visual_busy"
    finally:
        listen.cancel()
        await asyncio.gather(listen, return_exceptions=True)


def test_gentle_probe_may_follow_up_but_later_stages_start_a_new_topic():
    async def run():
        session = DirectedSession("repeat")
        session.history = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "我今天去吃了重庆火锅，特别辣。"},
            {"role": "assistant", "content": "重庆火锅确实狠，你是点那种特辣的吗？"},
        ]

        gentle = {"command_id": "c-gentle", "intent": "playful_probe",
                  "constraints": ["no_interrogation"]}
        await session._agent.proactive(gentle)
        request = session.replies[-1]
        system = request["messages"][0]["content"]
        assert "gently follow up on what they last said" in system.lower()
        assert "brand-new topic" not in system.lower()
        assert any("重庆火锅" in str(message.get("content")) for message in request["messages"])

        fresh = {"command_id": "c-fresh", "intent": "self_disclosure",
                 "topic": "", "constraints": ["no_interrogation"]}
        await session._agent.proactive(fresh)
        request = session.replies[-1]
        system = request["messages"][0]["content"]
        assert "brand-new topic" in system.lower()
        assert "change the subject completely" in system.lower()
        assert "do not mention, answer or follow up" in system.lower()
        assert "do not repeat" in system.lower()
        assert "reply in chinese" in system.lower()
        assert "may invent ordinary" in system.lower()
        assert "treat them as lived experience" in system.lower()
        assert "treat earlier assistant lines as canon" in system.lower()
        assert len(request["messages"]) == 1
        assert request["messages"][0]["content"] == system
        assert "avoid the same activity, setting and opening phrase" in system.lower()
        assert "重庆火锅" in system  # negative context only, not an assistant message
        assert session._agent.fresh_topic is False
        assert session._agent.session.comps.llm is session._agent.session.comps.llm
    asyncio.run(run())

def test_proactive_uses_reply_pipeline_without_fake_user_history():
    async def run():
        session = DirectedSession("proactive")
        command = {"command_id": "c1", "intent": "quiet_companion",
                   "constraints": ["one sentence"]}
        await session._agent.proactive(command)
        assert session.history == [
            {"role": "system", "content": "persona"},
            {"role": "assistant", "content": "hello"},
        ]
        assert any(item.get("type") == "agent.trace" for item in session.sent)
        await session.close()
    asyncio.run(run())


def test_user_speech_start_cancels_an_active_proactive_reply():
    async def run():
        from server.turn.state_machine import Action

        session = DirectedSession("proactive-barge-in")
        session.reply_gate = asyncio.Event()
        task = asyncio.create_task(session._agent.proactive({
            "command_id": "proactive-barge-in-1",
            "intent": "quiet_companion",
            "constraints": [],
        }))
        await _wait_until(lambda: session._agent.pending_prompt is not None)
        await session._dispatch(Action.USER_SPEECH_START)
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
        assert task.cancelled()
        states = [item.get("state") for item in session.sent
                  if item.get("type") == "agent.trace"]
        assert "cancelled" in states
        assert session.cancelled_reasons == ["proactive user speech"]
        assert session.dispatched == [Action.USER_SPEECH_START]

    asyncio.run(run())


def test_replay_is_bounded():
    async def run():
        session = DirectedSession("replay")
        for index in range(agent_control.REPLAY_LIMIT + 5):
            await session._agent.emit({"type": "agent.event", "index": index})
        assert len(session._agent.replay) == agent_control.REPLAY_LIMIT
        assert session._agent.replay[0]["index"] == 5
        await session.close()
    asyncio.run(run())


# ------------------------------------------------------------------ auth + serve


def test_authorized_requires_the_agent_key(monkeypatch):
    monkeypatch.delenv("DH_AGENT_API_KEY", raising=False)
    assert not agent_control.authorized("")
    monkeypatch.setenv("DH_AGENT_API_KEY", "")
    assert not agent_control.authorized("Bearer ")
    monkeypatch.setenv("DH_AGENT_API_KEY", "agent-secret")
    assert agent_control.authorized("Bearer agent-secret")
    assert not agent_control.authorized("Bearer wrong")
    assert not agent_control.authorized("agent-secret")


def test_serve_rejects_unknown_session_without_accepting():
    async def run():
        ws = FakeWebSocket()
        await agent_control.serve(ws, "missing-session")
        assert ws.accepted is False
        assert ws.closed == (1008, "session unavailable")
    asyncio.run(run())


def test_serve_reports_session_starting_with_retryable_close():
    async def run():
        ws = FakeWebSocket()
        await agent_control.serve(ws, "starting-session", starting=True)
        assert ws.accepted is False
        assert ws.closed == (1013, "session starting")
    asyncio.run(run())


def test_serve_rechecks_binding_after_accept():
    class BlockingAcceptSocket(FakeWebSocket):
        def __init__(self):
            super().__init__(hold=True)
            self.accepting = asyncio.Event()
            self.release_accept = asyncio.Event()

        async def accept(self):
            self.accepting.set()
            await self.release_accept.wait()
            self.accepted = True

    async def run():
        session = DirectedSession("accept-close-race")
        ws = BlockingAcceptSocket()
        task = asyncio.create_task(agent_control.serve(ws, session.sid))
        await ws.accepting.wait()
        await session.close()
        ws.release_accept.set()
        await asyncio.wait_for(task, 1)
        assert ws.accepted is True
        assert ws.sent == []
        assert ws.closed == (1008, "session unavailable")
    asyncio.run(run())


def test_serve_hello_and_replay_after_cursor():
    async def run():
        session = DirectedSession("serve-hello")
        for index in range(3):
            await session._agent.emit({"type": "agent.event", "index": index})
        ws = await _serve_once(session, [], after=1)
        assert ws.accepted is True
        hello = ws.sent[0]
        assert hello == {
            "type": "agent.hello",
            "session_id": "serve-hello",
            "epoch": session._agent.epoch,
            "turn_seq": 4,
            "event_seq": 3,
            "visual": {
                "preset": "unavailable",
                "busy": False,
                "relocation_id": None,
            },
        }
        replayed = ws.sent[1:]
        assert [item["event_seq"] for item in replayed] == [2, 3]
        assert [item["index"] for item in replayed] == [1, 2]
        assert all(item["session_id"] == "serve-hello" for item in replayed)
        assert ws not in session._agent.sockets
        await session.close()
        assert agent_control.current("serve-hello") is None
    asyncio.run(run())


# ------------------------------------------------------------ agent trace traces


def test_serve_forwards_valid_agent_trace_to_platform_socket():
    async def run():
        session = DirectedSession("trace-forward")
        trace = {"stage": "self_disclosure", "decision": {"action": "warm_smile"}}
        message = {
            "type": "agent.trace",
            "session_id": session.sid,
            "epoch": session._agent.epoch,
            "trace": trace,
        }
        ws = await _serve_once(session, [json.dumps(message)])
        forwarded = [item for item in session.sent
                     if item.get("type") == "agent.trace" and "trace" in item]
        assert forwarded == [{
            "type": "agent.trace",
            "session_id": session.sid,
            "epoch": session._agent.epoch,
            "turn_seq": session._turn_seq,
            "trace": trace,
        }]
        assert not _results(ws)
        await session.close()
    asyncio.run(run())


def test_serve_rejects_invalid_agent_traces():
    async def run():
        session = DirectedSession("trace-invalid")
        epoch = session._agent.epoch
        cases = [
            ({"type": "agent.trace", "session_id": "other",
              "epoch": epoch, "trace": {}}, "session mismatch"),
            ({"type": "agent.trace", "session_id": session.sid,
              "epoch": "old", "trace": {}}, "session mismatch"),
            ({"type": "agent.trace", "session_id": session.sid,
              "epoch": epoch, "trace": "raw text"}, "invalid trace payload"),
            ({"type": "agent.trace", "session_id": session.sid, "epoch": epoch,
              "trace": {f"key{i}": i for i in range(33)}}, "invalid trace payload"),
            ({"type": "agent.trace", "session_id": session.sid, "epoch": epoch,
              "trace": {"text": "x" * 17000}}, "trace payload too large"),
        ]
        ws = await _serve_once(session, [json.dumps(case) for case, _ in cases])
        assert [(item["status"], item["reason"]) for item in _results(ws)] == [
            ("rejected", reason) for _, reason in cases
        ]
        assert not [item for item in session.sent if item.get("type") == "agent.trace"]
        await session.close()
    asyncio.run(run())


# ---------------------------------------------------------------- action commands


def test_listening_actions_keep_the_mouth_closed_and_forbid_head_motion():
    for name in ("listen_focus", "listen_nod", "think_glance", "return_gaze", "warm_smile"):
        prompt = agent_control.ACTION_PROMPTS[name].lower()
        assert "no nod" in prompt or "no tilt, nod" in prompt
        assert ("head stays level and still" in prompt
                or "head remains level and still" in prompt)
        assert ("lips" in prompt and "closed" in prompt)
        assert "teeth" in prompt


def _mock_finite_submission(monkeypatch):
    async def finite(live, prompt, *, stages, after, phases, background):
        assert phases == [(prompt, 1)] and background is True
        await live.client.set_prompt(live.run_id, prompt, stages=stages, after=after)
        return True
    monkeypatch.setattr(agent_control.avatar_scene, "finite_prompt", finite)


def test_serve_action_command_performs_semantic_avatar_action(monkeypatch):
    _mock_finite_submission(monkeypatch)
    prompts = []

    async def run():
        session = DirectedSession("action-serve")
        async def set_prompt(run_id, prompt, **kwargs):
            prompts.append((run_id, prompt, kwargs))

        live = SimpleNamespace(
            _closed=False, run_id="run-1", LISTEN_PROMPT="rest",
            client=SimpleNamespace(set_prompt=set_prompt),
        )
        session._avatar_live = live
        ws = await _serve_once(session, [_command(session, command_id="action-1")])
        assert len(prompts) == 1
        assert prompts[0][0] == "run-1"
        assert agent_control.ACTION_PROMPTS["warm_smile"] in prompts[0][1]
        assert "no nod, shake or turn" in prompts[0][1]
        assert "teeth not visible" in prompts[0][1]
        assert prompts[0][2] == {"stages": 1, "after": "rest"}
        assert live._prompt == "rest"
        assert _results(ws) == [{
            "type": "agent.command_result",
            "command_id": "action-1",
            "status": "accepted",
        }]
        accepted = [item for item in session.sent
                    if item.get("type") == "agent.trace"
                    and item.get("result") == "accepted"]
        assert accepted and accepted[0]["command_type"] == "agent.action"
        assert session._turn_seq == 4
        await session.close()
    asyncio.run(run())


def test_serve_action_rejected_without_live_avatar():
    async def run():
        session = DirectedSession("action-no-live")
        ws = await _serve_once(session, [_command(session, command_id="action-2")])
        assert [(item["status"], item.get("reason")) for item in _results(ws)] == [
            ("rejected", "avatar unavailable"),
        ]
        await session.close()
    asyncio.run(run())


def test_serve_action_failure_keeps_the_channel_alive(monkeypatch):
    _mock_finite_submission(monkeypatch)
    calls = []

    async def set_prompt(run_id, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("liveact worker unavailable")

    async def run():
        session = DirectedSession("action-failure")
        session._avatar_live = SimpleNamespace(
            _closed=False, run_id="run-1", LISTEN_PROMPT="rest",
            client=SimpleNamespace(set_prompt=set_prompt),
        )
        ws = await _serve_once(session, [
            _command(session, command_id="action-fail"),
            _command(session, command_id="action-retry"),
        ])
        assert [(item["status"], item.get("reason")) for item in _results(ws)] == [
            ("rejected", "avatar action failed: liveact worker unavailable"),
            ("accepted", None),
        ]
        assert len(calls) == 2
        await session.close()
    asyncio.run(run())


def test_serve_micro_shot_uses_engine_preset_adapter(monkeypatch):
    calls = []

    async def command(live, packet, on_status):
        calls.append((live, packet, on_status))
        return {"type": "avatar.shot", "status": "accepted"}

    monkeypatch.setattr(agent_control.agent_shot, "command", command)

    async def run():
        session = DirectedSession("shot-serve")
        session._avatar_live = SimpleNamespace(_closed=False)
        packet = {
            "type": "agent.shot_intent",
            "command_id": "shot-1",
            "session_id": session.sid,
            "epoch": session._agent.epoch,
            "turn_seq": session._turn_seq,
            "expires_at_ms": _now_ms() + 2_000,
            "preset": "pan_left",
            "reason": "topic_change",
        }
        ws = await _serve_once(session, [json.dumps(packet)])
        assert _results(ws) == [{
            "type": "agent.command_result",
            "command_id": "shot-1",
            "status": "accepted",
        }]
        assert len(calls) == 1
        assert calls[0][0] is session._avatar_live
        assert calls[0][1]["preset"] == "pan_left"
        await session.close()
    asyncio.run(run())


def test_reanchor_shot_reason_is_allowed():
    assert agent_control.agent_shot.validate({
        "preset": "front",
        "reason": "reanchor",
    }) == ("front", "reanchor")


def test_reanchor_uses_the_original_reference_target(monkeypatch):
    packets = []
    scene = SimpleNamespace(requests={}, task=None, current="")

    async def command(live, packet):
        packets.append(packet)
        if packet["type"] == "avatar_relocate":
            scene.requests[packet["command_id"]] = {"status": "accepted"}
        return {"type": "avatar.relocation", "status": "accepted"}

    monkeypatch.setattr(agent_control.avatar_scene, "command", command)
    monkeypatch.setattr(agent_control.avatar_scene, "state", lambda live: scene)

    async def run():
        live = SimpleNamespace(
            alive=True, run_id="run", _closed=False, sid="session-1",
            _dh_agent_shot=None, _dh_scene=None,
        )
        result = await agent_control.agent_shot.command(live, {
            "command_id": "reanchor-1",
            "preset": "front",
            "reason": "reanchor",
        })
        assert result["status"] == "accepted"
        assert packets[0]["type"] == "avatar_target"
        assert packets[0]["target_id"] == "dh_agent.reanchor_reference"
        assert "original reference image" in packets[0]["description"]
        assert "front-facing composition" in packets[0]["description"]
        assert "looking straight toward the camera" in packets[0]["description"]
        task = live._dh_agent_shot.monitor_task
        if task is not None:
            await task
    asyncio.run(run())


# ------------------------------------------------------------ proactive commands


def test_serve_proactive_runs_reply_pipeline_with_local_time(monkeypatch):
    monkeypatch.setenv("DH_LOCAL_TIMEZONE", "Asia/Kolkata")

    async def run():
        session = DirectedSession("proactive-serve")
        stale_metrics = session.metrics
        stale_metrics.t_llm_first = 77.0
        command = json.loads(_command(
            session, "agent.proactive_intent", command_id="proactive-1",
            intent="quiet_companion", constraints=["one sentence"],
        ))
        ws = await _serve_once(session, [json.dumps(command)])
        assert _results(ws) == [{
            "type": "agent.command_result",
            "command_id": "proactive-1",
            "status": "accepted",
        }]
        assert len(session.replies) == 1
        request = session.replies[0]
        assert request["text"].startswith("__agent_proactive_")
        sentinel = request["text"]
        messages = request["messages"]
        system = messages[0]
        assert system["role"] == "system"
        for needle in ("Host local time:", "Asia/Kolkata",
                       "Direction for your next proactive line", "quiet_companion",
                       "one sentence"):
            assert needle in system["content"]
        assert all(message.get("content") != sentinel for message in messages)
        assert "[placeholder]" not in system["content"]
        # The sentinel only enters the Roadmap producer; it is not retained.
        assert session.history == [
            {"role": "system", "content": "persona"},
            {"role": "assistant", "content": "hello"},
        ]
        assert session._turn_seq == 5
        assert session.metrics.turn_seq == 5
        assert session.metrics is not stale_metrics
        assert session.metrics.t_llm_first == 0.0
        assert session._agent.pending_prompt is None
        states = [item.get("state") for item in session.sent
                  if item.get("type") == "agent.trace"]
        assert "generating" in states
        assert "completed" in states
        await session.close()
        assert agent_control.current("proactive-serve") is None
    asyncio.run(run())


def test_serve_proactive_failure_emits_terminal_failure():
    async def run():
        session = DirectedSession("proactive-failure")

        async def fail_reply(text, spec):
            raise RuntimeError("llm unavailable")

        session._run_reply = fail_reply
        command = _command(
            session, "agent.proactive_intent", command_id="proactive-fail",
            intent="quiet_companion",
        )
        ws = await _serve_once(session, [command])
        assert _results(ws) == [{
            "type": "agent.command_result",
            "command_id": "proactive-fail",
            "status": "accepted",
        }]
        states = [item.get("state") for item in session.sent
                  if item.get("type") == "agent.trace"]
        assert states == ["arbitrated", "generating", "failed"]
        failed = next(item for item in session.sent
                      if item.get("type") == "agent.trace"
                      and item.get("state") == "failed")
        assert failed["reason"] == "generation_failed"
        assert failed["error"] == "RuntimeError"
        assert session._reply_task.done()
        # The inner Roadmap reply task retains its exception for diagnostics,
        # but proactive() awaited it and therefore consumed the task result.
        assert isinstance(session._reply_task.exception(), RuntimeError)
        await session.close()
    asyncio.run(run())


def test_presence_check_uses_a_short_direct_prompt():
    async def run():
        session = DirectedSession("presence-check")
        session.history.append({"role": "assistant", "content": "那你平时喜欢看什么？"})
        command = json.loads(_command(
            session, "agent.proactive_intent", command_id="presence-1",
            intent="presence_check",
            constraints=["one_short_presence_question"],
        ))
        ws = await _serve_once(session, [json.dumps(command)])
        assert _results(ws) == [{
            "type": "agent.command_result",
            "command_id": "presence-1",
            "status": "accepted",
        }]
        system = session.replies[0]["messages"][0]["content"]
        assert "short presence check" in system
        assert "Do not mention elapsed time" in system
        assert "do not sound needy" in system
        assert "this turn do not ask another question" not in system
        await session.close()
    asyncio.run(run())


# ------------------------------------------------------- rejections + idempotency


def test_serve_rejects_invalid_commands_with_reasons():
    async def run():
        session = DirectedSession("invalid-commands")
        base = json.loads(_command(session, command_id="bad"))
        cases = [
            ("not-json", "Expecting value"),
            (json.dumps({**base, "type": "agent.unknown"}), "unsupported command"),
            (json.dumps({**base, "epoch": "old"}), "session mismatch"),
            (json.dumps({**base, "session_id": "other"}), "session mismatch"),
            (json.dumps({**base, "expires_at_ms": _now_ms() - 1000}), "expired"),
            (json.dumps({**base, "expires_at_ms": _now_ms() + 60_000}), "expired"),
            (json.dumps({**base, "turn_seq": 3}), "stale_turn"),
            (json.dumps({**base, "action": "wave"}), "unknown action"),
            (json.dumps({**base, "type": "agent.shot_intent",
                         "preset": "crane_shot", "reason": "variety"}), "unknown shot preset"),
            (json.dumps({**base, "payload": {}}), "unexpected fields"),
            (json.dumps({**base, "command_id": ""}), "invalid command id"),
            (json.dumps({**base, "turn_seq": "4"}), "invalid sequencing"),
            (json.dumps({**base, "type": "agent.proactive_intent",
                         "intent": "hang_up"}), "unknown intent"),
            (json.dumps({**base, "type": "agent.proactive_intent",
                         "intent": "quiet_companion",
                         "constraints": ["x" * 161]}), "invalid constraints"),
            (json.dumps({**base, "type": "agent.proactive_intent",
                         "intent": "quiet_companion",
                         "topic": "x" * 257}), "invalid topic"),
        ]
        ws = await _serve_once(session, [case for case, _ in cases])
        reasons = [item["reason"] for item in _results(ws)]
        assert len(reasons) == len(cases)
        assert all(item["status"] == "rejected" for item in _results(ws))
        assert reasons[0].startswith(cases[0][1])
        assert reasons[1:] == [reason for _, reason in cases[1:]]
        assert session.replies == []
        assert session._turn_seq == 4
        await session.close()
    asyncio.run(run())


def test_serve_marks_duplicate_command_without_repeating_action(monkeypatch):
    _mock_finite_submission(monkeypatch)
    performed = []

    async def set_prompt(run_id, prompt, **kwargs):
        performed.append(prompt)

    async def run():
        session = DirectedSession("duplicates")
        session._avatar_live = SimpleNamespace(
            _closed=False, run_id="run-1", LISTEN_PROMPT="rest",
            client=SimpleNamespace(set_prompt=set_prompt),
        )
        command = _command(session, command_id="dup-1")
        ws = await _serve_once(session, [command, command])
        assert [item["status"] for item in _results(ws)] == ["accepted", "duplicate"]
        assert len(performed) == 1
        await session.close()
    asyncio.run(run())


# ------------------------------------------------------- event fan-out and close


def test_send_json_forwards_stable_events_to_the_agent_socket():
    async def run():
        session = DirectedSession("events")
        ws = FakeWebSocket(hold=True)
        serve_task = asyncio.create_task(agent_control.serve(ws, session.sid))
        await _wait_until(lambda: ws.accepted and bool(ws.sent))
        await session.send_json({"type": "asr_final", "text": "你好"})
        await session.send_json({"type": "asr_partial", "text": "你"})
        await session.send_json({"type": "persona", "text": "新人物设定"})
        await session.send_json({"type": "llm_delta", "text": "半句"})
        await _wait_until(lambda: any(
            item.get("type") == "agent.event" for item in ws.sent))
        forwarded = [item for item in ws.sent if item.get("type") == "agent.event"]
        assert len(forwarded) == 3
        assert forwarded[0]["event"] == {"type": "asr_final", "text": "你好"}
        assert forwarded[1]["event"] == {"type": "asr_partial", "text": "你"}
        assert forwarded[2]["event"] == {"type": "persona", "text": "新人物设定"}
        assert forwarded[0]["session_id"] == session.sid
        assert forwarded[0]["epoch"] == session._agent.epoch
        assert forwarded[0]["turn_seq"] == session._turn_seq
        assert forwarded[0]["event_seq"] == 1
        await session.close()
        await asyncio.wait_for(serve_task, 2)
        assert ws.closed == (1000, "session ended")
    asyncio.run(run())


def test_concurrent_emits_are_delivered_in_sequence():
    class OrderedSocket:
        def __init__(self):
            self.seen = []
            self.first_send = asyncio.Event()
            self.release_first = asyncio.Event()

        async def send_json(self, item):
            if item["event_seq"] == 1:
                self.first_send.set()
                await self.release_first.wait()
            self.seen.append(item["event_seq"])

    async def run():
        session = DirectedSession("emit-order")
        socket = OrderedSocket()
        session._agent.sockets.add(socket)
        first = asyncio.create_task(
            session._agent.emit({"type": "agent.event", "event": "first"}))
        await socket.first_send.wait()
        second = asyncio.create_task(
            session._agent.emit({"type": "agent.event", "event": "second"}))
        await asyncio.sleep(0)
        assert not second.done()
        socket.release_first.set()
        await asyncio.gather(first, second)
        assert socket.seen == [1, 2]
    asyncio.run(run())


def test_direct_send_timeout_releases_lock_and_removes_socket():
    class StalledSocket:
        async def send_json(self, item):
            await asyncio.sleep(60)

    async def run():
        session = DirectedSession("send-timeout")
        socket = StalledSocket()
        session._agent.sockets.add(socket)
        with pytest.raises(agent_control.WebSocketDisconnect):
            await session._agent.send(socket, {"type": "agent.command_result"})
        assert socket not in session._agent.sockets
        assert not session._agent.send_lock.locked()
    asyncio.run(run())


def test_close_removes_binding_cancels_proactive_and_closes_sockets():
    async def run():
        session = DirectedSession("close-agent")
        session.reply_gate = asyncio.Event()
        ws = FakeWebSocket(hold=True)
        serve_task = asyncio.create_task(agent_control.serve(ws, session.sid))
        await _wait_until(lambda: ws.accepted and bool(ws.sent))
        ws.push(_command(session, "agent.proactive_intent", command_id="close-1"))
        await _wait_until(lambda: bool(_results(ws)))
        assert _results(ws)[0]["status"] == "accepted"
        await _wait_until(lambda: session.replies)
        assert agent_control.current("close-agent") is not None
        assert session._agent.proactive_task is not None

        await session.close()

        assert agent_control.current("close-agent") is None
        assert ws.closed == (1000, "session ended")
        await asyncio.wait_for(serve_task, 2)
        await _settle(session)
        assert session._agent.proactive_task is None
        assert session._agent.pending_prompt is None
        assert not [message for message in session.history
                    if str(message.get("content", "")).startswith("__agent_proactive_")]
        states = [item.get("state") for item in session.sent
                  if item.get("type") == "agent.trace"]
        assert "cancelled" in states
    asyncio.run(run())

def test_unknown_viewer_timezone_is_omitted_instead_of_using_the_host_clock():
    from types import SimpleNamespace

    assert agent_control.optional_timezone(None) is None
    assert agent_control.optional_timezone("Not/AZone") is None
    session = SimpleNamespace(
        _dh_host_timezone=agent_control.resolve_timezone("Asia/Shanghai"),
        _dh_client_timezone=agent_control.optional_timezone("Not/AZone"),
    )
    context = agent_control._time_context(session)
    assert "Viewer local time" not in context
    assert "Host local time" in context

def test_agent_bot_done_waits_for_playback_done():
    import asyncio

    async def run():
        session = DirectedSession("playback-clock")
        await session.send_json({"type": "bot_done", "audio_sec": 1.0})
        await asyncio.sleep(0)
        early = [item for item in session._agent.replay
                 if item.get("type") == "agent.event" and item.get("event", {}).get("type") == "bot_done"]
        assert early == []
        await session.on_control({"type": "playback_done"})
        await asyncio.sleep(0)
        events = [item for item in session._agent.replay
                  if item.get("type") == "agent.event" and item.get("event", {}).get("type") == "bot_done"]
        assert len(events) == 1
        assert events[0]["session_id"] == session.sid
        assert events[0]["turn_seq"] == session._turn_seq
        assert events[0]["event"]["source"] == "host_reply"

        await session.on_control({"type": "feedback_playback_done"})
        await asyncio.sleep(0)
        events = [item for item in session._agent.replay
                  if item.get("type") == "agent.event" and item.get("event", {}).get("type") == "bot_done"]
        assert events[-1]["event"]["source"] == "listener_feedback"

    asyncio.run(run())
