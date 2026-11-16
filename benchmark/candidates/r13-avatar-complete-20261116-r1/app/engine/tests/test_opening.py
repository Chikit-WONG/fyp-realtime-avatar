import asyncio

import pytest

from engine import opening
from server.turn.state_machine import Action


class BaseSession:
    def __init__(self):
        self.sid = "ses_test"
        self.history = [{"role": "system", "content": "persona"}]
        self.dispatched = []
        self._avatar_task = None

    async def _dispatch(self, action):
        self.dispatched.append(action)

    async def send_json(self, message):
        pass

    async def close(self):
        await opening._cancel_direct_speech(self)

    async def on_control(self, message):
        if message.get("type") == "avatar_test":
            self._avatar_task = asyncio.create_task(asyncio.Event().wait())


def make_session():
    return opening.wrap_session(BaseSession)()


def test_duplicate_greeting_command_is_idempotent():
    opening._seen.clear()
    assert opening.claim_greeting("ses_test", "greeting-1")
    assert not opening.claim_greeting("ses_test", "greeting-1")
    assert opening.claim_greeting("ses_test", "greeting-2")
    assert opening.claim_greeting("ses_other", "greeting-1")


@pytest.mark.asyncio
async def test_completed_opening_becomes_assistant_history():
    session = make_session()
    await session.on_control({
        "type": "avatar_test",
        "text": "晚上好，今天想聊点什么？",
    })
    assert session._dh_greeting_text == "晚上好，今天想聊点什么？"
    assert len(session.history) == 1

    await session.on_control({"type": "playback_done"})

    assert session.history[-1] == {
        "role": "assistant",
        "content": "晚上好，今天想聊点什么？",
    }
    assert session._dh_greeting_text == ""
    await opening._cancel_direct_speech(session)


@pytest.mark.asyncio
async def test_user_speech_cancels_pending_opening_and_excludes_it_from_history():
    session = make_session()
    await session.on_control({"type": "avatar_test", "text": "欢迎来到直播间"})
    task = session._avatar_task

    await session._dispatch(Action.USER_SPEECH_START)
    await session.on_control({"type": "playback_done"})

    assert task.cancelled()
    assert session._avatar_task is None
    assert [message["role"] for message in session.history] == ["system"]


@pytest.mark.asyncio
@pytest.mark.parametrize('started,interrupted,retry', [(False, False, True),
    (True, False, False), (False, True, False)])
async def test_greeting_retry_only_before_any_playback_or_user_interruption(started, interrupted, retry):
    opening._seen.clear()
    session = make_session()
    assert opening.claim_greeting(session.sid, 'greeting-retry')
    await session.on_control({'type':'avatar_test', 'command_id':'greeting-retry', 'text':'你好'})
    if started:
        await session.send_json({'type':'avatar_audio_start'})
    if interrupted:
        await session._dispatch(Action.USER_SPEECH_START)
    await session.send_json({'type':'avatar_error', 'message':'synthesis failed'})
    assert opening.claim_greeting(session.sid, 'greeting-retry') is retry
    await opening._cancel_direct_speech(session)


def test_unexecuted_greeting_claim_can_be_released_without_releasing_other_commands():
    opening._seen.clear()
    session = make_session()
    assert opening.claim_greeting(session.sid, 'failed')
    assert opening.claim_greeting(session.sid, 'other')
    opening.release_pending_greeting(session, 'failed')
    assert opening.claim_greeting(session.sid, 'failed')
    assert not opening.claim_greeting(session.sid, 'other')


@pytest.mark.asyncio
@pytest.mark.parametrize('started', [False, True])
async def test_disconnect_only_releases_unstarted_greeting(started):
    opening._seen.clear()
    session = make_session()
    assert opening.claim_greeting(session.sid, 'disconnect')
    await session.on_control({'type':'avatar_test', 'command_id':'disconnect', 'text':'你好'})
    if started:
        await session.send_json({'type':'avatar_audio_start'})
    await session.close()
    assert opening.claim_greeting(session.sid, 'disconnect') is not started


@pytest.mark.asyncio
async def test_user_speech_before_playback_excludes_already_generated_opening():
    session = make_session()
    await session.on_control({"type": "avatar_test", "text": "欢迎来到直播间"})
    task = session._avatar_task
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    session._avatar_task = None

    await session._dispatch(Action.USER_SPEECH_START)
    await session.on_control({"type": "playback_done"})

    assert [message["role"] for message in session.history] == ["system"]
