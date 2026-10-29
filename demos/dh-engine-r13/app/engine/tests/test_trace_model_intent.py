import hashlib

import pytest

from engine.tests.dit_lab.trace_model_intent import install


@pytest.mark.parametrize('role,text', [('user', '我懂你的意思了'),
                                    ('user', '哼我懂你的意思了'), ('assistant', '我懂你的意思了')])
def test_intent_trace_keeps_messages_unchanged_and_never_logs_text(role, text):
    events = []
    raw = '哼我懂你的意思了'
    messages = [{'role': role, 'content': text}]

    class Session:
        sid = 'test'

        def _reply_messages(self, value):
            assert value == raw
            return messages

    install(Session, lambda stage, **fields: events.append((stage, fields)))
    assert Session()._reply_messages(raw) is messages
    if role == 'user' and text != raw:
        assert events == [('model_intent_view', dict(
            sid='test', raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            model_sha256=hashlib.sha256(text.encode()).hexdigest(),
            raw_chars=len(raw), model_chars=len(text)))]
        assert raw not in str(events) and text not in str(events)
    else:
        assert not events
