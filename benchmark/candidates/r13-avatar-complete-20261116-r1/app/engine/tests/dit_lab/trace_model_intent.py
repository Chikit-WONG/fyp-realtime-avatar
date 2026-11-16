"""Read-only, hashed evidence of the actual current model input view."""
from functools import wraps
import hashlib


def install(session_class, emit):
    original = session_class._reply_messages

    @wraps(original)
    def observed(session, text):
        messages = original(session, text)
        if messages and messages[-1].get('role') == 'user':
            model_text = messages[-1].get('content')
            if isinstance(model_text, str) and model_text != text:
                emit('model_intent_view', sid=session.sid,
                     raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     model_sha256=hashlib.sha256(model_text.encode()).hexdigest(),
                     raw_chars=len(text), model_chars=len(model_text))
        return messages

    session_class._reply_messages = observed
