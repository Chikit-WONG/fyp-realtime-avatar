"""The lazy chat resource must be ready before a session is accepted."""

from types import SimpleNamespace

from engine.av_prewarm import prewarm_llm_resources


def test_prewarm_touches_each_lazy_chat_client_once():
    calls = []

    class Client:
        @property
        def chat(self):
            calls.append("chat")
            return SimpleNamespace(completions=object())

    llm = SimpleNamespace(client=Client())
    components = SimpleNamespace(llm=llm, text_eot=None,
                                 langs={"hi": SimpleNamespace(text_eot=None)})
    prewarm_llm_resources(components)
    assert calls == ["chat"]
