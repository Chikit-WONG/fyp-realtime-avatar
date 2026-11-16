import pytest

from engine.tests.host_text_replay import histories, messages_for


def test_frozen_replay_rejects_ambiguous_turn_association():
    data = {'inputs': [{'start': 0}], 'observationEnd': 100,
            'events': [{'type': 'asr_final', 'at': 10, 'text': 'one'},
                       {'type': 'asr_final', 'at': 20, 'text': 'two'}]}
    with pytest.raises(ValueError, match='Ambiguous'):
        histories(data, 'Vivi')


def test_equivalent_ack_variants_have_identical_model_requests():
    original = [{'role': 'system', 'content': 'persona'},
                {'role': 'assistant', 'content': '咱们聊电影吧'}]
    requests = [messages_for(original, text) for text in
                ('哼我懂你的意思了', '嗯，我懂你的意思了。', '呃，我懂你的意思了。')]
    assert requests[0] == requests[1] == requests[2]
    assert original[0]['content'] == 'persona'
    assert requests[0][-1]['content'] == '我懂你的意思了'


@pytest.mark.parametrize('reason', ['stop', 'length'])
def test_text_probe_preserves_model_completion_and_usage_metadata(tmp_path, monkeypatch, reason):
    import io
    import json
    from engine.tests.host_text_replay import main

    paths = {name: tmp_path / (name + '.json') for name in ('probe', 'scenarios', 'cases', 'output')}
    paths['probe'].write_text(json.dumps({
        'inputs': [{'start': 0}], 'observationEnd': 100,
        'events': [{'type': 'asr_final', 'at': 10, 'text': '你好'},
                   {'type': 'llm_done', 'at': 20, 'text': '你好呀'}]}))
    paths['scenarios'].write_text(json.dumps({'persona': '你叫Vivi'}))
    paths['cases'].write_text(json.dumps([{'id': 'probe', 'turn_index': 0, 'text': '我懂了'}]))
    usage = {'prompt_tokens': 200, 'completion_tokens': 8, 'total_tokens': 208}

    def respond(request, timeout):
        assert timeout == 45
        assert json.loads(request.data)['messages'][-1]['content'] == '我懂了'
        return io.BytesIO(json.dumps({'model': 'test-model', 'usage': usage, 'choices': [
            {'message': {'content': '[emo=calm act=none]\n好。'}, 'finish_reason': reason}]}).encode())

    monkeypatch.setattr('urllib.request.urlopen', respond)
    argv = ['host_text_replay', '--url', 'http://test.invalid/v1', '--model', 'test-model']
    for name, path in paths.items():
        argv += ['--' + name, str(path)]
    monkeypatch.setattr('sys.argv', argv)
    main()
    row = json.loads(paths['output'].read_text())['cases'][0]
    assert row['finish_reason'] == reason
    assert row['usage'] == usage
    assert row['response_model'] == 'test-model'
