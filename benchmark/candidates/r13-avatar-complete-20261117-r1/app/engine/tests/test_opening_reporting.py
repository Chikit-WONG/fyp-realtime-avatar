import json
import zlib

import pytest

from engine.tests.dit_lab.summarize_opening import summarize


@pytest.fixture
def recording(tmp_path):
    run = 'test-run'
    code = zlib.crc32(run.encode()) & 65535
    events = [dict(stage='playback_open', mono_ns=1_000_000_000, turn='turn', run=run,
                   offset_ms=50, lookahead_ms=450),
              dict(stage='pcm_first_received', mono_ns=1_100_000_000, turn='turn'),
              dict(stage='pcm_release', mono_ns=1_600_000_000, turn='turn')]
    for index in (0, 1, 10):
        events += [dict(stage='source', mono_ns=1_200_000_000 + index * 1000,
                        run=run, index=index, pts_ms=index * 50),
                   dict(stage='emitted', mono_ns=1_700_000_000 + index * 1000,
                        run=run, index=index, source_pts_ms=index * 50,
                        turn='turn' if index else None)]
    browser = dict(frames=[dict(atMs=at, marker=dict(runCode=code, index=index))
                          for at, index in [(1100, 0), (1700, 1), (1750, 10)]],
                   events=[dict(type='asr_final', text='hello', at=1200),
                           dict(type='llm_done', text='reply', at=1500)],
                   audio=[dict(at=900, rms=.1), dict(at=1800, rms=.1)],
                   errors=[], input=dict(start=950, end=1000), scope='test')
    (tmp_path / 'browser.json').write_text(json.dumps(browser))
    (tmp_path / 'engine.log').write_text('\n'.join('avtrace ' + json.dumps(e) for e in events))
    return tmp_path


def test_reply_onset_uses_actual_source_turn_and_ignores_previous_sound(recording):
    result = summarize(recording)
    assert result['end_to_browser_reply_video_ms'] == 700
    assert result['end_to_browser_audio_ms'] == 800
    assert result['gateway_pcm_to_release_ms'] == 500
    assert result['identity']['browser_frames'] == 3


def test_incomplete_or_split_turn_is_not_reported_as_a_valid_latency(recording):
    p = recording / 'browser.json'
    browser = json.loads(p.read_text())
    browser['events'] = []
    p.write_text(json.dumps(browser))
    with pytest.raises(AssertionError, match='complete input'):
        summarize(recording)


def test_premature_audio_is_not_hidden_by_searching_only_after_input(recording):
    p = recording / 'browser.json'
    browser = json.loads(p.read_text())
    browser['audio'].append(dict(at=975, rms=.1))
    p.write_text(json.dumps(browser))
    with pytest.raises(AssertionError, match='leaked'):
        summarize(recording)


def test_agora_requires_unique_successful_send_records(recording):
    p = recording / 'browser.json'
    browser = json.loads(p.read_text())
    browser['transport'] = 'agora'
    p.write_text(json.dumps(browser))
    with pytest.raises(AssertionError, match='no Agora send'):
        summarize(recording)
    log = recording / 'engine.log'
    sends = [dict(stage='agora_send', run='test-run', index=i, send_code=0) for i in (0, 1, 10)]
    with log.open('a') as f:
        for event in sends:
            f.write('\navtrace ' + json.dumps(event))
    assert summarize(recording)['identity']['agora_sends_verified']
    with log.open('a') as f:
        f.write('\navtrace ' + json.dumps(sends[-1]))
    with pytest.raises(AssertionError, match='sent a source record twice'):
        summarize(recording)
