from engine.tests.dit_lab.trace_frame_discard import install


def test_discard_trace_distinguishes_selection_and_nested_cleanup():
    events = []

    class Video:
        _display = 'listen'
        _awaiting_epoch = True
        _pending_offset = 1.0
        _speech_frame_floor = .1

        def __init__(self):
            self._frames = [(i, i / 20, b'', 'run') for i in range(4)]
            self._seen_frames = set()

        def _discard_prespeech_transition(self):
            self._frames.pop(0)
            self._speech_frame_floor = None

        def _drop_speech_frames(self):
            pass

        def _drop_spoken_frames(self):
            pass

        def _tick(self):
            self._discard_prespeech_transition()
            self._seen_frames.add(('run', self._frames.pop(0)[0]))
            self._frames.pop(0)
            return True

    install(Video, lambda stage, **fields: events.append((stage, fields)))
    video = Video()
    assert video._tick() is True
    assert [(e['index'], e['reason']) for _, e in events] == [
        (0, '_discard_prespeech_transition'), (2, '_tick')]
    assert [f[0] for f in video._frames] == [3]
    assert video._seen_frames == {('run', 1)}
    assert events[0][1]['prior_speech_floor_ms'] == 100
    assert events[0][1]['speech_floor_ms'] is None
    assert events[0][1]['prior_offset_ms'] == 1000
