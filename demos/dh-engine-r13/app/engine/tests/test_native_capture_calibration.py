import pytest

from engine.tests.dit_lab.native_capture_calibration import make_tracks


@pytest.mark.parametrize('lead_ms', [0, 50, 100])
def test_native_calibration_uses_real_tracks_with_unique_source_and_known_epoch(lead_ms):
    audio, video = make_tracks(lead_ms)
    try:
        assert audio.queued == 8
        assert video._epoch == lead_ms / 1000
        assert video.pending_offset == 0
        assert video._display == 'sync'
        assert [frame[0] for frame in video._frames] == list(range(160))
        assert [frame[1] for frame in video._frames] == [index / 20 for index in range(160)]
        assert {frame[3] for frame in video._frames} == {'capture-calibration'}
        assert not video._seen_frames
    finally:
        audio.stop()
        video.stop()
