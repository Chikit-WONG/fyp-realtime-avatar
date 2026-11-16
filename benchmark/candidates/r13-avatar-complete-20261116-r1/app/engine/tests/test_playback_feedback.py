import asyncio
import struct
from types import SimpleNamespace

from engine.playback_feedback import NativePlaybackFeedback


def test_rtp_feedback_maps_actual_timestamp_and_ignores_retransmits():
    async def run():
        sent = []
        async def packet(data):
            sent.append(data)
        async def encoded(codec):
            return SimpleNamespace(timestamp=4500)
        async def text(data):
            pass
        transport = SimpleNamespace(_send_rtp=packet)
        sender = SimpleNamespace(_ssrc=123, _next_encoded_frame=encoded, transport=transport)
        video = SimpleNamespace(_drawn_run_id='run', _trace_identity_by_pts={4500: ('run', 7)},
                                _source_pts_by_identity={('run', 7): .35, ('run', 8): .4})
        pacer = SimpleNamespace(presented=None)
        feedback = NativePlaybackFeedback(sender, video, SimpleNamespace(send_text=text), pacer)
        await sender._next_encoded_frame(None)
        raw = struct.pack('!BBHII', 0x80, 96, 1, 4294967200, 123)
        await transport._send_rtp(raw)
        assert feedback.acknowledge(4294967200)
        assert pacer.presented[:2] == ('run', .35)
        assert not feedback.acknowledge(1)
        assert not feedback.acknowledge(True)
        feedback.current = ('run', 8)
        await transport._send_rtp(raw)
        assert feedback.records[4294967200] == ('run', 7, .35)
        assert not feedback.acknowledge(4294967200)
        assert len(sent) == 2
        await feedback.close()
        assert sender._next_encoded_frame == encoded
        assert transport._send_rtp == packet
    asyncio.run(run())
