"""Map native RTP presentation acknowledgements to unique source records.

The two sender hooks are isolated here because aiortc does not expose the
random RTP timestamp origin. Neither hook changes a packet or media clock.
"""
import asyncio
from collections import OrderedDict
import struct
import time

from . import av_trace


class NativePlaybackFeedback:
    def __init__(self, sender, video, websocket, pacer):
        self.sender, self.video, self.websocket, self.pacer = sender, video, websocket, pacer
        self.records = OrderedDict()
        self.queue = asyncio.Queue(maxsize=32)
        self.current = None
        self.last_rtp = None
        self.task = asyncio.create_task(self._send_maps())
        self.next_frame = sender._next_encoded_frame
        self.send_rtp = sender.transport._send_rtp
        sender._next_encoded_frame = self._encoded
        sender.transport._send_rtp = self._packet

    async def _encoded(self, codec):
        frame = await self.next_frame(codec)
        self.current = None if frame is None else self.video._trace_identity_by_pts.get(frame.timestamp)
        return frame

    async def _packet(self, data):
        await self.send_rtp(data)
        if len(data) < 12 or 192 <= data[1] <= 223:
            return
        timestamp, ssrc = struct.unpack_from('!II', data, 4)
        if ssrc != self.sender._ssrc or timestamp in self.records or self.current is None:
            return
        self.last_rtp = timestamp
        run, index = self.current
        pts = self.video._source_pts_by_identity.get((run, index))
        if pts is None:
            return
        self.records[timestamp] = (run, index, pts)
        while len(self.records) > 512:
            self.records.popitem(last=False)
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(timestamp)

    async def _send_maps(self):
        try:
            while True:
                timestamp = await self.queue.get()
                await self.websocket.send_text('{"type":"video_frame_map","rtp_timestamp":%d}' % timestamp)
        except (RuntimeError, ConnectionError):
            return

    def acknowledge(self, timestamp):
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            return False
        record = self.records.get(timestamp)
        if record is None:
            return False
        run, index, pts = record
        if run != self.video._drawn_run_id:
            return False
        previous = self.pacer.presented
        if previous is not None and previous[0] == run and pts <= previous[1]:
            return False
        self.pacer.presented = (run, pts, time.monotonic())
        av_trace.event("video_presented", run=run, index=index,
                       pts_ms=round(pts * 1000), rtp_timestamp=timestamp)
        return True

    async def close(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        self.sender._next_encoded_frame = self.next_frame
        self.sender.transport._send_rtp = self.send_rtp
