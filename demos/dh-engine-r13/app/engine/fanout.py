"""Bounded, session-owned media fanout for passive operator peers."""
import asyncio
import time
import numpy as np
from av import AudioFrame, AudioResampler
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError

from . import av_trace


class Subscription(MediaStreamTrack):
    def __init__(self, owner, microphone=False, queue_size=1):
        super().__init__()
        self.owner = owner
        self.kind = owner.source.kind
        self.queue = asyncio.Queue(maxsize=max(1, queue_size))
        self.mixer = MicrophoneMixer() if microphone else None

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        self.owner.start()
        frame = await self.queue.get()
        if frame is None:
            self.stop()
            raise MediaStreamError
        return frame

    def publish(self, frame):
        if self.queue.full():
            dropped = self.queue.get_nowait()
            if self.kind == "video" and dropped is not None:
                av_trace.event("fanout_drop", rtp_pts=dropped.pts)
        self.queue.put_nowait(frame)

    def stop(self):
        super().stop()
        self.owner.subscribers.discard(self)
        self.publish(None)


class Fanout:
    def __init__(self, source):
        self.source = source
        self.subscribers = set()
        self.task = None
        self.closed = False

    def subscribe(self, *, microphone=False, queue_size=1):
        if self.closed:
            raise MediaStreamError
        subscription = Subscription(self, microphone=microphone, queue_size=queue_size)
        self.subscribers.add(subscription)
        return subscription

    def microphone(self, frame):
        for subscriber in tuple(self.subscribers):
            if subscriber.mixer is not None:
                subscriber.mixer.feed(frame)

    def start(self):
        if self.task is None and not self.closed:
            self.task = asyncio.create_task(self.pump())

    async def pump(self):
        try:
            while True:
                frame = await self.source.recv()
                for subscriber in tuple(self.subscribers):
                    subscriber.publish(subscriber.mixer.mix(frame) if subscriber.mixer else frame)
        except MediaStreamError:
            pass
        finally:
            for subscriber in tuple(self.subscribers):
                subscriber.stop()

    async def close(self):
        self.closed = True
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        for subscriber in tuple(self.subscribers):
            subscriber.stop()
        self.source.stop()


class MicrophoneMixer:
    """Mix a bounded recent microphone window into observer audio only."""
    MAX_SAMPLES = 9600

    def __init__(self):
        self.resampler = AudioResampler(format="s16", layout="mono", rate=48000)
        self.samples = np.empty(0, dtype=np.int16)
        self.updated = 0.0

    def feed(self, frame):
        for output in self.resampler.resample(frame):
            samples = output.to_ndarray().reshape(-1)
            self.samples = np.concatenate((self.samples, samples))[-self.MAX_SAMPLES:]
        self.updated = time.monotonic()

    def mix(self, frame):
        if time.monotonic() - self.updated > 0.2:
            self.samples = np.empty(0, dtype=np.int16)
        output = frame.to_ndarray().reshape(-1).astype(np.int32)
        count = min(len(output), len(self.samples))
        output[:count] += self.samples[:count].astype(np.int32)
        self.samples = self.samples[count:]
        mixed = AudioFrame.from_ndarray(np.clip(output, -32768, 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono")
        mixed.sample_rate = frame.sample_rate
        mixed.pts, mixed.time_base = frame.pts, frame.time_base
        return mixed
