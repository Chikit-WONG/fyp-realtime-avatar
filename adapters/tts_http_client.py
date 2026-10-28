"""Bounded, cancellable HTTP client for the independent local CosyVoice service."""
import asyncio
import http.client
import json
import threading
from urllib.parse import urlsplit
from .audio_wire import PCMDecoder,ProtocolError


class Cancelled(RuntimeError):
    pass


class SpeechRequest:
    def __init__(self,base_url,request_id,sample_rate=22050,timeout=15,max_seconds=60):
        self.url=urlsplit(base_url)
        if self.url.scheme!='http' or self.url.path not in ('','/') or self.url.username or self.url.query or self.url.fragment:
            raise ValueError('Expected a local HTTP service origin')
        if self.url.hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('The initial baseline uses a loopback-only TTS service')
        if not 0<timeout<=60 or not 0<max_seconds<=300:raise ValueError('Invalid bounded timeout')
        self.id=request_id;self.sample_rate=sample_rate;self.timeout=timeout;self.max_seconds=max_seconds
        self.cancelled=threading.Event();self._lock=threading.Lock();self._loop=None;self._task=None

    def cancel(self):
        self.cancelled.set()
        with self._lock:
            if self._loop is not None and self._task is not None:
                self._loop.call_soon_threadsafe(self._task.cancel)

    def chunks(self,text,speaker):
        if self.cancelled.is_set():raise Cancelled('Cancelled before request')
        loop=asyncio.new_event_loop()
        stream=self._chunks_async(text,speaker)
        try:
            while True:
                with self._lock:
                    self._loop=loop;self._task=loop.create_task(anext(stream))
                    if self.cancelled.is_set():self._task.cancel()
                    task=self._task
                try:pcm=loop.run_until_complete(task)
                except StopAsyncIteration:break
                except asyncio.CancelledError:raise Cancelled('Speech cancelled') from None
                if self.cancelled.is_set():raise Cancelled('Cancelled before delivery')
                yield pcm
        finally:
            with self._lock:self._loop=None;self._task=None
            try:
                loop.run_until_complete(stream.aclose())
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:loop.close()

    async def _chunks_async(self,text,speaker):
        import httpx
        decoder=PCMDecoder(self.id,self.sample_rate,self.max_seconds)
        payload={'request_id':self.id,'text':text,'speaker':speaker}
        # Async task cancellation interrupts a stalled read on Windows and Linux.
        # Socket.shutdown alone did not reliably wake Windows buffered HTTP reads.
        async with asyncio.timeout(self.max_seconds):
            async with httpx.AsyncClient(timeout=self.timeout,trust_env=False) as client:
                async with client.stream('POST',self.url.geturl().rstrip('/')+'/synthesize',json=payload) as response:
                    if response.status_code!=200:raise ProtocolError(f'TTS HTTP status {response.status_code}')
                    if response.headers.get('Content-Type','').split(';')[0]!='application/x-avatar-pcm':
                        raise ProtocolError('Unexpected TTS content type')
                    async for data in response.aiter_bytes():
                        for pcm in decoder.feed(data):yield pcm
                    decoder.finish()


def readiness(base_url,sample_rate=22050,timeout=5):
    request=SpeechRequest(base_url,'readiness',sample_rate,timeout)
    conn=http.client.HTTPConnection(request.url.hostname,request.url.port or 80,timeout=timeout)
    try:
        conn.request('GET','/health');response=conn.getresponse()
        if response.status!=200:raise ProtocolError('TTS service not ready')
        info=json.loads(response.read(8193))
        if info.get('ready') is not True or info.get('protocol')!=1 or info.get('sample_rate')!=sample_rate:
            raise ProtocolError('TTS readiness contract mismatch')
        return info
    finally:conn.close()
