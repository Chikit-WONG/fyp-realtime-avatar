"""Persistent renderer ownership, presentation ACKs and consumed-state splices.

This module never allocates GPUs. The caller must enforce the existing Demo
authentication and session ownership. Renderer capabilities stay server-side.
"""
import asyncio
import base64
import contextlib
import io
import json
import secrets
import time
import uuid
import wave

import httpx

RATE = 48000
FPS = 20


class SessionFailure(RuntimeError):
    pass


def silence_wav(frames):
    if type(frames) is not int or not 1 <= frames <= 640:
        raise ValueError('Bounded silence frames required')
    return silence_samples_wav(frames * RATE // FPS)


def silence_samples_wav(samples):
    if type(samples) is not int or not 0 < samples <= 32*RATE:
        raise ValueError('Bounded exact silence samples required')
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(RATE)
        wav.writeframes(bytes(samples * 2))
    return out.getvalue()


class RenderSession:
    """One persistent native task. Input epochs never reset visual frame PTS."""
    def __init__(self, reference, catalog_sha, *, client_factory=None, lead_frames=64):
        if lead_frames not in (43, 53, 64):
            raise ValueError('Unsupported explicit render lead')
        self.reference = reference
        self.catalog_sha = catalog_sha
        self.lead_frames = lead_frames
        self.task_id = uuid.uuid4().hex
        self._task_key = None
        self._client_factory = client_factory or (lambda: httpx.AsyncClient(
            base_url='http://127.0.0.1:19600', timeout=httpx.Timeout(10, read=100)))
        self.client = None
        self.command_lock = asyncio.Lock()
        self.events = asyncio.Queue(maxsize=4)
        self.controls = asyncio.Queue(maxsize=64)
        self.epoch = 0
        self.status = {}
        self.closed = False
        self.reader_attached = False
        self.pump = self.feeder = None
        self.speech_active = False
        self.clauses = []
        self.heard = []
        self.reply_end_sample = None
        self.reply_turn_id = None
        self._operations = {}
        self.started_at = None
        self.visible_samples = 64 * RATE // FPS
        self.commit_changed = asyncio.Event()
        self.received_frames = 0
        self.last_packet_epoch = 0
        self.pending_change = False
        self.failure = None

    async def emit(self, packet):
        """Control metadata has its own bounded lane; never waits under a lock."""
        try:
            self.controls.put_nowait(packet)
        except asyncio.QueueFull as error:
            raise SessionFailure('Control event consumer stopped') from error

    async def next_event(self, timeout=1):
        deadline = time.monotonic()+timeout
        while True:
            if not self.controls.empty(): return self.controls.get_nowait()
            if self.closed and self.events.empty(): return {'type':'done','closed':True}
            remaining = deadline-time.monotonic()
            if remaining <= 0: raise asyncio.TimeoutError()
            try: return await asyncio.wait_for(self.events.get(),min(.05,remaining))
            except asyncio.TimeoutError: pass

    async def fatal(self, message):
        if self.failure is None:
            self.failure = message
            # On failure, deliver a terminal notice rather than deadlock behind
            # a stalled media receiver. Existing media is not claimed played.
            while not self.controls.empty(): self.controls.get_nowait()
            self.controls.put_nowait({'type':'error','message':message})
        await self.close()

    async def request(self, method, path, **kwargs):
        headers = dict(kwargs.pop('headers', {}))
        if self._task_key:
            headers['X-FYP-Task-Key'] = self._task_key
        kwargs.setdefault('timeout', httpx.Timeout(10))
        try:
            async with asyncio.timeout(10):
                response = await self.client.request(method, path, headers=headers, **kwargs)
        except (httpx.HTTPError,TimeoutError) as error:
            raise SessionFailure('Renderer acknowledgement not confirmed') from error
        if not response.is_success:
            raise SessionFailure('Renderer rejected request (%s)' % response.status_code)
        value = response.json()
        if not isinstance(value, dict):
            raise SessionFailure('Invalid renderer acknowledgement')
        return value

    async def open(self):
        if self.client is not None or self.closed:
            raise SessionFailure('Session cannot be opened twice')
        self.client = self._client_factory()
        self._task_key = secrets.token_urlsafe(32)
        raw = self.reference.raw
        try:
            receipt = await self.request('POST', '/fyp/render', data={
                'task_id':self.task_id, 'streaming':'1', 'validated_stream':'1',
                'continuity':'1', 'max_render_ahead_frames':str(self.lead_frames),
                'reference_id':self.reference.id, 'catalog_sha256':self.catalog_sha,
                'prompt':'人物面对镜头，自然倾听和说话，保持人物外观和背景一致。', 'edits':'[]'},
                files={'audio':('idle.wav',silence_wav(64),'audio/wav'),
                       'image':('reference.png',raw,'image/png'),
                       'identity':('identity.png',raw,'image/png')})
            if (receipt.get('task_id') != self.task_id
                    or receipt.get('reference_sha256') != self.reference.sha256
                    or receipt.get('catalog_sha256') != self.catalog_sha
                    or receipt.get('input_epoch') != 0
                    or receipt.get('task_token') != self._task_key):
                raise SessionFailure('Renderer identity/capability binding differs')
            await self.refresh()
            self.started_at = time.monotonic()
            self.pump = asyncio.create_task(self._pump())
            self.feeder = asyncio.create_task(self._idle())
            # Never return the native task capability to a browser or a log.
            return {'type':'ready', 'task_id':self.task_id,
                    'reference_sha256':self.reference.sha256,
                    'reference_id':self.reference.id, 'input_epoch':self.epoch,
                    'max_render_ahead_frames':self.lead_frames, 'first_buffer_s':.55,
                    'reply_limit_s':60, 'state_splice':'consumed_block_no_rollback'}
        except BaseException:
            await self.close()
            raise

    async def refresh(self):
        value = await self.request('GET', '/fyp/continuity/'+self.task_id)
        required = ('input_epoch','claimed_frames','drawn_frames','emitted_frames','admitted_samples')
        if any(type(value.get(key)) is not int or value[key] < 0 for key in required):
            raise SessionFailure('Invalid native monotonic state')
        if value['input_epoch'] < self.epoch:
            raise SessionFailure('Native input epoch regressed')
        self.status = value; self.epoch = value['input_epoch']
        return value

    async def _pump(self):
        terminal = False
        normal_done = None
        try:
            headers = {'X-FYP-Task-Key':self._task_key}
            async with self.client.stream('GET','/fyp/chunks/'+self.task_id,headers=headers) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if self.closed: break
                    if not line: continue
                    if len(line)>6_000_000: raise SessionFailure('Native record exceeds bounds')
                    packet = json.loads(line)
                    if not isinstance(packet,dict) or packet.get('type') not in ('media','waiting','done','error'):
                        raise SessionFailure('Unknown native stream event')
                    if packet.get('type') == 'media':
                        self.validate_packet(packet)
                        frame_start = packet['frame_start']
                        end = (frame_start+len(packet['frames']))*RATE//FPS
                        # A whole clause is validated before sending. Additionally
                        # hold media until every chunk append is acknowledged, so
                        # a failed multi-chunk admission cannot leak its prefix.
                        while end > self.visible_samples and not self.closed:
                            self.commit_changed.clear()
                            if end <= self.visible_samples: break
                            await self.commit_changed.wait()
                        if self.closed: break
                        packet['reference_sha256'] = self.reference.sha256
                        self.received_frames += len(packet['frames'])
                        self.last_packet_epoch = packet['input_epoch']
                        await self.events.put(packet)
                    elif packet['type']=='error':
                        await self.fatal('Continuous renderer reported failure');terminal=True;break
                    elif packet['type']=='done':
                        normal_done=packet;terminal=True;break
                    # Native waiting heartbeats do not occupy the media queue.
            if normal_done is not None:
                if self.feeder is not None:
                    self.feeder.cancel()
                    await asyncio.gather(self.feeder,return_exceptions=True)
                # Unlike failure/control metadata, normal EOS cannot overtake
                # the final media block. The browser still drains its schedule.
                await self.events.put(normal_done)
                await self.close()
            elif not terminal and not self.closed:
                await self.fatal('Continuous stream ended without a terminal record')
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.fatal('Continuous renderer stream failed')

    def validate_packet(self, packet):
        count = len(packet.get('frames',()))
        if (packet.get('fps') != FPS or packet.get('sample_rate') != RATE
                or type(packet.get('frame_start')) is not int
                or packet['frame_start'] != self.received_frames
                or not isinstance(packet.get('frames'),list) or not 1<=count<=32
                or self.received_frames==0 and count>21):
            raise SessionFailure('Invalid or non-contiguous native media position')
        epoch=packet.get('input_epoch')
        if (type(epoch) is not int or epoch<self.last_packet_epoch
                or epoch>self.epoch+int(self.pending_change)):
            raise SessionFailure('Native packet input epoch differs')
        if packet.get('reference_sha256',self.reference.sha256)!=self.reference.sha256:
            raise SessionFailure('Native reference binding differs')
        try:
            pcm=base64.b64decode(packet['audio'],validate=True)
            if len(pcm)!=count*4800: raise ValueError()
            for encoded in packet['frames']:
                if not isinstance(encoded,str) or len(encoded)>2_000_000: raise ValueError()
                jpeg=base64.b64decode(encoded,validate=True)
                if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'): raise ValueError()
        except (ValueError,TypeError,KeyError) as error:
            raise SessionFailure('Invalid bounded native JPEG/PCM record') from error

    async def _idle(self):
        try:
            while not self.closed:
                await asyncio.sleep(.1)
                if await self._fill_idle_once(): return
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.fatal('Idle audio admission stopped')

    async def _fill_idle_once(self):
        """Admit one complete idle block per claimed-block low water crossing.

        Native claim/actual-draw ACK pacing remains unchanged. Extra unclaimed
        silence can be discarded by a splice; it is not permission to render it.
        """
        async with self.command_lock:
            if self.closed or self.speech_active: return False
            state = await self.refresh()
            maximum = state['session_limit_seconds'] * RATE
            have_samples = state['admitted_samples']
            if have_samples >= maximum:
                await self.request('POST','/fyp/append/'+self.task_id,
                    data={'expected_epoch':str(self.epoch),'final':'1',
                          'final_samples':str(have_samples)})
                await self.emit({'type':'visual_session_limit',
                                       'seconds':state['session_limit_seconds']})
                return True
            low_water = min(maximum,(state['claimed_frames']+32)*RATE//FPS)
            if have_samples >= low_water: return False
            extra_samples = min(32*RATE//FPS,maximum-have_samples)
            await self.request('POST','/fyp/append/'+self.task_id,
                data={'expected_epoch':str(self.epoch)},
                files={'audio':('idle.wav',silence_samples_wav(extra_samples),'audio/wav')})
            self.visible_samples = have_samples+extra_samples
            self.commit_changed.set()
            return False

    async def acknowledge(self, drawn_frames, played_samples):
        if type(drawn_frames) is not int or type(played_samples) is not int:
            raise ValueError('Integer presentation cursors required')
        async with self.command_lock:
            value = await self.request('POST','/fyp/ack/'+self.task_id,data={
                'expected_epoch':str(self.epoch), 'drawn_frames':str(drawn_frames),
                'played_samples':str(played_samples)})
            self.status.update(value)
            while self.clauses and self.clauses[0]['end_sample'] <= played_samples:
                clause = self.clauses.pop(0)
                self.heard.append(clause['text'])
                await self.emit({'type':'heard','text':clause['text'],'turn_id':clause.get('turn_id'),
                                       'scope':'browser_audio_clock_estimate'})
            if self.reply_end_sample is not None and played_samples >= self.reply_end_sample:
                self.reply_end_sample = None
                completed_turn = self.reply_turn_id; self.reply_turn_id = None
                await self.emit({'type':'reply_finished','turn_id':completed_turn})
            return {'acknowledged':True,'input_epoch':self.epoch}

    async def replace_speech(self, clause, *, operation_id=None, turn_id=None):
        """Caller has already validated this entire clause before any admission."""
        chunks = tuple(clause['chunks'])
        if not chunks or sum(c.samples for c in chunks) != clause['samples']:
            raise ValueError('Validated clause boundaries differ')
        operation_id = operation_id or uuid.uuid4().hex
        async with self.command_lock:
            self.speech_active = True
            await self.refresh()
            # Native claims can advance while HTTP is in transit. Use the
            # configured maximum lead as a conservative atomic-admission bound.
            worst_start = (self.status['drawn_frames']+self.lead_frames)*RATE//FPS
            if worst_start+clause['samples'] > self.status['session_limit_seconds']*RATE:
                raise SessionFailure('Full clause does not fit remaining visual session')
            self.visible_samples = min(self.visible_samples,self.status['claimed_frames']*RATE//FPS)
            self.pending_change = True
            await self.emit({'type':'input_change','kind':'speech',
                                   'operation_id':operation_id,'expected_epoch':self.epoch,'turn_id':turn_id})
            receipt = await self.request('POST','/fyp/replace/'+self.task_id,
                data={'expected_epoch':str(self.epoch),'operation_id':operation_id},
                files={'audio':('speech.wav',chunks[0].wav,'audio/wav')})
            self._accept_change(receipt, operation_id)
            await self.emit({'type':'splice_ack',**receipt,'turn_id':turn_id})
            self.pending_change = False
            start = receipt['replacement_from_frame'] * RATE // FPS
            for chunk in chunks[1:]:
                await self.request('POST','/fyp/append/'+self.task_id,
                    data={'expected_epoch':str(self.epoch)},
                    files={'audio':('speech.wav',chunk.wav,'audio/wav')})
            await self.refresh()
            expected_end = start + clause['samples']
            if self.status['admitted_samples'] != expected_end:
                raise SessionFailure('Native speech admission differs from validated clause')
            self.visible_samples = expected_end; self.commit_changed.set()
            self.clauses.append({'text':clause['text'],'end_sample':expected_end,'turn_id':turn_id})
            return expected_end

    async def append_clause(self, clause, *, turn_id=None):
        chunks=tuple(clause['chunks'])
        if not chunks or sum(c.samples for c in chunks)!=clause['samples']:
            raise ValueError('Validated clause boundaries differ')
        async with self.command_lock:
            await self.refresh()
            start = self.status['admitted_samples']
            if start+clause['samples'] > self.status['session_limit_seconds']*RATE:
                raise SessionFailure('Full clause does not fit remaining visual session')
            for chunk in chunks:
                await self.request('POST','/fyp/append/'+self.task_id,
                    data={'expected_epoch':str(self.epoch)},
                    files={'audio':('speech.wav',chunk.wav,'audio/wav')})
            await self.refresh()
            end = start + clause['samples']
            if self.status['admitted_samples'] != end:
                raise SessionFailure('Native clause append acknowledgement differs')
            self.visible_samples = end; self.commit_changed.set()
            self.clauses.append({'text':clause['text'],'end_sample':end,'turn_id':turn_id})
            return end

    def _accept_change(self, receipt, operation_id):
        if receipt.get('operation_id') != operation_id or receipt.get('input_epoch') != self.epoch+1:
            raise SessionFailure('Native input-change acknowledgement differs')
        self.epoch = receipt['input_epoch']

    async def interrupt(self, operation_id, expected_epoch):
        async with self.command_lock:
            previous = self._operations.get(operation_id)
            if previous is not None: return previous.copy()
            if expected_epoch != self.epoch:
                raise SessionFailure('Input epoch changed; retain local mute until reconciled')
            self.clauses.clear(); self.reply_end_sample = None; self.reply_turn_id = None
            self.pending_change = True
            receipt = await self.request('POST','/fyp/splice/'+self.task_id,data={
                'expected_epoch':str(self.epoch),'operation_id':operation_id})
            self._accept_change(receipt, operation_id)
            self._operations[operation_id] = receipt.copy()
            # Bound idempotency memory for a bounded experimental session.
            if len(self._operations) > 64: raise SessionFailure('Input change limit reached')
            self.speech_active = False
            await self.refresh()
            self.visible_samples = self.status['admitted_samples']; self.commit_changed.set()
            await self.emit({'type':'splice_ack',**receipt})
            self.pending_change = False
            return receipt

    async def finish_reply(self, *, turn_id=None):
        async with self.command_lock:
            await self.refresh()
            self.reply_end_sample = self.status['admitted_samples']
            self.reply_turn_id = turn_id
            self.speech_active = False

    async def close(self):
        if self.closed: return
        self.closed = True
        self.commit_changed.set()
        for task in (self.pump,self.feeder):
            if task is not None and task is not asyncio.current_task(): task.cancel()
        await asyncio.gather(*(t for t in (self.pump,self.feeder)
                             if t is not None and t is not asyncio.current_task()),return_exceptions=True)
        if self.client is not None:
            if self._task_key:
                with contextlib.suppress(Exception):
                    await self.request('POST','/fyp/cancel/'+self.task_id)
            await self.client.aclose()
