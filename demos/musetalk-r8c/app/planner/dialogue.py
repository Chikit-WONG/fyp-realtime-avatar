"""Real loopback ASR -> streaming Qwen -> complete-clause TTS planner.

Imports the unchanged r3 deployment dependencies (Clauses, ReplyAudioBudget,
read_chunk, experiment_metrics). It does not import the r3 ASGI app, which owns
unrelated server/GPU state. No model/client/server is created at import.

Consume with contextlib.aclosing when breaking early. Cancelling the consumer
task or closing the generator cancels/awaits the per-turn producer and closes
all HTTP streams; no state or queues are shared between turns.
"""
import asyncio
import base64
import copy
import io
import json
import math
import time

import httpx
from PIL import Image

from .clauses import Clauses
from .reply_audio_budget import ReplyAudioBudget, SpeechAudioError, read_chunk, LIMIT_MESSAGE, RATE
from .experiment_metrics import tts_payload, text_hash, wav_evidence

SYSTEM = '你是友好自然的中文对话助手。先直接回答重点，通常回复一到三句短句。不要输出 JSON、动作指令、括号舞台描述或思考过程。只有收到图片时才描述其中可见内容，不编造摄像头画面。'
ASR_URL = 'http://127.0.0.1:19767/transcribe'
QWEN_URL = 'http://127.0.0.1:19410/v1/chat/completions'
TTS_URL = 'http://127.0.0.1:19501/tts-stream'
MODEL = 'qwen3.6-35b'


class DialogueProtocolError(ValueError):
    """Upstream protocol failure, never a successful partial clause."""


async def _lines(response, maximum):
    pending = bytearray()
    # Do not request a fixed chunk_size: HTTPX otherwise buffers small SSE
    # tokens until that many bytes arrive, destroying first-clause latency.
    async for block in response.aiter_bytes():
        pending.extend(block)
        while True:
            at = pending.find(b'\n')
            if at < 0:
                break
            if at > maximum:
                raise DialogueProtocolError('upstream line exceeds bound')
            raw = bytes(pending[:at]).rstrip(b'\r')
            del pending[:at+1]
            try:
                yield raw.decode('utf-8')
            except UnicodeDecodeError as exc:
                raise DialogueProtocolError('invalid upstream UTF-8') from exc
        if len(pending) > maximum:
            raise DialogueProtocolError('upstream line exceeds bound')
    if pending:
        try:
            yield bytes(pending).rstrip(b'\r').decode('utf-8')
        except UnicodeDecodeError as exc:
            raise DialogueProtocolError('invalid upstream UTF-8') from exc


def _failed(task):
    if task.cancelled():
        raise asyncio.CancelledError()
    if task.done() and task.exception() is not None:
        raise task.exception()


async def _stop(task):
    if task is not None:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _next_clause(queue, producer):
    _failed(producer)
    if not queue.empty():
        return queue.get_nowait()
    if producer.done():
        return None
    getter = asyncio.create_task(queue.get(), name='dialogue-clause-get')
    try:
        await asyncio.wait({getter, producer}, return_when=asyncio.FIRST_COMPLETED)
        _failed(producer)
        if getter.done():
            return getter.result()
        # Producer completed normally without additional clauses.
        return None
    finally:
        await _stop(getter)


async def _guarded(awaitable, producer, name):
    """An LLM failure also stops an in-progress TTS HTTP response."""
    operation = asyncio.create_task(awaitable, name=name)
    try:
        await asyncio.wait({operation, producer}, return_when=asyncio.FIRST_COMPLETED)
        _failed(producer)
        result = await operation
        _failed(producer)
        return result
    finally:
        await _stop(operation)


class DialoguePlanner:
    def __init__(self, *, transport=None, timeout=180.0):
        """transport is for explicit HTTPX MockTransport CPU tests only.

        Production URLs, model, system prompt and 160-token limit are fixed.
        Client proxy environment and redirects are disabled.
        """
        self._transport = transport
        self._timeout = timeout

    async def plan(self, *, turn_id, text='', audio_b64='', image_b64='',
                   history=(), seed=None, temperature=None):
        if not isinstance(turn_id, str) or not 1 <= len(turn_id) <= 128:
            raise ValueError('turn_id required')
        if not isinstance(text, str) or len(text) > 1500:
            raise ValueError('text limit')
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31):
            raise ValueError('invalid seed')
        temperature = 0.3 if temperature is None else temperature
        if isinstance(temperature, bool) or not isinstance(temperature, (int,float)) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError('invalid temperature')
        if not text.strip() and not audio_b64:
            raise ValueError('text or audio required')
        for data, maximum, label in ((audio_b64,2_000_000,'audio'),(image_b64,700000,'image')):
            if not isinstance(data,str) or len(data)>maximum:
                raise ValueError(f'{label} limit')
        audio = None
        if audio_b64:
            try:
                audio = base64.b64decode(audio_b64,validate=True)
            except (ValueError,TypeError) as exc:
                raise ValueError('invalid audio base64') from exc
        if image_b64:
            try:
                jpeg = base64.b64decode(image_b64,validate=True)
                with Image.open(io.BytesIO(jpeg)) as image:
                    if image.format != 'JPEG' or max(image.size)>1920:
                        raise ValueError()
                    image.verify()
            except Exception as exc:
                raise ValueError('invalid camera JPEG') from exc
        # Snapshot history; never mutate shared conversation state or admit
        # planner output to history before the downstream real playback ACK.
        turns = copy.deepcopy(list(history)[-8:])
        for entry in turns:
            if not isinstance(entry,dict) or entry.get('role') not in {'user','assistant'} or not isinstance(entry.get('content'),str):
                raise ValueError('history must contain user/assistant text entries')

        start = time.monotonic()
        timings = {}
        def mark(key):
            timings.setdefault(key,time.monotonic()-start)
        def event(kind, **fields):
            return dict(type=kind,turn_id=turn_id,**fields)

        budget = ReplyAudioBudget()
        accepted = []
        tts_records = []
        producer = None
        clauses = asyncio.Queue(maxsize=3)
        async with httpx.AsyncClient(transport=self._transport,timeout=self._timeout,
                                     trust_env=False,follow_redirects=False) as client:
            try:
                user_text = text.strip()
                if audio is not None:
                    mark('asr_start_s')
                    response = await client.post(ASR_URL,files={'audio':('speech.wav',audio,'audio/wav')})
                    response.raise_for_status()
                    result = response.json()
                    user_text = result.get('text') if isinstance(result,dict) else None
                    if not isinstance(user_text,str):
                        raise DialogueProtocolError('ASR text missing')
                    user_text = user_text.strip()
                mark('asr_done_s')
                if not user_text:
                    raise ValueError('没有识别到语音')
                yield event('user',text=user_text)
                content = [{'type':'text','text':user_text}]
                if image_b64:
                    content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+image_b64}})
                payload = dict(model=MODEL,messages=[{'role':'system','content':SYSTEM},*turns,{'role':'user','content':content}],
                               max_tokens=160,temperature=temperature,stream=True,
                               chat_template_kwargs={'enable_thinking':False})
                if seed is not None:
                    payload['seed'] = seed

                async def llm():
                    splitter = Clauses()
                    saw_done = False
                    mark('llm_request_s')
                    async with client.stream('POST',QWEN_URL,json=payload) as response:
                        response.raise_for_status()
                        async for line in _lines(response,262144):
                            if not line.startswith('data:'):
                                continue
                            raw = line[5:].lstrip()
                            if raw == '[DONE]':
                                saw_done = True
                                break
                            try:
                                packet = json.loads(raw)
                                if 'error' in packet:
                                    raise ValueError('upstream error')
                                choices = packet.get('choices')
                                if choices == [] and 'usage' in packet:
                                    continue
                                delta = choices[0].get('delta',{}).get('content') or ''
                                if not isinstance(delta,str):
                                    raise ValueError()
                            except (ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
                                raise DialogueProtocolError('invalid Qwen SSE event') from exc
                            if delta:
                                mark('first_token_s')
                            for clause in splitter.feed(delta):
                                mark('first_clause_s')
                                await clauses.put(clause)
                    if not saw_done:
                        raise DialogueProtocolError('Qwen stream ended without DONE')
                    for clause in splitter.feed('',final=True):
                        mark('first_clause_s')
                        await clauses.put(clause)
                    mark('llm_done_s')

                async def tts(clause,index):
                    tts_request = tts_payload(clause,seed,index)
                    chunks = []
                    samples = 0
                    raw_bytes = 0
                    packet_count = 0
                    record = dict(index=index,text_sha256=text_hash(clause),seed=tts_request.get('seed'),chunks=[])
                    mark('tts_request_s')
                    async with client.stream('POST',TTS_URL,json=tts_request) as response:
                        response.raise_for_status()
                        async for line in _lines(response,6_000_000):
                            if not line:
                                continue
                            mark('first_tts_packet_s')
                            try:
                                packet = json.loads(line)
                                raw = base64.b64decode(packet['wav'],validate=True)
                            except (ValueError,TypeError,KeyError) as exc:
                                raise SpeechAudioError('语音生成结果无效，请重试。') from exc
                            chunk = read_chunk(raw)
                            raw_bytes += len(raw)
                            packet_count += 1
                            if raw_bytes > 32_000_000 or packet_count > 4096:
                                raise SpeechAudioError('语音分句数据超过安全上限，请重试。')
                            record['chunks'].append(wav_evidence(raw))
                            if not chunk.samples:
                                budget.empty_chunks += 1
                                continue
                            mark('first_tts_s')
                            samples += chunk.samples
                            chunks.append(chunk)
                            if samples > budget.remaining_samples:
                                # Rejected clause is wholly withheld. Its remaining
                                # HTTP stream can be closed without finishing work.
                                return chunks,samples,record,True
                    if not samples:
                        raise SpeechAudioError('语音生成结果为空，请重试。')
                    mark('first_tts_clause_complete_s')
                    return chunks,samples,record,False

                producer = asyncio.create_task(llm(),name=f'dialogue-llm:{turn_id}')
                index = 0
                while True:
                    clause = await _next_clause(clauses,producer)
                    if clause is None:
                        break
                    chunks,samples,record,oversized = await _guarded(
                        tts(clause,index),producer,f'dialogue-tts:{turn_id}:{index}')
                    if oversized:
                        budget.reject(samples)
                        _failed(producer)
                        await _stop(producer)
                        if not budget.reserved_samples:
                            raise SpeechAudioError('首句语音过长，无法完整输出，请重试。')
                        yield event('limit',message=LIMIT_MESSAGE,code='reply_length_limit',
                                    accepted_samples=budget.reserved_samples,
                                    rejected_samples_at_least=samples,rate=RATE)
                        break
                    _failed(producer)
                    start_sample = budget.reserved_samples
                    if not budget.reserve(clause,chunks):
                        raise RuntimeError('complete clause budget disagreement')
                    accepted.append(clause)
                    tts_records.append(record)
                    mark('first_audio_admitted_s')
                    timings['last_tts_s'] = time.monotonic()-start
                    yield event('clause',index=index,text=clause,chunks=tuple(chunks),
                                samples=samples,start_sample=start_sample,
                                end_sample=budget.reserved_samples,rate=RATE,
                                tts_seed=record['seed'],evidence=record)
                    yield event('text',index=index,text=clause,scope='admitted_not_played')
                    index += 1
                if not budget.limit_reached:
                    await producer
                if not accepted:
                    raise SpeechAudioError('没有可完整输出的语音，请重试。')
                mark('total_s')
                yield event('done',answer_admitted=''.join(accepted),samples=budget.reserved_samples,
                            rate=RATE,limit_reached=budget.limit_reached,
                            partial_clause_samples=0,empty_tts_chunks=budget.empty_chunks,
                            tts_clauses=tts_records,timings=dict(timings),
                            input_text_sha256=text_hash(user_text),
                            answer_text_sha256=text_hash(''.join(accepted)),
                            scope='planner_admission_not_playback')
            finally:
                await _stop(producer)

