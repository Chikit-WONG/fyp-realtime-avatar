"""Local SFT adapter for the pinned public OpenAvatarChat HandlerBase interface.

Integration-only change: explicit HTTP readiness, native-rate PCM and bounded
request lifetime. Existing OAC stream identities and cancellation are preserved.
"""
from dataclasses import dataclass,field
import queue
import re
import threading
import uuid

import numpy as np
from loguru import logger
from pydantic import Field
from chat_engine.common.handler_base import HandlerBase,HandlerBaseInfo,HandlerDataInfo,HandlerDetail
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import HandlerBaseConfigModel
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import SignalFilterRule,ChatSignal
from chat_engine.data_models.chat_signal_type import ChatSignalType,ChatSignalSourceType
from chat_engine.data_models.chat_stream_config import ChatStreamConfig
from chat_engine.data_models.runtime_data.data_bundle import DataBundle,DataBundleDefinition,DataBundleEntry
from adapters.tts_http_client import SpeechRequest,Cancelled,readiness


class Config(HandlerBaseConfigModel):
    api_url:str='http://127.0.0.1:18231'
    speaker:str='中文女'
    sample_rate:int=Field(default=22050,ge=8000,le=48000)
    output_sample_rate:int=Field(default=24000,ge=8000,le=48000)
    request_timeout:float=Field(default=15,gt=0,le=60)
    max_request_seconds:float=Field(default=60,gt=0,le=300)
    max_queued_sentences:int=Field(default=8,ge=1,le=32)


@dataclass
class Turn:
    input_id:object
    output_id:object
    tasks:queue.Queue
    text:str=''
    closed:bool=False
    cancelled:threading.Event=field(default_factory=threading.Event)
    request:object=None
    worker:object=None


class Context(HandlerContext):
    def __init__(self,session_id,config):
        super().__init__(session_id)
        self.config=config;self.lock=threading.RLock();self.active=None;self.retired=[];self.workers=[]


class HandlerTTS(HandlerBase):
    def get_handler_info(self):return HandlerBaseInfo(config_model=Config)

    def load(self,engine_config,handler_config=None):
        self.config=handler_config or Config()
        info=readiness(self.config.api_url,self.config.sample_rate,timeout=5)
        if self.config.speaker not in info.get('speakers',[]):raise ValueError('Configured public SFT speaker not available')

    def get_handler_detail(self,session_context,context):
        definition=DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry('avatar_audio',1,self.config.output_sample_rate))
        return HandlerDetail(inputs=[HandlerDataInfo(type=ChatDataType.AVATAR_TEXT)],
            outputs=[HandlerDataInfo(type=ChatDataType.AVATAR_AUDIO,definition=definition)],
            signal_filters=[SignalFilterRule(ChatSignalType.STREAM_CANCEL,None,None)])

    def create_context(self,session_context,handler_config=None):
        return Context(session_context.session_info.session_id,handler_config or self.config)

    def start_context(self,session_context,context):pass

    def _cancel(self,context,turn):
        turn.cancelled.set()
        if turn.request:turn.request.cancel()
        key=turn.input_id.key
        if key not in context.retired:context.retired=(context.retired+[key])[-64:]
        if context.active is turn:context.active=None

    def _output(self,context,turn,pcm=None,finish=False):
        with context.lock:
            if context.active is not turn or turn.cancelled.is_set():return
            streamer=context.data_submitter.get_streamer(ChatDataType.AVATAR_AUDIO)
            current=streamer.current_stream
            if current is None or current.identity.key!=turn.output_id.key:return
            values=np.zeros((1,max(1,context.config.output_sample_rate//100)),dtype=np.float32) if pcm is None else np.asarray(pcm,dtype=np.float32)[None,:]
            if not values.size:return
            data=DataBundle(streamer.data_definition);data.set_main_data(values)
            streamer.stream_data(data,finish_stream=finish)

    def _worker(self,context,turn):
        try:
            while not turn.cancelled.is_set():
                try:text=turn.tasks.get(timeout=0.1)
                except queue.Empty:continue
                if text is None:
                    self._output(context,turn,finish=True)
                    return
                request=SpeechRequest(context.config.api_url,uuid.uuid4().hex,context.config.sample_rate,
                                      context.config.request_timeout,context.config.max_request_seconds)
                with context.lock:
                    if turn.cancelled.is_set():return
                    turn.request=request
                # Preserve filter state across network chunks; finish once per
                # independently synthesized sentence, never on cancellation.
                converter=None
                if context.config.sample_rate!=context.config.output_sample_rate:
                    import soxr
                    converter=soxr.ResampleStream(context.config.sample_rate,context.config.output_sample_rate,1,dtype='float32',quality='HQ')
                for pcm in request.chunks(text,context.config.speaker):
                    values=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768.0
                    if converter is not None:values=converter.resample_chunk(values,last=False)
                    self._output(context,turn,values)
                if converter is not None and not turn.cancelled.is_set():
                    self._output(context,turn,converter.resample_chunk(np.empty(0,dtype=np.float32),last=True))
                with context.lock:
                    if turn.request is request:turn.request=None
        except Cancelled:pass
        except Exception as exc:
            with context.lock:
                was_active=context.active is turn and not turn.cancelled.is_set()
                self._cancel(context,turn)
                if was_active:
                    context.data_submitter.get_streamer(ChatDataType.AVATAR_AUDIO).cancel_stream(turn.output_id)
                    context.emit_signal(ChatSignal(type=ChatSignalType.ERROR,source_type=ChatSignalSourceType.HANDLER,
                        related_stream=turn.output_id,signal_data={'component':'local_tts','error':type(exc).__name__}))
            logger.error('Local TTS request failed: {}',type(exc).__name__)

    def handle(self,context,inputs,output_definitions):
        if inputs.type!=ChatDataType.AVATAR_TEXT:return
        if inputs.stream_id is None or inputs.stream_id.key is None:raise ValueError('TTS requires a valid explicit input stream identity')
        with context.lock:
            if inputs.stream_id.key in context.retired:return
            turn=context.active
            if turn is None or turn.input_id.key!=inputs.stream_id.key:
                if turn:self._cancel(context,turn)
                context.workers=[worker for worker in context.workers if worker.is_alive()]
                if len(context.workers)>=2:raise RuntimeError('Previous TTS workers have not stopped')
                streamer=context.data_submitter.get_streamer(ChatDataType.AVATAR_AUDIO)
                out=streamer.new_stream(sources=[inputs.stream_id],name='public_local_tts',config=ChatStreamConfig(cancelable=True))
                turn=Turn(inputs.stream_id,out,queue.Queue(context.config.max_queued_sentences))
                context.active=turn
                turn.worker=threading.Thread(target=self._worker,args=(context,turn),daemon=True)
                context.workers.append(turn.worker);turn.worker.start()
            if turn.closed:return
            text=inputs.data.get_main_data() if inputs.data is not None else None
            if text is not None:turn.text+=re.sub(r'<\|.*?\|>','',str(text))
            parts=re.split(r'(?<=[。！？.!?；;])',turn.text)
            ready=[part for part in parts[:-1] if part.strip()];turn.text=parts[-1]
            if inputs.is_last_data:
                if turn.text.strip():ready.append(turn.text)
                ready.append(None);turn.text='';turn.closed=True
            try:
                if len(turn.text)>500 or any(x is not None and len(x)>500 for x in ready):raise ValueError('TTS sentence too long')
                for sentence in ready:turn.tasks.put_nowait(sentence)
            except (queue.Full,ValueError):
                self._cancel(context,turn)
                context.data_submitter.get_streamer(ChatDataType.AVATAR_AUDIO).cancel_stream(turn.output_id)
                raise

    def on_signal(self,context,signal):
        if signal.type!=ChatSignalType.STREAM_CANCEL or signal.related_stream is None:return
        with context.lock:
            turn=context.active
            if turn and signal.related_stream.key in (turn.input_id.key,turn.output_id.key):self._cancel(context,turn)

    def destroy_context(self,context):
        with context.lock:
            if context.active:self._cancel(context,context.active)
            workers=list(context.workers)
        for worker in workers:
            if worker is not threading.current_thread():worker.join(timeout=2)
