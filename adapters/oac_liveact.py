"""Public LiveAct worker bridge for the pinned OpenAvatarChat interfaces.

No model inference occurs in this process. The separate Conda worker owns two
H100s. RGB and 24 kHz PCM cross localhost without JPEG re-encoding. The held
last frame is the explicit idle policy; no crossfade or hidden reference reset.
"""
from dataclasses import dataclass,field
import io,queue,threading,time
import numpy as np
import httpx
from pydantic import Field
from loguru import logger
from chat_engine.common.handler_base import HandlerBase,HandlerBaseInfo,HandlerDataInfo,HandlerDetail,ChatDataConsumeMode
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import HandlerBaseConfigModel
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_signal import SignalFilterRule,ChatSignal
from chat_engine.data_models.chat_signal_type import ChatSignalType,ChatSignalSourceType
from chat_engine.data_models.chat_stream_config import ChatStreamConfig
from chat_engine.data_models.runtime_data.data_bundle import DataBundle,DataBundleDefinition,DataBundleEntry,VariableSize

class Config(HandlerBaseConfigModel):
    api_url:str='http://127.0.0.1:18233'
    reference_image:str
    fps:int=Field(default=25,ge=25,le=25)
    sample_rate:int=Field(default=24000,ge=24000,le=24000)
    max_queued_chunks:int=Field(default=128,ge=4,le=256)

def reference_frame(path):
    from PIL import Image
    image=Image.open(path).convert('RGB');w,h=image.size;scale=max(512/w,512/h)
    image=image.resize((round(w*scale),round(h*scale)),Image.Resampling.BICUBIC);w,h=image.size
    return np.asarray(image.crop(((w-512)//2,(h-512)//2,(w-512)//2+512,(h-512)//2+512))).copy()

@dataclass
class Turn:
    input_id:object
    key:str
    playback_id:object
    uploads:queue.Queue
    media:queue.Queue=field(default_factory=lambda:queue.Queue(64))
    stop:threading.Event=field(default_factory=threading.Event)
    ready:threading.Event=field(default_factory=threading.Event)
    threads:list=field(default_factory=list)

class Context(HandlerContext):
    def __init__(self,session_id,config,definitions):
        super().__init__(session_id);self.config=config;self.definitions=definitions
        self.lock=threading.RLock();self.turn=None;self.retired=[];self.stop=threading.Event();self.workers=[]
        self.control=queue.Queue(32)
        self.playback=None;self.held=reference_frame(config.reference_image)
    def emit_media(self,frame,audio):
        for kind,value in [(ChatDataType.AVATAR_VIDEO,frame[None]),(ChatDataType.AVATAR_AUDIO,audio[None])]:
            bundle=DataBundle(self.definitions[kind]);bundle.set_main_data(value);self.submit_data(ChatData(type=kind,data=bundle))

class HandlerLiveAct(HandlerBase):
    def get_handler_info(self):return HandlerBaseInfo(config_model=Config,load_priority=-999)
    def load(self,engine_config,handler_config=None):
        self.config=handler_config
        info=httpx.get(self.config.api_url+'/health',timeout=5,trust_env=False);info.raise_for_status();info=info.json()
        if not info['ready'] or info['sample_rate']!=24000 or info['fps']!=25:raise ValueError('LiveAct worker contract mismatch')
        if engine_config.handler_configs['RtcClient']['output_video_fps']!=25:raise ValueError('Transport FPS mismatch')
        audio=DataBundleDefinition();audio.add_entry(DataBundleEntry.create_audio_entry('public_liveact_audio',1,24000));audio.lockdown()
        video=DataBundleDefinition();video.add_entry(DataBundleEntry.create_framed_entry('public_liveact_video',[VariableSize(),VariableSize(),VariableSize(),3],0,25));video.lockdown()
        self.definitions={ChatDataType.AVATAR_AUDIO:audio,ChatDataType.AVATAR_VIDEO:video}
    def create_context(self,session_context,handler_config=None):
        return Context(session_context.session_info.session_id,handler_config or self.config,self.definitions)
    def start_context(self,session_context,context):
        context.playback=context.stream_manager.create_lifecycle_streamer(data_type=ChatDataType.CLIENT_PLAYBACK,producer_name='PublicLiveAct',config=ChatStreamConfig(cancelable=False))
        for target in (self._control,self._pace):
            worker=threading.Thread(target=target,args=(context,),daemon=True);context.workers.append(worker);worker.start()
    def get_handler_detail(self,session_context,context):
        return HandlerDetail(inputs={ChatDataType.AVATAR_AUDIO:HandlerDataInfo(type=ChatDataType.AVATAR_AUDIO,input_consume_mode=ChatDataConsumeMode.ONCE)},
            outputs={kind:HandlerDataInfo(type=kind,definition=definition,output_stream_config=ChatStreamConfig(cancelable=False,auto_link_input=False)) for kind,definition in self.definitions.items()},
            signal_filters=[SignalFilterRule(ChatSignalType.STREAM_CANCEL,None,None)])
    def _cancel(self,context,turn):
        turn.stop.set()
        context.retired=(context.retired+[turn.input_id.key])[-64:]
        if context.turn is turn:context.turn=None;context.playback.finish_current()
        # Local playback retires synchronously. Network waits never own the
        # presentation lock; ordered control requests cannot retire a newer turn.
        context.control.put_nowait(('cancel',turn))
    def _control(self,context):
        with httpx.Client(trust_env=False) as client:
            while not context.stop.is_set() or not context.control.empty():
                try:operation,turn=context.control.get(timeout=.1)
                except queue.Empty:continue
                try:
                    if operation=='begin':
                        if turn.stop.is_set():continue
                        response=client.post(context.config.api_url+'/turn',timeout=5);response.raise_for_status()
                        turn.key=response.json()['key']
                        if not isinstance(turn.key,str) or not turn.key:raise ValueError('Missing renderer turn identity')
                        turn.ready.set()
                        if turn.stop.is_set():
                            client.post(context.config.api_url+'/cancel/'+turn.key,timeout=2).raise_for_status()
                    elif turn.key:
                        client.post(context.config.api_url+'/cancel/'+turn.key,timeout=2).raise_for_status()
                except Exception as exc:
                    if operation=='begin':self._failure(context,turn,exc)
                    else:logger.warning('LiveAct cancel transport failed; local epoch filtering remains active')
    @staticmethod
    def _wait_ready(turn):
        while not turn.stop.is_set():
            if turn.ready.wait(.05):return not turn.stop.is_set()
        return False
    def _failure(self,context,turn,exc):
        with context.lock:
            if context.turn is not turn or turn.stop.is_set():return
            self._cancel(context,turn)
            context.emit_signal(ChatSignal(type=ChatSignalType.ERROR,source_type=ChatSignalSourceType.HANDLER,related_stream=turn.input_id,
                signal_data={'component':'public_liveact','error':type(exc).__name__}))
        logger.error('Public LiveAct bridge failed: {}',type(exc).__name__)
    def _upload(self,context,turn):
        offset=0
        try:
            if not self._wait_ready(turn):return
            with httpx.Client(trust_env=False) as client:
                while not turn.stop.is_set():
                    try:pcm,final=turn.uploads.get(timeout=.1)
                    except queue.Empty:continue
                    if turn.stop.is_set():return
                    response=client.post(context.config.api_url+'/audio/'+turn.key,params={'offset':offset,'final':int(final)},content=pcm.astype('<f4',copy=False).tobytes(),timeout=5)
                    response.raise_for_status();ack=response.json();offset=ack['samples']
                    if ack['truncated']:logger.warning('LiveAct reached the explicit 60-second turn cap')
                    if ack['final']:return
        except Exception as exc:self._failure(context,turn,exc)
    def _download(self,context,turn):
        expected_block=0;expected_frame=0
        try:
            if not self._wait_ready(turn):return
            with httpx.Client(trust_env=False) as client:
                while not turn.stop.is_set():
                    response=client.get(context.config.api_url+'/block/'+turn.key,timeout=5)
                    if turn.stop.is_set():return
                    response.raise_for_status()
                    if response.status_code==204:continue
                    if response.headers.get('Content-Type','').startswith('application/json'):
                        if not response.json().get('done'):raise ValueError('Unexpected worker response')
                        item=None
                        while not turn.stop.is_set():
                            try:turn.media.put(item,timeout=.1);return
                            except queue.Full:continue
                    with np.load(io.BytesIO(response.content),allow_pickle=False) as arrays:
                        frames=arrays['video'];audio=arrays['audio'];block=int(arrays['block']);frame_offset=int(arrays['frame_offset'])
                    if block!=expected_block or frame_offset!=expected_frame or len(audio)!=len(frames)*960:raise ValueError('Reordered or unsynchronised worker block')
                    expected_block+=1;expected_frame+=len(frames)
                    for i,frame in enumerate(frames):
                        while not turn.stop.is_set():
                            try:turn.media.put((frame,audio[i*960:(i+1)*960]),timeout=.1);break
                            except queue.Full:continue
        except Exception as exc:self._failure(context,turn,exc)
    def _pace(self,context):
        deadline=time.monotonic();silence=np.zeros(960,np.float32)
        while not context.stop.is_set():
            with context.lock:
                turn=context.turn;frame=context.held;audio=silence
                if turn and not turn.stop.is_set():
                    try:
                        item=turn.media.get_nowait()
                        if item is None:
                            context.playback.finish_current();context.retired=(context.retired+[turn.input_id.key])[-64:];context.turn=None
                        else:frame,audio=item;context.held=frame
                    except queue.Empty:pass
                # Emission and cancellation share this lock. A retired worker cannot
                # enqueue another turn's frame, but downstream/browser buffers still
                # need measurement; this is not a claim of zero stale playback.
                context.emit_media(frame,audio)
            deadline+=1/25
            context.stop.wait(max(0,deadline-time.monotonic()))
            if time.monotonic()-deadline>1/25:deadline=time.monotonic()
    def handle(self,context,inputs,output_definitions):
        if inputs.type!=ChatDataType.AVATAR_AUDIO:return
        if inputs.stream_id is None:raise ValueError('Explicit TTS stream required')
        with context.lock:
            if inputs.stream_id.key in context.retired:return
            turn=context.turn
            if turn is None or turn.input_id.key!=inputs.stream_id.key:
                if turn:self._cancel(context,turn)
                context.workers=[t for t in context.workers if t.is_alive()]
                if len(context.workers)>6:raise RuntimeError('Previous renderer workers did not exit')
                playback=context.playback.open_stream(sources=[inputs.stream_id],name='liveact:'+inputs.stream_id.key)
                turn=Turn(inputs.stream_id,'',playback,queue.Queue(context.config.max_queued_chunks));context.turn=turn
                context.control.put_nowait(('begin',turn))
                for target in (self._upload,self._download):
                    worker=threading.Thread(target=target,args=(context,turn),daemon=True);turn.threads.append(worker);context.workers.append(worker);worker.start()
            pcm=np.empty(0,np.float32)
            if inputs.data is not None:
                if inputs.data.get_main_definition_entry().sample_rate!=24000:raise ValueError('Unexpected TTS sample rate')
                data=inputs.data.get_main_data()
                if data is not None:pcm=np.asarray(data,dtype=np.float32).reshape(-1)
            try:turn.uploads.put_nowait((pcm.copy(),bool(inputs.is_last_data)))
            except queue.Full:
                self._cancel(context,turn);raise RuntimeError('LiveAct input queue overflow')
    def on_signal(self,context,signal):
        if signal.type!=ChatSignalType.STREAM_CANCEL or signal.related_stream is None:return
        with context.lock:
            turn=context.turn
            if turn and (signal.related_stream.key==turn.input_id.key or (turn.playback_id and signal.related_stream.key==turn.playback_id.key)):
                self._cancel(context,turn)
    def destroy_context(self,context):
        context.stop.set()
        with context.lock:
            if context.turn:self._cancel(context,context.turn)
            workers=list(context.workers)
        for worker in workers:
            if worker is not threading.current_thread():worker.join(timeout=2)
