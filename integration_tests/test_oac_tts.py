"""Use pinned OAC's real stream manager; substitute only the GPU speech call."""
import os,queue,sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(os.environ['PUBLIC_OAC_SOURCE'])/'src'))
from adapters import oac_tts as adapter
from chat_engine.contexts.session_clock import SessionClock
from chat_engine.core.signal_manager import SignalManager
from chat_engine.core.stream_manager import StreamManager,ChatDataSubmitter
from chat_engine.common.handler_base import HandlerDataInfo
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal
from chat_engine.data_models.chat_signal_type import ChatSignalType
from chat_engine.data_models.chat_stream import ChatStreamIdentity
from chat_engine.data_models.runtime_data.data_bundle import DataBundle,DataBundleDefinition,DataBundleEntry

class FakeSpeech:
    release=threading.Event()
    def __init__(self,*args):self.cancelled=False
    def cancel(self):self.cancelled=True
    def chunks(self,text,speaker):
        yield b'\x01\0\x02\0'
        if text.startswith('旧'):
            self.release.wait(2)
            # Simulate a chunk already in flight when cancellation arrives.
            yield b'\x03\0\x04\0'

class OACContractTests(unittest.TestCase):
    def setUp(self):
        FakeSpeech.release.clear();self.patch=patch.object(adapter,'SpeechRequest',FakeSpeech);self.patch.start()
        self.clock=SessionClock();self.clock.start();self.signals=SignalManager(self.clock);self.manager=StreamManager(self.signals)
        self.handler=adapter.HandlerTTS();self.handler.config=adapter.Config(output_sample_rate=22050);self.ctx=adapter.Context('cpu-test',self.handler.config)
        detail=self.handler.get_handler_detail(None,self.ctx);detail.validate()
        self.queue=queue.Queue();sink=SimpleNamespace(owner='test_sink',sink_queue=self.queue,consume_info=HandlerDataInfo(type=ChatDataType.AVATAR_AUDIO))
        self.streamer=self.manager.create_streamer(detail.outputs[ChatDataType.AVATAR_AUDIO],{ChatDataType.AVATAR_AUDIO:[sink]},'public_local_tts')
        self.ctx.data_submitter=ChatDataSubmitter(False);self.ctx.data_submitter.register_streamer(self.streamer)
        self.ctx.signal_emitter=self.signals.get_emitter('public_local_tts')
        self.input=self.manager.create_lifecycle_streamer(ChatDataType.AVATAR_TEXT,'test_llm')
        self.textdef=DataBundleDefinition();self.textdef.add_entry(DataBundleEntry.create_text_entry('text'))
    def tearDown(self):
        FakeSpeech.release.set();self.handler.destroy_context(self.ctx);self.patch.stop()
    def send(self,identity,text,last=False):
        data=DataBundle(self.textdef);data.set_main_data(text)
        self.handler.handle(self.ctx,ChatData(stream_id=identity,type=ChatDataType.AVATAR_TEXT,data=data,is_last_data=last),{})
    def test_normal_stream_preserves_identity_and_completes(self):
        identity=self.input.open_stream();self.send(identity,'你好。',True)
        first=self.queue.get(timeout=1);last=self.queue.get(timeout=1)
        self.assertEqual(first.stream_id.key,last.stream_id.key);self.assertTrue(last.is_last_data)
        self.assertIsNone(self.streamer.current_stream)
    def test_cancel_drops_late_pcm_and_old_end_without_stopping_new_turn(self):
        old=self.input.open_stream();self.send(old,'旧回答。')
        first=self.queue.get(timeout=1);old_output=first.stream_id
        self.manager.cancel_stream_chain(old_output)
        self.handler.on_signal(self.ctx,ChatSignal(type=ChatSignalType.STREAM_CANCEL,related_stream=old))
        fresh=self.input.open_stream();self.send(fresh,'新回答。',True)
        new_first=self.queue.get(timeout=1);new_last=self.queue.get(timeout=1)
        self.assertNotEqual(new_first.stream_id.key,old_output.key);self.assertTrue(new_last.is_last_data)
        FakeSpeech.release.set()
        for worker in self.ctx.workers:worker.join(timeout=1)
        self.send(old,'迟到的尾段。',True)
        self.handler.on_signal(self.ctx,ChatSignal(type=ChatSignalType.STREAM_CANCEL,related_stream=old_output))
        self.assertTrue(self.queue.empty());self.assertEqual(self.ctx.active.input_id.key,fresh.key)
    def test_uninitialized_stream_identity_is_rejected(self):
        with self.assertRaises(ValueError):self.send(ChatStreamIdentity(ChatDataType.AVATAR_TEXT),'你好。',True)

if __name__=='__main__':unittest.main()
