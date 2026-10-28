"""Real upstream lifecycle cancellation with a fake remote GPU worker only."""
import os,sys,threading,unittest,queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(os.environ['PUBLIC_OAC_SOURCE'])/'src'))
import numpy as np
from adapters import oac_liveact as adapter
from chat_engine.contexts.session_clock import SessionClock
from chat_engine.core.signal_manager import SignalManager
from chat_engine.core.stream_manager import StreamManager
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal
from chat_engine.data_models.chat_signal_type import ChatSignalType

class LiveActContractTests(unittest.TestCase):
    def setUp(self):
        clock=SessionClock();clock.start();signals=SignalManager(clock);self.manager=StreamManager(signals)
        self.handler=adapter.HandlerLiveAct();self.config=adapter.Config(reference_image='unused.png')
        with patch.object(adapter,'reference_frame',return_value=np.zeros((512,512,3),np.uint8)):
            self.ctx=adapter.Context('test',self.config,{})
        self.ctx.playback=self.manager.create_lifecycle_streamer(ChatDataType.CLIENT_PLAYBACK,'PublicLiveAct')
        self.parent=self.manager.create_lifecycle_streamer(ChatDataType.AVATAR_AUDIO,'tts')
    def test_cancel_old_parent_cannot_close_replacement_playback(self):
        old=self.parent.open_stream();playback=self.ctx.playback.open_stream(sources=[old]);turn=adapter.Turn(old,'old',playback,queue.Queue(8));self.ctx.turn=turn
        with patch.object(adapter.httpx,'post') as post:
            post.return_value.raise_for_status.return_value=None
            self.handler.on_signal(self.ctx,ChatSignal(type=ChatSignalType.STREAM_CANCEL,related_stream=playback))
        self.assertTrue(turn.stop.is_set());self.assertIsNone(self.ctx.turn)
        fresh=self.parent.open_stream();new_playback=self.ctx.playback.open_stream(sources=[fresh]);replacement=adapter.Turn(fresh,'new',new_playback,queue.Queue(8));self.ctx.turn=replacement
        self.handler.on_signal(self.ctx,ChatSignal(type=ChatSignalType.STREAM_CANCEL,related_stream=old))
        self.assertIs(self.ctx.turn,replacement);self.assertFalse(replacement.stop.is_set());self.assertEqual(self.ctx.playback.current_stream.identity.key,new_playback.key)
    def test_input_consumed_once_and_continuous_outputs_not_auto_cancelled(self):
        from chat_engine.common.handler_base import ChatDataConsumeMode
        from chat_engine.data_models.runtime_data.data_bundle import DataBundleDefinition,DataBundleEntry,VariableSize
        a=DataBundleDefinition();a.add_entry(DataBundleEntry.create_audio_entry('audio',1,24000));v=DataBundleDefinition();v.add_entry(DataBundleEntry.create_framed_entry('video',[VariableSize(),VariableSize(),VariableSize(),3],0,25))
        self.handler.definitions={ChatDataType.AVATAR_AUDIO:a,ChatDataType.AVATAR_VIDEO:v}
        detail=self.handler.get_handler_detail(None,self.ctx);detail.validate()
        self.assertEqual(detail.inputs[ChatDataType.AVATAR_AUDIO].input_consume_mode,ChatDataConsumeMode.ONCE)
        self.assertFalse(detail.outputs[ChatDataType.AVATAR_VIDEO].output_stream_config.auto_link_input)
    def test_slow_control_request_does_not_block_frames_or_local_cancel(self):
        entered=threading.Event();release=threading.Event();painted=threading.Event()
        parent=self.parent.open_stream();playback=self.ctx.playback.open_stream(sources=[parent])
        turn=adapter.Turn(parent,'',playback,queue.Queue(8));self.ctx.turn=turn
        self.ctx.emit_media=lambda frame,audio:painted.set()
        def post(url,**kwargs):
            if url.endswith('/turn'):
                entered.set();self.assertTrue(release.wait(2))
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'key':'remote-key'})
        with patch.object(adapter.httpx,'Client') as factory:
            factory.return_value.__enter__.return_value.post.side_effect=post
            control=threading.Thread(target=self.handler._control,args=(self.ctx,))
            pace=threading.Thread(target=self.handler._pace,args=(self.ctx,))
            self.ctx.control.put(('begin',turn));control.start()
            try:
                self.assertTrue(entered.wait(1));pace.start()
                self.assertTrue(painted.wait(1),'Waiting for HTTP must not hold the presentation lock')
                self.handler.on_signal(self.ctx,ChatSignal(type=ChatSignalType.STREAM_CANCEL,related_stream=parent))
                self.assertTrue(turn.stop.is_set());self.assertIsNone(self.ctx.turn)
                self.assertFalse(release.is_set(),'Local cancellation must finish before the remote response')
            finally:
                release.set();self.ctx.stop.set();control.join(3)
                if pace.ident:pace.join(2)
            self.assertFalse(control.is_alive());self.assertFalse(pace.is_alive())
if __name__=='__main__':unittest.main()
