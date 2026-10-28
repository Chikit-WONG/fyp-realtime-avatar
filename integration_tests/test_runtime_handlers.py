"""Register all configured handlers; only the small VAD runs on CPU."""
import hashlib,json,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

@unittest.skipUnless(os.environ.get('PUBLIC_RENDERER') in ('flashhead','musetalk','liveact'),
                     'Requires explicitly selected, prepared renderer Conda environment')
class RuntimeHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from chat_engine.core.handler_manager import HandlerManager
        from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel
        from tools.compose_configs import compose
        cls.source=Path(os.environ['PUBLIC_OAC_SOURCE']);cls.project=Path(__file__).resolve().parents[1]
        cls.root=Path(os.environ['PUBLIC_RUNTIME_ROOT'])
        cls.renderer=os.environ['PUBLIC_RENDERER']
        raw=compose(cls.source,cls.project,cls.root/'models',cls.renderer)['default']['chat_engine']
        cls.config=ChatEngineConfigModel.model_validate(raw)
        class EmptyEngine:pass
        cls.engine=EmptyEngine();cls.manager=HandlerManager(cls.engine)
        # initialize imports/registers interfaces; it does not call load_handlers.
        cls.manager.initialize(cls.config)

    def test_actual_config_registers_every_handler(self):
        expected={k for k,v in self.config.handler_configs.items() if v.get('enabled',True)}
        self.assertEqual(set(self.manager.handler_registries),expected)
        handlers=self.manager.handler_registries
        self.assertEqual(type(handlers['SileroVad'].handler).__name__,'DuplexVADHandler')
        self.assertEqual(type(handlers['CosyVoice'].handler).__name__,'HandlerTTS')
        self.assertTrue(handlers['LLMOpenAICompatible'].handler_config.enable_video_input)
        self.assertTrue(handlers['LLMOpenAICompatible'].handler_config.api_url.startswith('http://127.0.0.1:'))
        self.assertTrue(handlers['SemanticTurnDetector'].handler_config.duplex_mode)
        import torch
        self.assertFalse(torch.cuda.is_initialized())

    def test_bundled_vad_matches_lock_and_runs_on_cpu(self):
        row=json.loads((self.project/'provenance/bundled-models.lock.json').read_text())['files'][0]
        path=self.source/row['source_relative_path']
        self.assertEqual(path.stat().st_size,row['size'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row['sha256'])
        registry=self.manager.handler_registries['SileroVad'];handler=registry.handler
        handler.load(self.config,registry.handler_config)
        self.assertEqual(handler.model.get_providers(),['CPUExecutionProvider'])
        context=SimpleNamespace(model_state=np.zeros((2,1,128),dtype=np.float32))
        probability=float(handler._inference(context,np.zeros(512,dtype=np.float32)))
        self.assertTrue(np.isfinite(probability));self.assertTrue(0<=probability<=1)
        self.assertEqual(context.model_state.shape,(2,1,128))

if __name__=='__main__':unittest.main()
