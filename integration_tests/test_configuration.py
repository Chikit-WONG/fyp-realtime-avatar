"""Check shared speech controls and native sampling before spending GPU time."""
import os,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.compose_configs import compose

class ConfigTests(unittest.TestCase):
    def test_shared_speech_and_native_rate(self):
        source=Path(os.environ['PUBLIC_OAC_SOURCE']);project=Path('/tmp/public-avatar-cpu-fixture');models=project/'models'
        configs={name:compose(source,project,models,name)['default'] for name in ['flashhead','musetalk']}
        a=configs['flashhead']['chat_engine']['handler_configs'];b=configs['musetalk']['chat_engine']['handler_configs']
        for key in ['SileroVad','SenseVoice','SmartTurnEOU','SemanticTurnDetector','CosyVoice','LLMOpenAICompatible','RtcClient']:
            self.assertEqual(a[key],b[key],key)
        self.assertEqual({k:v for k,v in a.items() if k!='FlashHead'},
                         {k:v for k,v in b.items() if k!='AvatarMusetalk'})
        self.assertEqual(configs['flashhead']['history'],configs['musetalk']['history'])
        for handlers,name in [(a,'FlashHead'),(b,'AvatarMusetalk')]:
            self.assertEqual(handlers['CosyVoice']['output_sample_rate'],handlers[name]['output_audio_sample_rate'])
            self.assertEqual(handlers['CosyVoice']['output_sample_rate'],24000)
            self.assertNotIn('output_audio_sample_rate',handlers['RtcClient'])
            self.assertEqual(handlers[name]['output_audio_sample_rate']%handlers[name]['fps'],0)
            self.assertTrue(handlers['LLMOpenAICompatible']['enable_video_input'])
            self.assertTrue(handlers['LLMOpenAICompatible']['api_url'].startswith('http://127.0.0.1:'))
    def test_liveact_is_not_silently_replaced_by_another_renderer(self):
        source=Path(os.environ['PUBLIC_OAC_SOURCE']);project=Path('/tmp/public-avatar-cpu-fixture');models=project/'models'
        actual=compose(source,project,models,'liveact')['default']['chat_engine']['handler_configs']
        reference=compose(source,project,models,'flashhead')['default']['chat_engine']['handler_configs']
        self.assertIn('LiveAct',actual);self.assertNotIn('FlashHead',actual);self.assertNotIn('AvatarMusetalk',actual)
        self.assertEqual(actual['LiveAct']['module'],'oac_liveact')
        self.assertEqual({k:v for k,v in actual.items() if k!='LiveAct'},{k:v for k,v in reference.items() if k!='FlashHead'})

if __name__=='__main__':unittest.main()
