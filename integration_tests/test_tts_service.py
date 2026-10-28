"""Exercise actual FastAPI routes with synthetic PCM, without model loading."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from services.cosyvoice_server import create_app
from adapters.audio_wire import PCMDecoder,ProtocolError

class Engine:
    sample_rate=22050;speakers=['中文女']
    def stream(self,text,speaker):
        if text=='overlong':yield b'\0\0'*(self.sample_rate*60+1)
        else:yield b'\0\0\xff\x7f'

class ServiceContractTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(create_app(Engine()))
    def tearDown(self):self.client.close()
    def post(self,text='你好',speaker='中文女'):
        return self.client.post('/synthesize',json={'request_id':'cpu-test','text':text,'speaker':speaker})
    def test_native_format_and_explicit_completion(self):
        self.assertEqual(self.client.get('/health').json()['sample_rate'],22050)
        response=self.post();self.assertEqual(response.status_code,200)
        decoder=PCMDecoder('cpu-test',22050);self.assertEqual(b''.join(decoder.feed(response.content)),b'\0\0\xff\x7f');decoder.finish()
    def test_unknown_voice_is_rejected(self):self.assertEqual(self.post(speaker='unknown').status_code,400)
    def test_duration_failure_is_not_successful_eos(self):
        with self.assertRaises(ProtocolError):PCMDecoder('cpu-test',22050).feed(self.post('overlong').content)
    def test_invalid_request_is_rejected(self):
        self.assertEqual(self.client.post('/synthesize',json={'request_id':'../bad','text':'hello','speaker':'中文女'}).status_code,422)

if __name__=='__main__':unittest.main()
