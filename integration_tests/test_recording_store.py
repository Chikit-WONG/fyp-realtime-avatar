import hashlib,json,tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from benchmark.server import create_app

class RecordingStoreTests(unittest.TestCase):
    def test_missing_and_duplicate_chunks_cannot_silently_corrupt_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixtures=root/'fixtures';fixtures.mkdir();payload=b'fixture';(fixtures/'short.wav').write_bytes(payload)
            config={'renderer':'cpu-calibration','phase':'calibration','run_id':'unit-test','fixture_directory':str(fixtures),'fixtures':[{'id':'short','sha256':hashlib.sha256(payload).hexdigest(),'text':'synthetic test'}]}
            path=root/'config.json';path.write_text(json.dumps(config));client=TestClient(create_app(path,root/'out','http://127.0.0.1:1'))
            public=client.get('/api/config').json();key=client.post('/api/record').json()['id']
            self.assertEqual(client.put(f'/api/record/{key}/1',content=b'B').status_code,200)
            self.assertEqual(client.post(f'/api/record/{key}/finish',json={'run':public,'events':[]}).status_code,409)
            self.assertEqual(client.put(f'/api/record/{key}/0',content=b'A').status_code,200)
            self.assertEqual(client.put(f'/api/record/{key}/0',content=b'A').status_code,200)
            self.assertEqual(client.put(f'/api/record/{key}/0',content=b'wrong').status_code,409)
            result=client.post(f'/api/record/{key}/finish',json={'run':public,'events':[]});self.assertEqual(result.status_code,200)
            self.assertEqual(result.json()['sha256'],hashlib.sha256(b'AB').hexdigest())
            self.assertEqual((root/'out'/key/'recording.webm').read_bytes(),b'AB')
            self.assertEqual(client.put(f'/api/record/{key}/2',content=b'late').status_code,409)
            changed={**public,'renderer':'fake'}
            self.assertEqual(client.post(f'/api/record/{key}/finish',json={'run':changed,'events':[]}).status_code,400)
if __name__=='__main__':unittest.main()
