"""A private-node benchmark never accepts requests without its scoped key."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from benchmark.server import create_app

class AccessTests(unittest.TestCase):
    def test_private_routes_require_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixtures=root/'fixtures';fixtures.mkdir();(fixtures/'short.wav').write_bytes(b'fixture')
            config={'run_id':'cpu','renderer':'synthetic','phase':'calibration','fixture_directory':str(fixtures),
                    'fixtures':[{'id':'short','sha256':hashlib.sha256(b'fixture').hexdigest()}]}
            path=root/'config.json';path.write_text(json.dumps(config));key='test-only-scoped-key-'+'a'*32
            client=TestClient(create_app(path,root/'out','http://127.0.0.1:18384',key))
            for route in ['/','/api/config','/web/client.js','/fixtures/short.wav']:
                with self.subTest(route=route):
                    self.assertEqual(client.get(route).status_code,401)
                    self.assertEqual(client.get(route,headers={'Authorization':'Bearer wrong'}).status_code,401)
                    reply=client.get(route,headers={'Authorization':'Bearer '+key})
                    self.assertEqual(reply.status_code,200)
                    self.assertEqual(reply.headers['cache-control'],'no-store')
            self.assertEqual(client.post('/api/record').status_code,401)
            self.assertEqual(client.post('/api/record',headers={'Authorization':'Bearer '+key}).status_code,200)
