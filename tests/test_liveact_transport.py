"""Exercise actual localhost PCM/RGB framing, never a simulated latency result."""
import io,threading,unittest
from http.server import ThreadingHTTPServer
import numpy as np
import httpx
from services.liveact_stream import StreamState
from services.liveact_server import make_handler

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.state=StreamState();ready=threading.Event();ready.set()
        self.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(self.state,ready));self.server.daemon_threads=True
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}';self.client=httpx.Client(trust_env=False)
    def tearDown(self):self.client.close();self.server.shutdown();self.server.server_close();self.thread.join(2)
    def test_exact_rgb_pcm_roundtrip_and_retired_poll(self):
        key=self.client.post(self.url+'/turn',timeout=2).json()['key']
        pcm=np.linspace(-.5,.5,1921,dtype='<f4')
        response=self.client.post(self.url+'/audio/'+key,params={'offset':0,'final':1},content=pcm.tobytes(),timeout=2);response.raise_for_status()
        work=self.state.take_work();video=np.arange(work.frames*2*2*3,dtype=np.uint8).reshape(work.frames,2,2,3);self.state.complete(work,video)
        response=self.client.get(self.url+'/block/'+key,timeout=2);response.raise_for_status()
        with np.load(io.BytesIO(response.content),allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['video'],video);np.testing.assert_array_equal(arrays['audio'][:len(pcm)],pcm)
            self.assertEqual(int(arrays['frame_offset']),0)
        self.assertTrue(self.client.get(self.url+'/block/'+key,timeout=2).json()['done'])
        self.client.post(self.url+'/cancel/'+key,timeout=2).raise_for_status()
        self.assertEqual(self.client.get(self.url+'/block/'+key,timeout=2).status_code,410)
    def test_malformed_pcm_does_not_mutate_turn(self):
        key=self.client.post(self.url+'/turn',timeout=2).json()['key']
        response=self.client.post(self.url+'/audio/'+key,params={'offset':0},content=b'x',timeout=2)
        self.assertEqual(response.status_code,400);self.assertEqual(len(self.state.active.audio),0)
if __name__=='__main__':unittest.main()
