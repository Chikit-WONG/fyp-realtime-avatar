"""Actual loopback HTTP transport with synthetic PCM; not an avatar benchmark."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import traceback
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.audio_wire import metadata,record,completed,ProtocolError
from adapters.tts_http_client import SpeechRequest,Cancelled,readiness


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def handle(self):
        try:super().handle()
        except (ConnectionResetError,ConnectionAbortedError):pass
    def do_GET(self):
        body=json.dumps({'ready':True,'protocol':1,'sample_rate':22050,'speakers':['中文女']}).encode()
        self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.server.mode=='status':
            self.send_response(503);self.send_header('Content-Length','0');self.end_headers();return
        first=metadata(body['request_id'],22050)+record(b'A',b'\0\0\xff\x7f')
        tail=b'' if self.server.mode=='truncated' else completed(2)
        self.send_response(200);self.send_header('Content-Type','application/x-avatar-pcm')
        self.send_header('Content-Length',str(len(first)+len(tail)));self.end_headers()
        self.wfile.write(first);self.wfile.flush()
        if self.server.mode=='stall':self.server.release.wait(3)
        try:self.wfile.write(tail);self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError):pass


class HTTPTransportTests(unittest.TestCase):
    def setUp(self):
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.mode='normal';self.server.release=threading.Event()
        self.thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':0.01},daemon=True);self.thread.start()
        self.url='http://127.0.0.1:'+str(self.server.server_port)
    def tearDown(self):
        self.server.release.set();self.server.shutdown();self.server.server_close();self.thread.join(2)
    def test_real_readiness_and_audio(self):
        self.assertEqual(readiness(self.url)['sample_rate'],22050)
        self.assertEqual(b''.join(SpeechRequest(self.url,'a').chunks('你好','中文女')),b'\0\0\xff\x7f')
    def test_truncated_http_is_not_success(self):
        self.server.mode='truncated'
        with self.assertRaises(ProtocolError):list(SpeechRequest(self.url,'a').chunks('你好','中文女'))
    def test_non_success_http_status(self):
        self.server.mode='status'
        with self.assertRaises(ProtocolError):list(SpeechRequest(self.url,'a').chunks('你好','中文女'))
    def test_cancellation_unblocks_a_stalled_socket(self):
        self.server.mode='stall';request=SpeechRequest(self.url,'a',timeout=5)
        first=threading.Event();errors=[]
        def consume():
            try:
                for _ in request.chunks('测试','中文女'):first.set()
            except Exception as exc:errors.append(exc)
        worker=threading.Thread(target=consume,daemon=True);worker.start()
        self.assertTrue(first.wait(2));request.cancel();worker.join(1)
        frame=sys._current_frames().get(worker.ident)
        self.assertFalse(worker.is_alive(),''.join(traceback.format_stack(frame)) if frame else '')
        self.assertIsInstance(errors[0],Cancelled)


if __name__=='__main__':unittest.main()
