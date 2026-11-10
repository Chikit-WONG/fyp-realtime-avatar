import errno
import http.server
import importlib.util
import socket
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).parent
sys.path.insert(0,str(P))
import browser_ports as bp
import network_ports as np

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        body=b"owned";self.send_response(200);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)

class BrowserPorts(unittest.TestCase):
    def test_reject_restricted_and_invalid_candidates(self):
        for p in [0,1,6665,6666,6667,6697,10080,19999,61000,65536,-1,True,"20000",20000.0]:
            self.assertFalse(bp.browser_port(p))
        for p in [20000,49152,60999]:self.assertTrue(bp.browser_port(p))
    def test_bad_candidates_never_bind(self):
        calls=[]
        class Fake:
            server_port=25000
        def factory(addr,handler):calls.append(addr);return Fake()
        choices=iter([6665,10080,25000]);s=bp.http_server(Handler,choose=lambda:next(choices),factory=factory,attempts=3)
        self.assertEqual(calls,[("127.0.0.1",25000)]);self.assertEqual(s.server_port,25000)
    def test_busy_port_keeps_existing_listener(self):
        first=bp.http_server(Handler)
        try:
            choices=iter([first.server_port,bp.candidate_port()]);second=bp.http_server(Handler,choose=lambda:next(choices))
            try:self.assertNotEqual(first.server_port,second.server_port);self.assertGreaterEqual(first.fileno(),0)
            finally:second.server_close()
        finally:first.server_close()
    def test_exhaustion_is_bounded(self):
        calls=[]
        def choose():calls.append(1);return 6665
        with self.assertRaises(RuntimeError):bp.http_server(Handler,choose=choose,attempts=3)
        self.assertEqual(len(calls),3)
    def test_unexpected_failure_propagates(self):
        def factory(*args):raise OSError(errno.EIO,"test")
        with self.assertRaises(OSError):bp.http_server(Handler,choose=lambda:25000,factory=factory)
    def test_wrong_bind_result_is_closed(self):
        class Wrong:
            server_port=6665
            closed=False
            def server_close(self):self.closed=True
        x=Wrong()
        with self.assertRaises(RuntimeError):bp.http_server(Handler,choose=lambda:25000,factory=lambda *args:x)
        self.assertTrue(x.closed)
    def test_real_http_and_parallel_owned_sockets(self):
        servers=[bp.http_server(Handler) for _ in range(4)];threads=[]
        try:
            self.assertEqual(len({s.server_port for s in servers}),4)
            for s in servers:
                t=threading.Thread(target=s.serve_forever,daemon=True);t.start();threads.append(t)
                with urllib.request.urlopen('http://127.0.0.1:%d/'%s.server_port,timeout=3) as r:self.assertEqual(r.read(),b'owned')
        finally:
            for s in servers:s.shutdown();s.server_close()
            for t in threads:t.join(2);self.assertFalse(t.is_alive())
    def test_gateway_reservations_avoid_restricted_range(self):
        a=np.PortLease();b=np.PortLease()
        try:
            self.assertTrue(bp.browser_port(a.ports['engine']));self.assertTrue(bp.browser_port(b.ports['engine']))
            self.assertNotEqual(a.ports['engine'],b.ports['engine'])
            for lease in [a,b]:
                with socket.socket() as s:
                    with self.assertRaises(OSError):s.bind(('0.0.0.0',lease.ports['engine']))
        finally:a.close();b.close()

if __name__=='__main__':unittest.main()
