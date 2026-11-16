"""Loopback-only, single-use TTS prefetch proxy for the greeting browser probe.

Run independently of the gateway process. The proxy learns the exact request
from a baseline synthesis, then /__probe/arm starts a fresh synthesis of that
request. Only one identical /tts request may consume it; other traffic passes
through. /__probe/state returns timings and sizes, never speech or credentials.
This is a diagnostic service, not a deployment entrypoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18105)
    parser.add_argument('--upstream', default='http://127.0.0.1:8105')
    args = parser.parse_args()
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=1)
    state = {'learned': None, 'key': None, 'future': None, 'metrics': {}, 'last_pcm': b''}

    def key(body):
        return json.dumps(json.loads(body), sort_keys=True, ensure_ascii=False)

    def request(path, body=None, content_type='application/json'):
        started = time.monotonic()
        req = urllib.request.Request(args.upstream + path, data=body)
        if body is not None:
            req.add_header('Content-Type', content_type)
        with urllib.request.urlopen(req, timeout=30) as response:
            chunks = []
            first = None
            while chunk := response.read1(65536):
                first = first or time.monotonic()
                chunks.append(chunk)
            return (b''.join(chunks), response.headers.get('Content-Type', 'application/octet-stream'),
                    {'first_pcm_ms': (first-started)*1000 if first else None,
                     'complete_ms': (time.monotonic()-started)*1000,
                     'bytes': sum(map(len, chunks)), 'started_mono': started})

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type='application/json'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/__probe/pcm':
                with lock:
                    pcm = state['last_pcm']
                self.reply(200, pcm, 'application/octet-stream')
                return
            if self.path == '/__probe/state':
                with lock:
                    output = dict(state['metrics'])
                    output['learned'] = state['learned'] is not None
                    output['armed'] = state['future'] is not None
                self.reply(200, json.dumps(output).encode())
                return
            self.forward()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
            if self.path == '/__probe/clear':
                with lock:
                    if state['future'] is not None and not state['future'].done():
                        self.reply(409, b'{"error":"prefetch still running"}')
                        return
                    state.update(key=None, future=None, metrics={}, last_pcm=b'')
                self.reply(200, b'{}')
                return
            if self.path == '/__probe/arm':
                with lock:
                    if state['learned'] is None or state['future'] is not None:
                        self.reply(409, b'{"error":"baseline required or already armed"}')
                        return
                    payload = state['learned']
                    state['key'] = key(payload)
                    state['metrics'] = {'armed_mono': time.monotonic(), 'hits': 0}
                    state['future'] = pool.submit(request, '/tts', payload)
                self.reply(202, b'{}')
                return
            self.forward(body)

        def forward(self, body=None):
            try:
                future = None
                if self.path == '/tts' and body is not None:
                    with lock:
                        state['learned'] = body
                        if state['future'] is not None and state['key'] == key(body):
                            future = state['future']
                            state['future'] = None
                            state['metrics']['hits'] += 1
                            state['metrics']['consumed_mono'] = time.monotonic()
                if future is not None:
                    result, content_type, metrics = future.result(timeout=30)
                else:
                    result, content_type, metrics = request(
                        self.path, body, self.headers.get('Content-Type', 'application/json'))
                if self.path == '/tts':
                    with lock:
                        state['metrics'].update(metrics)
                        state['last_pcm'] = result
                self.reply(200, result, content_type)
            except urllib.error.HTTPError as exc:
                self.reply(exc.code, exc.read(), exc.headers.get('Content-Type', 'application/json'))
            except Exception as exc:
                self.reply(502, json.dumps({'error': type(exc).__name__}).encode())

    print(f'greeting TTS probe listening on 127.0.0.1:{args.port}', flush=True)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
