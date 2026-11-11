"""Retain ordinary high-port sockets; leave Chromium port restrictions intact.

Source: https://github.com/chromium/chromium/blob/main/net/base/port_util.cc
Known restricted range ends at10080; use20000..60999 for our HTTP/WS endpoints.
"""
import errno
import http.server
import secrets

LOW, HIGH = 20000, 60999

class OwnedHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    allow_reuse_port = False

def browser_port(port):
    return type(port) is int and LOW <= port <= HIGH

def candidate_port():
    return LOW + secrets.randbelow(HIGH - LOW + 1)

def http_server(handler, *, choose=None, factory=None, attempts=64):
    choose = candidate_port if choose is None else choose
    factory = OwnedHTTPServer if factory is None else factory
    last = None
    for _ in range(attempts):
        port = choose()
        if not browser_port(port):
            continue
        try:
            server = factory(("127.0.0.1", port), handler)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES, 10048, 10013):
                raise
            last = exc
            continue
        if server.server_port != port:
            server.server_close()
            raise RuntimeError("HTTP port differs from the owned reservation")
        return server
    raise RuntimeError("No owned browser-compatible HTTP port available") from last
