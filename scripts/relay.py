#!/usr/bin/env python3
"""Explicit host-loopback to private Unix-socket bridge (no outbound relay)."""
import argparse
import json
import select
import socket
import socketserver
import threading


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        prefix = b''
        metadata = self.server.service_metadata
        if metadata is not None:
            # Inspect only the initial request line; forward every buffered byte
            # unchanged for ordinary API calls, including streamed POST bodies.
            self.request.settimeout(20)
            while b'\r\n' not in prefix and len(prefix) < 8192:
                chunk = self.request.recv(8192)
                if not chunk:
                    return
                prefix += chunk
            self.request.settimeout(None)
            if prefix.split(b'\r\n', 1)[0] in (
                    b'GET /_inkling/service HTTP/1.1', b'GET /_inkling/service HTTP/1.0'):
                body = json.dumps(metadata).encode('utf8')
                self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                    + b'Connection: close\r\nContent-Length: ' + str(len(body)).encode()
                    + b'\r\n\r\n' + body)
                return
        family = socket.AF_UNIX if isinstance(self.server.target, str) else socket.AF_INET
        with socket.socket(family) as target:
            target.connect(self.server.target)
            if prefix:
                target.sendall(prefix)
            while True:
                ready, _, _ = select.select([target, self.request], [], [], 7200)
                if not ready:
                    return
                for source in ready:
                    data = source.recv(65536)
                    destination = self.request if source is target else target
                    if not data:
                        return
                    destination.sendall(data)


def server(address, target, service_metadata=None):
    cls = socketserver.ThreadingUnixStreamServer if isinstance(address, str) else socketserver.ThreadingTCPServer
    cls.allow_reuse_address = True
    cls.daemon_threads = True
    instance = cls(address, Handler)
    instance.target = target
    instance.service_metadata = service_metadata
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    return instance


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--socket', required=True)
    ap.add_argument('--port', type=int, default=8191)
    a = ap.parse_args()
    if not 1024 <= a.port <= 65535:
        ap.error('port must be between 1024 and 65535')
    bridge = server(('127.0.0.1', a.port), a.socket)
    print(f'Loopback bridge: http://127.0.0.1:{a.port} -> {a.socket}', flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.shutdown()
        bridge.server_close()
