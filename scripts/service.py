#!/usr/bin/env python3
"""Runs only inside the network namespace; exports a single inference socket."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request

from relay import server
from pi_profiles import PROFILES


def main():
    command = json.loads(sys.argv[1])
    expected_context = int(command[command.index('--max-context') + 1])
    alias = command[command.index('--alias') + 1]
    model_file = Path(command[2]).name
    profile = next((key for key,value in PROFILES.items() if value['file']==model_file), None)
    metadata = {'profile':profile, 'model_file':model_file,
                'reasoning_effort':PROFILES[profile]['reasoning_effort'] if profile else 'none'}
    stop = threading.Event()
    process = subprocess.Popen(command)
    bridge = None

    termination_lock = threading.RLock()
    termination_sent = False

    def terminate(*args):
        nonlocal termination_sent
        stop.set()
        with termination_lock:
            if not termination_sent and process.poll() is None:
                termination_sent = True
                process.terminate()

    watcher_done = threading.Event()

    def watch_shutdown():
        while not watcher_done.wait(0.1):
            if Path('/bridge/stop-request').exists():
                terminate()
                return

    watcher = threading.Thread(target=watch_shutdown, daemon=True)
    watcher.start()
    returncode = 0
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)
    try:
        deadline = time.monotonic() + 900
        while not stop.is_set() and process.poll() is None:
            try:
                with urllib.request.urlopen('http://127.0.0.1:8191/health', timeout=5) as response:
                    health = json.load(response)
                if not (health.get('loaded') is True and health.get('loading') is False
                        and health.get('model') == alias and health.get('max_context') == expected_context):
                    raise ValueError('Weights/context not ready')
                break
            except (OSError, ValueError):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Model did not become ready within 900 seconds')
                stop.wait(1)
        else:
            if not stop.is_set():
                returncode = process.returncode or 1
        if not stop.is_set() and process.poll() is None:
            # Socket publication is a one-shot operation; failures must clean up,
            # not retry health and attempt to rebind an already-live socket.
            bridge = server('/bridge/inference.sock', ('127.0.0.1', 8191), metadata)
            Path('/bridge/health.json').write_text(json.dumps(health, indent=2) + '\n')
            print('Ready: private inference.sock', flush=True)
            while process.poll() is None and not stop.wait(0.1):
                pass
            if not stop.is_set():
                returncode = process.returncode

    finally:
        if bridge is not None:
            bridge.shutdown()
            bridge.server_close()
        watcher_done.set()
        terminate()
        try:
            stopped_code = process.wait(timeout=30)
            if returncode == 0 and stopped_code not in (0, -signal.SIGTERM):
                returncode = stopped_code
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            returncode = 124
        Path('/bridge/inference.sock').unlink(missing_ok=True)
        Path('/bridge/health.json').unlink(missing_ok=True)
    return returncode


if __name__ == '__main__':
    raise SystemExit(main())
