#!/usr/bin/env python3
"""Foreground WSL2 GPU sandbox. No network except an explicit inference socket."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess

from download import ROOT, STATE, digest
from pi_profiles import PROFILES, stamp_matches

NAMES = {**{key:value['file'] for key,value in PROFILES.items()},
         'gsq': 'Inkling-2-Mini-GSQ-RCO-IQ3_S-DFlash2.basalt',
         'mx8': 'Inkling-2-Mini-DFlash2-MX8.basalt'}
RUNTIME = json.loads((ROOT / 'manifests/runtime.json').read_text())
RUNTIME_SOURCE = STATE / RUNTIME['source_directory']

REFERENCE = {**{key:value['reference_sha256'] for key,value in PROFILES.items()},
             'gsq': '1fc2e87ab9fa12446319c1429d9edcda38c541ed0db064ec437b60247e6c680e',
             'mx8': '5c1f52101cd598c1578832f6c17c20a9c72a0a50ede0839b31d971369301907a'}


def command(profile, context=None, expert_cache=None, vram_reserve_mib=None, pool_workers=None):
    context = context if context is not None else 270336
    selected = profile in ('gsq', 'pi', 'pi-preview', 'caveling-step100') and context == 270336
    tuned = profile in ('gsq', 'pi', 'pi-preview', 'caveling-step100') and context == 393216
    if expert_cache is None and tuned:
        expert_cache = 450
    if vram_reserve_mib is None:
        vram_reserve_mib = 768 if selected or tuned else 512
    if pool_workers is None:
        pool_workers = 8 if selected else 10
    args = ['/basalt/bin/basalt', 'serve', '/model/' + NAMES[profile],
            '--alias', 'inkling-2-mini', '--host', '127.0.0.1', '--port', '8191',
            '--max-running', '1', '--conversation-cache-disk-mib', '0', '--max-context', str(context), '--kv', 'fp8', '--spec', '8',
            '--suffix-draft', '0', '--vision', 'off', '--pool-workers', str(pool_workers),
            '--vram-reserve-mib', str(vram_reserve_mib), '--ram-reserve-mib', '4096', '--fit-max-tokens', '--request-lines']
    if expert_cache is not None:
        args += ['--expert-cache', str(expert_cache)]
    return args


def sandbox(cuda):
    args = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--clearenv',
            '--proc', '/proc', '--dev', '/dev', '--dev-bind', '/dev/dxg', '/dev/dxg', '--tmpfs', '/tmp']
    for path in ('/usr', '/bin', '/lib', '/lib64', '/sys'):
        args += ['--ro-bind', path, path]
    args += ['--ro-bind', str(cuda), '/cuda', '--setenv', 'HOME', '/tmp',
             '--setenv', 'PATH', '/venv/bin:/usr/bin:/bin:/usr/lib/wsl/lib',
             '--setenv', 'LD_LIBRARY_PATH', '/cuda/lib64:/cuda/lib:/usr/lib/wsl/lib',
             '--setenv', 'PYTHONUNBUFFERED', '1']
    return args


def supervise(launch, run):
    process = subprocess.Popen(launch)

    stopping = False

    def stop(*args):
        nonlocal stopping
        stopping = True
        # Keep bwrap alive: killing its supervisor bypasses child handlers.
        (run / 'stop-request').touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while process.poll() is None and not stopping:
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
        if stopping:
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                return 124
        return process.returncode
    finally:
        if process.poll() is None:
            stop()
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        (run / 'stop-request').unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', choices=NAMES, default='caveling-step100')
    ap.add_argument('--context', type=int,
                    help='total context cap (default: 270336); GSQ larger window: 393216')
    ap.add_argument('--expert-cache', type=int,
                    help='expert-cache count (1-3072); default: 450 for GSQ at 393216, automatic otherwise')
    ap.add_argument('--vram-reserve-mib', type=int, choices=(512, 768, 1024),
                    help='VRAM reserve in MiB (GSQ at 270336 or 393216: 768; otherwise: 512)')
    ap.add_argument('--pool-workers', type=int,
                    help='CPU worker count from 1 to 2147483647 (GSQ at 270336 defaults to 8, otherwise 10)')
    ap.add_argument('--dry-run', action='store_true', help='print contract without loading files or GPU')
    ap.add_argument('--check-sandbox', action='store_true', help='check namespace visibility without loading the model')
    a = ap.parse_args()
    if a.context is not None and not 1024 <= a.context <= 1048576:
        ap.error('context must be between 1024 and the model limit 1048576')
    if a.expert_cache is not None and not 1 <= a.expert_cache <= 3072:
        ap.error('expert-cache must be between 1 and 3072')
    if a.pool_workers is not None and not 1 <= a.pool_workers <= 2147483647:
        ap.error('pool-workers must be between 1 and 2147483647')
    cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-13.0')).resolve()
    mounts = sandbox(cuda)
    cmd = command(a.profile, a.context, a.expert_cache, a.vram_reserve_mib, a.pool_workers)
    if a.check_sandbox:
        subprocess.run(mounts + ['/usr/bin/python3', '-c',
            "import os,socket; assert not os.path.exists('/home'); assert not os.path.exists('/mnt/c'); "
            "assert socket.if_nameindex()==[(1,'lo')]; assert socket.socket().connect_ex(('1.1.1.1',443))!=0; "
            "assert os.path.exists('/dev/dxg'); print('Private network, hidden homes, GPU device visible: PASS')"], check=True)
        return
    mounts += ['--ro-bind', str(RUNTIME_SOURCE), '/basalt', '--ro-bind', str(STATE / 'venv'), '/venv',
               '--ro-bind', str(ROOT / 'scripts'), '/scripts', '--ro-bind',
               str(STATE / 'models' / NAMES[a.profile]), '/model/' + NAMES[a.profile],
               '--bind', str(STATE / 'run'), '/bridge', '--chdir', '/basalt']
    launch = mounts + ['/usr/bin/python3', '/scripts/service.py', json.dumps(cmd)]
    if a.dry_run:
        print(json.dumps({'profile': a.profile, 'command': cmd, 'sandbox': launch}, indent=2))
        return
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'gpu.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build = json.loads((STATE / 'runtime-build.json').read_text())
        if any(build.get(key) != value for key, value in RUNTIME.items()):
            raise SystemExit('Runtime pin changed; run scripts/build.sh before serving')
        if digest(RUNTIME_SOURCE / 'bin/basalt') != build['binary_sha256']:
            raise SystemExit('Binary changed since build; rebuild before serving')
        expected = REFERENCE[a.profile]
        verification = STATE / 'pack-verification.json'
        if verification.exists():
            matches = [r for r in json.loads(verification.read_text())
                       if stamp_matches(r, a.profile, NAMES[a.profile])]
            if matches:
                expected = matches[0]['sha256']
        if digest(STATE / 'models' / NAMES[a.profile]) != expected:
            raise SystemExit('Pack checksum mismatch; run pack.py verify or download verified release packs')
        run = STATE / 'run'
        run.mkdir(mode=0o700, exist_ok=True)
        run.chmod(0o700)
        (run / 'stop-request').unlink(missing_ok=True)
        (run / 'inference.sock').unlink(missing_ok=True)
        (run / 'health.json').unlink(missing_ok=True)
        (run / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
        print(f'Private API: curl --unix-socket {run}/inference.sock http://localhost/health', flush=True)
        try:
            raise SystemExit(supervise(launch, run))
        finally:
            (run / 'inference.sock').unlink(missing_ok=True)
            (run / 'health.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
