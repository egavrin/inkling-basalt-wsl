"""Pinned native BF16 attention ranges; no remote model code is executed."""
import json
import time
import urllib.request
from download import ROOT, STATE, digest

MANIFEST = json.loads((ROOT / 'manifests/caveling-step100-equivalence.json').read_text())
CACHE = STATE / 'inputs/caveling-ad83648'


def download(dry_run=False):
    m = MANIFEST
    url = f"https://huggingface.co/{m['source_repo']}/resolve/{m['source_revision']}/{m['source_file']}"
    for t in m['tensors']:
        a, b = t['source_data_offsets']
        start, end = m['data_offset'] + a, m['data_offset'] + b
        out = CACHE / (t['source'] + '.bf16')
        if dry_run:
            print(json.dumps({'url': url, 'range': [start, end-1], 'bytes': b-a,
                              'sha256': t['source_bf16_sha256'], 'local': 'caveling-ad83648/'+out.name}))
            continue
        CACHE.mkdir(parents=True, exist_ok=True)
        if out.exists():
            if out.stat().st_size != b-a or digest(out) != t['source_bf16_sha256']:
                raise ValueError(f'Corrupt range; inspect/remove explicitly: {out}')
            continue
        partial = out.with_suffix('.bf16.partial')
        for attempt in range(5):
            have = partial.stat().st_size if partial.exists() else 0
            if have > b-a:
                raise ValueError(f'Oversized partial: {partial}')
            if have == b-a:
                break
            request = urllib.request.Request(url + f'?range={start+have}-{end-1}', headers={'Range': f'bytes={start+have}-{end-1}'})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    expected = f'bytes {start+have}-{end-1}/{m["source_file_bytes"]}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Server did not honor exact pinned byte range')
                    with partial.open('ab') as f:
                        remaining = b-a-have
                        while remaining:
                            block = response.read(min(1 << 20, remaining))
                            if not block:
                                raise OSError('Short range response')
                            f.write(block)
                            remaining -= len(block)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2)
        if partial.stat().st_size != b-a or digest(partial) != t['source_bf16_sha256']:
            raise ValueError(f'Range checksum mismatch; inspect/remove explicitly: {partial}')
        partial.replace(out)
        print('Verified range:', out.name, flush=True)
