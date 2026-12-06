#!/usr/bin/env python3
"""CPU-only Caveling attention + step100 LoRA, quantized once against pinned hashes."""
import importlib.util
import json
from pathlib import Path
from caveling_ranges import MANIFEST, CACHE

# Reuse the pinned converter, streaming writer and adapter readers.
spec = importlib.util.spec_from_file_location('pi_pack', Path(__file__).with_name('pi-pack.py'))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
np = s.np
PROFILE = 'caveling-step100'
WORK = s.STATE / s.PROFILES[PROFILE]['work']
OUT = s.STATE / 'models' / s.PROFILES[PROFILE]['file']


def verify(candidate):
    s.verify_stock(s.BASE, 'gsq')
    base, out = s.ModelFile(str(s.BASE)), s.ModelFile(str(candidate))
    assert base.names() == out.names()
    assert base.read('meta') == out.read('meta')
    meta = json.loads(base.read('meta'))
    targets = {t['tensor']: t for t in MANIFEST['tensors']}
    assert len(targets) == 168
    for name, (off, size, checksum) in out.sections.items():
        assert s.sha(s.chunks(candidate, off, size)) == checksum.hex(), name
        if name != 'gguf':
            assert out.sections[name][1:] == base.sections[name][1:], name
    unchanged = dflash = 0
    for name, t in meta['tensors'].items():
        actual = s.sha(s.chunks(candidate, out.section('gguf')[0]+t['offset'], t['bytes']))
        if name in targets:
            expected = targets[name]['gsq-caveling-step100_sha256']
        else:
            expected = s.sha(s.chunks(s.BASE, base.section('gguf')[0]+t['offset'], t['bytes']))
            unchanged += 1
            dflash += name.startswith('dflash2.')
        assert actual == expected, name
    assert unchanged == 569 and dflash == 81
    return {'pass': True, 'profile': PROFILE, 'file': OUT.name,
            'sha256': s.digest(candidate), 'bytes': candidate.stat().st_size,
            'replaced_tensors': 168, 'unchanged_tensors': unchanged,
            'unchanged_dflash2_tensors': dflash, 'metadata_byte_identical': True}


def build():
    if OUT.exists():
        return verify(OUT)
    s.verify_stock(s.BASE, 'gsq')
    adapter = s.STATE / 'inputs/pi-step100/adapter_model.safetensors'
    assert s.digest(adapter) == MANIFEST['adapter_sha256']
    cfg = json.loads((s.ROOT / 'manifests/pi-adapter-config.json').read_text())
    assert cfg['r'] == 32 and cfg['lora_alpha'] == 64 and cfg['bias'] == 'none'
    ah, ao = s.st_header(adapter)
    base = s.ModelFile(str(s.BASE))
    meta = json.loads(base.read('meta'))
    gg = base.section('gguf')[0]
    replacements = []
    consumed = set()
    for record in MANIFEST['tensors']:
        name = record['tensor']
        t = meta['tensors'][name]
        shape = record['source_shape']
        source = CACHE / (record['source']+'.bf16')
        assert s.digest(source) == record['source_bf16_sha256'], name
        assert t['type'] == 'Q8_0' and shape == list(reversed(t['shape']))
        x = s._bf16_to_f32(np.frombuffer(source.read_bytes(), dtype='<u2')).reshape(shape)
        assert np.isfinite(x).all()
        if record['overlap']:
            layer, projection = name.split('.')[1], name.split('.')[2][5:]
            projection = 'o' if projection == 'output' else projection
            ak = f'base_model.model.model.language_model.layers.{layer}.self_attn.{projection}_proj.linear.lora_A.weight'
            bk = ak.replace('.lora_A.', '.lora_B.')
            a, b = s.array(adapter, ah, ao, ak), s.array(adapter, ah, ao, bk)
            consumed.update((ak, bk))
            assert a.shape == (32, shape[1]) and b.shape == (shape[0], 32)
            pieces = []
            for start in range(0, shape[0], 128):
                y = x[start:start+128] + (b[start:start+128] @ a)*np.float32(2)
                assert np.isfinite(y).all()
                pieces.append(s.q8_0(y))
            result = b''.join(pieces)
        else:
            result = s.q8_0(x)
        assert len(result) == t['bytes'] and s.sha([result]) == record['gsq-caveling-step100_sha256'], name
        dest = WORK / (name+'.q8')
        dest.write_bytes(result)
        replacements.append((t['offset'], t['bytes'], dest))
        print('Verified quantization:', name, flush=True)
    assert consumed == set(ah)-{'__metadata__'}
    def merged_chunks():
        pos = 0
        for off, size, path in sorted(replacements):
            assert off >= pos
            yield from s.chunks(s.BASE, gg+pos, off-pos)
            yield from s.chunks(path)
            pos = off+size
        yield from s.chunks(s.BASE, gg+pos, base.section('gguf')[1]-pos)
    partial = OUT.with_suffix('.basalt.partial')
    writer = s.ModelWriter(str(partial))
    s.ACTIVE_WRITER = writer
    for name in base.names():
        off, size = base.section(name)
        writer.add_chunks(name, merged_chunks() if name == 'gguf' else s.chunks(s.BASE, off, size))
    writer.close()
    s.ACTIVE_WRITER = None
    result = verify(partial)
    partial.replace(OUT)
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('build', 'verify'))
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    result = build() if args.action == 'build' else verify(OUT)
    (WORK / 'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    stamp = s.STATE / 'pack-verification.json'
    records = json.loads(stamp.read_text()) if stamp.exists() else []
    records = [r for r in records if r.get('profile') != PROFILE] + [result]
    stamp.write_text(json.dumps(records, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
