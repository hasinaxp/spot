#!/usr/bin/env python3
"""Put the models together from the pieces in artifact_dumps/.

python3 setup.py            build artifacts/ (skips files that are already right)
python3 setup.py --force    also replace files in artifacts/ that differ from the dumps
python3 setup.py --check    only report
python3 setup.py --pack     the other way round: cut artifacts/ into new dumps, after training a new model

Standard library only. Every piece and every finished file is checked against its SHA-256."""
import argparse
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ART, DUMPS = os.path.join(ROOT, 'artifacts'), os.path.join(ROOT, 'artifact_dumps')
MANIFEST = os.path.join(DUMPS, 'manifest.json')
FILES = [
    'tts/voice.pt',
    'tts/lexicon.json',
    'ocr/find.onnx',
    'ocr/read.onnx',
    'ocr/read2.onnx',
    'ocr/tag.onnx',
]
CHUNK = 40 * 1024 * 1024  # GitHub warns above 50 MB and refuses files above 100 MB


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def pack():
    missing = [f for f in FILES if not os.path.exists(os.path.join(ART, f))]
    if missing:
        sys.exit('cannot pack, missing from artifacts/: ' + ', '.join(missing))
    os.makedirs(DUMPS, exist_ok=True)
    entries = []
    new = set()
    for name in FILES:
        src = os.path.join(ART, name)
        with open(src, 'rb') as f:
            data = f.read()
        zipped = name.endswith('.json')  # model weights do not compress, text does
        if zipped:
            data = gzip.compress(data, 9, mtime=0)
        parts = []
        for i in range(0, len(data), CHUNK):
            part = '%s.part%02d' % (name.replace('/', '_'), i // CHUNK)
            b = data[i : i + CHUNK]
            tmp = os.path.join(DUMPS, part + '.tmp')
            with open(tmp, 'wb') as f:
                f.write(b)
            os.replace(tmp, os.path.join(DUMPS, part))
            new.add(part)
            parts.append(dict(name=part, sha256=hashlib.sha256(b).hexdigest()))
        entries.append(
            dict(path=name, size=os.path.getsize(src), sha256=sha(src), gzip=zipped, parts=parts)
        )
        print('packed  %-18s %d piece(s), %.1f MB' % (name, len(parts), len(data) / 1e6))
    with open(MANIFEST, 'w') as f:
        json.dump(dict(files=entries), f, indent=2)
        f.write('\n')
    for f in os.listdir(DUMPS):  # pieces of an older, longer file
        if '.part' in f and f not in new:
            os.remove(os.path.join(DUMPS, f))


def build(e):
    out = os.path.join(ART, e['path'])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    blob = []
    for p in e['parts']:
        f = os.path.join(DUMPS, p['name'])
        if not os.path.exists(f):
            raise ValueError('missing piece ' + p['name'])
        with open(f, 'rb') as h:
            b = h.read()
        if hashlib.sha256(b).hexdigest() != p['sha256']:
            raise ValueError('damaged piece ' + p['name'])
        blob.append(b)
    data = b''.join(blob)
    data = gzip.decompress(data) if e['gzip'] else data
    if hashlib.sha256(data).hexdigest() != e['sha256']:
        raise ValueError('the finished file does not match its checksum')
    with open(out + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(out + '.tmp', out)


def assemble(force=False, check=False):
    if not os.path.exists(MANIFEST):
        sys.exit('artifact_dumps/manifest.json is missing')
    with open(MANIFEST) as f:
        files = json.load(f)['files']
    problems = 0
    for e in files:
        out = os.path.join(ART, e['path'])
        state = (
            'missing' if not os.path.exists(out) else 'ok' if sha(out) == e['sha256'] else 'differs'
        )
        if state != 'ok' and not check:
            if state == 'differs' and not force:
                state = 'differs from the dumps, kept (--force replaces it, --pack saves it)'
            else:
                try:
                    build(e)
                    state = 'built'
                except ValueError as x:
                    state = 'FAILED: %s' % x
        problems += state not in ('ok', 'built')
        print('%-18s %s' % (e['path'], state))
    return problems


if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = p.add_mutually_exclusive_group()
    for f in ('--force', '--check', '--pack'):
        g.add_argument(f, action='store_true')
    a = p.parse_args()
    if a.pack:
        pack()
    else:
        sys.exit(1 if assemble(a.force, a.check) else 0)
