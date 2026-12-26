"""Parquet corpora + voice recordings -> data/<name>.{wav,jsonl}; one worker per shard,
resumable.
"""

import sys
import os
import io
import json
import glob
import numpy as np
import torch
import soundfile as sf
import torchaudio
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from .. import frontend as F
from ..audio import SR

OUT = 'data'


def norm(x):
    x = x - x.mean()
    n = len(x) // 480
    e = np.sqrt((x[: n * 480].reshape(n, 480) ** 2).mean(1) + 1e-12)
    act = np.where(e > max(e.max() * 10 ** (-40 / 20), 1e-4))[0]
    if len(act) < 10:
        return None
    a, b = max(0, act[0] * 480 - 1920), min(len(x), (act[-1] + 1) * 480 + 2880)
    x = x[a:b]
    rms = np.sqrt((e[act] ** 2).mean())
    x = x * (0.08 / rms)
    p = abs(x).max()
    return x * min(1, 0.97 / p)


class Writer:
    def __init__(s, name):
        s.name = name
        s.f = open(f'{OUT}/{name}.wav16.tmp', 'wb')
        s.rows = []
        s.off = 0

    def add(s, x, text, spk):
        toks = F.tokenize(text)
        if not toks or x is None:
            return
        s.f.write((x * 32767).astype('<i2').tobytes())
        s.rows.append(dict(spk=spk, off=s.off, n=len(x), text=text, toks=toks))
        s.off += len(x)

    def close(s):
        s.f.close()
        F.warm([tuple(t) for r in s.rows for t in r['toks'] if t[1] != F.PU])
        with open(f'{OUT}/{s.name}.tmp', 'w') as g:
            for r in s.rows:
                ids, langs, ph = F.encode('', r.pop('toks'))
                fr = r['n'] / 256
                if len(ids) + 4 < fr and 2.5 < fr / len(ids) < 25:
                    g.write(
                        json.dumps(dict(r, ids=ids, langs=langs, ph=ph), ensure_ascii=False) + '\n'
                    )
        os.rename(f'{OUT}/{s.name}.wav16.tmp', f'{OUT}/{s.name}.wav16')
        os.rename(f'{OUT}/{s.name}.tmp', f'{OUT}/{s.name}.jsonl')


def rs(x, sr):
    return (
        torchaudio.functional.resample(torch.from_numpy(x).float(), sr, SR).numpy()
        if sr != SR
        else x
    )


def shard(path):
    torch.set_num_threads(1)
    corp = path.split('/')[1]
    name = corp + '_' + os.path.basename(path)[:-8]
    if os.path.exists(f'{OUT}/{name}.jsonl'):
        return name, -1
    W = Writer(name)
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    tc = next(c for c in ('text_normalized', 'text') if c in cols)
    sc = next((c for c in ('speaker_id', 'gender') if c in cols))
    for b in pf.iter_batches(64, columns=['audio', tc, sc]):
        for r in b.to_pylist():
            x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
            if x.ndim > 1:
                x = x.mean(1)
            if not 1 < len(x) / sr < 17:
                continue
            W.add(norm(rs(x, sr)), r[tc], f'{corp}_{r[sc]}')
    W.close()
    return name, len(W.rows)


def voice_file(job):
    """Cut a recording at real silences, transcribe every clip on its own, drop clips with
    stutters the text does not show.
    """
    n, f = job
    from . import disfluency as D
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    M = WhisperModel('large-v3', device='cuda', compute_type='int8_float16')
    W = Writer(f'voice_{n}')
    tot = bad = 0
    st = []
    if 1:
        x = decode_audio(f, sampling_rate=SR)
        lang = M.detect_language(decode_audio(f)[: 16000 * 90], language_detection_segments=3)[0]
        e = 10 * np.log10(np.convolve(x**2, np.ones(480) / 480, 'same')[::240] + 1e-10)
        q = np.r_[False, e < np.percentile(e, 90) - 24, False]
        S = np.flatnonzero(q[1:] != q[:-1]).reshape(-1, 2) / 100
        S = S[S[:, 1] - S[:, 0] >= 0.12]  # silences (start, end) in s
        S = np.r_[[[-1, 0]], S, [[len(x) / SR, len(x) / SR + 1]]]
        i = 0
        clips = []
        while i < len(S) - 1:
            best = None  # end at a long pause, aiming for 2.5-9 s
            for j in range(i + 1, len(S)):
                d = S[j, 0] - S[i, 1]
                if d > 10 and best:
                    break
                sc = min(S[j, 1] - S[j, 0], 0.6) - 0.15 * max(0, 2.5 - d) - 0.04 * max(0, d - 6)
                if d > 0.4 and (best is None or sc > best[0]):
                    best = (sc, j)
                if S[j, 1] - S[j, 0] > 0.7 and d > 1.2:
                    break
            if not best:
                break
            j = best[1]
            clips.append((i, j))
            i = j
        for i, j in clips:
            a, b = S[i, 1], S[j, 0]
            if not 0.8 < b - a < 14:
                continue
            parts, last = [], max(0, a - 0.08)
            for k in range(i + 1, j):  # shorten long inner pauses to 0.25 s
                if S[k, 1] - S[k, 0] > 0.25:
                    parts.append(x[int(last * SR) : int((S[k, 0] + 0.125) * SR)])
                    last = S[k, 1] - 0.125
            y = np.concatenate(parts + [x[int(last * SR) : int((b + 0.1) * SR)]])
            g = list(
                M.transcribe(
                    torchaudio.functional.resample(torch.from_numpy(y), SR, 16000).numpy(),
                    language=lang,
                    beam_size=5,
                    condition_on_previous_text=False,
                )[0]
            )
            t = ' '.join(z.text.strip() for z in g).strip()
            if (
                not t
                or min(z.avg_logprob for z in g) < -0.7
                or max(z.compression_ratio for z in g) > 2.2
            ):
                bad += 1
                continue
            if lang == 'en':
                rep = D.self_repeats(t) + D.stutters(t, D.heard(y))
            else:
                # no literal recogniser for Hindi: a repeat-prompted Whisper loops
                rep = D.self_repeats(t)
            if rep:
                st.append((rep, t[:60], round(len(y) / SR, 1)))
                continue
            if S[j, 1] - S[j, 0] < 0.45 and t[-1] in '.।':
                t = t[:-1] + ','  # short pause: mid-sentence, not an ending
            W.add(norm(y), t, 'me')
            tot += len(y) / SR
    W.close()
    return (
        f"{f} {lang}: kept {len(W.rows)} of {len(clips)}, {tot/60:.1f} min; unclear "
        f"{bad}, stutter {len(st)} ({sum(q[2] for q in st)/60:.1f} min) {st[:4]}"
    )


def voice():
    import multiprocessing as mp

    fs = sorted(glob.glob('raw/*'), key=os.path.getsize, reverse=True)
    for o in glob.glob(OUT + '/voice*'):
        os.remove(o)
    with ProcessPoolExecutor(
        int(os.environ.get('VOICE_WORKERS', 3)), mp_context=mp.get_context('spawn')
    ) as ex:
        for r in ex.map(voice_file, enumerate(fs)):
            print(r, flush=True)


def pauses():
    """Hesitations inside a clip that no punctuation explains teach the model to pause at
    random: squeeze them to 90 ms.
    """
    import re

    for j in sorted(glob.glob(OUT + '/voice_*.jsonl')):
        rows = [json.loads(l) for l in open(j)]
        w = np.fromfile(j[:-6] + '.wav16', '<i2')
        out, off, fixed, cut = [], 0, 0, 0
        for r in rows:
            x = w[r['off'] : r['off'] + r['n']]
            f = x.astype('f4') / 32768
            e = 10 * np.log10(np.convolve(f**2, np.ones(480) / 480, 'same')[::240] + 1e-10)
            q = np.r_[False, e < np.percentile(e, 90) - 24, False]
            S = np.flatnonzero(q[1:] != q[:-1]).reshape(-1, 2) * 240
            S = [
                (a, b)
                for a, b in S
                if b - a > 0.14 * SR and a > 0.15 * SR and b < len(x) - 0.2 * SR
            ]
            S.sort(key=lambda s: s[0] - s[1])
            # longest k pauses belong to the k punctuation marks
            k = len(re.findall(r'[,.?!;:।…]', r['text'].strip()[:-1]))
            drop = sorted(S[k:])
            parts, last = [], 0
            for a, b in drop:
                parts.append(x[last : a + int(0.045 * SR)])
                last = b - int(0.045 * SR)
                cut += last - a
            y = np.concatenate(parts + [x[last:]])
            fixed += bool(drop)
            if len(r['ids']) + 4 < len(y) / 256:
                out.append(y)
                r.update(off=off, n=len(y))
                off += len(y)
            else:
                r['n'] = 0
        np.concatenate(out).tofile(j[:-6] + '.wav16.t')
        open(j + '.t', 'w').write(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows if r['n'])
        )
        os.replace(j[:-6] + '.wav16.t', j[:-6] + '.wav16')
        os.replace(j + '.t', j)
        print(
            j,
            'clips',
            len(out),
            'with hidden pauses',
            fixed,
            'removed %.0fs' % (cut / SR),
            flush=True,
        )


def long():
    """Join neighbouring clips of a recording into 8-14 s passages, so the voice also learns
    long-form flow.
    """
    tot = 0
    for j in sorted(glob.glob(OUT + '/voice_[0-9].jsonl')):
        rows = [json.loads(l) for l in open(j)]
        w = np.fromfile(j[:-6] + '.wav16', '<i2')
        name = os.path.basename(j)[:-6].replace('voice_', 'voicelong_')
        W = Writer(name)
        for shift in (0, 1):  # two different groupings
            cur, txt = [], ''
            for r in rows[shift:]:
                x = w[r['off'] : r['off'] + r['n']].astype('f4') / 32768
                n = sum(map(len, cur))
                if cur and (n + len(x) > 14 * SR or n > 8 * SR):
                    if n > 6 * SR:
                        W.add(np.concatenate(cur), txt, 'me')
                        tot += n
                    cur, txt = [], ''
                if cur:
                    txt = txt if txt[-1] in '.,?!।' else txt + ','
                cur.append(x)
                txt = (txt + ' ' + r['text']).strip()
            if sum(map(len, cur)) > 6 * SR:
                W.add(np.concatenate(cur), txt, 'me')
        W.close()
    print('long passages %.1f min' % (tot / SR / 60))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'voice':
        voice()
    elif sys.argv[1] == 'voice1':
        print(voice_file((sys.argv[2], sys.argv[3])))
    elif sys.argv[1] == 'pauses':
        pauses()
    elif sys.argv[1] == 'long':
        long()
    else:
        fs = sorted(sum((glob.glob(p, recursive=True) for p in sys.argv[1:]), []))
        with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 14))) as ex:
            for r in ex.map(shard, fs):
                print(*r, flush=True)
