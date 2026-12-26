"""Pick the best, most consistent voice clips and even out the tone between recordings: data/ ->
data_best/   (needs logs/score.json from score.py)
"""

import json
import glob
import os
import collections
import numpy as np

R = json.load(open('logs/score.json'))
med = lambda k: float(np.median([r[k] for r in R]))
os.makedirs('data_best', exist_ok=True)
for f in glob.glob('data/*'):
    b = os.path.basename(f)
    if not b.startswith('voice') and not os.path.lexists('data_best/' + b):
        os.symlink(os.path.abspath(f), 'data_best/' + b)
C = dict(
    sim=lambda r: r['sim'] > 0.94,
    noise=lambda r: r['snr'] > 27,
    pace=lambda r: 6.3 < r['rate'] < 12.3,
    tone=lambda r: abs(r['tilt'] - med('tilt')) < 9,
    clipped=lambda r: r['clip'] < 1e-4,
    short=lambda r: r['sec'] > 1.2,
    loud=lambda r: abs(r['loud'] - med('loud')) < 2.5,
)
why = collections.Counter(k for r in R for k, c in C.items() if not c(r))
K = {(r['file'], r['k']) for r in R if all(c(r) for c in C.values())}
print('fails', dict(why))
N = 1024
W = np.hanning(N).astype('f4')
D = {}


def ltas(a):
    x = np.lib.stride_tricks.sliding_window_view(a, N)[::512] * W
    p = np.abs(np.fft.rfft(x)) ** 2
    e = p.sum(1)
    return p[e > np.percentile(e, 50)].mean(0)


for j in sorted(glob.glob('data/voice_*.jsonl')):
    n = os.path.basename(j)[6:-6]
    w = np.fromfile(j[:-6] + '.wav16', '<i2').astype('f4') / 32768
    D[n] = [
        (r, w[r['off'] : r['off'] + r['n']])
        for k, r in enumerate(map(json.loads, open(j)))
        if (n, k) in K
    ]
S = {n: ltas(np.concatenate([a for _, a in v])) for n, v in D.items() if v}
f = np.arange(N // 2 + 1) * 24000 / N
T = np.exp(np.mean([np.log(s / s.sum()) for s in S.values()], 0))
tot = 0
for n, v in D.items():
    if not v:
        continue
    g = 10 * np.log10(T / (S[n] / S[n].sum()))
    o = np.array([g[(f > c / 1.35) & (f < c * 1.35)].mean() if c > 60 else 0 for c in f])
    # smooth, at most 5 dB, leaves the very top alone
    o = np.clip(o, -5, 5) * np.clip((9500 - f) / 1500, 0, 1)
    h = np.fft.irfft(10 ** (o / 20))
    h = np.roll(h, N // 2) * np.hanning(N)
    off = 0
    with open(f'data_best/voice_{n}.jsonl', 'w') as J, open(
        f'data_best/voice_{n}.wav16', 'wb'
    ) as A:
        for r, a in v:
            L = len(a) + N
            M = 1 << (L - 1).bit_length()
            y = np.fft.irfft(np.fft.rfft(a, M) * np.fft.rfft(h, M), M)[N // 2 : N // 2 + len(a)]
            y *= np.sqrt((a**2).mean() / ((y**2).mean() + 1e-12))
            y *= min(1, 0.97 / (np.abs(y).max() + 1e-9))
            (y * 32767).astype('<i2').tofile(A)
            r['off'] = off
            off += len(a)
            J.write(json.dumps(r) + '\n')
    tot += off
    print(
        n,
        'kept',
        len(v),
        'min %.1f' % (off / 24000 / 60),
        'EQ dB at 200/1k/4k/7k',
        [round(float(o[int(c * N / 24000)]), 1) for c in (200, 1000, 4000, 7000)],
    )
print('TOTAL kept', sum(map(len, D.values())), 'of', len(R), 'clips, %.1f min' % (tot / 24000 / 60))
