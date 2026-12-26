"""Train the speech model (tts) or the vocoder (voc).

    PYTHONPATH=src python -m modules.tts.training.train tts --hours 5 --out ckpt/base.pt
    PYTHONPATH=src python -m modules.tts.training.train tts --init ckpt/base.pt --voice-frac .6 ...
    PYTHONPATH=src python -m modules.tts.training.train voc --hours 3

The LR schedule follows wall-clock, so a run ends on budget. Resumes from its own --out file.
"""

import argparse
import glob
import json
import os
import time
import copy
import random
import threading
import queue
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .. import frontend as FE
from ..audio import mel, SR, HOP, NFFT
from ..model import TTS, Vocoder

p = argparse.ArgumentParser()
p.add_argument('kind')
p.add_argument('--hours', type=float, default=1)
p.add_argument('--out', required=True)
p.add_argument('--init')
p.add_argument('--lr', type=float, default=5e-4)
p.add_argument('--frames', type=int, default=24000)
p.add_argument('--bs', type=int, default=16)
p.add_argument('--voice-frac', type=float, default=0.04)
p.add_argument('--steps', type=int, default=10**9)
p.add_argument('--data', default='data')
A = p.parse_args()
dev = 'cuda'
torch.backends.cudnn.benchmark = A.kind == 'voc'
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True

rows, wavs = [], {}
for f in sorted(glob.glob(A.data + '/*.jsonl')):
    k = os.path.basename(f)[:-6]
    wavs[k] = np.memmap(f[:-6] + '.wav16', '<i2', 'r')
    for l in open(f):
        r = json.loads(l)
        r['k'] = k
        rows.append(r)
spk = ['me'] + sorted({r['spk'] for r in rows} - {'me'})
si = {s: i for i, s in enumerate(spk)}
if A.init and A.kind == 'tts':
    known = torch.load(A.init, map_location='cpu', weights_only=False)['spk']
    assert set(spk) <= set(known)
    spk = known
    si = {s: i for i, s in enumerate(spk)}
me = [r for r in rows if r['spk'] == 'me']
random.Random(0).shuffle(me)
val = me[: max(4, len(me) // 40)]
me = me[len(val) :]
base = [r for r in rows if r['spk'] != 'me']
print(
    f'{len(base)} base clips {sum(r["n"] for r in base)/SR/3600:.1f} h, voice {len(me)}'
    f'+{len(val)} clips {sum(r["n"] for r in me)/SR/60:.1f} min, {len(spk)} speakers',
    flush=True,
)


def wav(r, a=0, n=None):
    return (
        np.asarray(
            wavs[r['k']][r['off'] + a : r['off'] + (r['n'] if n is None else min(r['n'], a + n))],
            np.float32,
        )
        / 32768
    )


# equal Hindi/English exposure, voice clips at a fixed share
def ishi(r):
    return sum(l == 1 for l in r['langs']) > len(r['langs']) / 3


hi = [r for r in base if ishi(r)]
en = [r for r in base if not ishi(r)]
mh = [r for r in me if ishi(r)]
mn = [r for r in me if not ishi(r)]
print('voice clips: hinglish', len(mh), 'english', len(mn))
pools = [
    (q, w)
    for q, w in (
        (mh, A.voice_frac * 0.3),
        (mn, A.voice_frac * 0.7),
        (hi, (1 - A.voice_frac) * 0.42),
        (en, (1 - A.voice_frac) * 0.58),
    )
    if q
]


def pick(k):
    return [
        random.choice(q) for q in random.choices([a for a, _ in pools], [w for _, w in pools], k=k)
    ]


def pad(z, v=0):
    m = max(map(len, z))
    return torch.from_numpy(np.stack([np.pad(a, (0, m - len(a)), constant_values=v) for a in z]))


def tts_batch(rs):
    ws = [wav(r) for r in rs]
    return (
        pad([np.array(r['ids']) for r in rs]),
        pad([np.array(r['langs']) for r in rs]),
        torch.tensor([len(r['ids']) for r in rs]),
        pad(ws),
        torch.tensor([len(w) // HOP + 1 for w in ws]),
        torch.tensor([si[r['spk']] for r in rs]),
    )


def gen_tts():
    while True:
        c = sorted(pick(512), key=lambda r: r['n'])
        bs, cur = [], []
        for r in c:
            if cur and (len(cur) + 1) * (r['n'] // HOP + 1) > A.frames:
                bs.append(cur)
                cur = []
            cur.append(r)
        bs.append(cur)
        random.shuffle(bs)
        for b in bs:
            yield tts_batch(b)


SEG = 16384


def gen_voc():
    while True:
        o = []
        for r in pick(A.bs):
            w = wav(r, random.randint(0, max(0, r['n'] - SEG)), SEG)
            o.append(np.pad(w, (0, SEG - len(w))) * random.uniform(0.5, 1.15))
        yield (torch.from_numpy(np.stack(o)),)


def loader(g, n=6):
    q = queue.Queue(12)

    def run():
        for b in g():
            q.put([x.pin_memory() for x in b])

    for _ in range(n):
        threading.Thread(target=run, daemon=True).start()
    while True:
        yield [x.to(dev, non_blocking=True) for x in q.get()]


t0 = time.time()
used = 0.0
step = 0


def frac():
    return min(1.0, (used + time.time() - t0) / (A.hours * 3600))


MAXT = float(os.environ.get('MAX_TEMP', 0))
_tc = [0.0]


def cool():
    """MAX_TEMP=80: rest the GPU whenever it gets hotter than that; resting does not use up the
    training budget
    """
    global t0
    if not MAXT or time.time() - _tc[0] < 5:
        return
    _tc[0] = time.time()
    s = time.time()

    def temp():
        import subprocess

        try:
            return float(
                subprocess.run(
                    ['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.split()[0]
            )
        except Exception:
            return 0.0

    T = temp()
    if T < MAXT:
        return
    while temp() > MAXT - 8 and time.time() - s < 180:
        time.sleep(3)
    t0 += time.time() - s
    _tc[0] = time.time()
    print(f'cooled from {T:.0f}C for {time.time()-s:.0f}s', flush=True)


def lr():
    return A.lr * min(1, (step + 1) / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac())))


def ema_up(e, m, d):
    with torch.no_grad():
        torch._foreach_lerp_(list(e.parameters()), list(m.parameters()), 1 - d)


def save(d):
    torch.save(d, A.out + '.tmp')
    os.replace(A.out + '.tmp', A.out)


resume = (
    torch.load(A.out, map_location='cpu', weights_only=False) if os.path.exists(A.out) else None
)
init = torch.load(A.init, map_location='cpu', weights_only=False) if A.init and not resume else None
os.makedirs(os.path.dirname(A.out) or '.', exist_ok=True)

if A.kind == 'tts':
    M = TTS(len(FE.VOCAB), 1024 if len(spk) > 900 else 900).to(dev)
    if init:
        M.load_state_dict(init['ema'])
        assert init['spk'] == spk
    elif not resume:
        ms = torch.cat([mel(torch.from_numpy(wav(r)).to(dev)).T for r in pick(400)])
        M.mean.copy_(ms.mean(0))
        M.std.copy_(ms.std(0))
    E = copy.deepcopy(M).eval()
    opt = torch.optim.AdamW(M.parameters(), A.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    if resume:
        M.load_state_dict(resume['model'])
        E.load_state_dict(resume['ema'])
        opt.load_state_dict(resume['opt'])
        step, used = resume['step'], resume['used']
    print('params %.1fM' % (sum(q.numel() for q in M.parameters()) / 1e6), flush=True)
    import torch._dynamo

    torch._dynamo.config.recompile_limit = 64  # block variants share one cache
    for l in (M.enc, M.dp, M.dec):
        for m in l:
            m.compile(dynamic=True)  # 1.6x faster on L4; state_dict keys unchanged

    def state():
        return dict(
            model=M.state_dict(),
            ema=E.state_dict(),
            opt=opt.state_dict(),
            step=step,
            used=used + time.time() - t0,
            spk=spk,
            cfg=M.cfg,
        )

    def losses(m, b):
        x, lg, tl, w, ml, s = b
        y = mel(w).transpose(1, 2)[:, : int(ml.max())]
        return m(x, lg, tl, y, ml, s)

    vb = [x.to(dev) for x in tts_batch(val[:16])]
    acc = torch.zeros(3, device=dev)
    tl = time.time()
    last = time.time()
    for b in loader(gen_tts):
        cool()
        for g in opt.param_groups:
            g['lr'] = lr()
        with torch.autocast('cuda', torch.bfloat16):
            L = losses(M, b)
            loss = L[0] + L[1] + 0.3 * L[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
            ema_up(E, M, min(0.9995, (step + 1) / (step + 10)))
        else:
            print('skip nonfinite', step, flush=True)
        acc += torch.stack([l.detach() for l in L])
        step += 1
        end = frac() >= 1 or step >= A.steps
        if step % 200 == 0 or end or step in (10, 50):
            torch.manual_seed(0)
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                v = [round(float(q), 3) for q in losses(E, vb)]
            torch.seed()
            n = (
                10
                if step == 10
                else 40 if step == 50 else 150 if step == 200 else (step - 1) % 200 + 1
            )
            print(
                f'step {step} {frac()*100:.1f}% flow/prior/dur',
                [round(q, 3) for q in (acc / n).tolist()],
                'val',
                v,
                f'{n/(time.time()-tl):.2f} it/s mem {torch.cuda.max_memory_allocated()/1e9:.1f}G',
                flush=True,
            )
            acc.zero_()
            tl = time.time()
        if time.time() - last > 600 or end:
            save(state())
            last = time.time()
        if end:
            break
else:

    class DP(nn.Module):
        def __init__(s, p):
            super().__init__()
            s.p = p
            c = [1, 32, 64, 128, 256]
            N = nn.utils.parametrizations.weight_norm
            s.c = nn.ModuleList(
                [N(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(c, c[1:])]
                + [N(nn.Conv2d(256, 256, (5, 1), 1, (2, 0)))]
            )
            s.o = N(nn.Conv2d(256, 1, (3, 1), 1, (1, 0)))

        def forward(s, x):
            x = Fn.pad(x, (0, -x.shape[-1] % s.p)).view(len(x), 1, -1, s.p)
            f = []
            for c in s.c:
                x = Fn.leaky_relu(c(x), 0.1)
                f.append(x)
            return s.o(x), f

    class DR(nn.Module):
        def __init__(s, n, c=64):
            super().__init__()
            s.n = n
            N = nn.utils.parametrizations.weight_norm
            s.register_buffer('w', torch.hann_window(n))
            s.c = nn.ModuleList(
                [
                    N(nn.Conv2d(2, c, (7, 5), (2, 2), (3, 2))),
                    N(nn.Conv2d(c, c, (5, 3), (2, 1), (2, 1))),
                    N(nn.Conv2d(c, c, (5, 3), (2, 2), (2, 1))),
                    N(nn.Conv2d(c, c, 3, (2, 1), 1)),
                    N(nn.Conv2d(c, c, 3, (2, 2), 1)),
                ]
            )
            s.o = N(nn.Conv2d(c, 1, 3, 1, 1))

        def forward(s, x):
            with torch.autocast('cuda', enabled=False):
                X = torch.stft(x.float(), s.n, s.n // 4, window=s.w, return_complex=True)
                X = torch.stack([X.real, X.imag], 1)
                X = X / (X.pow(2).sum(1, keepdim=True) + 1e-5).pow(0.35)
            f = []
            for c in s.c:
                X = Fn.leaky_relu(c(X), 0.1)
                f.append(X)
            return s.o(X), f

    G = Vocoder().to(dev)
    D = nn.ModuleList([DP(q) for q in (2, 3, 5, 7, 11)] + [DR(n) for n in (2048, 1024, 512)]).to(
        dev
    )
    if init:
        G.load_state_dict(init['ema'])
        D.load_state_dict(init['D'])
    E = copy.deepcopy(G).eval()
    og, od = (torch.optim.AdamW(m.parameters(), A.lr, betas=(0.8, 0.9), fused=True) for m in (G, D))
    if resume:
        G.load_state_dict(resume['model'])
        E.load_state_dict(resume['ema'])
        D.load_state_dict(resume['D'])
        og.load_state_dict(resume['og'])
        od.load_state_dict(resume['od'])
        step, used = resume['step'], resume['used']
    print('params %.1fM' % (sum(q.numel() for q in G.parameters()) / 1e6), flush=True)
    import torchaudio

    MS = [
        torchaudio.transforms.MelSpectrogram(SR, n, hop_length=n // 4, n_mels=m, power=1).to(dev)
        for n, m in ((2048, 128), (1024, 100), (512, 64), (256, 32))
    ]

    def ml(a, b):
        return sum(
            Fn.l1_loss(m(a).clamp(min=1e-5).log(), m(b).clamp(min=1e-5).log()) for m in MS
        ) / len(MS)

    def state():
        return dict(
            model=G.state_dict(),
            ema=E.state_dict(),
            D=D.state_dict(),
            og=og.state_dict(),
            od=od.state_dict(),
            step=step,
            used=used + time.time() - t0,
            cfg=G.cfg,
        )

    vw = pad([wav(r, 0, SEG * 4) for r in val[:12]]).to(dev)
    tl = time.time()
    last = time.time()
    warm = 0 if init else 10000
    for (w,) in loader(gen_voc):
        cool()
        for o in (og, od):
            for g in o.param_groups:
                g['lr'] = lr()
        with torch.autocast('cuda', torch.bfloat16):
            y = G(mel(w))
        x = w[:, : y.shape[-1]]
        adv = step >= warm
        ld = torch.zeros(())
        if adv:
            with torch.autocast('cuda', torch.bfloat16):
                R = [d(x) for d in D]
                ld = sum(
                    Fn.relu(1 - q[0].float()).mean() + Fn.relu(1 + d(y.detach())[0].float()).mean()
                    for d, q in zip(D, R)
                ) / len(D)
            od.zero_grad(set_to_none=True)
            ld.backward()
            nn.utils.clip_grad_norm_(D.parameters(), 10.0)
            od.step()
        m = ml(y, x)
        lg = 15 * m
        if adv:
            D.requires_grad_(False)
            with torch.autocast('cuda', torch.bfloat16):
                for d, (_, fr) in zip(D, R):
                    o, ff = d(y)
                    lg = (
                        lg
                        + (
                            Fn.relu(1 - o.float()).mean()
                            + 2
                            * sum(
                                Fn.l1_loss(a.float(), b.float())
                                for a, b in zip(ff, [q.detach() for q in fr])
                            )
                            / len(ff)
                        )
                        / len(D)
                        * 2
                    )
            D.requires_grad_(True)
        og.zero_grad(set_to_none=True)
        lg.backward()
        gn = nn.utils.clip_grad_norm_(G.parameters(), 10.0)
        if torch.isfinite(gn):
            og.step()
            ema_up(E, G, min(0.999, (step + 1) / (step + 10)))
        step += 1
        end = frac() >= 1 or step >= A.steps
        if step % 500 == 0 or end:
            with torch.no_grad():
                yv = E(mel(vw))
                v = float(ml(yv, vw[:, : yv.shape[-1]]))
            print(
                f'step {step} {frac()*100:.1f}% mel {m.item():.3f} D {ld.item():.3f} G '
                f'{lg.item():.2f} val_mel {v:.4f} '
                f'{((step-1)%500+1)/(time.time()-tl):.2f} it/s mem '
                f'{torch.cuda.max_memory_allocated()/1e9:.1f}G',
                flush=True,
            )
            tl = time.time()
        if time.time() - last > 600 or end:
            save(state())
            last = time.time()
        if end:
            break
print('FINISHED', flush=True)
os._exit(0)
