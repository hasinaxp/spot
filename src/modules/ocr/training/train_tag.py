import glob
import pickle
import random
import time
import math
import copy
import sys
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from ..models import Tagger
from ..fields import FIELDS, CHARS
from .. import tokens as K

P = argparse.ArgumentParser()
P.add_argument('--min', type=float, default=15)
P.add_argument('--out', default='ckpt/tag.pt')
P.add_argument('--init')
P.add_argument('--lr', type=float, default=1.5e-3)
A = P.parse_args()
C = len(FIELDS)
CONF = {
    '0': 'O8',
    'O': '0',
    '1': 'lI7',
    'l': '1I',
    'I': '1l',
    '5': 'S',
    'S': '5',
    '8': 'B',
    'B': '8',
    '.': ',',
    ',': '.',
    '6': '8',
    'e': 'c',
    'a': 'o',
    'n': 'm',
    ':': '.',
}


def load(f):
    return [
        dict(
            t=[s['text'] for s in p['segs']],
            q=np.float32([s['quad'] for s in p['segs']]),
            g=[s['tags'] for s in p['segs']],
            known=p['known'],
        )
        for p in pickle.load(open(f, 'rb'))
    ]


def aug(p):
    t, q, g = p['t'], p['q'], p['g']
    idx = [i for i in range(len(t)) if random.random() > 0.015]
    T, Q, G = [], [], []
    up = random.random() < 0.08
    for i in idx:
        s, b, tg = t[i], q[i], g[i]
        if len(tg) != len(s.split(' ')):
            continue
        if len(tg) > 1 and random.random() < 0.06:  # finder may split a line in two
            k = random.randint(1, len(tg) - 1)
            w = s.split(' ')
            f = len(' '.join(w[:k])) / len(s)
            m0, m1 = b[0] + (b[1] - b[0]) * f, b[3] + (b[2] - b[3]) * f
            T += [' '.join(w[:k]), ' '.join(w[k:])]
            Q += [np.stack([b[0], m0, m1, b[3]]), np.stack([m0, b[1], b[2], m1])]
            G += [tg[:k], tg[k:]]
            continue
        # or merge neighbours
        if (
            T
            and random.random() < 0.12
            and abs(Q[-1][1][1] - b[0][1]) < 0.4 * (b[3][1] - b[0][1])
            and 0 < b[0][0] - Q[-1][1][0] < 2.5 * (b[3][1] - b[0][1])
        ):
            T[-1] += ' ' + s
            Q[-1] = np.stack([Q[-1][0], b[1], b[2], Q[-1][3]])
            G[-1] = G[-1] + tg
            continue
        T.append(s)
        Q.append(b)
        G.append(tg)
    r = random.choice([0, 0.01, 0.02, 0.05])
    if r or up:
        T = [
            ''.join(
                random.choice(CONF.get(c, CHARS[1:95])) if c != ' ' and random.random() < r else c
                for c in (s.upper() if up else s)
            )
            for s in T
        ]
    Q = np.stack(Q)
    h = np.abs(Q[:, 3, 1] - Q[:, 0, 1])[:, None, None]
    Q = (Q + np.random.normal(0, 0.05, Q.shape) * h) * [1, random.uniform(0.8, 1.25)]
    return T, Q, G


def pack(ps, train=True, N=420):
    R = []
    for p in ps:
        T, Q, G = aug(p) if train else (p['t'], p['q'], p['g'])
        if not train:
            k = [i for i in range(len(T)) if len(G[i]) == len(T[i].split(' '))]
            T, Q, G = [T[i] for i in k], Q[k], [G[i] for i in k]
        w, x, s, t = K.words(T, Q, G)
        a = random.randint(0, max(0, len(w) - N)) if train else 0
        w, x, s, t = w[a : a + N], x[a : a + N], s[a : a + N], t[a : a + N]
        k = np.ones(C, 'f4')
        k[1:] = 0
        for i in p['known']:
            k[i] = 1
        # last: classes an "O" word may secretly be in this source
        R.append((np.int64([K.chars(z) for z in w]), x, s, t, 1 - k + (np.arange(C) == 0)))
    n = max(len(r[0]) for r in R)
    Z = lambda i, sh, d: np.stack(
        [np.concatenate([r[i], np.zeros((n - len(r[i]),) + sh, d)]) for r in R]
    )
    return [
        torch.from_numpy(z)
        for z in (
            Z(0, (K.L,), 'i8'),
            Z(1, (4,), 'f4'),
            Z(2, (), 'i8'),
            Z(3, (), 'i8'),
            np.float32([r[4] for r in R]),
            np.stack([np.arange(n) < len(r[0]) for r in R]),
        )
    ]


class DS(torch.utils.data.IterableDataset):
    def __iter__(s):
        w = torch.utils.data.get_worker_info()
        random.seed(w.seed % 2**31)
        np.random.seed(w.seed % 2**31)
        while True:
            yield pack(
                sorted(
                    (random.choice(random.choices(POOL, WT)[0]) for _ in range(48)),
                    key=lambda p: sum(map(len, p['g'])),
                )[::1]
            )


def ev(m, ps):
    tp = np.zeros(C)
    fp = np.zeros(C)
    fn = np.zeros(C)
    for i in range(0, len(ps), 16):
        c, x, s, t, k, mk = pack(ps[i : i + 16], False)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            o = m(c.cuda(), x.cuda(), s.cuda(), mk.cuda()).float().cpu()
        o = o.masked_fill((k[:, None] > 0) & (torch.arange(C) != 0), -99)
        y = o.argmax(-1)
        for f in range(1, C):
            a, b = (y == f) & mk, (t == f) & mk
            tp[f] += (a & b).sum()
            fp[f] += (a & ~b).sum()
            fn[f] += (b & ~a).sum()
    return (
        2 * tp / np.maximum(1, 2 * tp + fp + fn),
        2 * tp.sum() / max(1, (2 * tp + fp + fn).sum()),
        tp + fn,
    )


if __name__ == '__main__':
    sf = sorted(glob.glob('pages/synth_*.pkl'))
    syn = sum((load(f) for f in sf[:-1]), [])
    vs = load(sf[-1])[:100]
    sr = load('pages/sroie_train.pkl')
    vq = sr[-40:]
    co = load('pages/cord_train.pkl')
    vc = load('pages/cord_val.pkl')
    POOL = [syn, sr[:-40], co]
    WT = [0.66, 0.15, 0.19]
    M = Tagger().cuda()
    A.init and M.load_state_dict(torch.load(A.init))
    E = copy.deepcopy(M).eval()
    opt = torch.optim.AdamW(M.parameters(), A.lr, weight_decay=0.05, fused=True)
    t0 = lastv = time.time()
    step = 0
    acc = []
    cw = torch.ones(C).cuda()
    cw[0] = 0.6
    for b in torch.utils.data.DataLoader(
        DS(), batch_size=None, num_workers=6, prefetch_factor=8, pin_memory=True
    ):
        f = min(1, (time.time() - t0) / A.min / 60)
        c, x, s, t, k, mk = (z.cuda(non_blocking=True) for z in b)
        for g in opt.param_groups:
            g['lr'] = (
                A.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * f)))
            )
        with torch.autocast('cuda', torch.bfloat16):
            o = M(c, x, s, mk)
        lp = o.float().log_softmax(-1)
        lab = -lp.gather(-1, t[..., None])[..., 0]
        unk = -(lp + torch.log(k[:, None] + 1e-9)).logsumexp(-1)
        l = torch.where(t == 0, unk, lab) * cw[t]
        loss = (l * mk).sum() / (cw[t] * mk).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        opt.step()
        step += 1
        acc.append(loss.detach())
        d = min(0.999, step / (step + 20))
        with torch.no_grad():
            torch._foreach_lerp_(list(E.parameters()), list(M.parameters()), 1 - d)
        if time.time() - lastv > 100 or f >= 1:
            r = [(n, *ev(E, v)) for n, v in (('synth', vs), ('sroie', vq), ('cord', vc))]
            print(
                f'step {step} {f*100:.0f}% loss {torch.stack(acc).mean().item():.4f} '
                f'{step/(time.time()-t0):.1f} it/s | '
                + ' | '.join(f'{n} F1 {a:.3f}' for n, _, a, _ in r),
                flush=True,
            )
            acc = []
            lastv = time.time()
            torch.save(E.state_dict(), A.out)
        if f >= 1:
            break
    for n, q, _, c in r:
        print(n, {FIELDS[i]: round(float(q[i]), 2) for i in range(1, C) if c[i]}, flush=True)
    print('FINISHED', flush=True)
    os._exit(0)
