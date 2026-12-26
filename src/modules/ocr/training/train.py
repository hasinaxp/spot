"""Train the line finder or the reader (LR follows the clock).

    PYTHONPATH=src python -m modules.ocr.training.train find|read --min 20 --out ckpt/find.pt
"""

import argparse
import glob
import pickle
import random
import time
import math
import os
import copy
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from ..models import *
from .. import ops

P = argparse.ArgumentParser()
P.add_argument('kind')
P.add_argument('--min', type=float, default=10)
P.add_argument('--out')
P.add_argument('--lr', type=float, default=2e-3)
P.add_argument('--bs', type=int, default=16)
P.add_argument('--workers', type=int, default=7)
P.add_argument('--init')
P.add_argument('--real', type=float, default=0.35)
A = P.parse_args()
cv2.setNumThreads(1)
torch.set_float32_matmul_precision('high')
CI = {c: i + 1 for i, c in enumerate(CHARS)}
load = lambda f: pickle.load(open(f, 'rb'))
dec = lambda b: cv2.imdecode(np.frombuffer(b, 'u1'), 0)


def jitter(a):
    a = a.astype('f4')
    if random.random() < 0.5:
        a = (a - 128) * random.uniform(0.6, 1.25) + 128 + random.uniform(-40, 25)
    if random.random() < 0.3:
        a = a + np.random.normal(0, random.uniform(2, 12), a.shape)
    if random.random() < 0.2:
        a = cv2.GaussianBlur(a, (0, 0), random.uniform(0.3, 0.9))
    return np.clip(a, 0, 255).astype('u1')


def visible(c):
    """False when a harsh black/white scan erased the ink (under 3% of the line differs from its
    background)
    """
    d = c.astype('f4')
    w = d.shape[1]
    k = max(1, int(w * 0.04)) if w > 40 else 3
    d = d[3:-3, k : w - k] if w > 12 else d
    e = np.abs(d - np.median(d))
    return (
        np.percentile(d, 99.5) - np.percentile(d, 0.5) >= 12
        and (e > 0.3 * max(12, e.max())).mean() >= 0.03
    )


UP = [CI[c] for c in CHARS if c.isascii() and c.isupper()]
LO = [CI[CHARS[k - 1].lower()] for k in UP]


def find_item(p, train=True, S=736):
    a = dec(p['img'])
    z = ops.scale_for(a) * (random.uniform(0.8, 1.25) if train else 1)
    a = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    H, W = a.shape
    Q = [np.float32(s['quad']) * z for s in p['segs']]
    x, y = (random.randint(0, max(0, W - S)), random.randint(0, max(0, H - S)))
    c = a[y : y + S, x : x + S]
    t = np.zeros((S // 2, S // 2), 'u1')
    for q in Q:
        cv2.fillPoly(t, [np.int32(np.round((ops.core(q) - [x, y]) / 2 * 16 - 4))], 1, shift=4)
    b = np.full((S, S), int(np.median(c[-1])) if c.size else 255, 'u1')
    b[: c.shape[0], : c.shape[1]] = c
    return (jitter(b) if train else b), t


class Find(IterableDataset):
    def __init__(s, syn, real):
        s.syn = syn
        s.real = real

    def __iter__(s):
        w = torch.utils.data.get_worker_info()
        random.seed(w.seed % 2**31)
        np.random.seed(w.seed % 2**31)
        while True:
            x, t = zip(
                *[
                    find_item(random.choice(s.real if random.random() < 0.4 else s.syn))
                    for _ in range(A.bs)
                ]
            )
            yield torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(t))


class Read(IterableDataset):
    """buckets of similar width; text crops wobble a little because the finder is never
    pixel-perfect
    """

    def __init__(s, syn, real):
        s.syn = syn
        s.real = real

    def __iter__(s):
        w = torch.utils.data.get_worker_info()
        random.seed(w.seed % 2**31)
        np.random.seed(w.seed % 2**31)
        while True:
            pool = []
            while len(pool) < 1536:
                p = random.choice(s.real if random.random() < A.real else s.syn)
                caps = 'company' in (p.get('gt') or {})
                a = dec(p['img'])
                z = min(1, ops.scale_for(a) * random.uniform(1.0, 1.7))
                if z < 0.95:
                    a = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
                else:
                    z = 1
                for g in random.sample(p['segs'], min(24, len(p['segs']))):
                    q = np.float32(g['quad']) * z
                    h = np.linalg.norm(q[3] - q[0])
                    q = (
                        q
                        + np.random.normal(0, 0.045, (4, 2)).astype('f4') * h
                        + np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
                        * h
                        * random.uniform(-0.03, 0.14)
                    )
                    t = g['text']
                    if h < 5 or not t:
                        continue
                    c = ops.crop(a, q)
                    y = [CI[k] for k in t if k in CI]
                    if len(y) and c.shape[1] // 4 > len(y) * 1.15 + 1 and visible(c):
                        pool.append((jitter(c), y, caps))
            pool.sort(key=lambda r: r[0].shape[1])
            B = []
            i = 0
            while i < len(pool):
                n = max(8, min(256, 60000 // pool[min(i + 64, len(pool) - 1)][0].shape[1]))
                B.append(pool[i : i + n])
                i += n
            random.shuffle(B)
            for b in B:
                yield coll(b)


def coll(b):
    W = (max(q[0].shape[1] for q in b) + 7) // 8 * 8
    x = np.zeros((len(b), 32, W), 'u1')
    l = []
    for i, (c, *_) in enumerate(b):
        x[i, :, : c.shape[1]] = c
        x[i, :, c.shape[1] :] = c[:, -1:]
        l.append(math.ceil(c.shape[1] / 4))
    return (
        torch.from_numpy(x),
        torch.tensor(l),
        torch.cat([torch.tensor(q[1]) for q in b]),
        torch.tensor([len(q[1]) for q in b]),
        torch.tensor([len(q) > 2 and q[2] for q in b]),
    )


nx = lambda x: (x.cuda(non_blocking=True).float() - 127.5) / 64


def ctc_text(l, n):
    p = l.argmax(-1).cpu().numpy()
    return [
        ''.join(CHARS[k - 1] for j, k in enumerate(r[:m]) if k and (j == 0 or r[j - 1] != k))
        for r, m in zip(p, n)
    ]


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def evalfind(m, pages):
    tp = fp = fn = 0
    for p in pages:
        a = dec(p['img'])
        z = ops.scale_for(a)
        a = cv2.resize(
            a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR
        )
        H, W = a.shape
        b = np.full((-(-H // 32) * 32, -(-W // 32) * 32), int(np.median(a)), 'u1')
        b[:H, :W] = a
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            pr = m(nx(torch.from_numpy(b)[None, None])).float().sigmoid()[0].cpu().numpy()
        L = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in ops.lines(pr)]
        G = [
            (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
            for q in (np.float32(s['quad']) * z for s in p['segs'])
        ]
        if not L:
            fn += len(G)
            continue
        l, g = np.float32(L)[:, None], np.float32(G)[None]
        I = np.clip(
            np.minimum(l[..., 2], g[..., 2]) - np.maximum(l[..., 0], g[..., 0]), 0, None
        ) * np.clip(np.minimum(l[..., 3], g[..., 3]) - np.maximum(l[..., 1], g[..., 1]), 0, None)
        al = (l[..., 2] - l[..., 0]) * (l[..., 3] - l[..., 1])
        ag = (g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1])
        fp += int(((I / al).sum(1) < 0.5).sum())
        c = (I * (I / al > 0.5)).sum(0) / ag[0]
        tp += int((c > 0.6).sum())
        fn += int((c <= 0.6).sum())  # text covered by found lines (splits/merges allowed)
    return tp / max(1, tp + fn), tp / max(1, tp + fp)


if __name__ == '__main__':
    syn = sum((load(f) for f in sorted(glob.glob('pages/synth_*.pkl'))[:-1]), [])
    real = load('pages/sroie_train.pkl') + load('pages/cord_train.pkl')
    vs = load(sorted(glob.glob('pages/synth_*.pkl'))[-1])[:40]
    vr = load('pages/cord_val.pkl')[:40]
    hold = real[-40:] if False else None
    sr = load('pages/sroie_train.pkl')
    vq = sr[-40:]
    ids = {id(x) for x in vq}
    real = sr[:-40] + load('pages/cord_train.pkl')
    print('synthetic', len(syn), 'real', len(real), flush=True)
    M = dict(find=Finder, read=Reader)[A.kind]().cuda()
    A.init and M.load_state_dict(torch.load(A.init))
    E = copy.deepcopy(M).eval()
    print('params %.2fM' % (sum(p.numel() for p in M.parameters()) / 1e6))
    opt = torch.optim.AdamW(M.parameters(), A.lr, weight_decay=0.02, fused=True)
    dl = DataLoader(
        dict(find=Find, read=Read)[A.kind](syn, real),
        batch_size=None,
        num_workers=A.workers,
        pin_memory=True,
        prefetch_factor=6 if A.kind == 'find' else 40,
    )
    t0 = time.time()
    step = 0
    acc = []
    os.makedirs('ckpt', exist_ok=True)
    lastv = t0

    def validate():
        E.eval()
        r = []
        for n, pg in (('synth', vs), ('sroie', vq), ('cord', vr)):
            if A.kind == 'find':
                r.append(n + ' recall %.3f precision %.3f' % evalfind(E, pg))
            else:
                b = [(ops.crop(dec(p['img']), g['quad']), g['text']) for p in pg for g in p['segs']]
                b.sort(key=lambda c: c[0].shape[1])
                e = c = ok = 0
                for i in range(0, len(b), 64):
                    x, l, *_ = coll([(q, [0]) for q, _ in b[i : i + 64]])
                    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                        h = ctc_text(
                            E(
                                nx(x)[:, None],
                                (torch.arange(x.shape[2] // 4)[None] < l[:, None]).cuda(),
                            ).float(),
                            l,
                        )
                    for (q, t), u in zip(b[i : i + 64], h):
                        d = ed(t, u.upper() if n == 'sroie' else u)
                        e += d
                        c += len(t)
                        ok += d == 0
                r.append(f'{n} CER {e/c:.4f} exact {ok/len(b):.3f}')
        return ' | '.join(r)

    for b in dl:
        f = min(1, (time.time() - t0) / (A.min * 60))
        lr = A.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * f)))
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.autocast('cuda', torch.bfloat16):
            if A.kind == 'find':
                o = M(nx(b[0])[:, None])
            else:
                x, l, y, yl, caps = b
                msk = (torch.arange(x.shape[2] // 4)[None] < l[:, None]).cuda(non_blocking=True)
                o = M(nx(x)[:, None], msk)
        if A.kind == 'find':
            t = b[1].cuda().float()
            o = o.float()
            p = o.sigmoid()
            w = 1 + 2 * t
            loss = (
                (F.binary_cross_entropy_with_logits(o, t, reduction='none') * w).mean() * 3
                + 1
                - (2 * (p * t).sum((1, 2)) + 1).div(p.sum((1, 2)) + t.sum((1, 2)) + 1).mean()
            )
        else:
            lp = o.float().log_softmax(-1)
            q = lp.clone()
            # SROIE labels are ALL CAPS whatever the print: accept either case there
            q[..., UP] = torch.where(
                caps.cuda()[:, None, None], torch.logaddexp(lp[..., UP], lp[..., LO]), lp[..., UP]
            )
            loss = F.ctc_loss(q.transpose(0, 1), y.cuda(), l.cuda(), yl.cuda(), zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 5.0)
        opt.step()
        step += 1
        acc.append(loss.detach())
        with torch.no_grad():
            d = min(0.999, step / (step + 20))
            for p, q in zip(E.state_dict().values(), M.state_dict().values()):
                p.lerp_(q, 1 - d) if p.is_floating_point() else p.copy_(q)
        if time.time() - lastv > 120 or f >= 1:
            print(
                f'step {step} {f*100:.0f}% loss {torch.stack(acc).mean().item():.4f} '
                f'{step/(time.time()-t0):.1f} it/s | {validate()}',
                flush=True,
            )
            acc = []
            lastv = time.time()
            torch.save(E.state_dict(), A.out)
        if f >= 1:
            break
    print('FINISHED', flush=True)
    os._exit(0)
