"""Page image -> text lines -> tagged words -> JSON. Runs the ONNX models on CPU (or the
training checkpoints with torch_=True).
"""

import os
import time
import numpy as np
import cv2
from ..common.paths import OCR_DIR, need
from . import ops, tokens as K
from .assemble import assemble
from .fields import CHARS, FIELDS
from .numbers import alts

C = len(FIELDS)


def pages(path, dpi=200):
    if path.lower().endswith('.pdf'):
        import pypdfium2 as P

        d = P.PdfDocument(path)
        return [
            d[i].render(scale=dpi / 72, grayscale=True).to_numpy().squeeze() for i in range(len(d))
        ]
    a = cv2.imread(path, 0)
    if a is None:
        raise ValueError(f'cannot read {path} as an image or PDF')
    return [a]


class TorchNet:
    def __init__(s, d, dev):
        import torch
        from . import models

        s.t = torch
        s.dev = dev
        s.m = []
        for n, M in (
            ('find', models.Finder),
            ('read', models.Reader),
            ('tag', models.Tagger),
            ('read2', models.SmallReader),
        ):
            m = M()
            m.load_state_dict(torch.load(f'{d}/{n}.pt', map_location='cpu'))
            s.m.append(m.eval().to(dev))

    def run(s, i, *a):
        with s.t.inference_mode():
            return s.m[i](*[s.t.from_numpy(x).to(s.dev) for x in a]).float().cpu().numpy()


class OnnxNet:
    def __init__(s, d, threads=0):
        import onnxruntime as o

        q = o.SessionOptions()
        q.intra_op_num_threads = threads or int(os.environ.get('DOCX_THREADS', 0))
        q.log_severity_level = 3
        s.m = [
            o.InferenceSession(need(f'{d}/{n}.onnx'), q, providers=['CPUExecutionProvider'])
            for n in ('find', 'read', 'tag', 'read2')
        ]

    def run(s, i, *a):
        return s.m[i].run(None, {k.name: x for k, x in zip(s.m[i].get_inputs(), a)})[0]


def soft(x):
    x = x - x.max(-1, keepdims=True)
    x = np.exp(x)
    return x / x.sum(-1, keepdims=True)


def wordalts(ls):
    """runner-up digits per word, in the same order as tokens.words"""
    o = []
    for l in ls:
        c = 0
        for w in l['text'].split(' '):
            if w:
                o.append(l['alt'][c : c + len(w)] if 'alt' in l else [])
            c += len(w) + 1
    return o


def light(k):
    """light text on a dark band? (a dim photo is dark too, but there the text is darker still)"""
    a, m, b = np.percentile(k, (2, 50, 98))
    return m < 130 and b - m > 2 * (m - a) and b - m > 40


SURE = float(os.environ.get('DOCX_SURE', -0.02))


class Extractor:
    def __init__(s, d=None, dev='cpu', torch_=False):
        s.n = TorchNet(d or 'ckpt', dev) if torch_ else OnnxNet(d or OCR_DIR)

    def ocr(s, a):
        z = ops.scale_for(a)
        b = cv2.resize(
            a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR
        )
        H, W = b.shape
        p = np.full((-(-H // 32) * 32, -(-W // 32) * 32), int(np.median(b)), 'u1')
        p[:H, :W] = b
        pr = 1 / (1 + np.exp(-s.n.run(0, ((p.astype('f4') - 127.5) / 64)[None, None])[0]))
        q = [l / z for l in ops.lines(pr)]
        if not q:
            return []
        z2 = min(1, z * 1.35)
        a2 = cv2.resize(a, None, fx=z2, fy=z2, interpolation=cv2.INTER_AREA) if z2 < 0.95 else a
        z2 = z2 if z2 < 0.95 else 1
        c = [ops.crop(a2, l * z2) for l in q]
        c = [255 - k if light(k) else k for k in c]
        o = sorted(range(len(c)), key=lambda i: c[i].shape[1])
        out = [None] * len(c)
        i = 0
        while i < len(o):
            g = [j for j in o[i : i + 32] if c[j].shape[1] <= c[o[i]].shape[1] * 1.4 + 32]
            w = (max(c[j].shape[1] for j in g) + 7) // 8 * 8
            x = np.zeros((len(g), 32, w), 'f4')
            m = np.zeros((len(g), w // 4), bool)
            for r, j in enumerate(g):
                n = c[j].shape[1]
                x[r, :, :n] = c[j]
                x[r, :, n:] = c[j][:, -1:]
                m[r, : -(-n // 4)] = 1
            x = (x[:, None] - 127.5) / 64
            y = soft(s.n.run(1, x, m))
            sure = lambda p, q: float(np.log(p[q].max(1)).mean())
            u = [sure(y[r], m[r]) for r in range(len(g))]
            # second opinion on doubtful lines: keep the surer reading
            d = [r for r in range(len(g)) if u[r] < SURE]
            if d:
                y2 = soft(s.n.run(3, x[d], m[d]))
                for e, r in enumerate(d):
                    if sure(y2[e], m[r]) > u[r]:
                        y[r] = y2[e]
            for r, j in enumerate(g):
                t = y[r][m[r]]
                k = t.argmax(1)
                e = [v for v in range(len(k)) if k[v] and (v == 0 or k[v] != k[v - 1])]
                out[j] = (
                    ''.join(CHARS[k[v] - 1] for v in e),
                    float(np.mean([t[v, k[v]] for v in e])) if e else 0.0,
                    alts(t, k, e),
                )
            i += len(g)
        R = []
        for (t, f, al), l in zip(out, q):
            if not t.strip() or f <= 0.35:
                continue
            k = [i for i, c in enumerate(t) if c != ' ' or (i and t[i - 1] != ' ')]
            k = k[1:] if t[k[0]] == ' ' else k
            u = ''.join(t[i] for i in k).rstrip()
            R.append(dict(text=u, conf=f, quad=l, alt=[al[i] for i in k][: len(u)]))
        return R

    def tag(s, ls):
        w, x, g, _ = K.words([l['text'] for l in ls], [l['quad'] for l in ls])
        P = np.zeros((len(w), C), 'f4')
        n = np.zeros((len(w), 1), 'f4')
        o = np.lexsort((x[:, 0], np.round(x[:, 1] / 0.012)))
        st = 0
        while True:  # long pages: overlapping windows, top to bottom
            k = o[st : st + 420]
            y = s.n.run(
                2,
                np.int64([K.chars(w[i]) for i in k])[None],
                x[k][None],
                g[k][None],
                np.ones((1, len(k)), bool),
            )[0]
            P[k] += soft(y)
            n[k] += 1
            if st + 420 >= len(w):
                break
            st += 300
        return w, x, g, P / n

    def upright(s, a):
        """read the page; if the lines are mostly tall or the text makes no sense, try it turned"""
        ls = s.ocr(a)
        side = lambda q: np.ptp(np.float32(q)[:, 1]) > 1.5 * np.ptp(np.float32(q)[:, 0])
        sc = lambda L: sum(l['conf'] ** 2 * len(l['text']) for l in L if len(l['text']) > 2)
        n = [l for l in ls if len(l['text']) > 2]
        tall = np.mean([side(l['quad']) for l in ls]) if ls else 1
        cf = np.average([l['conf'] for l in n], weights=[len(l['text']) for l in n]) if n else 0
        if tall < 0.4 and cf > 0.9:
            return ls, 0
        best = (sc(ls), ls, 0)
        for k in (1, 3, 2) if tall >= 0.4 else (2, 1, 3):
            L = s.ocr(np.ascontiguousarray(np.rot90(a, k)))
            if sc(L) > best[0] * 1.15:
                best = (sc(L), L, k)
        return best[1], best[2] * 90

    def __call__(s, a, debug=False):
        ls, turned = s.upright(a)
        if not ls:
            return dict(
                doc_type='unknown', fields={}, items=[], checks={}, warnings=['no text found']
            )
        w, x, g, P = s.tag(ls)
        r = assemble(w, x, g, P, ls, wordalts(ls))
        r['text'] = None
        if turned:
            r['turned'] = turned
        if debug:
            r['lines'] = [
                dict(text=l['text'], conf=round(l['conf'], 3), quad=l['quad'].round(1).tolist())
                for l in ls
            ]
            r['_tags'] = [
                (a_, FIELDS[i], round(float(p[i]), 2)) for a_, p, i in zip(w, P, P.argmax(1))
            ]
        r.pop('text')
        return r


EXT = ('.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp')


def find_files(paths):
    """files and folders -> (documents, paths that do not exist); a folder means every document
    in it
    """
    fs, missing = [], []
    for f in map(str, paths):
        if os.path.isdir(f):
            fs += sorted(os.path.join(f, q) for q in os.listdir(f) if q.lower().endswith(EXT))
        elif os.path.exists(f):
            fs.append(f)
        else:
            missing.append(f)
    return fs, missing


def read_file(x, path, debug=False):
    """yield one result per page"""
    for i, im in enumerate(pages(path)):
        t = time.time()
        r = x(im, debug)
        yield dict(file=os.path.basename(path), page=i + 1, seconds=round(time.time() - t, 2), **r)


def summary(r):
    q = r['fields']
    return (
        f"{r['file']} p{r['page']}: {r['doc_type']}, {q.get('seller_name', '?')}, "
        f"total {q.get('total', '?')} {q.get('currency', '')}, {len(r['items'])} items"
        + (f", CHECK: {'; '.join(r['warnings'])}" if r['warnings'] else '')
    )
