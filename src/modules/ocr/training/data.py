"""Build the training pages.

    PYTHONPATH=src python -m modules.ocr.training.data synth N
    PYTHONPATH=src python -m modules.ocr.training.data real

Writes pages/*.pkl: a list of dict(img=jpg/png bytes, segs=[{text,tags,quad}],
known=[field ids labelled in this source]).
"""

import sys
import os
import io
import json
import glob
import pickle
import random
import re
import numpy as np
import cv2
from . import gen
from .gen import FI, FIELDS
from concurrent.futures import ProcessPoolExecutor


def enc(a):
    return cv2.imencode('.png', a, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def synth(k):
    n, seed = 250, int(os.environ.get('SEED', 1000)) + k
    random.seed(seed)
    np.random.seed(seed)
    [f.seed_instance(seed) for f in gen.FK]
    out = []
    cv2.setNumThreads(1)
    while len(out) < n:
        try:
            a, g = gen.sample()
        except Exception as e:
            err = repr(e)
            out and out[0].setdefault('err', err)
            continue
        if len(g) > 5:
            out.append(dict(img=enc(a), segs=g, known=list(range(len(FIELDS)))))
    pickle.dump(out, open(f'pages/synth_{k:04d}{os.environ.get("SUF", "")}.pkl', 'wb'))
    return k


def gray(b):
    return cv2.imdecode(np.frombuffer(b, 'u1'), 0)


def fit(a, m=1800):
    z = min(1, m / max(a.shape))
    return (cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else a), z


def sroie(split):
    """train: original ICDAR release (full text lines). The HF copy cuts every line at its first
    comma, so it is used only for test images + key fields.
    """
    import csv

    if split == 'train':
        R = 'real/sroie_orig/data/'
        out = []
        for f in sorted(glob.glob(R + 'box/*.csv')):
            i = os.path.basename(f)[:-4]
            img = f'{R}img/{i}.jpg'
            if not (os.path.exists(img) and os.path.exists(f'{R}key/{i}.json')):
                continue
            W, B = [], []
            for l in open(f, encoding='utf8', errors='ignore'):
                p = l.rstrip('\n').split(',', 8)
                if len(p) == 9 and p[8].strip():
                    W.append(p[8].strip())
                    q = list(map(float, p[:8]))
                    B.append([min(q[::2]), min(q[1::2]), max(q[::2]), max(q[1::2])])
            r = receipt_page(open(img, 'rb').read(), W, B, json.load(open(f'{R}key/{i}.json')), i)
            r and out.append(r)
        return out
    import pyarrow.parquet as pq

    out = []
    for f in sorted(glob.glob(f'real/ICDAR2019-SROIE/**/*{split}*.parquet', recursive=True)):
        for r in pq.read_table(f).to_pylist():
            e = r['entities']
            q = receipt_page(
                r['image']['bytes'],
                r['words'],
                r['bboxes'],
                json.loads(e) if isinstance(e, str) else e,
                r['key'],
            )
            q and out.append(q)
    return out


def receipt_page(img, W, B, e, key):
    from rapidfuzz import fuzz

    a = gray(img)
    H = a.shape[0]
    segs = []
    for t, b in zip(W, B):
        t = gen.clean(t)
        if not t or b[2] - b[0] < 3 or b[3] - b[1] < 3:
            continue
        x0, y0, x1, y1 = map(float, b)
        w = t.split(' ')
        tags = [0] * len(w)
        T = t.upper()
        co, ad, da = ((e.get(k) or '').upper() for k in ('company', 'address', 'date'))
        if (
            co
            and len(T) > 3
            and fuzz.partial_ratio(T, co) > 90
            and len(T) <= len(co) * 1.2
            and y0 < H * 0.4
        ):
            tags = [FI['seller_name']] * len(w)
        elif (
            ad
            and len(T) > 4
            and fuzz.partial_ratio(T, ad) > 86
            and len(T) <= len(ad) * 1.1
            and y0 < H * 0.45
        ):
            tags = [FI['seller_address']] * len(w)
        elif da and da in T:
            dw = da.split()
            for i in range(len(w)):
                if w[i].upper().strip(',:') in dw or da in w[i].upper():
                    tags[i] = FI['date']
        # name shares its line with something else: 'ABC SDN BHD (12345-X)'
        if co and not any(tags) and len(T) > len(co) and y0 < H * 0.4:
            m = fuzz.partial_ratio_alignment(co, T, score_cutoff=88)
            if m:
                c = 0
                for i, q in enumerate(w):
                    if min(c + len(q), m.dest_end) - max(c, m.dest_start) > len(q) * 0.6:
                        tags[i] = FI['seller_name']
                    c += len(q) + 1
        segs.append(dict(text=t, tags=tags, quad=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    tot = (e.get('total') or '').replace('RM', '').replace('$', '').strip()
    if tot:
        c = [
            (i, j)
            for i, s in enumerate(segs)
            for j, w in enumerate(s['text'].split(' '))
            if w.replace('RM', '').strip('$: ') == tot
        ]

        def near(i):
            y = segs[i]['quad'][0][1]
            h = segs[i]['quad'][2][1] - y
            row = ' '.join(s['text'].upper() for s in segs if abs(s['quad'][0][1] - y) < h * 0.6)
            return 'TOTAL' in row and 'SUB' not in row

        for i, j in [q for q in c if near(q[0])] or c[:1]:
            segs[i]['tags'][j] = FI['total']
    if len(segs) <= 4:
        return None
    b, z = fit(a)
    [s.update(quad=(np.float32(s['quad']) * z).tolist()) for s in segs]
    return dict(
        img=enc(b),
        segs=segs,
        known=[
            FI[k]
            for k in ('seller_name', 'seller_address', 'date', 'total')
            if any(FI[k] in q['tags'] for q in segs)
        ],
        gt=e,
        id=key,
    )


CM = {
    'menu.nm': 'item_desc',
    'menu.cnt': 'item_qty',
    'menu.unitprice': 'item_price',
    'menu.price': 'item_amount',
    'sub_total.subtotal_price': 'subtotal',
    'sub_total.tax_price': 'tax',
    'sub_total.discount_price': 'discount',
    'total.total_price': 'total',
}


def cord(split):
    import pyarrow.parquet as pq

    out = []
    for f in sorted(glob.glob(f'real/cord-v2/**/*{split}*.parquet', recursive=True)):
        for r in pq.read_table(f).to_pylist():
            a = gray(r['image']['bytes'])
            g = json.loads(r['ground_truth'])
            segs = []
            seen = set()
            for l in g['valid_line']:
                ws = [
                    (
                        gen.clean(w['text']),
                        np.float32(
                            [[w['quad'][f'x{i}'], w['quad'][f'y{i}']] for i in (1, 2, 3, 4)]
                        ),
                        w.get('is_key'),
                    )
                    for w in l['words']
                ]
                ws = [w for w in ws if w[0]]
                fld = CM.get(l['category'], 'O')
                cur = None
                for t, q, key in ws:
                    tg = 0 if key else FI[fld]
                    if fld == 'item_desc' and not key and l['group_id'] not in seen:
                        tg = FI['item_desc_first']
                        seen.add(l['group_id'])
                    h = max(4, q[3][1] - q[0][1])
                    tags = [tg] + [FI['item_desc'] if tg == FI['item_desc_first'] else tg] * (
                        len(t.split(' ')) - 1
                    )
                    if (
                        cur
                        and abs(q[0][1] - cur['quad'][1][1]) < h * 0.5
                        and -h < q[0][0] - cur['quad'][1][0] < h * 1.1
                    ):
                        cur['text'] += ' ' + t
                        cur['tags'] += tags
                        cur['quad'][1] = q[1].tolist()
                        cur['quad'][2] = q[2].tolist()
                    else:
                        cur = dict(text=t, tags=tags, quad=q.tolist())
                        segs.append(cur)
            if len(segs) > 3:
                b, z = fit(a)
                [s.update(quad=(np.float32(s['quad']) * z).tolist()) for s in segs]
                out.append(
                    dict(
                        img=enc(b),
                        segs=segs,
                        known=[FI[k] for k in set(CM.values()) | {'item_desc_first'}],
                        gt=g['gt_parse'],
                    )
                )
    return out


if __name__ == '__main__':
    os.makedirs('pages', exist_ok=True)
    if sys.argv[1] == 'synth':
        with ProcessPoolExecutor(15) as ex:
            for k in ex.map(synth, range(int(sys.argv[2]))):
                print(k, end=' ', flush=True)
    elif sys.argv[1] == 'sroie':
        o = sroie('train')
        te = pickle.load(open('pages/sroie_test.pkl', 'rb'))
        k = lambda p: tuple(
            ''.join(filter(str.isalnum, str(p['gt'].get(q, '')).upper()))
            for q in ('company', 'date', 'total')
        )
        T = {k(p) for p in te}
        d = [p for p in o if k(p) in T]
        o = [p for p in o if k(p) not in T]
        print(
            'train pages',
            len(o),
            'dropped as possible test duplicates',
            len(d),
            '| lines with a comma',
            sum(',' in s['text'] for p in o for s in p['segs']),
            np.bincount(
                [t for p in o for q in p['segs'] for t in q['tags']], minlength=21
            ).tolist(),
        )
        pickle.dump(o, open('pages/sroie_train.pkl', 'wb'))
        [print('  ', s['text']) for s in o[0]['segs'][:6]]
    else:
        J = dict(
            sroie_train=(sroie, 'train'),
            sroie_test=(sroie, 'test'),
            cord_train=(cord, 'train'),
            cord_val=(cord, 'validation'),
            cord_test=(cord, 'test'),
        )
        for n, (f, s) in J.items():
            o = f(s)
            pickle.dump(o, open(f'pages/{n}.pkl', 'wb'))
            c = np.bincount(
                [t for p in o for q in p['segs'] for t in q['tags']], minlength=len(FIELDS)
            )
            print(n, len(o), {FIELDS[i]: int(v) for i, v in enumerate(c) if v}, flush=True)
