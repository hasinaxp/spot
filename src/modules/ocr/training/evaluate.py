"""End-to-end score on held-out REAL documents: page image in, JSON out.

    PYTHONPATH=src python -m modules.ocr.training.evaluate [n per set] [--torch]
"""

import os
import sys
import re
import json
import glob
import pickle
import time
import collections
import numpy as np
import cv2
from rapidfuzz import fuzz
from ..engine import Extractor
from .. import numbers as N
from multiprocessing.pool import ThreadPool

n = int(next((a for a in sys.argv[1:] if a.isdigit()), 400))
E = Extractor(
    os.environ.get('W'),
    torch_='--torch' in sys.argv,
    dev='cuda' if '--torch' in sys.argv else 'cpu',
)
dec = lambda b: cv2.imdecode(np.frombuffer(b, 'u1'), 0)
alnum = lambda s: re.sub(r'[^A-Z0-9]', '', str(s).upper())


def same(k, p, g):
    if p is None:
        return False
    if isinstance(g, float):
        return p is not None and not isinstance(p, str) and abs(abs(p) - abs(g)) < 0.011
    if 'address' in k or 'name' in k:
        # allow a couple of wrong characters in long text
        return fuzz.ratio(alnum(p), alnum(g)) >= 90
    return alnum(p) == alnum(g)


# SET=SROIE|CORD|Invoices runs one part, so parts can run side by side
ONLY = os.environ.get('SET', '')


def score(name, docs):
    if ONLY not in name:
        return
    turned = 0
    ok, tot, pred = collections.Counter(), collections.Counter(), collections.Counter()
    t = time.time()
    bad = []
    R = []
    for a, g, items in docs:
        r = E(a)
        R.append(r)
        turned += 'turned' in r
        for k, v in g.items():
            if v in (None, ''):
                continue
            tot[k] += 1
            p = r['fields'].get(k)
            pred[k] += p is not None
            s = same(k, p, v)
            ok[k] += s
            if not s and len(bad) < 400:
                bad.append((k, v, p))
        if items is not None:
            A = collections.Counter(round(abs(i['amount']), 2) for i in r['items'] if 'amount' in i)
            G = collections.Counter(items)
            tot['item_amounts'] += sum(G.values())
            ok['item_amounts'] += sum((A & G).values())
            pred['item_amounts'] += sum(A.values())
            tot['item_count_right'] += 1
            ok['item_count_right'] += len(r['items']) == len(items)
    print(
        f'\n## {name}: {len(docs)} documents, {(time.time()-t)/max(1,len(docs)):.2f} s '
        f'each, turned {turned}, corrections '
        f'{sum(len(q.get("corrected", [])) for q in R)}'
    )
    [
        print(
            f'   {k:18s} {ok[k]/tot[k]*100:5.1f}%  ({ok[k]}/{tot[k]}, answered {pred[k] or tot[k]})'
        )
        for k in tot
    ]
    tt = sum(v for k, v in tot.items() if 'item' not in k)
    print(
        f'   ALL HEADER FIELDS  '
        f'{sum(v for k, v in ok.items() if "item" not in k)/max(1,tt)*100:.1f}%'
    )
    import random

    random.Random(0).shuffle(bad)
    [print('      miss', k, '| want', str(g)[:60], '| got', str(p)[:60]) for k, g, p in bad[:12]]


def num(v):
    v = v[0] if isinstance(v, list) and v else v
    return N.num(str(v)) if v else None


S = [
    (
        dec(p['img']),
        dict(
            seller_name=p['gt'].get('company'),
            date=p['gt'].get('date'),
            seller_address=p['gt'].get('address'),
            total=num(p['gt'].get('total')),
        ),
        None,
    )
    for p in pickle.load(open('pages/sroie_test.pkl', 'rb'))[:n]
]
score('SROIE test (real scanned receipts)', S)
D = []
for p in pickle.load(open('pages/cord_test.pkl', 'rb'))[:n]:
    g = p['gt']
    m = g.get('menu', [])
    m = m if isinstance(m, list) else [m]
    q = lambda a, b: num((g.get(a) or {}).get(b)) if isinstance(g.get(a), dict) else None
    it = [num(i.get('price')) for i in m if isinstance(i, dict) and i.get('price')]
    D.append(
        (
            dec(p['img']),
            dict(
                subtotal=q('sub_total', 'subtotal_price'),
                tax=q('sub_total', 'tax_price'),
                total=q('total', 'total_price'),
            ),
            [round(abs(i), 2) for i in it if i is not None],
        )
    )
score('CORD test (real photographed receipts, with line items)', D)
import pyarrow.parquet as pq

D = []
for f in sorted(glob.glob('real/invoices-donut-data-v1/**/*.parquet', recursive=True)):
    if 'train' in f:
        continue
    for r in pq.read_table(f).to_pylist():
        g = json.loads(r['ground_truth'])['gt_parse']
        h = g.get('header')
        if not h:
            continue
        s = g.get('summary', {})
        D.append(
            (
                dec(r['image']['bytes']),
                dict(
                    invoice_number=h.get('invoice_no'),
                    date=h.get('invoice_date'),
                    seller_tax_id=h.get('seller_tax_id'),
                    buyer_tax_id=h.get('client_tax_id'),
                    total=num(s.get('total_gross_worth')),
                    subtotal=num(s.get('total_net_worth')),
                    tax=num(s.get('total_vat')),
                    _seller=h.get('seller'),
                    _buyer=h.get('client'),
                ),
                [
                    round(num(i.get('item_net_worth') or i.get('item_gross_worth')) or 0, 2)
                    for i in g.get('items', [])
                ],
            )
        )
D = [(a, {k: v for k, v in g.items() if k[0] != '_'}, i) for a, g, i in D[:n]]
score(
    'Invoices test (never trained on, but one page was looked at while improving the generator)', D
)
