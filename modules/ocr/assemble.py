"""Tagged words -> the final JSON for one page: fields, items, charges, checks, warnings."""

import re
import numpy as np
from .checks import plus, repair
from .fields import FIELDS
from .numbers import DATE, digits, gstin, number, variants

FI = {f: i for i, f in enumerate(FIELDS)}
MULTI = ('seller_address', 'buyer_address', 'seller_name', 'buyer_name')
MONEY = ('subtotal', 'tax', 'discount', 'total')


def assemble(w, x, g, P, ls, wa=None):
    AL = {}

    def note(key, ix):  # remember the runner-up digits of single-word numbers
        d = [i for i in ix if re.search(r'\d', w[i])]
        if wa and len(d) == 1 and len(wa[d[0]]) == len(w[d[0]]):
            AL[key] = variants(w[d[0]], wa[d[0]])

    y = P.argmax(1)
    # '@35.50' is a price per unit
    y[[i for i in range(len(w)) if w[i][0] == '@' and y[i] == FI['item_amount']]] = FI['item_price']
    cy = (x[:, 1] + x[:, 3]) / 2
    hh = x[:, 3] - x[:, 1]
    h = np.median(hh)
    cf = P.max(1) * np.float32([ls[i]['conf'] for i in g])
    F, conf = {}, {}
    for f in FIELDS[1:15]:
        k = np.flatnonzero(y == FI[f])
        if not len(k):
            continue
        G = {}
        for i in k:
            G.setdefault(g[i], []).append(i)
        L = sorted(G.values(), key=lambda v: (round(float(cy[v[0]] / h)), x[v[0], 0]))
        if f in MULTI:  # follow neighbouring lines from the most certain one
            b = max(L, key=lambda v: cf[v].sum())
            keep = [b]
            for _ in L:
                for v in L:
                    if v not in keep and any(
                        abs(cy[v[0]] - cy[u[0]]) < 2.4 * max(h, min(hh[v[0]], hh[u[0]]))
                        and x[v].min(0)[0] < x[u].max(0)[2] + 3 * h
                        and x[v].max(0)[2] > x[u].min(0)[0] - 3 * h
                        for u in keep
                    ):
                        keep.append(v)
            L = [v for v in L if v in keep][: 2 if f.endswith('name') else 7]
            t = ' '.join(' '.join(w[i] for i in v) for v in L)
            i = sum(L, [])
        else:
            i = max(L, key=lambda v: float(cf[v].mean()) + (0.02 * cy[v[0]] if f == 'total' else 0))
            t = ' '.join(w[j] for j in i)
        if f in MONEY:
            v = number([w[j] for j in i])
            if v is None:
                continue
            F[f] = v
            note(f, i)
        else:
            t = t.strip(' ,:;')
            if f in ('date', 'due_date'):
                t = digits(t)
                m = DATE.search(t)
                t = m[0] if m else t
            elif f in ('invoice_number', 'po_number'):
                t = digits(t)
            elif f.endswith('tax_id'):
                t = gstin(digits(t))[0]
            F[f] = t
        conf[f] = round(float(cf[i].mean()), 2)
    it = []
    first = sorted(np.flatnonzero(y == FI['item_desc_first']), key=lambda i: cy[i])
    if not first:
        first = sorted(
            {g[i]: i for i in reversed(np.flatnonzero(y == FI['item_desc']))}.values(),
            key=lambda i: cy[i],
        )
    A = [i for n, i in enumerate(first) if n == 0 or cy[i] - cy[first[n - 1]] > 0.5 * h]
    OWN = {}
    REAL = lambda q: any(
        re.search(r'\d', w[i]) for k in ('quantity', 'unit_price', 'amount') for i in q.get(k, [])
    )
    for turn in range(2 if A else 0):
        rows = [dict() for _ in A]
        ay = np.float32([cy[i] for i in A])
        COL = {}
        # one number per item in a column: pair them in order, whatever the tilt
        for f in (
            'item_qty',
            'item_price',
            'item_amount',
        ):
            c = []
            for i in sorted(
                (i for i in np.flatnonzero(y == FI[f]) if re.search(r'\d', w[i])),
                key=lambda i: cy[i],
            ):
                if c and cy[i] - np.mean([cy[j] for j in c[-1]]) < 0.5 * h:
                    c[-1].append(i)
                else:
                    c.append([i])
            if not c:
                continue
            m = np.float32([np.mean([cy[j] for j in q]) for q in c])
            if len(c) == len(A) and np.abs(m - ay - np.median(m - ay)).max() < 1.5 * h:
                t = range(len(c))
            else:
                e = m - ay[np.abs(m[:, None] - ay[None]).argmin(1)]
                e = np.median(e) if abs(np.median(e)) < h else 0
                t = np.maximum(0, np.searchsorted(ay, m - e + 0.55 * h) - 1)
            for q, n in zip(c, t):
                for j in q:
                    COL[j] = int(n)
        for i in sorted(range(len(w)), key=lambda i: (round(float(cy[i] / (h * 0.7))), x[i, 0])):
            f = FIELDS[y[i]]
            if not f.startswith('item_'):
                continue
            if OWN.get(i) == -1:
                continue
            n = (
                A.index(OWN[i])
                if i in OWN
                else COL.get(i, int(np.searchsorted(ay, cy[i] + 0.55 * h)) - 1)
            )
            n = max(n, 0)
            n = n if cy[i] - ay[n] < 6 * h else -1
            if n >= 0:
                rows[n].setdefault(
                    {
                        'item_desc_first': 'description',
                        'item_desc': 'description',
                        'item_code': 'code',
                        'item_qty': 'quantity',
                        'item_price': 'unit_price',
                        'item_amount': 'amount',
                    }[f],
                    [],
                ).append(i)
        # "items" without a single number: names of people, headings, wrapped descriptions
        bare = [n for n, q in enumerate(rows) if not REAL(q)]
        if turn or not bare or len(bare) == len(rows):
            break
        am = [number([w[i] for i in q['amount']]) for q in rows if 'amount' in q]
        tg = [F[k] for k in ('subtotal', 'total') if k in F] + (
            [F['total'] - F['tax']] if 'total' in F and 'tax' in F else []
        )
        sums = bool(am) and None not in am and any(abs(sum(am) - z) < 0.06 for z in tg)
        same = [
            abs(np.mean([cy[i] for i in q['amount']]) - ay[n]) < 0.7 * h
            for n, q in enumerate(rows)
            if 'amount' in q
        ]
        oneline = bool(same) and np.mean(same) > 0.6
        drop = set()
        for n in bare:
            if not sums and oneline and 0 < n < len(rows) - 1:
                continue  # probably a real item whose price could not be read: keep it and warn
            e = lambda k: [i for q in ('description', 'code') for i in rows[k].get(q, [])]
            me = e(n) or [A[n]]
            to = -1
            for k in (n - 1, n + 1) if not oneline or sums else (n - 1,):
                while 0 <= k < len(rows) and k in bare:
                    k += -1 if k < n else 1
                if (
                    0 <= k < len(rows)
                    and e(k)
                    and min(
                        abs(cy[i] - cy[j])
                        for i in me
                        for j in e(k)
                        + [t for q in ('quantity', 'amount') for t in rows[k].get(q, [])]
                    )
                    < 1.9 * h
                ):
                    to = A[k]
                    break
            drop.add(n)
            OWN.update({i: to for i in me})
        if not drop:
            break
        A = [a for n, a in enumerate(A) if n not in drop]
    if A:
        for r in rows:
            o = dict(description=' '.join(w[i] for i in r.get('description', [])))
            if 'code' in r:
                o['code'] = ' '.join(w[i] for i in r['code'])
            for k in ('quantity', 'unit_price', 'amount'):
                v = number([w[i] for i in r[k]]) if k in r else None
                if v is not None:
                    o[k] = v
                    note((len(it), k), r[k])
            it.append(o)
    extra = []  # service, delivery, rounding...: money that is neither item nor tax
    for i in range(len(w)):
        if (
            y[i] == 0
            and re.match(
                r'(service|svc|delivery|shipping|freight|packing|packaging|'
                r'handling|round|rounding|adj)',
                w[i],
                re.I,
            )
            and not any(abs(cy[i] - e[2]) < 0.5 * h for e in extra)
        ):
            q = (
                [
                    j
                    for j in range(len(w))
                    if abs(cy[j] - cy[i]) < 0.5 * h
                    and x[j, 0] > x[i, 2]
                    and re.fullmatch(r'\D{0,4}\d[\d.,]*', w[j])
                ]
                if len(ls[g[i]]['text'].split()) <= 6
                else []
            )
            v = number([w[max(q, key=lambda j: x[j, 0])]]) if q else None
            if v:
                extra.append(
                    (' '.join(w[j] for j in range(len(w)) if g[j] == g[i] and j not in q), v, cy[i])
                )
    gst = {}  # CGST + SGST (+ cess) without a 'total tax' line
    for i in range(len(w)):
        k = re.match(r'(CGST|SGST|UTGST|IGST|CESS)', w[i], re.I)
        if k and (not A or cy[i] > cy[A[-1]]):
            q = [
                j
                for j in range(len(w))
                if abs(cy[j] - cy[i]) < 0.5 * h
                and x[j, 0] > x[i, 2]
                and re.fullmatch(r'\D{0,4}\d[\d.,]*', w[j])
            ]
            v = number([w[max(q, key=lambda j: x[j, 0])]]) if q else None
            if v is not None:
                gst.setdefault(k[1].upper(), v)
    if gst:
        z = round(sum(gst.values()), 2)
        U_, T_ = F.get('subtotal'), F.get('total')
        fits = (
            U_
            and T_
            and any(
                abs(U_ - d + z + e - T_) < 0.06
                for d in {0, abs(F.get('discount', 0))}
                for e in plus([e[1] for e in extra][:4])
            )
        )
        if 'tax' not in F or (fits and len(gst) > 1 and F['tax'] in gst.values()):
            F['tax'] = z
            conf['tax'] = 0.9 if fits else 0.5
    # '#NS-2071' or 'Bill No 7734' that the tagger passed over
    if 'invoice_number' not in F and 'po_number' not in F:
        for l in ls:
            m = re.match(r'#\s?([A-Z0-9/-]*\d[\w/-]*)$', l['text']) or re.search(
                r'\b(?:invoice|bill|receipt|inv)\s*(?:no|number|num|#)'
                r'[\s.:#-]*([A-Z0-9][\w/-]*\d[\w/-]*)',
                l['text'],
                re.I,
            )
            if m:
                F['invoice_number'] = digits(m[1])
                conf['invoice_number'] = 0.6
                break
    V = {k: F[k] for k in MONEY if k in F}
    V['extra'] = [e[1] for e in extra][:4]
    V.update(
        {
            (i, k): o[k]
            for i, o in enumerate(it)
            for k in ('quantity', 'unit_price', 'amount')
            if k in o
        }
    )
    fixed = []
    for k, a, b in repair(V, AL, len(it)):
        if isinstance(k, str):
            F[k] = b
        else:
            it[k[0]][k[1]] = b
        fixed.append(
            dict(field=k if isinstance(k, str) else f'item {k[0]+1} {k[1]}', read=a, corrected_to=b)
        )
    T = ' '.join(l['text'] for l in ls)
    U = T.upper()
    S = re.search(r'₹|\bRs\.?|\bINR\b|\bUSD\b|\bEUR\b|\bGBP\b|\bRM\b|\bIDR\b|[$€£]', T)
    near = lambda a, b: abs(a - b) <= max(0.06, 0.011 * abs(b))
    ck = {}
    warn = []
    s = [i.get('amount') for i in it]
    if s and None not in s and (F.get('subtotal') or F.get('total')):
        ck['items_add_up'] = any(
            near(sum(s), z)
            for z in (F.get('subtotal'), F.get('total'), F.get('total', 0) - F.get('tax', 0))
            if z
        )
    if 'subtotal' in F and 'total' in F:
        ck['totals_add_up'] = any(
            near(F['subtotal'] - d + t + e, F['total'])
            for d in {0, abs(F.get('discount', 0))}
            for t in {0, F.get('tax', 0)}
            for e in plus(V['extra'])
        )
    for i, o in enumerate(it):
        if {'quantity', 'unit_price', 'amount'} <= set(o) and not near(
            o['quantity'] * o['unit_price'], o['amount']
        ):
            warn.append(f'item {i+1}: quantity x price does not equal amount')
    warn += [f'item {i+1}: no amount read' for i, o in enumerate(it) if 'amount' not in o]
    warn += (
        [f'low confidence: {f}' for f, c in conf.items() if c < 0.6]
        + ([] if ck.get('items_add_up', True) else ['line items do not add up to the total'])
        + ([] if ck.get('totals_add_up', True) else ['subtotal, tax and total do not add up'])
    )
    dt = (
        'purchase_order'
        if 'PURCHASE ORDER' in U and 'invoice_number' not in F
        else (
            'invoice'
            if 'INVOICE' in U and 'buyer_name' in F
            else (
                'receipt'
                if 'total' in F and 'buyer_name' not in F
                else 'invoice' if F else 'unknown'
            )
        )
    )
    if S:
        F['currency'] = {
            '₹': 'INR',
            'Rs': 'INR',
            'Rs.': 'INR',
            '$': 'USD',
            '€': 'EUR',
            '£': 'GBP',
            'RM': 'MYR',
        }.get(S[0], S[0])
    return dict(
        doc_type=dt,
        fields=F,
        confidence=conf,
        items=it,
        checks=ck,
        warnings=warn,
        **(dict(other_charges=[dict(label=a, amount=b) for a, b, _ in extra]) if extra else {}),
        **(dict(corrected=fixed) if fixed else {}),
    )
