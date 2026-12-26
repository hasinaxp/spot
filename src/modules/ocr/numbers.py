"""Turning read characters into numbers, dates and GST ids, and settling look-alike characters."""

import re
from .fields import CHARS

DG = [CHARS.index(str(i)) + 1 for i in range(10)]
DATE = re.compile(
    # 31/12/2025, 2025-12-31
    r"\d{1,4}\s?[-/.]\s?\d{1,2}\s?[-/.]\s?\d{2,4}"
    # 31st Dec 2025
    r"|\d{1,2}(?:st|nd|rd|th)?[-\s/.,]*"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"[-\s/.,']*\d{2,4}"
    # Dec 31, 2025
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"[-\s/.,]*\d{1,2}(?:st|nd|rd|th)?[-\s/.,]+\d{2,4}",
    re.I,
)
GS = re.compile(r'\b[0-9A-Z]{15}\b')
T2D = dict(O='0', Q='0', D='0', I='1', L='1', Z='2', S='5', B='8', G='6', A='4')
T2L = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '6': 'G', '4': 'A'}


def num(t):
    """'1,23,456.00' '25.000' 'Rs. 1 200,50' -> float"""
    m = re.search(r'\d[\d.,]*', t.replace(' ', ''))
    if not m:
        return None
    s = m[0].rstrip('.,')
    k = max(s.rfind('.'), s.rfind(','))
    v = re.sub('[.,]', '', s)
    if k >= 0 and len(s) - k - 1 in (1, 2):
        v = re.sub('[.,]', '', s[:k]) + '.' + s[k + 1 :]
    v = float(v)
    return -v if re.match(r'\s*[(-]', t) else v


def digits(t):
    """look-alike letters inside a number: 79l28264 -> 79128264, 1O0 -> 100. Only touches
    letters sitting between/next to digits in mostly-digit words
    """

    def f(m):
        w = m[0]
        k = sum(c.isdigit() for c in w)
        if k < 2 or k < 0.6 * sum(c.isalnum() for c in w):
            return w
        w = re.sub(r'(?<=[\dl|-])[l|](?=[\dl|.,-]|$)|^[l|](?=[\dl|])', '1', w)
        return re.sub(r'(?<=\d)[Oo](?=[\d.,]|$)', '0', w)

    return re.sub(r'\S+', f, t)


def number(ws):
    """words of one cell -> number; joins '$ 7,50' and '1 234,56' but not two neighbouring
    amounts
    """
    ws = re.sub(r'([.,]\d{3}) (\d{2})$', r'\1.\2', ' '.join(ws)).split()  # 98,188 80 -> 98,188.80
    ws = re.sub(r'(\d)\s?[.,)]\s?(\d{3})(?=\s|$)', r'\1,\2', digits(' '.join(ws))).split()
    ws = [w for w in ws if re.search(r'\d', w)]
    if not ws:
        return None
    t = ws[0]
    for w in ws[1:]:
        if re.fullmatch(r'\D*\d{1,3}( ?\d{3})*', t) and re.fullmatch(r'\d{3}([.,]\d{1,2})?', w):
            t += w
        else:
            break
    return num(t)


def alts(t, k, e):
    """for every character read: the second-best digit there and how much less likely it is
    (ratio 0..1)
    """
    r = []
    for v in e:
        d = t[v, DG].copy()
        c = CHARS[k[v] - 1]
        if c.isdigit():
            d[int(c)] = 0
        r.append((int(d.argmax()), float(d.max() / t[v, k[v]])))
    return r


def variants(w, al, lim=0.002):
    """numbers this word could be if ONE doubtful digit were misread: [(value, plausibility)]"""
    v0 = number([w])
    o = []
    for i, (c, (d, p)) in enumerate(zip(w, al)):
        if (
            c.isdigit()
            or (
                c.isalpha()
                and re.match(r'[\d,.]*\d', w[i + 1 :])
                and not re.search(r'[A-Za-z]', w[i + 1 :])
                and not re.search(r'[A-Za-z]', w[:i])
            )
        ) and p > lim:
            v = number([w[:i] + str(d) + w[i + 1 :]])
            if v is not None and v != v0:
                o.append((v, p))
    return sorted(o, key=lambda q: -q[1])


def gstin(t):
    """Indian GST number: digits and letters have fixed places (22AAAAA0000A1Z5), so look-alikes
    can be settled. -> (text, check digit ok)
    """
    A = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'

    def good(g):
        n = sum(
            divmod(A.index(c) * (1 + i % 2), 36)[0] + divmod(A.index(c) * (1 + i % 2), 36)[1]
            for i, c in enumerate(g[:14])
        )
        return A[(36 - n % 36) % 36] == g[14]

    u = re.sub(r'\s', '', t).upper()
    m = re.search(r'[0-9A-Z]{15}$', u)
    if not m:
        return t, None
    g = list(m[0])
    for i, c in enumerate(g):
        if i in (0, 1, 7, 8, 9, 10):
            g[i] = T2D.get(c, c)
        elif i in (2, 3, 4, 5, 6, 11):
            g[i] = T2L.get(c, c)
        elif i == 13 and c in '2Z':
            g[i] = 'Z'
    g = ''.join(g)
    if (
        not re.fullmatch(r'\d\d[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]', g)
        or not 1 <= int(g[:2]) <= 38
        and int(g[:2]) not in (97, 99)
    ):
        return t, None
    if not good(g):
        # the two free places: accept a look-alike only if the check digit then agrees
        for i in (
            12,
            14,
        ):
            # place 13 is nearly always a digit: never turn a digit into a letter there
            q = T2D.get(g[i]) or (T2L.get(g[i]) if i == 14 else None)
            if q and good(g[:i] + q + g[i + 1 :]):
                return g[:i] + q + g[i + 1 :], True
    return g, good(g)
