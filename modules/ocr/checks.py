"""Do the sums on a bill hold, and can one doubtful digit explain a sum that does not?"""


def plus(e):
    """every total the extra charges can add up to; a rounding line may count either way"""
    r = {0.0}
    for v in e or []:
        r |= {round(a + z, 2) for a in r for z in (v, -v) if z > 0 or abs(v) < 1}
    return r


def rules(V, n):
    """which sums hold? V: {'total': .., (item, 'amount'): ..}. -> {rule: True/False}, only
    rules whose numbers are all present
    """
    near = lambda a, b: abs(a - b) <= max(0.021, 2e-5 * abs(b))
    R = {}
    g = V.get
    for i in range(n):
        q, p, a = (g((i, k)) for k in ('quantity', 'unit_price', 'amount'))
        if None not in (q, p, a):
            R[f'item {i+1}'] = near(q * p, a)
    A = [g((i, 'amount')) for i in range(n)]
    T, U = g('total'), g('subtotal')
    x = abs(g('discount') or 0)
    t = g('tax')
    if A and None not in A and (U or T):
        R['items'] = any(near(sum(A), z) for z in (U, T, (T or 0) - (t or 0)) if z)
    if U and T:
        R['totals'] = any(
            near(U - d + v + e, T) for d in {0, x} for v in {0, t or 0} for e in plus(g('extra'))
        )
    return R


def repair(V, alt, n):
    """change ONE doubtful digit at a time, only if that makes a failing sum work and breaks none"""
    log = []
    for _ in range(5):
        R = rules(V, n)
        bad = [k for k, v in R.items() if not v]
        if not bad:
            break
        C = []
        for k, vs in alt.items():
            if k not in V:
                continue
            for v, p in vs:
                Q = rules({**V, k: v}, n)
                fix = sum(bool(Q.get(b)) for b in bad)
                if fix and all(Q.get(b, True) for b, ok in R.items() if ok):
                    C.append((fix, p, k, v))
        C.sort(key=lambda c: (-c[0], -c[1]))
        if not C or (len(C) > 1 and C[1][0] == C[0][0] and C[1][1] > 0.4 * C[0][1]):
            break  # nothing fits, or two equally good explanations: leave it
        _, p, k, v = C[0]
        log.append((k, V[k], v))
        V[k] = v
        alt[k] = []
    return log
