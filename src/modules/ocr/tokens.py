"""Lines -> words with positions, identical for training and inference."""

import numpy as np
from .fields import CHARS

CI = {c: i + 1 for i, c in enumerate(CHARS)}
UNK = len(CHARS) + 1
L = 20


def geometry(quads):
    """undo page tilt; units = width of the text area, origin = its top left"""
    q = np.float32(quads).reshape(-1, 4, 2)
    w = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    a = np.arctan2(q[:, 1, 1] - q[:, 0, 1], q[:, 1, 0] - q[:, 0, 0])
    k = w >= np.quantile(w, 0.5)
    t = -np.median(a[k])
    R = np.float32([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    p = q @ R
    lo = p.reshape(-1, 2).min(0)
    W = max(1.0, np.ptp(p[..., 0]))
    p = (p - lo) / W
    return np.c_[
        (p[:, 0, 0] + p[:, 3, 0]) / 2,
        (p[:, 0, 1] + p[:, 1, 1]) / 2,
        (p[:, 1, 0] + p[:, 2, 0]) / 2,
        (p[:, 2, 1] + p[:, 3, 1]) / 2,
    ]


def words(texts, quads, tags=None):
    g = geometry(quads)
    W, X, S, T = [], [], [], []
    for i, (t, b) in enumerate(zip(texts, g)):
        n = max(1, len(t))
        c = 0
        for j, w in enumerate(t.split(' ')):
            if w:
                W.append(w)
                X.append(
                    [
                        b[0] + (b[2] - b[0]) * c / n,
                        b[1],
                        b[0] + (b[2] - b[0]) * (c + len(w)) / n,
                        b[3],
                    ]
                )
                S.append(i)
                T.append(tags[i][j] if tags else 0)
            c += len(w) + 1
    return W, np.float32(X).reshape(-1, 4), np.int64(S), np.int64(T)


def chars(w):
    w = w if len(w) <= L else w[: L - 6] + w[-6:]
    r = [CI.get(c, UNK) for c in w]
    return r + [0] * (L - len(r))
