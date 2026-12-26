"""Image geometry shared by training and inference."""

import numpy as np
import cv2


def crop(a, q, h=32, maxw=1024, pad=0.08):
    """straighten one line (quad: tl,tr,br,bl) to a 32 px high strip"""
    q = np.float32(q)
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    hh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]), 1)
    W = int(np.clip(round(w / hh * h), 8, maxw))
    p = pad * h
    M = cv2.getPerspectiveTransform(q, np.float32([[p, p], [W - p, p], [W - p, h - p], [p, h - p]]))
    return cv2.warpPerspective(
        a,
        M,
        (W, h),
        flags=cv2.INTER_AREA if hh > h * 1.4 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def scale_for(a):
    """working scale: long side 1280 for pages, narrower receipts get enough pixels across"""
    H, W = a.shape
    return min(1280 / max(H, W) if H < 1.9 * W else 640 / W, 2400 / max(H, W), 2.0)


def core(q, r=0.27):
    """shrink a line quad to its core so neighbouring lines never touch"""
    q = np.float32(q)
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    w = max(np.linalg.norm(q[1] - q[0]), 1e-3)
    v = (q[3] - q[0] + q[2] - q[1]) / 2 * r
    u = (q[1] - q[0]) / w * min(h * 0.2, w * 0.25)
    return np.float32([q[0] + v + u, q[1] + v - u, q[2] - v - u, q[3] - v + u])


# core -> full line size in half-res pixels, measured by calibrate.py
A, B = (1.741, 0.279), (
    0.242,
    0.336,
)


def lines(prob, thr=0.4, minscore=0.55, r=0.27, raw=False):
    """probability map (half res) -> line quads in input pixels, undoing core()"""
    b = (prob > thr).astype('u1')
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < 6 or w < 3:
            continue
        m = lab[y : y + h, x : x + w] == i
        if prob[y : y + h, x : x + w][m].mean() < minscore:
            continue
        ys, xs = np.nonzero(m)
        (cx, cy), (rw, rh), an = cv2.minAreaRect(np.float32(np.c_[xs + x, ys + y]))
        if an > 45:
            an -= 90
            rw, rh = rh, rw
        if an < -45:
            an += 90
            rw, rh = rh, rw
        if rw < rh * 1.5:
            an = 0.0
            # tiny blobs: angle is meaningless
            rw, rh, cx, cy = (
                w - 1,
                h - 1,
                x + (w - 1) / 2,
                y + (h - 1) / 2,
            )
        if raw:
            out.append((cx * 2 + 1, cy * 2 + 1, rw * 2, rh * 2))
            continue
        H = max(3.0, rh * A[0] + A[1])
        W = max(3.0, rw + H * B[0] + B[1])
        t = np.deg2rad(an)
        u = np.float32([np.cos(t), np.sin(t)])
        v = np.float32([-u[1], u[0]])
        c = np.float32([cx + 0.5, cy + 0.5])
        out.append(
            (
                np.float32(
                    [
                        c - u * W / 2 - v * H / 2,
                        c + u * W / 2 - v * H / 2,
                        c + u * W / 2 + v * H / 2,
                        c - u * W / 2 + v * H / 2,
                    ]
                )
                * 2
            )
        )
    return out
