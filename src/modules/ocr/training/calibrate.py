"""least-squares fit of true line size from the finder's core blobs, on training-side validation
pages
"""

import pickle
import glob
import cv2
import numpy as np
import torch
from .. import ops
from ..models import Finder

m = Finder()
m.load_state_dict(torch.load('ckpt/find.pt', map_location='cpu'))
m.eval().cuda()
P = (
    pickle.load(open('pages/sroie_train.pkl', 'rb'))[-40:]
    + pickle.load(open(sorted(glob.glob('pages/synth_*'))[-1], 'rb'))[:60]
    + pickle.load(open('pages/cord_val.pkl', 'rb'))[:40]
)
R = []
for p in P:
    a = cv2.imdecode(np.frombuffer(p['img'], 'u1'), 0)
    z = ops.scale_for(a)
    a = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    H, W = a.shape
    b = np.full((-(-H // 32) * 32, -(-W // 32) * 32), 255, 'u1')
    b[:H, :W] = a
    with torch.no_grad():
        pr = (
            m((torch.from_numpy(b)[None, None].cuda().float() - 127.5) / 64)
            .sigmoid()[0]
            .cpu()
            .numpy()
        )
    Q = [np.float32(s['quad']) * z for s in p['segs']]
    c = np.float32([q.mean(0) for q in Q])
    w = np.float32([np.linalg.norm(q[1] - q[0]) for q in Q])
    h = np.float32([np.linalg.norm(q[3] - q[0]) for q in Q])
    for x, y, rw, rh in ops.lines(pr, raw=True):
        i = int(np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y)))
        if (
            abs(c[i, 1] - y) < h[i] * 0.3
            and abs(c[i, 0] - x) < h[i] * 0.5
            and 0.6 < (rw + h[i] * 0.4) / w[i] < 1.4
        ):
            R.append((rw / 2, rh / 2, w[i] / 2, h[i] / 2))
R = np.float32(R)
A = np.linalg.lstsq(np.c_[R[:, 1], np.ones(len(R))], R[:, 3], rcond=None)[0]
Hh = R[:, 1] * A[0] + A[1]
B = np.linalg.lstsq(np.c_[Hh, np.ones(len(R))], R[:, 2] - R[:, 0], rcond=None)[0]
print(
    'matched',
    len(R),
    'A',
    A.round(3).tolist(),
    'B',
    B.round(3).tolist(),
    'height error before %.2f after %.2f'
    % (np.abs(R[:, 1] / 0.46 / R[:, 3] - 1).mean(), np.abs(Hh / R[:, 3] - 1).mean()),
)
