"""ckpt/*.pt -> artifacts/ocr/*.onnx, and checks both give the same numbers"""

import torch
import numpy as np
import os
import onnxruntime as o
from ..models import *
from ...common.paths import OCR_DIR

os.makedirs(OCR_DIR, exist_ok=True)
N = 24
T = torch
J = dict(
    find=(
        Finder,
        (T.rand(1, 1, 640, 480),),
        ['x'],
        dict(x={2: 'h', 3: 'w'}),
        (T.rand(1, 1, 1280, 928),),
    ),
    read=(
        Reader,
        (T.rand(2, 1, 32, 256), T.ones(2, 64).bool()),
        ['x', 'mask'],
        dict(x={0: 'b', 3: 'w'}, mask={0: 'b', 1: 't'}),
        (T.rand(5, 1, 32, 488), T.ones(5, 122).bool()),
    ),
    read2=(
        SmallReader,
        (T.rand(2, 1, 32, 256), T.ones(2, 64).bool()),
        ['x', 'mask'],
        dict(x={0: 'b', 3: 'w'}, mask={0: 'b', 1: 't'}),
        (T.rand(5, 1, 32, 488), T.ones(5, 122).bool()),
    ),
    tag=(
        Tagger,
        (T.ones(1, N, 20).long(), T.rand(1, N, 4), T.arange(N)[None], T.ones(1, N).bool()),
        ['ch', 'box', 'seg', 'mask'],
        dict(ch={1: 'n'}, box={1: 'n'}, seg={1: 'n'}, mask={1: 'n'}),
        (
            T.randint(0, 90, (1, 77, 20)),
            T.rand(1, 77, 4),
            T.arange(77)[None] // 3,
            T.ones(1, 77).bool(),
        ),
    ),
)
for n, (M, x, names, dyn, y) in J.items():
    m = M()
    m.load_state_dict(torch.load(f'ckpt/{n}.pt', map_location='cpu'))
    m.eval()
    f = f'{OCR_DIR}/{n}.onnx'
    torch.onnx.export(
        m,
        x,
        f,
        input_names=names,
        output_names=['y'],
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
    )
    s = o.InferenceSession(f, providers=['CPUExecutionProvider'])
    r = s.run(None, {k: v.numpy() for k, v in zip(names, y)})[0]
    with torch.no_grad():
        q = m(*y).numpy()
    print(n, 'max difference %.5f' % np.abs(r - q).max(), '%.1f MB' % (os.path.getsize(f) / 1e6))
