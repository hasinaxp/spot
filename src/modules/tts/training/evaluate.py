"""Wavs + phoneme error rate as heard by Whisper (0 = perfect).

    PYTHONPATH=src python -m modules.tts.training.evaluate ckpt/base.pt ckpt/voc.pt samples/base
"""

import sys
import os
import re
import numpy as np
import torch
import soundfile as sf
from .. import frontend as F, synth
from faster_whisper import WhisperModel

T = [
    "Main kal office ja raha hoon, but the main problem is budget.",
    "Yaar mujhe samajh nahi aaya ki tum kya bol rahe ho.",
    "Computers are basically machines that allow us to do computation.",
    "Is code ko run karne ke liye pehle Python install karna padega.",
    "I think we should evolve with technology and learn new things every day.",
    "Kya aap mujhe do minute de sakte ho? Mujhe ek important baat karni hai.",
    "Hello doston, aaj hum baat karenge compiler ke baare mein.",
    "The weather was beautiful, so we decided to walk to the station.",
]


def per(a, b):
    a, b = (re.sub(r'[ˈˌː.,!?\s\u0303]', '', F.encode(t)[2]) for t in (a, b))
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1] / len(a)


if __name__ == '__main__':
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    synth.export(sys.argv[1], sys.argv[2], out + '/voice.pt')
    v = synth.Voice(out + '/voice.pt')
    torch.manual_seed(0)
    W = WhisperModel('large-v3', device='cuda', compute_type='int8_float16')
    E = []
    for i, t in enumerate(T):
        w = v(t)
        sf.write(f'{out}/{i}.wav', w, 24000)
        h = ' '.join(
            s.text
            for s in W.transcribe(
                f'{out}/{i}.wav',
                language='hi' if sum(l == F.HI for _, l in F.tokenize(t)) > 3 else 'en',
            )[0]
        )
        e = per(t, h)
        E.append(e)
        print(f'{e:.2f} {len(w)/24000:.1f}s | {t} | {h}')
    print('MEAN PER %.3f' % np.mean(E))
