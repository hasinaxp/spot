"""Listen back to each generated sentence and keep the cleanest of a few takes
(wrong/missing/repeated sounds, odd pauses).
"""

import re
import numpy as np
import torch
import torchaudio
from . import frontend as F


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def sounds(t):
    return re.sub(r'[ˈˌː.,!?\s\u0303]', '', F.encode(t)[2]) if t.strip() else ''


def pauses(x, text):
    """silent gaps over 0.4 s beyond the ones the punctuation explains"""
    n = 480
    k = len(x) // n
    e = 20 * np.log10(np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(1)) + 1e-6)
    q = ''.join('1' if v < np.percentile(e, 90) - 32 else '0' for v in e).strip('1')
    return max(0, len(re.findall('1{20,}', q)) - len(re.findall(r'[,.?!;:।…—]', text.strip()[:-1])))


class Judge:
    def __init__(s, size='small'):
        from faster_whisper import WhisperModel

        g = torch.cuda.is_available()
        s.m = WhisperModel(
            size, device='cuda' if g else 'cpu', compute_type='int8_float16' if g else 'int8'
        )

    def __call__(s, x, text):
        """0 = perfect; about the share of sounds that came out wrong, plus 0.1 per odd pause"""
        y = torchaudio.functional.resample(
            torch.from_numpy(np.asarray(x, np.float32)), 24000, 16000
        ).numpy()
        hi = sum(l == F.HI for _, l in F.tokenize(text)) > 3
        h = ' '.join(
            z.text
            for z in s.m.transcribe(
                y,
                language='hi' if hi else 'en',
                beam_size=1,
                condition_on_previous_text=False,
                without_timestamps=True,
            )[0]
        )
        a, b = sounds(text), sounds(h)
        return ed(a, b) / max(1, len(a)) + 0.1 * pauses(x, text), h


def best(voice, judge, text, takes=3, good=0.04, **k):
    r = []
    for _ in range(takes):
        x = voice.say(text, **k)
        c, h = judge(x, text)
        r.append((c, x))
        if c <= good:
            break
    return min(r, key=lambda t: t[0])[1], [round(c, 3) for c, _ in r]
