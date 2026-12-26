"""Literal (CTC) recogniser vs intended text: finds repeats/fragments that Whisper silently
tidies away.
CTC writes down what it hears, so extra words next to a similar word = a stutter.
"""

import re
import difflib
import numpy as np
import torch
import torchaudio

_m = {}


def heard(x24):
    """24k float array -> literal English transcript, words with (start, end) seconds"""
    if not _m:
        b = torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H
        _m['m'] = (
            b.get_model().eval().to('cuda' if torch.cuda.is_available() else 'cpu').half()
            if torch.cuda.is_available()
            else b.get_model().eval()
        )
        _m['l'] = b.get_labels()
    m, L = _m['m'], _m['l']
    p = next(m.parameters())
    x = torchaudio.functional.resample(torch.from_numpy(np.asarray(x24, np.float32)), 24000, 16000)
    x = (x - x.mean()) / (x.std() + 1e-5)
    with torch.inference_mode():
        i = m(x[None].to(p.device, p.dtype))[0][0].argmax(-1).cpu().tolist()
    out, cur, prev, st = [], '', 0, 0
    for t, c in enumerate(i + [L.index('|')]):
        if c != prev and c != 0:
            if L[c] == '|':
                if cur:
                    out.append((cur.lower(), st * 0.02, t * 0.02))
                    cur = ''
            else:
                if not cur:
                    st = t
                cur += L[c]
        prev = c
    return out


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def stutters(text, h):
    """-> list of extra heard words that repeat (or are a fragment of) a neighbour, given the
    intended text
    """
    a, b = words(text), [w for w, *_ in h]
    bad = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == 'equal' or (j2 - j1) <= (i2 - i1):
            continue
        joined = ''.join(b[j1:j2])
        if sim(joined, ''.join(a[i1:i2])) > 0.8:
            continue  # same sounds, just split differently
        for j in range(j1, j2):
            near = b[max(0, j - 2) : j] + b[j + 1 : j + 3]
            if any(
                w == b[j]
                or (len(b[j]) < len(w) and w.startswith(b[j]))
                or (min(len(w), len(b[j])) > 2 and sim(w, b[j]) > 0.75)
                for w in near
            ):
                bad.append(b[j])
    return bad


def self_repeats(text):
    w = re.findall(r"[\w\u0900-\u0963']+", text.lower())
    return [
        a
        for a, b in zip(w, w[1:])
        if a == b and a not in ('that', 'had', 'बहुत', 'अलग', 'धीरे', 'कभी', 'साथ', 'क्या', 'जल्दी')
    ]
