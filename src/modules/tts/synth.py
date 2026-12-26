"""The finished voice: text -> audio.

Pack two training checkpoints into one voice file:
    PYTHONPATH=src python -m modules.tts.synth ckpt/ft.pt ckpt/voc_ft.pt artifacts/tts/voice.pt
"""

import re
import sys
import torch
import numpy as np
from . import frontend as F
from .audio import SR
from .model import TTS, Vocoder
from ..common.paths import VOICE, need


def export(a, v, out):
    a, v = (torch.load(f, map_location='cpu', weights_only=False) for f in (a, v))
    m = a['ema']
    m['spk.weight'] = m['spk.weight'][:1].clone()  # keep only your voice
    torch.save(
        dict(
            tts={k: x.half() if x.is_floating_point() else x for k, x in m.items()},
            cfg=dict(a['cfg'], nspk=1),
            voc={k: x.half() for k, x in v['ema'].items()},
            vcfg=v['cfg'],
            vocab=F.VOCAB,
        ),
        out,
    )


class Voice:
    def __init__(s, path=None, dev=None):
        s.dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
        d = torch.load(need(path or VOICE), map_location='cpu', weights_only=True)
        assert d['vocab'] == F.VOCAB
        s.t = TTS(**d['cfg'])
        s.t.load_state_dict(d['tts'])
        s.v = Vocoder(**d['vcfg'])
        s.v.load_state_dict(d['voc'])
        s.t.float().eval().to(s.dev)
        s.v.float().eval().to(s.dev)

    @torch.inference_mode()
    def say(s, c, **k):
        ids, lg, _ = F.encode(c)
        return s.v(s.t.synth(ids, lg, 0, **k))[0].cpu().numpy()

    def stream(s, text, **k):
        """yield audio sentence by sentence, with story-like pauses"""
        for c, gap in chunks(text):
            yield np.concatenate([s.say(c, **k), np.zeros(int(gap * 24000), np.float32)])

    def __call__(s, text, **k):
        return np.concatenate(list(s.stream(text, **k)))


ABBR = {
    'mr': 'mister',
    'mrs': 'missus',
    'ms': 'miss',
    'dr': 'doctor',
    'st': 'saint',
    'prof': 'professor',
    'vs': 'versus',
    'etc': 'etcetera',
}


def chunks(text, limit=190):
    """text -> [(sentence, pause after it in seconds)]; long sentences split at commas,
    paragraphs and scene breaks pause longer
    """
    out = []
    text = re.sub(r'\b(Mr|Mrs|Ms|Dr|St|Prof|vs|etc)\.', lambda m: ABBR[m[1].lower()], text)
    text = re.sub(r'\.{2,}|…', '… ', text)
    text = re.sub(r'\s+-+\s+|--+', ' — ', text)
    for para in re.split(r'\n+', text):
        if not re.search(r'\w', para):
            if out and para.strip():
                out[-1] = (out[-1][0], 1.2)  # *** or --- scene break
            continue
        for sent in re.findall(r'(?:[^.!?।]|\.(?=\d))+(?:[.!?।]+["”’\')\]]*|$)', para):
            sent = sent.strip()
            if not re.search(r'\w', sent):
                continue
            parts, cur = [], ''
            for p in re.split(r'(?<=[,;:—…])\s+', sent):
                if cur and len(cur) + len(p) > limit:
                    parts.append(cur)
                    cur = p
                else:
                    cur = (cur + ' ' + p).strip()
            parts.append(cur)
            for i, p in enumerate(parts):
                if not re.search(r'\w', p):
                    continue
                last = i == len(parts) - 1
                q = p.rstrip('"”’\')] ')
                if last and q[-1:] == '…':
                    q = q[:-1] + '.'
                elif last and q[-1:] not in '.!?।':
                    q += '.'
                elif not last:
                    q = q.rstrip(',;:—… ') + ','
                out.append((q, 0.22 if last else 0.08))
        if out:
            out[-1] = (out[-1][0], max(out[-1][1], 0.55))
    if out:
        out[-1] = (out[-1][0], 0.1)
    return out


def speak_to_file(voice, text, out, takes=1, judge=None, progress=None, **k):
    """Speak text into a wav, written as it goes, so chapters of any length fit in memory. takes
    > 1 needs a retake.Judge.
    progress(done, total, seconds of audio) may return False to stop early. -> (seconds of
    audio, sentences re-recorded)
    """
    import soundfile as sf
    from . import retake

    cs = chunks(text)
    d = redo = 0
    if not cs:
        raise ValueError('nothing to read in that text')
    with sf.SoundFile(str(out), 'w', SR, 1) as f:
        for i, (c, gap) in enumerate(cs, 1):
            if judge and takes > 1:
                w, sc = retake.best(voice, judge, c, takes, **k)
                redo += len(sc) > 1
            else:
                w = voice.say(c, **k)
            w = np.concatenate([w, np.zeros(int(gap * SR), np.float32)])
            f.write(w)
            d += len(w) / SR
            if progress and progress(i, len(cs), d) is False:
                break
    return d, redo


if __name__ == '__main__':
    export(*sys.argv[1:4])
