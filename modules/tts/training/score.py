import json
import glob
import numpy as np
import torch
import torchaudio
import re
import os
from transformers import AutoFeatureExtractor, WavLMForXVector

n = 'microsoft/wavlm-base-plus-sv'
fe = AutoFeatureExtractor.from_pretrained(n)
m = WavLMForXVector.from_pretrained(n).eval().cuda()
R = []
rs = torchaudio.transforms.Resample(24000, 16000)
for j in sorted(glob.glob('data/voice_*.jsonl'), key=lambda f: int(re.findall(r'\d+', f)[-1])):
    w = np.fromfile(j[:-6] + '.wav16', '<i2').astype('f4') / 32768
    for k, l in enumerate(open(j)):
        r = json.loads(l)
        a = w[r['off'] : r['off'] + r['n']]
        x = rs(torch.from_numpy(a))
        L = len(a) // 480
        e = 20 * np.log10(np.sqrt((a[: L * 480].reshape(L, 480) ** 2).mean(1)) + 1e-6)
        sp = np.percentile(e, 85)
        fl = np.percentile(e, 4)
        S = (
            torch.stft(
                torch.from_numpy(a), 1024, 256, window=torch.hann_window(1024), return_complex=True
            )
            .abs()
            .pow(2)
            .numpy()
        )
        v = S.sum(0) > np.percentile(S.sum(0), 50)
        P = S[:, v].mean(1)
        f = np.arange(513) * 24000 / 1024
        bd = lambda lo, hi: 10 * np.log10(P[(f >= lo) & (f < hi)].sum() + 1e-12)
        f0 = torchaudio.functional.detect_pitch_frequency(
            x, 16000, freq_low=65, freq_high=300
        ).numpy()
        f0 = np.median(f0)
        with torch.no_grad():
            q = (
                torch.nn.functional.normalize(
                    m(
                        **{
                            a_: b.cuda()
                            for a_, b in fe(
                                x.numpy(), sampling_rate=16000, return_tensors='pt'
                            ).items()
                        }
                    ).embeddings[0],
                    dim=0,
                )
                .cpu()
                .numpy()
                if len(x) > 8000
                else np.zeros(512)
            )
        sec = r['n'] / 24000
        voiced = (e > sp - 30).mean() * sec
        R.append(
            dict(
                file=os.path.basename(j)[6:-6],
                k=k,
                sec=sec,
                loud=sp,
                snr=sp - fl,
                tilt=bd(3000, 8000) - bd(200, 1000),
                air=bd(8000, 11500) - bd(200, 1000),
                rate=len(r['ids']) / 2 / max(voiced, 0.2),
                f0=float(f0),
                clip=float((np.abs(a) > 0.985).mean()),
                emb=q.tolist(),
                text=r['text'][:60],
            )
        )
json.dump(R, open('logs/score.json', 'w'), default=float)
E = np.array([r['emb'] for r in R])
c = E.mean(0)
for _ in range(3):
    s = E @ c / np.linalg.norm(c)
    c = E[s > np.percentile(s, 30)].mean(0)
for r, z in zip(R, E @ c / np.linalg.norm(c)):
    r['sim'] = float(z)
K = ('sec', 'loud', 'snr', 'tilt', 'air', 'rate', 'f0', 'sim')
print('file clips min |', '  '.join(K))
for f in dict.fromkeys(r['file'] for r in R):
    q = [r for r in R if r['file'] == f]
    print(
        f'{f:>3} {len(q):4d} {sum(r["sec"] for r in q)/60:5.1f} |',
        '  '.join(f'{np.median([r[k] for r in q]):.2f}±{np.std([r[k] for r in q]):.2f}' for k in K),
    )
[r.pop('emb') for r in R]
json.dump(R, open('logs/score.json', 'w'), default=float)
