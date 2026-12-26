import torch
import torchaudio

SR, HOP, NFFT, NMEL = 24000, 256, 1024, 100
_m = {}


def mel(w):
    """[B,T] or [T] 24k audio -> log-mel [...,100,F]"""
    k = str(w.device)
    if k not in _m:
        _m[k] = torchaudio.transforms.MelSpectrogram(
            SR, NFFT, hop_length=HOP, n_mels=NMEL, power=1, center=True
        ).to(w.device)
    with torch.autocast(w.device.type, enabled=False):
        return _m[k](w.float()).clamp(min=1e-5).log()
