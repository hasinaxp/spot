"""Small from-scratch TTS: text encoder + monotonic alignment + duration predictor +
flow-matching decoder.
"""

import math
import numpy as np
import numba
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .audio import NMEL


@numba.njit(cache=True)
def _mas(v, T, M):
    # v: [text, mel] log-likelihood -> durations of the best monotonic path
    q = np.full((T, M), -1e9, np.float32)
    q[0, 0] = v[0, 0]
    for m in range(1, M):
        for t in range(max(0, T - M + m), min(T, m + 1)):
            a = q[t, m - 1]
            b = q[t - 1, m - 1] if t else np.float32(-1e9)
            q[t, m] = v[t, m] + (a if a > b else b)
    d = np.zeros(T, np.int64)
    t = T - 1
    for m in range(M - 1, -1, -1):
        d[t] += 1
        if m and t and (t == m or q[t - 1, m - 1] > q[t, m - 1]):
            t -= 1
    return d


@numba.njit(parallel=True, cache=True)
def mas(v, tl, ml):
    out = np.zeros((v.shape[0], v.shape[1]), np.int64)
    for i in numba.prange(v.shape[0]):
        out[i, : tl[i]] = _mas(v[i], tl[i], ml[i])
    return out


def mask(l, n):
    return torch.arange(n, device=l.device)[None] < l[:, None]


def rope(n, d, dev):
    f = torch.outer(
        torch.arange(n, device=dev).float(), 1e4 ** (-torch.arange(0, d, 2, device=dev).float() / d)
    )
    return f.cos(), f.sin()


def rot(x, r):
    a, b = x.float().chunk(2, -1)
    c, s = r
    return torch.cat([a * c - b * s, a * s + b * c], -1).to(x.dtype)


class Block(nn.Module):
    """conv + attention + ffn; conditioned by adaLN-zero when c is given"""

    def __init__(s, d, h, k, cond=0, p=0.1):
        super().__init__()
        s.h = h
        s.p = p
        s.n = nn.ModuleList(nn.LayerNorm(d, elementwise_affine=not cond) for _ in range(3))
        s.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        s.pw = nn.Linear(d, d)
        s.qkv = nn.Linear(d, 3 * d)
        s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        # per-layer offset to one shared modulation
        s.ada = nn.Parameter(torch.zeros(9 * d)) if cond else None

    def forward(s, x, m, r, c=None):
        a = (c + s.ada)[:, None].chunk(9, -1) if c is not None else None

        def pre(i):
            y = s.n[i](x)
            return y * (1 + a[3 * i]) + a[3 * i + 1] if a else y

        def res(i, y):
            y = Fn.dropout(y, s.p, s.training)
            return y * a[3 * i + 2] if a else y

        mm = m[..., None]
        x = x + res(0, s.pw(Fn.gelu(s.dw((pre(0) * mm).transpose(1, 2)).transpose(1, 2))))
        B, T, D = x.shape
        q, k, v = s.qkv(pre(1)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        y = Fn.scaled_dot_product_attention(rot(q, r), rot(k, r), v, attn_mask=m[:, None, None])
        x = x + res(1, s.o(y.transpose(1, 2).reshape(B, T, D)))
        return (x + res(2, s.ff(pre(2)))) * mm


class TTS(nn.Module):
    def __init__(s, nvocab, nspk, de=256, le=6, dd=352, ld=8, ds=128):
        super().__init__()
        s.cfg = dict(nvocab=nvocab, nspk=nspk, de=de, le=le, dd=dd, ld=ld, ds=ds)
        s.emb = nn.Embedding(nvocab, de)
        s.lang = nn.Embedding(3, de)
        s.spk = nn.Embedding(nspk, ds)
        s.se = nn.Linear(ds, de)
        s.enc = nn.ModuleList(Block(de, 4, 5) for _ in range(le))
        s.mu = nn.Linear(de, NMEL)
        s.dp = nn.ModuleList(Block(de, 4, 3, p=0.2) for _ in range(2))
        s.dpo = nn.Linear(de, 1)
        s.dps = nn.Linear(ds, de)
        s.inp = nn.Linear(NMEL * 2 + de, dd)
        s.dec = nn.ModuleList(Block(dd, 4, 7, cond=dd, p=0.05) for _ in range(ld))
        s.te = nn.Sequential(nn.Linear(256, dd), nn.SiLU(), nn.Linear(dd, dd))
        s.sd = nn.Linear(ds, dd)
        s.ada = nn.Linear(dd, 9 * dd)
        nn.init.zeros_(s.ada.weight)
        nn.init.zeros_(s.ada.bias)
        s.on = nn.LayerNorm(dd)
        s.out = nn.Linear(dd, NMEL)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)
        for e in (s.emb, s.lang, s.spk):
            nn.init.normal_(e.weight, std=0.1)
        s.register_buffer('mean', torch.zeros(NMEL))
        s.register_buffer('std', torch.ones(NMEL))

    def encode(s, x, lg, tl, spk):
        m = mask(tl, x.shape[1])
        e = s.spk(spk)
        r = rope(x.shape[1], s.cfg['de'] // 4, x.device)
        h = (s.emb(x) + s.lang(lg)) * 4 + s.se(e)[:, None]
        for b in s.enc:
            h = b(h, m, r)
        d = h.detach() + s.dps(e.detach())[:, None]
        for b in s.dp:
            d = b(d, m, r)
        return h, s.mu(h), s.dpo(d)[..., 0], m, e

    def flow(s, x, t, mu, h, e, m):
        f = 1000 * t[:, None] * torch.exp(-math.log(1e4) * torch.arange(128, device=t.device) / 128)
        c = s.ada(Fn.silu(s.te(torch.cat([f.cos(), f.sin()], -1).to(h.dtype)) + s.sd(e)))
        y = s.inp(torch.cat([x, mu, h], -1))
        r = rope(x.shape[1], s.cfg['dd'] // 4, x.device)
        for b in s.dec:
            y = b(y, m, r, c)
        return s.out(s.on(y))

    def forward(s, x, lg, tl, y, ml, spk):
        """y: [B,M,100] raw log-mel"""
        y = (y - s.mean) / s.std
        h, mu, ld, tm, e = s.encode(x, lg, tl, spk)
        mm = mask(ml, y.shape[1])
        with torch.no_grad():
            u = mu.float()
            ll = -0.5 * (
                (u**2).sum(-1)[:, :, None] - 2 * u @ y.transpose(1, 2) + (y**2).sum(-1)[:, None]
            )
            d = torch.from_numpy(mas(ll.cpu().numpy(), tl.cpu().numpy(), ml.cpu().numpy())).to(
                x.device
            )
        df = d.clamp(min=1).float()
        # Poisson deviance: unbiased mean duration (log-MSE speaks too fast)
        l = ld.float().clamp(max=5.5)
        dl = 2 * ((l.exp() - df + df * (df.log() - l)) * tm).sum() / (df * tm).sum()
        ix = torch.stack(
            [
                Fn.pad(
                    torch.repeat_interleave(torch.arange(x.shape[1], device=x.device), di),
                    (0, y.shape[1] - int(di.sum())),
                )
                for di in d
            ]
        )
        g = lambda z: z.gather(1, ix[..., None].expand(-1, -1, z.shape[-1]))
        muy, hy = g(mu), g(h)
        n = mm.sum() * NMEL
        prior = (0.5 * (muy.float() - y) ** 2 * mm[..., None]).sum() / n
        t = torch.sigmoid(torch.randn(len(y), device=y.device))
        z = torch.randn_like(y)
        tt = t[:, None, None]
        keep = (torch.rand(len(y), device=y.device) > 0.1).float()[:, None, None]
        v = s.flow((1 - tt) * z + tt * y, t, muy * keep, hy * keep, e, mm)
        fl = ((v.float() - (y - z)) ** 2 * mm[..., None]).sum() / n
        return fl, prior, dl

    @torch.inference_mode()
    def synth(s, ids, langs, spk, steps=16, speed=1.0, cfg=1.5, temp=0.8):
        dev = s.mean.device
        x = torch.tensor([ids], device=dev)
        lg = torch.tensor([langs], device=dev)
        h, mu, ld, m, e = s.encode(
            x, lg, torch.tensor([len(ids)], device=dev), torch.tensor([spk], device=dev)
        )
        p = x[0]
        pu = (p >= 2) & (p <= 5)
        pu = pu | torch.roll(pu, 1) | (torch.arange(len(p), device=dev) == len(p) - 1)
        # only punctuation may hold a long pause
        cap = torch.where(pu, 45.0, torch.where(p == 1, 8.0, 24.0))
        c = (
            (torch.minimum(ld.float().exp(), cap) / speed)
            .clamp(0.5, 120)
            .cumsum(-1)
            .round()
            .long()[0]
        )
        d = torch.diff(c, prepend=c[:1] * 0)
        h, mu = (z.repeat_interleave(d, 1) for z in (h, mu))
        M = h.shape[1]
        mm = torch.ones(2, M, dtype=torch.bool, device=dev)
        y = torch.randn(1, M, NMEL, device=dev) * temp
        ts = 1 - torch.cos(torch.linspace(0, 1, steps + 1) * math.pi / 2)
        mu2, h2, e2 = torch.cat([mu, mu * 0]), torch.cat([h, h * 0]), e.expand(2, -1)
        for a, b in zip(ts[:-1], ts[1:]):
            v = s.flow(y.expand(2, -1, -1), torch.full((2,), float(a), device=dev), mu2, h2, e2, mm)
            y = y + float(b - a) * (v[1:] + cfg * (v[:1] - v[1:]))
        return (y * s.std + s.mean).transpose(1, 2)


class Vocoder(nn.Module):
    """Vocos-style: ConvNeXt on mel frames, inverse STFT to waveform."""

    def __init__(s, d=384, n=8):
        super().__init__()
        s.cfg = dict(d=d, n=n)
        s.i = nn.Conv1d(NMEL, d, 7, padding=3)
        s.n0 = nn.LayerNorm(d)
        s.dw = nn.ModuleList(nn.Conv1d(d, d, 7, padding=3, groups=d) for _ in range(n))
        s.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(n))
        s.ff = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d)) for _ in range(n)
        )
        s.g = nn.ParameterList(nn.Parameter(torch.full((d,), 1 / n)) for _ in range(n))
        s.n1 = nn.LayerNorm(d)
        s.o = nn.Linear(d, 1026)
        s.register_buffer('win', torch.hann_window(1024), persistent=False)
        for m in s.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(s, mel):
        x = s.n0(s.i(mel).transpose(1, 2))
        for dw, ln, ff, g in zip(s.dw, s.ln, s.ff, s.g):
            x = x + g * ff(ln(dw(x.transpose(1, 2)).transpose(1, 2)))
        a, p = s.o(s.n1(x)).float().transpose(1, 2).chunk(2, 1)
        with torch.autocast(mel.device.type, enabled=False):
            a = a.clamp(max=5).exp()
            return torch.istft(
                torch.complex(a * p.cos(), a * p.sin()), 1024, 256, window=s.win, center=True
            )
