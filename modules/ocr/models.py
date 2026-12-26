"""Three small networks, all trained from scratch: Finder (text lines), Reader (line -> text,
CTC), Tagger (word -> field).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .fields import FIELDS, CHARS


def cb(i, o, k=3, s=1, g=1, act=True):
    return nn.Sequential(
        nn.Conv2d(
            i,
            o,
            k,
            s,
            k // 2 if isinstance(k, int) else tuple(q // 2 for q in k),
            groups=g,
            bias=False,
        ),
        nn.BatchNorm2d(o),
        *([nn.Hardswish()] if act else [])
    )


class IR(nn.Module):
    """inverted residual with squeeze-excite (MobileNetV3 style): cheap on CPU"""

    def __init__(s, i, o, k=5, st=1, e=3):
        super().__init__()
        m = i * e
        s.r = i == o and st == 1
        s.a = nn.Sequential(cb(i, m, 1), cb(m, m, k, st, m))
        s.q = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(m, m // 4, 1),
            nn.ReLU(),
            nn.Conv2d(m // 4, m, 1),
            nn.Hardsigmoid(),
        )
        s.b = cb(m, o, 1, act=False)

    def forward(s, x):
        y = s.a(x)
        y = s.b(y * s.q(y))
        return x + y if s.r else y


class Finder(nn.Module):
    """page (any size, multiple of 32) -> text-core probability at half resolution"""

    def __init__(s, c=(16, 24, 48, 96, 160), d=64):
        super().__init__()
        s.s0 = cb(1, c[0], 3, 2)
        st = []
        for i, n in zip(range(4), (2, 3, 4, 3)):
            st.append(
                nn.Sequential(
                    IR(c[i], c[i + 1], 5 if i else 3, 2),
                    *[IR(c[i + 1], c[i + 1]) for _ in range(n - 1)]
                )
            )
        s.st = nn.ModuleList(st)
        s.lat = nn.ModuleList(nn.Conv2d(q, d, 1) for q in c[1:])
        s.sm = nn.ModuleList(nn.Sequential(cb(d, d, 5, 1, d), cb(d, d, 1)) for _ in range(3))
        s.up = cb(d, 32, 3)
        s.f = nn.Sequential(cb(32 + c[0], 24, 3), nn.Conv2d(24, 1, 1))

    def forward(s, x):
        a = s.s0(x)
        f = []
        y = a
        for m in s.st:
            y = m(y)
            f.append(y)
        y = s.lat[3](f[3])
        for i in (2, 1, 0):
            y = s.sm[i](F.interpolate(y, scale_factor=2.0, mode='nearest') + s.lat[i](f[i]))
        return s.f(torch.cat([F.interpolate(s.up(y), scale_factor=2.0, mode='nearest'), a], 1))[
            :, 0
        ]


class Att(nn.Module):
    def __init__(s, d, h, p=0.1):
        super().__init__()
        s.h = h
        s.n1 = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.q = nn.Linear(d, 3 * d)
        s.o = nn.Linear(d, d)
        s.f = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(p), nn.Linear(3 * d, d))
        s.p = nn.Dropout(p)

    def forward(s, x, bias=None):
        B, T, D = x.shape
        q, k, v = s.q(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + s.p(s.o(y.transpose(1, 2).reshape(B, T, D)))
        return x + s.p(s.f(s.n2(x)))


class Reader(nn.Module):
    """line image 32 px high -> CTC logits, one step per 4 px"""

    def __init__(s, d=256, n=4, c=(40, 64, 96, 152, 224), k=(1, 3), h=8):
        super().__init__()
        s.c = nn.Sequential(
            cb(1, c[0], 3, 2),
            IR(c[0], c[1], 3),
            *[IR(c[1], c[1], 3) for _ in range(k[0])],
            IR(c[1], c[2], 5, (2, 2)),
            *[IR(c[2], c[2]) for _ in range(k[1])],
            IR(c[2], c[3], 5, (2, 1)),
            *[IR(c[3], c[3]) for _ in range(k[1])],
            IR(c[3], c[4], 5, (2, 1)),
            IR(c[4], c[4]),
            cb(c[4], d, (2, 1))
        )
        s.mix = nn.Sequential(
            nn.Conv1d(d, d, 9, padding=4, groups=d), nn.Conv1d(d, d, 1), nn.GELU()
        )
        s.t = nn.ModuleList(Att(d, h) for _ in range(n))
        s.n = nn.LayerNorm(d)
        s.o = nn.Linear(d, len(CHARS) + 1)

    def forward(s, x, mask=None):
        y = s.c(x).mean(2)
        y = (y + s.mix(y)).transpose(1, 2)
        b = mask[:, None, None, : y.shape[1]] if mask is not None else None
        for t in s.t:
            y = t(y, b)
        return s.o(s.n(y))


def SmallReader():
    # the first reader; gives a second opinion on doubtful lines
    return Reader(192, 3, (32, 48, 64, 112, 160), (0, 2), 6)


NB = 33


def bucket(d, scale):  # signed log-ish distance buckets
    m = d.abs() * scale
    b = (
        torch.where(m < 4, m, 4 + torch.log2((m / 4).clamp(min=1)) * 2.4)
        .clamp(max=16)
        .round()
        .long()
    )
    return torch.where(d < 0, 16 - b, 16 + b)


class Tagger(nn.Module):
    """words (characters + position on page) -> field per word. Attention knows how far apart
    words are in x and y.
    """

    def __init__(s, d=192, n=5, h=6, L=20):
        super().__init__()
        s.L = L
        s.h = h
        s.ch = nn.Embedding(len(CHARS) + 2, 48, padding_idx=0)
        s.c3 = nn.Conv1d(48, 96, 3, padding=1)
        s.c5 = nn.Conv1d(48, 96, 5, padding=2)
        s.shape = nn.Linear(8, d)
        s.w = nn.Linear(192, d)
        s.b = nn.Sequential(nn.Linear(4 * 16, d), nn.GELU(), nn.Linear(d, d))
        s.bx = nn.Embedding(NB, h)
        s.by = nn.Embedding(NB, h)
        s.seg = nn.Embedding(2, h)
        s.t = nn.ModuleList(Att(d, h) for _ in range(n))
        s.n = nn.LayerNorm(d)
        s.o = nn.Linear(d, len(FIELDS))
        s.dr = nn.Dropout(0.1)

    def forward(s, ch, box, seg, mask):
        """ch [B,N,L] ids; box [B,N,4] in units of page width; seg [B,N] line id; mask [B,N]"""
        B, N, L = ch.shape
        e = s.ch(ch.view(B * N, L)).transpose(1, 2)
        m = ch.view(B * N, 1, L) == 0
        y = (
            torch.cat([s.c3(e), s.c5(e)], 1)
            .masked_fill(m, -1e4)
            .amax(2)
            .clamp(min=-50)
            .view(B, N, -1)
        )
        f = 2.0 ** torch.arange(8, device=box.device) * 3.1416
        p = (box[..., None] * f).flatten(2)
        x = s.dr(s.w(F.gelu(y)) + s.b(torch.cat([p.sin(), p.cos()], -1)))
        cx, cy = (box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2
        D = lambda a: a[:, None, :] - a[:, :, None]
        bias = (
            (
                s.bx(bucket(D(cx), 60.0))
                + s.by(bucket(D(cy), 160.0))
                + s.seg((seg[:, None] == seg[:, :, None]).long())
            )
            .permute(0, 3, 1, 2)
            .masked_fill(~mask[:, None, None], -1e4)
        )
        for t in s.t:
            x = t(x, bias.to(x.dtype))
        return s.o(s.n(x))


if __name__ == '__main__':
    for M in (Finder, Reader, SmallReader, Tagger):
        print(M.__name__, '%.2fM' % (sum(p.numel() for p in M().parameters()) / 1e6))
    print(
        Finder()(torch.zeros(1, 1, 640, 480)).shape,
        Reader()(torch.zeros(2, 1, 32, 256)).shape,
        Tagger()(
            torch.ones(2, 9, 20).long(),
            torch.rand(2, 9, 4),
            torch.zeros(2, 9).long(),
            torch.ones(2, 9).bool(),
        ).shape,
    )
