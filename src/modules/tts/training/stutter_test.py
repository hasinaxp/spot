"""Repeats and mid-sentence pauses per model on the same sentences and seeds.

    PYTHONPATH=src python -m modules.tts.training.stutter_test a.pt [b.pt]
"""

import sys
import numpy as np
import torch
from .. import synth
from . import disfluency as D

T = [
    'I think this is going to be a really good project.',
    'Let me show you how the compiler works.',
    'We need to store the results in memory before we continue.',
    'Can you please send me the file by tomorrow?',
    'The server was down for almost two hours yesterday.',
    'I have been working on this problem for a long time.',
    'You should take a break and go outside for a while.',
    'There are many different ways to solve this.',
    'The first thing you need to do is install Python.',
    'My brother is studying at a college in Kolkata.',
    'That is exactly what I was trying to explain.',
    'If the build fails, check the logs and try again.',
    'It was raining, so we stayed at home and watched a movie.',
    'What do you think about the new design?',
    'This function takes two numbers and returns the sum.',
    'I want to go home and get some sleep.',
    'Computers are basically very fast calculators.',
    'We should meet next week and discuss the plan.',
    'He told me that the train would be late.',
    'Open the settings page and change your password.',
    'The battery lasts for about ten hours.',
    'People often forget how important sleep is.',
    'Wait, are you serious? That is amazing!',
    'Artificial intelligence is changing how we write software.',
]
for p in sys.argv[1:]:
    v = synth.Voice(p)
    bad = []
    pauses = 0
    n = 0
    W = 0
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        for t in T:
            x = v(t)
            h = D.heard(x)
            s = D.stutters(t, h)
            n += 1
            W += len(D.words(t))
            if s:
                bad.append((t[:45], s, ' '.join(w for w, *_ in h)[:70]))
            pauses += (
                sum(b[1] - a[2] > 0.4 for a, b in zip(h, h[1:]))
                if not any(c in t[:-1] for c in ',?!.')
                else 0
            )
    print(f'== {p}: {len(bad)}/{n} takes with a repeat; {pauses} odd pauses')
    [print('  ', *b) for b in bad[:10]]
