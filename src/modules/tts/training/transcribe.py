import glob
import json
import os
from faster_whisper import WhisperModel

m = WhisperModel('large-v3', device='cuda', compute_type='int8_float16')
os.makedirs('data/transcripts', exist_ok=True)
for f in sorted(glob.glob('data/raw/*.m4a')):
    segs, info = m.transcribe(
        f,
        multilingual=True,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    out = []
    for s in segs:
        out.append(
            dict(
                start=s.start,
                end=s.end,
                text=s.text.strip(),
                logprob=s.avg_logprob,
                words=[(w.start, w.end, w.word, w.probability) for w in s.words],
            )
        )
    json.dump(
        out,
        open('data/transcripts/' + os.path.basename(f)[:-4] + '.json', 'w'),
        ensure_ascii=False,
        indent=1,
    )
    sp = sum(w[1] - w[0] for s in out for w in s['words'])
    print(
        f'## {f} lang={info.language} segs={len(out)} speech_min={sp/60:.1f} '
        f'mean_logprob={sum(s["logprob"] for s in out)/max(1,len(out)):.2f}',
        flush=True,
    )
    for s in out:
        print(f"{s['start']:.1f}-{s['end']:.1f} {s['text']}")
