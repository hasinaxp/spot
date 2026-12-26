#!/usr/bin/env python3
"""Spot: speak text in your own voice, and turn scanned bills into JSON.

python3 src/cli.py                                    open the terminal app
python3 src/cli.py --tts "Hello, kaise ho?" --play    speak a line
python3 src/cli.py --tts-file samples/tts.txt         narrate a story or chapter
python3 src/cli.py --ocr samples/ocr.pdf -o out.json  read documents (files or folders)"""
import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.common import venv
from modules.common.paths import OUTPUTS, MissingArtifact


def say(*a, **k):
    print(*a, file=sys.stderr, flush=True, **k)


def tts(a):
    text = a.tts
    if a.tts_file:
        try:
            with open(a.tts_file, encoding='utf-8-sig') as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            sys.exit(f'cannot read {a.tts_file}: {e}')
    from modules.common import player
    from modules.tts import retake, synth

    out = a.out or os.path.join(
        OUTPUTS,
        (os.path.splitext(os.path.basename(a.tts_file))[0] if a.tts_file else 'speech') + '.wav',
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    takes = a.takes or (3 if a.tts_file else 1)
    speed = a.speed or (0.95 if a.tts_file else 1.0)
    judge = None
    voice = synth.Voice(a.voice)
    if takes > 1:
        try:
            judge = retake.Judge()
        except Exception as e:
            say(f'(could not load the listener, making single takes: {e})')
    t = time.time()

    def progress(i, n, d):
        say(f'\r{i}/{n} sentences, {d:.0f}s of audio, {time.time() - t:.0f}s', end='')

    d, redo = synth.speak_to_file(
        voice, text, out, takes, judge, progress, speed=speed, steps=a.steps, temp=a.temp, cfg=a.cfg
    )
    say(
        f'\nsaved {os.path.abspath(out)}'
        + (f' ({redo} sentences were re-recorded)' if redo else '')
    )
    if a.play:
        p = player.start(os.path.abspath(out))
        err = player.finish(p) if p else 'no audio player found'
        if err:
            say(err)


def ocr(a):
    from modules.ocr import engine

    files, missing = engine.find_files(a.ocr)
    failed = len(missing)
    R = []
    for f in missing:
        say(f'not found: {f}')
    if not files:
        sys.exit('No documents to read, so nothing was saved. Check the file names.')
    x = engine.Extractor()
    for f in files:
        try:
            for r in engine.read_file(x, f, a.debug):
                R.append(r)
                say(engine.summary(r))
        except Exception as e:
            say(f'{f}: {e}')
            failed += 1
    if not R:
        sys.exit('None of the files could be read, so nothing was saved.')
    j = json.dumps(R, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as o:
            o.write(j)
        say('saved', os.path.abspath(a.out))
    else:
        print(j)
    return 1 if failed else 0


def between(lo, hi, kind=float):
    def f(s):
        try:
            v = kind(s)
        except ValueError:
            v = None
        if v is None or not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f'use a number from {lo:g} to {hi:g}')
        return v

    return f


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument('--tts', metavar='TEXT', help='speak this text')
    g.add_argument('--tts-file', metavar='FILE', help='narrate a text file')
    g.add_argument('--ocr', metavar='PATH', nargs='+', help='read documents into JSON')
    p.add_argument(
        '-o',
        '--out',
        help='where to save (speech: outputs/<name>.wav; documents: printed unless given)',
    )
    s = p.add_argument_group('speech')
    s.add_argument('--play', action='store_true', help='play the result')
    s.add_argument(
        '--speed', type=between(0.4, 2.5), help='slower < 1 < faster (1, or 0.95 for files)'
    )
    s.add_argument('--steps', type=between(1, 100, int), default=16, help='quality vs time (16)')
    s.add_argument('--temp', type=between(0, 1.5), default=0.8, help='variation (0.8)')
    s.add_argument(
        '--cfg', type=between(0, 5), default=1.5, help='how strictly it follows the text (1.5)'
    )
    s.add_argument(
        '--takes',
        type=between(1, 10, int),
        help='retry unclear sentences up to this often (1, or 3 for files)',
    )
    s.add_argument('--voice', metavar='FILE', help='another voice file')
    p.add_argument(
        '--debug', action='store_true', help='documents: include every line read, with its position'
    )
    return p


def main():
    p = parser()
    a = p.parse_args()
    warnings.filterwarnings('ignore')
    try:
        if a.tts is not None or a.tts_file:
            return tts(a)
        if a.ocr:
            return ocr(a)
        if len(sys.argv) > 1:
            p.error('say what to do: --tts, --tts-file or --ocr (no arguments opens the app)')
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            p.error('the app needs a terminal; use --tts, --tts-file or --ocr here')
        from tui import SpotApp

        SpotApp().run()
    except (MissingArtifact, ValueError) as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit('\nstopped')


if __name__ == '__main__':
    venv.ensure(__file__)
    sys.exit(main())
