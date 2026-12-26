"""The terminal app: a Speak tab and a Documents tab. Models load in the background, the first
time they are needed.
"""

import json
import os
import textwrap
import threading
import time
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)
from modules.common import player
from modules.common.paths import OUTPUTS, ROOT, SAMPLES

OPTIONS = dict(
    speed=('Speed', '1.0', 0.4, 2.5),
    steps=('Steps', '16', 1, 100),
    temp=('Variation', '0.8', 0, 1.5),
    cfg=('Strictness', '1.5', 0, 5),
)
DOCS = ('.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp')


def unique(folder, name, ext):
    """a file name that is not taken yet"""
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name + ext)
    n = 2
    while os.path.exists(p):
        p = os.path.join(folder, f'{name}_{n}{ext}')
        n += 1
    return p


class DocTree(DirectoryTree):
    def filter_paths(self, paths):
        return [
            p
            for p in paths
            if not p.name.startswith(('.', '__')) and (p.is_dir() or p.suffix.lower() in DOCS)
        ]


class SpeakPane(Vertical):
    voice = judge = proc = None

    def __init__(self):
        super().__init__()
        self.takes = []
        self.halt = threading.Event()

    def compose(self) -> ComposeResult:
        yield TextArea(id='text', soft_wrap=True)
        with Horizontal(classes='row'):
            for k, (label, v, lo, hi) in OPTIONS.items():
                yield Label(label)
                yield Input(v, id=k, classes='num', compact=True, tooltip=f'{lo:g} to {hi:g}')
            yield Label('Retry unclear')
            yield Switch(
                id='careful', tooltip='Listens back and keeps the best of 3 takes. Slower.'
            )
            yield Label('Play')
            yield Switch(True, id='autoplay')
        with Horizontal(classes='row'):
            yield Button('Speak', id='speak', variant='primary', compact=True)
            yield Button('Stop', id='stop', compact=True, disabled=True)
            yield Button('Pronunciation', id='show', compact=True)
            yield Button('Load sample', id='sample', compact=True)
            yield ProgressBar(id='progress', show_eta=False)
        yield Static(
            'Type English or Hinglish. Force a word with main|hi or main|en.',
            id='speak_status',
            classes='status',
            markup=False,
        )
        yield DataTable(id='takes', cursor_type='row', zebra_stripes=True)

    def on_mount(self):
        self.query_one('#takes', DataTable).add_columns('Time', 'Length', 'Text', 'File')
        self.query_one('#progress', ProgressBar).update(total=1, progress=0)

    def status(self, t):
        self.query_one('#speak_status', Static).update(t)

    def options(self):
        o = {}
        for k, (label, _, lo, hi) in OPTIONS.items():
            try:
                v = (int if k == 'steps' else float)(self.query_one('#' + k, Input).value)
            except ValueError:
                v = None
            if v is None or not lo <= v <= hi:
                raise ValueError(
                    f'{label}: use a {"whole " if k == "steps" else ""}number from {lo:g} to {hi:g}'
                )
            o[k] = v
        return o

    @on(Button.Pressed, '#speak')
    def speak(self):
        if self.query_one('#speak', Button).disabled:
            return
        text = self.query_one('#text', TextArea).text.strip()
        if not text:
            return self.status('Type something first.')
        try:
            o = self.options()
        except ValueError as e:
            return self.status(str(e))
        self.stop_playing()
        self.halt.clear()
        self.busy(True)
        self.make(text, o, self.query_one('#careful', Switch).value)

    def busy(self, on):
        self.query_one('#speak', Button).disabled = on
        self.query_one('#stop', Button).disabled = not on and self.proc is None

    @on(Button.Pressed, '#stop')
    def stop(self):
        self.halt.set()
        self.stop_playing()

    def stop_playing(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    @work(thread=True, group='speak')
    def make(self, text, o, careful):
        ui = self.app.call_from_thread
        out = None
        try:
            ui(self.status, 'Loading the voice...' if not self.voice else 'Speaking...')
            from modules.tts import retake, synth

            if not self.voice:
                self.voice = synth.Voice()
            if careful and not self.judge:
                ui(self.status, 'Loading the listener (downloaded the first time)...')
                try:
                    self.judge = retake.Judge()
                except Exception as e:
                    ui(
                        self.app.notify,
                        f'No listener, making single takes: {e}',
                        severity='warning',
                    )
            out = unique(OUTPUTS, time.strftime('speech_%Y%m%d_%H%M%S'), '.wav')
            t = time.time()

            def progress(i, n, d):
                ui(self.step, i, n, d)
                return not self.halt.is_set()

            if self.halt.is_set():
                return ui(self.status, 'Stopped.')
            d, redo = synth.speak_to_file(
                self.voice, text, out, 3 if careful else 1, self.judge, progress, **o
            )
            ui(self.done, text, out, d, time.time() - t, redo)
        except Exception as e:
            if out and os.path.exists(out):
                os.remove(out)
            ui(self.status, f'Failed: {e}')
        finally:
            ui(self.busy, False)

    def step(self, i, n, d):
        self.query_one('#progress', ProgressBar).update(total=n, progress=i)
        self.status(f'Sentence {i} of {n}, {d:.0f}s of audio')

    def done(self, text, out, d, took, redo):
        self.takes.append(out)
        self.query_one('#takes', DataTable).add_row(
            time.strftime('%H:%M:%S'),
            f'{d:.1f}s',
            ' '.join(text.split())[:60],
            os.path.relpath(out, ROOT),
            key=out,
        )
        self.status(
            ('Stopped early. ' if self.halt.is_set() else '')
            + f'{d:.1f}s of audio in {took:.1f}s'
            + (f', {redo} sentences re-recorded' if redo else '')
            + '. Enter on a row plays it again.'
        )
        if self.query_one('#autoplay', Switch).value and not self.halt.is_set():
            self.play(out)

    @on(DataTable.RowSelected, '#takes')
    def replay(self, e):
        self.play(e.row_key.value)

    def play(self, path):
        self.stop_playing()
        self.proc = player.start(path)
        if not self.proc:
            return self.status(f'No audio player found. The file is {path}')
        self.query_one('#stop', Button).disabled = False
        self.wait(self.proc)

    @work(thread=True, group='play')
    def wait(self, proc):
        err = player.finish(proc)
        self.app.call_from_thread(self.played, proc, err)

    def played(self, proc, err):
        if proc is not self.proc:
            return
        self.proc = None
        self.query_one('#stop', Button).disabled = not self.query_one('#speak', Button).disabled
        if err:
            self.status('Playback failed: ' + err)

    @on(Button.Pressed, '#show')
    def show(self):
        text = (
            self.query_one('#text', TextArea).selected_text
            or self.query_one('#text', TextArea).text
        )
        if text.strip():
            self.phonemes(text[:400])
        else:
            self.status('Type something first.')

    @work(thread=True, group='show', exclusive=True)
    def phonemes(self, text):
        try:
            from modules.tts import frontend as F

            k = F.tokenize(text)
            s = (
                ' '.join(f'{w}[hi]' if l == F.HI else w for w, l in k)
                + '\n'
                + F.encode(text, k)[2].strip()
                if k
                else 'Nothing to read in that.'
            )
        except Exception as e:
            s = f'Failed: {e}'
        self.app.call_from_thread(self.status, s)

    @on(Button.Pressed, '#sample')
    def sample(self):
        with open(os.path.join(SAMPLES, 'tts.txt'), encoding='utf-8') as f:
            self.query_one('#text', TextArea).text = f.read()


class DocsPane(Horizontal):
    engine = None

    def __init__(self):
        super().__init__()
        self.results = []

    def compose(self) -> ComposeResult:
        with Vertical(id='files'):
            yield Input(placeholder='File or folder, then Enter', id='path', compact=True)
            yield DocTree(ROOT, id='tree')
        with Vertical(id='result'):
            with Horizontal(classes='row'):
                yield Button('Read sample', id='read_sample', variant='primary', compact=True)
                yield Button('Save JSON', id='save', compact=True, disabled=True)
                yield Button('Clear', id='clear', compact=True)
            yield Static(
                'Pick a document on the left.', id='docs_status', classes='status', markup=False
            )
            yield DataTable(id='pages', cursor_type='row', zebra_stripes=True)
            with VerticalScroll(id='detail'):
                yield Static(id='warnings', markup=False)
                yield DataTable(id='fields', cursor_type='none')
                yield DataTable(id='items', cursor_type='none')

    def on_mount(self):
        self.query_one('#pages', DataTable).add_columns(
            'File', 'Page', 'Type', 'Seller', 'Total', 'Check'
        )
        self.query_one('#fields', DataTable).add_columns('Field', 'Sure', 'Value')
        self.query_one('#items', DataTable).add_columns('Item', 'Qty', 'Price', 'Amount')

    def status(self, t):
        self.query_one('#docs_status', Static).update(t)

    @on(DirectoryTree.FileSelected)
    def picked(self, e):
        self.query_one('#path', Input).value = str(e.path)
        self.read(str(e.path))

    @on(Input.Submitted, '#path')
    def typed(self, e):
        if e.value.strip():
            self.read(os.path.expanduser(e.value.strip().strip('"\'')))

    @on(Button.Pressed, '#read_sample')
    def sample(self):
        self.read(os.path.join(SAMPLES, 'ocr.pdf'))

    @work(thread=True, group='ocr')
    def read(self, path):
        ui = self.app.call_from_thread
        with LOCK:  # one document at a time, others wait their turn
            try:
                ui(
                    self.status,
                    (
                        'Loading the reader...'
                        if not self.engine
                        else f'Reading {os.path.basename(path)}...'
                    ),
                )
                from modules.ocr import engine

                files, missing = engine.find_files([path])
                if not files:
                    return ui(
                        self.status,
                        f'Not found: {path}' if missing else 'No documents in that folder.',
                    )
                if not self.engine:
                    self.engine = engine.Extractor()
            except Exception as e:
                return ui(self.status, f'Failed: {e}')
            n = 0
            bad = []
            for i, f in enumerate(files, 1):
                ui(self.status, f'Reading {os.path.basename(f)} ({i} of {len(files)})...')
                try:
                    for r in engine.read_file(self.engine, f):
                        n += 1
                        ui(self.add, r)
                except Exception as e:
                    bad.append(f'{os.path.basename(f)}: {e}')
            ui(
                self.status,
                f'{n} page(s) read.' + (' Could not read ' + '; '.join(bad) if bad else ''),
            )

    def add(self, r):
        self.results.append(r)
        q = r['fields']
        t = self.query_one('#pages', DataTable)
        k = str(len(self.results) - 1)
        t.add_row(
            r['file'],
            r['page'],
            r['doc_type'],
            str(q.get('seller_name', '?'))[:32],
            f"{q.get('total', '?')} {q.get('currency', '')}",
            '! look' if r['warnings'] else 'ok',
            key=k,
        )
        t.move_cursor(row=t.row_count - 1)
        self.query_one('#save', Button).disabled = False
        self.detail(r)

    @on(DataTable.RowHighlighted, '#pages')
    def chosen(self, e):
        if e.row_key and e.row_key.value is not None and int(e.row_key.value) < len(self.results):
            self.detail(self.results[int(e.row_key.value)])

    def detail(self, r):
        from rich.text import Text

        self.query_one('#warnings', Static).update('\n'.join('! ' + w for w in r['warnings']))
        f, t = self.query_one('#fields', DataTable), self.query_one('#items', DataTable)
        f.clear()
        t.clear()
        for k, v in r['fields'].items():
            c = r.get('confidence', {}).get(k)
            f.add_row(
                k.replace('_', ' '),
                '' if c is None else f'{c:.0%}',
                Text('\n'.join(textwrap.wrap(str(v), 48))),
                height=None,
            )
        for i in r['items']:
            t.add_row(
                Text(i.get('description', '')[:50]),
                *[str(i.get(k, '')) for k in ('quantity', 'unit_price', 'amount')],
            )
        for c in r.get('other_charges', []):
            t.add_row(Text(c['label'][:50]), '', '', str(c['amount']))

    @on(Button.Pressed, '#save')
    def save(self):
        if not self.results:
            return
        p = unique(OUTPUTS, time.strftime('documents_%Y%m%d_%H%M%S'), '.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        self.status(f'Saved {p}')

    @on(Button.Pressed, '#clear')
    def clear(self):
        self.results = []
        [self.query_one(q, DataTable).clear() for q in ('#pages', '#fields', '#items')]
        self.query_one('#warnings', Static).update('')
        self.query_one('#save', Button).disabled = True
        self.status('Pick a document on the left.')


LOCK = threading.Lock()


class SpotApp(App):
    TITLE = 'Spot'
    CSS = """
    .row {
        height: auto;
        margin: 0 0 1 0;
    }
    .row Label {
        margin: 0 1 0 1;
    }
    .row Button {
        margin: 0 1 0 0;
    }
    .num {
        width: 7;
    }
    Switch {
        border: none;
        height: 1;
        padding: 0;
    }
    .status {
        height: auto;
        max-height: 6;
        color: $text-muted;
        margin: 0 1 1 1;
    }
    #text {
        height: 1fr;
        min-height: 5;
        margin: 0 0 1 0;
    }
    #takes {
        height: 9;
    }
    #progress {
        width: 1fr;
    }
    #files {
        width: 34;
        margin: 0 1 0 0;
    }
    #path {
        margin: 0 0 1 0;
    }
    #pages {
        height: 8;
    }
    #detail {
        height: 1fr;
        margin: 1 0 0 0;
    }
    #warnings {
        color: $warning;
        height: auto;
    }
    #fields, #items {
        height: auto;
        margin: 0 0 1 0;
    }
    """
    BINDINGS = [
        Binding('f1', "tab('speak_tab')", 'Speak tab'),
        Binding('f2', "tab('docs_tab')", 'Documents tab'),
        Binding('f5', 'speak', 'Speak', priority=True),
        Binding('f6', 'halt', 'Stop', priority=True),
        Binding('ctrl+s', 'save', 'Save JSON', priority=True),
        Binding('ctrl+q', 'quit', 'Quit', priority=True),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial='speak_tab'):
            with TabPane('Speak', id='speak_tab'):
                yield SpeakPane()
            with TabPane('Documents', id='docs_tab'):
                yield DocsPane()
        yield Footer()

    def on_mount(self):
        self.query_one('#text').focus()

    def action_tab(self, tab):
        self.query_one(TabbedContent).active = tab
        self.query_one('#text' if tab == 'speak_tab' else '#path').focus()

    def action_speak(self):
        self.action_tab('speak_tab')
        self.query_one(SpeakPane).speak()

    def action_halt(self):
        self.query_one(SpeakPane).stop()

    def action_save(self):
        self.query_one(DocsPane).save()

    async def action_quit(self):
        self.query_one(SpeakPane).stop()
        self.exit()
