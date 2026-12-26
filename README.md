# Spot

Small models trained from scratch, running on your own machine:

- **Speech**: text to audio in one voice, for English and Hinglish.
- **Documents**: scanned invoices, receipts and purchase orders to JSON.

## Setup

    uv venv --python 3.11 .venv        # or: python3.11 -m venv .venv
    uv pip install -r requirements.txt # or: .venv/bin/pip install -r requirements.txt
    python3 setup.py                   # builds the models in artifacts/ from artifact_dumps/

## Use

    python3 src/cli.py                                     # terminal app
    python3 src/cli.py --tts "Hello, kaise ho?" --play
    python3 src/cli.py --tts-file samples/tts.txt          # narrate a story
    python3 src/cli.py --ocr samples/ocr.pdf -o out.json   # files or folders

The Documents tab of the terminal app, after reading an invented sample invoice:

![Documents tab: file list on the left; pages read, fields with confidence, and line items on the right](docs/documents-tab.png)

`--help` lists every option. Speech is saved in `outputs/` unless you pass `-o`. Narrating a file listens back and retries unclear sentences; that downloads a small Whisper model the first time, and `--takes 1` turns it off.

**Check `warnings` in the document JSON before trusting money values.** Handwriting, non-Latin scripts and very unusual layouts are not supported, and long shop receipts are the weakest part.

## Model architectures

All of these start from random weights; nothing is fine-tuned from someone else's model.

### Speech (29.3M parameters)

```mermaid
flowchart TD
    T["Text: English, Hinglish or Devanagari"] --> F["Front end (rules + lexicon)<br/>picks each word's language, then phonemes"]
    F --> E["Text encoder, 5.2M<br/>6 blocks, width 256"]
    E --> D["Duration predictor, 1.7M<br/>2 blocks: how long each sound lasts"]
    E --> X["Stretch each sound to its length"]
    D --> X
    N["Random noise"] --> G
    X --> G["Flow-matching decoder, 14.5M<br/>8 blocks, width 352, 16 steps"]
    G --> M["Mel spectrogram<br/>100 bands"]
    M --> V["Vocoder, 7.8M (Vocos style)<br/>8 ConvNeXt blocks + inverse STFT"]
    V --> A["Audio, 24 kHz"]
```

Each encoder, duration and decoder block is a depthwise convolution, self-attention with rotary positions, and a feed-forward layer. The decoder blocks are also told the current step and the speaker (adaLN-zero).

How the speech model learns which sound goes where, without hand-made timings:

```mermaid
flowchart LR
    P["Phonemes"] --> E["Text encoder"]
    R["Recording"] --> M["Mel spectrogram"]
    E --> S["Monotonic alignment search<br/>best left-to-right match"]
    M --> S
    S -->|"true lengths"| D["Duration loss<br/>(Poisson)"]
    S -->|"stretched text"| L["Flow-matching loss<br/>+ prior loss"]
    M --> L
```

### Documents (10.4M parameters)

```mermaid
flowchart TD
    I["PDF page or photo"] --> F["Finder, 1.2M<br/>where are the lines of text?"]
    F --> C["Cut out each line, 32 px high"]
    C --> R["Reader, 5.0M<br/>line image to characters"]
    R --> Q{"Sure?"}
    Q -->|"no"| R2["Second reader, 2.2M<br/>the surer reading wins"]
    Q -->|"yes"| W["Words + positions"]
    R2 --> W
    W --> T["Tagger, 2.0M<br/>20 field types, or none"]
    T --> A["Rules: group items, parse numbers,<br/>check GSTINs and sums, fix doubtful digits"]
    A --> J["JSON + warnings"]
```

If the lines are mostly tall or the reader is unsure of the whole page, the page is turned and read again.

Inside the three networks:

```mermaid
flowchart TB
    subgraph Finder
        direction TB
        F1["Page, grayscale"] --> F2["12 MobileNetV3-style blocks<br/>down to 1/32 size"] --> F3["Feature pyramid<br/>back up to 1/2 size"] --> F4["Text mask"]
    end
    subgraph Reader
        direction TB
        R1["Line, 32 px high"] --> R2["Convolutions<br/>one step per 4 px of width"] --> R3["4 attention layers, width 256<br/>(second reader: 3, width 192)"] --> R4["CTC: 102 characters + blank"]
    end
    subgraph Tagger
        direction TB
        T1["Letters of each word<br/>(small CNN)"] --> T3["5 attention layers, width 192<br/>aware of distance across and down the page"]
        T2["Position on the page"] --> T3
        T3 --> T4["Field for each word"]
    end
```

## Layout

    src/                  cli.py (commands), tui.py (terminal app)
    src/modules/tts/      speech; training/ has the data and training scripts
    src/modules/ocr/      documents; training/ likewise
    src/modules/common/   paths, audio playback, virtualenv handling
    samples/              one input for each
    docs/                 pictures for this README
    artifact_dumps/       models in pieces small enough for git
    artifacts/            finished models, built by setup.py (not in git)
    tests/                python tests/test_ocr_rules.py

## Training

Needs a GPU and `requirements-train.txt`. Run from this folder, for example `PYTHONPATH=src python -m modules.ocr.training.train find`, or `bash src/modules/tts/training/run.sh`. After training, `python3 setup.py --pack` cuts the new models into `artifact_dumps/`.

## License

Code: [MIT](LICENSE). The voice model is **not** MIT; see [NOTICE.md](NOTICE.md) for that and for dataset credits.
