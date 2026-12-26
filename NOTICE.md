# Notices

## The voice model

`tts/voice.pt`, including its pieces in `artifact_dumps/`, reproduces a real person's voice. It is not covered by the MIT license. All rights reserved: do not use, share or modify it, or audio made with it, without written permission from the owner.

## Data the models learned from

- Speech: LibriTTS and IndicTTS
- Word list (`tts/lexicon.json`): Aksharantar and an English pronunciation dictionary
- Documents: SROIE (text-line release MIT, Hugging Face copy CC-BY-4.0), CORD-v2 (CC-BY-4.0) and generated pages

Check each dataset's current terms before publishing the models.

## Dependencies

Speech uses `phonemizer-fork` and eSpeak NG, which are GPL-3.0 licensed. The code here is MIT, but a bundle shipped together with them has to follow the GPL.
