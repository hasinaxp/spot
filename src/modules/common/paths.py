"""Where everything lives. Paths are absolute, so commands work from any folder."""

import os

# this file is <root>/src/modules/common/paths.py
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
ARTIFACTS = os.path.join(ROOT, 'artifacts')
OUTPUTS = os.path.join(ROOT, 'outputs')
SAMPLES = os.path.join(ROOT, 'samples')
VOICE = os.path.join(ARTIFACTS, 'tts', 'voice.pt')
LEXICON = os.path.join(ARTIFACTS, 'tts', 'lexicon.json')
OCR_DIR = os.path.join(ARTIFACTS, 'ocr')


class MissingArtifact(FileNotFoundError):
    pass


def need(path):
    """the path itself, or a clear message when the model has not been assembled yet"""
    if not os.path.exists(path):
        raise MissingArtifact(
            f'{path} is missing. Run: python3 setup.py'
            if os.path.abspath(path).startswith(ARTIFACTS)
            else f'{path} does not exist'
        )
    return path
