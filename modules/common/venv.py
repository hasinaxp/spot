"""Lets plain `python3 src/cli.py` work: restarts the script inside .venv when there is one.
Standard library only.
"""

import os
import sys
from .paths import ROOT


def ensure(script):
    venv = os.path.join(ROOT, '.venv')
    py = os.path.join(venv, 'bin', 'python')
    if os.path.realpath(sys.prefix) != os.path.realpath(venv) and os.path.exists(py):
        os.execv(py, [py, os.path.abspath(script)] + sys.argv[1:])
