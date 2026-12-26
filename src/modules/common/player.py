"""Play a wav file on Linux, macOS or WSL (through Windows)."""

import shutil
import subprocess


def start(path):
    """-> running player process, or None when this machine has no player"""
    path = str(path)
    if shutil.which('powershell.exe') and shutil.which('wslpath'):
        win = (
            subprocess.run(['wslpath', '-w', path], capture_output=True, text=True)
            .stdout.strip()
            .replace("'", "''")
        )
        cmd = [
            'powershell.exe',
            '-NoProfile',
            '-c',
            f"(New-Object Media.SoundPlayer '{win}').PlaySync()",
        ]
    else:
        p = next((p for p in ('paplay', 'aplay', 'afplay') if shutil.which(p)), None)
        if not p:
            return None
        cmd = [p, path]
    return subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )


def finish(proc):
    """wait for the player -> error text, or '' when it went fine"""
    err = proc.communicate()[1]
    return (
        (err.strip().splitlines() or ['unknown playback error'])[0] if proc.returncode > 0 else ''
    )
