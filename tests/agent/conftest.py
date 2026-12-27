"""
Test setup shared by everything in tests/agent.

app.voice.asr imports sounddevice at module level, and sounddevice initialises PortAudio the
moment it is imported. On a machine with no sound server (a CI runner, a server) that import
raises PortAudioError even though these tests never touch audio. If the real import fails,
put a harmless stand-in in its place before the tests import app.voice.asr.
On a machine where sounddevice works (your Mac), nothing is replaced.
"""

import sys
from unittest.mock import MagicMock

try:
    import sounddevice  # noqa: F401
except Exception:
    sys.modules["sounddevice"] = MagicMock(name="sounddevice")
