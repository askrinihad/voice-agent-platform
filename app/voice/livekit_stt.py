"""
Wraps our existing faster-whisper ASR (app/voice/asr.py) into LiveKit's
STT plugin interface. Whisper is inherently a BATCH transcriber (give it
a complete audio clip, get back complete text) -- this matches LiveKit's
non-streaming _recognize_impl well: LiveKit's own VAD handles detecting
when the user has finished speaking, then hands us the complete
utterance as one buffer, replacing the manual silence-detection loop we
built in asr.py's record_audio() for the earlier turn-based CLI mode.

UNVERIFIED beyond structural correctness -- needs a real LiveKit session
with real audio to confirm actual transcription quality/behavior.
"""

import tempfile
from livekit.agents import stt as stt_mod
from livekit.agents.utils.audio import merge_frames
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN

from app.voice.asr import transcribe


class WhisperSTT(stt_mod.STT):
    def __init__(self):
        super().__init__(
            capabilities=stt_mod.STTCapabilities(streaming=False, interim_results=False),
        )

    async def _recognize_impl(self, buffer, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        # LiveKit may hand us a list of frames (accumulated over the
        # utterance) or a single frame -- merge_frames handles both.
        frame = merge_frames(buffer)
        wav_bytes = frame.to_wav_bytes()

        # Our existing transcribe() takes a file PATH, not raw bytes --
        # write to a real temp file rather than changing that function's
        # interface, since it's already proven working from Day 5.
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            text = transcribe(tmp.name)

        return stt_mod.SpeechEvent(
            type=stt_mod.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt_mod.SpeechData(language="en", text=text)],
        )
