"""
Wraps our existing Kokoro TTS (app/voice/tts.py) into LiveKit's TTS
plugin interface. Kokoro is inherently a BATCH synthesizer (give it
complete text, get back complete audio) rather than a true incremental
streamer -- this wrapper generates the full audio, converts it to raw
PCM bytes, and pushes it to LiveKit's AudioEmitter, which handles the
actual real-time playback timing on LiveKit's side.

UNVERIFIED beyond structural correctness and the PCM math tested below
-- needs a real LiveKit session with real audio to confirm playback
actually works correctly.
"""

import asyncio
import time
import numpy as np
from livekit.agents import tts
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

from app.voice.tts import _get_pipeline

SAMPLE_RATE = 24000  # Kokoro's documented output rate
NUM_CHANNELS = 1


def audio_to_pcm_bytes(audio) -> bytes:
    """
    Converts Kokoro's float32 audio (range -1.0 to 1.0) into 16-bit PCM
    bytes -- the raw format LiveKit's AudioEmitter expects. Pure
    conversion logic, deliberately separated so it's testable without
    any real Kokoro model or LiveKit session.
    """
    if hasattr(audio, "numpy"):
        audio = audio.numpy()
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767).astype(np.int16).tobytes()


def _synthesize_blocking(text: str) -> list:
    """
    The actual blocking work -- calling Kokoro's real, synchronous
    generator and collecting every chunk -- isolated into its own plain
    function so it can run via asyncio.to_thread, off the main event
    loop. Returns a list of already-converted PCM byte chunks.
    """
    started = time.perf_counter()
    pipeline = _get_pipeline()
    generator = pipeline(text, voice="af_heart")
    chunks = [audio_to_pcm_bytes(audio) for _, _, audio in generator]
    print(f"[TIMING] TTS: {len(text)} chars synthesized in {time.perf_counter() - started:.1f}s", flush=True)
    return chunks


class KokoroTTS(tts.TTS):
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),  # Kokoro is batch, not truly incremental
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> "KokoroChunkedStream":
        return KokoroChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class KokoroChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        # Real testing showed LiveKit warning "event loop blocked" --
        # Kokoro's generation is real, synchronous, CPU-bound work;
        # running it directly here would freeze ALL audio handling for
        # its whole duration. asyncio.to_thread runs it in the background.
        pcm_chunks = await asyncio.to_thread(_synthesize_blocking, self.input_text)

        output_emitter.initialize(
            request_id=str(id(self)),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )

        for pcm_bytes in pcm_chunks:
            output_emitter.push(pcm_bytes)

        output_emitter.flush()