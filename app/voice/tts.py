"""
Text-to-speech via Kokoro (real, open, Apache 2.0, 82M params, CPU-friendly).

HONEST FLAG: this could not be fully tested in the sandbox this was built
in -- Kokoro needs to download model weights (~few hundred MB) from
Hugging Face on first run, and that sandbox has no network access to it
(same limitation hit earlier with sentence-transformers). The package
import and API surface (KPipeline, KModel) were confirmed real; the
EXACT call signature and return shape below are my best understanding
of Kokoro's documented usage, not independently verified end-to-end.
Expect to debug this together against whatever error (if any) shows up
on your first real run -- same process as every other real integration
this session.
"""

import numpy as np
import soundfile as sf

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from kokoro import KPipeline
        _pipeline = KPipeline(lang_code="a")  # "a" = American English
    return _pipeline


def speak(text: str, output_path: str = "output.wav", voice: str = "af_heart") -> str:
    """
    Synthesizes `text` to speech, writes it to a real WAV file, returns
    the path. Playback is a separate step (see play_audio_file below) --
    kept separate so you can generate without immediately playing, useful
    for testing.
    """
    pipeline = _get_pipeline()
    generator = pipeline(text, voice=voice)

    # Kokoro's pipeline yields MULTIPLE chunks for longer text (one per
    # sentence/paragraph, roughly) -- real testing confirmed this: a
    # multi-paragraph reply only spoke its first sentence, because an
    # earlier version of this code took only the first chunk and threw
    # the rest away. Now we collect every chunk and stitch them together.
    audio_chunks = []
    for _, _, audio in generator:
        if hasattr(audio, "numpy"):  # Kokoro may yield torch tensors -- normalize to plain arrays
            audio = audio.numpy()
        audio_chunks.append(audio)

    if not audio_chunks:
        raise ValueError(f"Kokoro produced no audio at all for text: {text!r}")

    full_audio = np.concatenate(audio_chunks)
    sf.write(output_path, full_audio, 24000)  # Kokoro's documented output rate is 24kHz

    return output_path


def play_audio_file(path: str):
    """
    macOS-specific playback via the built-in `afplay` command -- zero
    extra Python audio-backend dependencies, just a real system binary
    every Mac already has.
    """
    import subprocess
    subprocess.run(["afplay", path], check=True)