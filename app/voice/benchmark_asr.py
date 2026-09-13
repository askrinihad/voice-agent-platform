"""
Run: python -m app.voice.benchmark_asr

Same idea as benchmark_tts.py: separates the one-time model
download/load cost from the actual per-request transcription time,
which is the number that matters for a live conversation.
"""

import time
from app.voice.asr import _get_model, record_audio, transcribe

if __name__ == "__main__":
    print("Loading the Whisper model (downloads on first run, one-time cost)...")
    t0 = time.time()
    _get_model()
    load_time = time.time() - t0
    print(f"  Model load time: {load_time:.2f}s\n")

    input("Press Enter, then speak clearly for 5 seconds...")
    audio_path = record_audio(duration_seconds=5.0)

    print("Transcribing (this is the number that matters for a live conversation)...")
    t0 = time.time()
    text = transcribe(audio_path)
    transcribe_time = time.time() - t0
    print(f"  Transcription time: {transcribe_time:.2f}s")
    print(f"\nTranscribed text: {text!r}")
