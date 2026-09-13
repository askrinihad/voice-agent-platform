"""
Run: python -m app.voice.debug_mic

Checks whether the microphone is capturing REAL audio (any real sound
has varying amplitude) or just silence/nothing (flat near-zero values,
usually meaning a permissions or wrong-input-device problem, not an
ASR/transcription problem at all).
"""

import numpy as np
from app.voice.asr import record_audio, SAMPLE_RATE
import soundfile as sf

if __name__ == "__main__":
    input("Press Enter, then talk/make noise, pausing when done...")
    path = record_audio()

    audio, sr = sf.read(path)
    max_amplitude = np.abs(audio).max()
    mean_amplitude = np.abs(audio).mean()

    print(f"\nMax amplitude: {max_amplitude:.6f}")
    print(f"Mean amplitude: {mean_amplitude:.6f}")

    if max_amplitude < 0.001:
        print("\n-> Looks like SILENCE was recorded. This points to a microphone")
        print("   permissions or wrong-input-device problem, not a transcription bug.")
        print("   Check: System Settings -> Privacy & Security -> Microphone -> Terminal")
    else:
        print("\n-> Real audio was captured. If transcription still fails/is wrong,")
        print("   that's a Whisper accuracy issue, not a microphone problem.")