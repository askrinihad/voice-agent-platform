"""
Run: python -m app.voice.test_asr

First real end-to-end test: records 5 seconds of your actual voice,
transcribes it with faster-whisper, prints what it heard. Say something
clear like "what should I eat before my colonoscopy" and see if it
comes back correctly.
"""

from app.voice.asr import record_audio, transcribe

if __name__ == "__main__":
    input("Press Enter, then speak clearly, pausing when you're done...")
    audio_path = record_audio()
    print("Transcribing (downloads the Whisper model on first run)...")
    text = transcribe(audio_path)
    print(f"\nTranscribed text: {text!r}")