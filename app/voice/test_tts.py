"""
Run: python -m app.voice.test_tts

First real test of Kokoro TTS -- generates real speech audio from real
text and plays it through your Mac's speakers. This is the first
end-to-end verification of this integration; expect to iterate on
whatever the actual error/behavior is.
"""

from app.voice.tts import speak, play_audio_file

TEST_TEXT = "Your appointment for a colonoscopy has been booked successfully. The confirmation number is CONF-1000."

if __name__ == "__main__":
    print("Generating speech (downloads Kokoro's model on first run, ~few hundred MB)...")
    output_path = speak(TEST_TEXT)
    print(f"Audio written to {output_path}")

    print("Playing it back...")
    play_audio_file(output_path)
    print("Done.")
