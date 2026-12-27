"""
Speech-to-text via faster-whisper (a more memory-efficient
reimplementation of OpenAI's Whisper).

HONEST FLAG, stronger than usual: this could NOT be tested at all in the
sandbox this was built in -- sounddevice needs a system library
(PortAudio) that isn't installed there, and there's no microphone
hardware in a sandboxed container regardless. Both the recording and
transcription pieces below are unverified beyond "the code is
structurally reasonable based on these libraries' documented APIs" --
expect real debugging on your first run, more so than any other
integration today.
"""

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000  # Whisper expects 16kHz audio
CHUNK_SECONDS = 0.1  # small enough for responsive stop-detection

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        # "small" balances accuracy vs. speed/memory on a CPU-only Mac
        # already running several other models -- "tiny" if this is too
        # slow, "base"/"medium" if accuracy is more important than speed.
        _model = WhisperModel("small", device="cpu", compute_type="int8")
    return _model


def should_stop_recording(amplitude_history: list, silence_threshold: float, silence_chunks_needed: int) -> bool:
    """
    Pure decision logic, deliberately separated from the real audio
    hardware loop below so it's fully testable without a microphone:
    given the loudness of every chunk recorded SO FAR, should we stop?

    Stops once BOTH are true: (1) the person has actually spoken at some
    point (at least one chunk was loud enough), AND (2) the most recent
    `silence_chunks_needed` chunks were all quiet -- meaning they've
    paused/finished, not that they just haven't started yet.
    """
    if len(amplitude_history) < silence_chunks_needed:
        return False  # not enough history yet to judge a pause

    has_spoken = any(a > silence_threshold for a in amplitude_history)
    recent_chunks_are_quiet = all(a <= silence_threshold for a in amplitude_history[-silence_chunks_needed:])
    return has_spoken and recent_chunks_are_quiet


def record_audio(
    max_duration_seconds: float = 15.0,
    silence_threshold: float = 0.01,
    silence_duration_seconds: float = 1.0,
    output_path: str = "recording.wav",
) -> str:
    """
    Records until the person actually stops talking (silence-based
    end-of-utterance detection), instead of a rigid fixed duration --
    this fixes two real problems with a fixed window: getting cut off
    mid-sentence if you need more time, and waiting out unused seconds
    if you finish early. `max_duration_seconds` is just a safety cap in
    case detection fails for some reason -- not the normal stopping point.
    """
    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE)
    silence_chunks_needed = int(silence_duration_seconds / CHUNK_SECONDS)
    max_chunks = int(max_duration_seconds / CHUNK_SECONDS)

    amplitude_history = []
    recorded_chunks = []

    print("Listening... (speak, then pause when you're done)")
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1)
    stream.start()
    for _ in range(max_chunks):
        chunk, _ = stream.read(chunk_samples)
        recorded_chunks.append(chunk)
        amplitude_history.append(float(np.abs(chunk).mean()))

        if should_stop_recording(amplitude_history, silence_threshold, silence_chunks_needed):
            break
    stream.stop()
    stream.close()

    audio = np.concatenate(recorded_chunks)
    sf.write(output_path, audio, SAMPLE_RATE)
    return output_path


def _keep_segment(segment) -> bool:
    """
    Whisper invents plausible text ("Thank you.", repeated phrases) when
    handed silence or noise. These are the guard criteria Whisper itself
    uses: drop a segment that is probably-not-speech AND low confidence,
    or whose text is highly repetitive (a looping hallucination).
    """
    import os
    # Stricter than Whisper's own rule below. Measured on live clips: real questions had
    # no_speech_prob <= 0.03 and avg_logprob >= -0.34, while the phantom ones ("Mm-hmm.",
    # "We'll see you in a minute.") had >= 0.29 and <= -0.89. Small sample, so tunable;
    # STT_DROP_NSP=1 turns this rule off.
    if (segment.no_speech_prob > float(os.environ.get("STT_DROP_NSP", "0.2"))
            and segment.avg_logprob < float(os.environ.get("STT_DROP_LOGPROB", "-0.7"))):
        return False
    if segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0:
        return False
    if segment.compression_ratio > 2.4:
        return False
    return True


# Stock phrases Whisper-style models emit on silence or noise (training-data
# artifacts such as video outros). Matched after lowercasing and stripping
# punctuation. Add to these lists whenever a new junk phrase shows up in agent.log.
HALLUCINATION_SUBSTRINGS = (
    "thank you for watching",
    "thanks for watching",
    "end of the video",
    "like and subscribe",
    "subscribe to",
    "see you in the next",
    "please subscribe",
)
HALLUCINATION_EXACT = {
    "you", "bye", "bye bye", "thank you", "thanks", "thank you very much",
    "oh", "ah", "uh", "um", "hmm", "huh", "mm", "mhm",
}


def _normalize(text: str) -> str:
    import re
    return re.sub(r"[^a-z' ]", "", text.lower()).strip()


def _is_hallucination(text: str) -> bool:
    t = _normalize(text)
    if not t or t in HALLUCINATION_EXACT:
        return True
    import re
    if re.search(r"(.)\1{4,}", t):  # one character looping ("MMMMMMMM"): Whisper noise artifact
        return True
    return any(p in t for p in HALLUCINATION_SUBSTRINGS)


def segments_to_text(segments) -> str:
    kept = [s.text for s in segments if _keep_segment(s) and not _is_hallucination(s.text)]
    text = " ".join(kept).strip()
    return "" if _is_hallucination(text) else text


def _log_stt(audio_path: str, segments: list, text: str) -> None:
    """One line per utterance: how loud it was and how sure Whisper was.
    Set STT_DEBUG_DIR to also keep a copy of every clip, named after its transcript,
    so you can LISTEN to exactly what Whisper was given (keep that folder out of git)."""
    import os
    import shutil
    import time
    try:
        audio, sr = sf.read(audio_path)
        audio = np.asarray(audio, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        dur = audio.size / sr
    except Exception:
        rms = peak = dur = float("nan")
    stats = " ".join(
        f"[nsp={s.no_speech_prob:.2f} lp={s.avg_logprob:.2f} cr={s.compression_ratio:.1f}]" for s in segments
    ) or "[no segments]"
    print(f"[STT] dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} {stats} -> {text!r}", flush=True)
    debug_dir = os.environ.get("STT_DEBUG_DIR")
    if debug_dir:
        try:
            os.makedirs(debug_dir, exist_ok=True)
            slug = "".join(c if c.isalnum() else "_" for c in (text or "EMPTY"))[:40]
            shutil.copy(audio_path, os.path.join(debug_dir, f"{time.strftime('%H%M%S')}_{slug}.wav"))
        except Exception as e:
            print(f"[STT] debug copy failed: {e}", flush=True)


def _too_quiet(audio_path: str) -> bool:
    """Skip Whisper for clips far quieter than real speech. On near-silence Whisper loops and
    invents text (seen: 22 identical segments, ~3.4 s of CPU, compression ratio 7.7).
    Measured on this setup: real speech rms 0.054-0.213, the phantom clip 0.0062.
    STT_MIN_RMS=0 turns the gate off. If a quiet "Stop." ever stops working, look for
    '[STT] skipped' lines in the log and lower this value."""
    import os
    min_rms = float(os.environ.get("STT_MIN_RMS", "0.015"))
    if min_rms <= 0:
        return False
    try:
        audio, _sr = sf.read(audio_path)
        audio = np.asarray(audio, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    except Exception:
        return False  # cannot measure -> never block
    if rms < min_rms:
        print(f"[STT] skipped: rms={rms:.4f} is below STT_MIN_RMS={min_rms}", flush=True)
        return True
    return False


def transcribe(audio_path: str) -> str:
    if _too_quiet(audio_path):
        return ""
    model = _get_model()
    # language="en" forces English rather than relying on auto-detection --
    # real testing showed auto-detect misidentifying English speech as
    # Welsh, producing nonsense output.
    #
    # initial_prompt biases recognition toward expected vocabulary -- real
    # testing showed "MRI with contrast" getting misheard as "I'm right
    # with contrast" without this hint. This doesn't force these exact
    # words, it just shifts the model's expectations toward them.
    domain_vocabulary = (
        "MRI, CT scan, contrast, colonoscopy, fasting, blood work, "
        "appointment, procedure, surgery, prep instructions, book, schedule."
    )
    # vad_filter drops non-speech before decoding; condition_on_previous_text=False
    # stops the repeat-loop hallucinations seen in real testing.
    segments, info = model.transcribe(
        audio_path,
        language="en",
        initial_prompt=domain_vocabulary,
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,  # no fallback retries: they cost seconds and the high-temperature ones invent text
    )
    segments = list(segments)
    text = segments_to_text(segments)
    _log_stt(audio_path, segments, text)
    return text