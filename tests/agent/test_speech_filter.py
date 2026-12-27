"""
Tests for the speech-recognition confidence filter, app/voice/asr.py::_keep_segment.

The numbers come from live clips: real questions had no_speech_prob <= 0.03 and
avg_logprob >= -0.34; the phantom ones had >= 0.29 and <= -0.89. Small sample, so these
tests pin the behaviour, they do not prove the thresholds are right for every voice or room.
"""

from types import SimpleNamespace

import pytest

from app.voice.asr import _keep_segment


def seg(nsp, lp, cr=1.0):
    return SimpleNamespace(no_speech_prob=nsp, avg_logprob=lp, compression_ratio=cr)


@pytest.mark.parametrize("s", [seg(0.02, -0.27), seg(0.03, -0.34, 0.8), seg(0.0, -0.1, 1.2)],
                         ids=["real-1", "real-2", "real-3"])
def test_real_speech_is_kept(s):
    assert _keep_segment(s) is True


@pytest.mark.parametrize("s", [seg(0.29, -0.98), seg(0.49, -0.89), seg(0.58, -1.10), seg(0.73, -0.17, 5.4)],
                         ids=["getting-done", "mm-hmm", "see-you-in-a-minute", "looping-MMMM"])
def test_phantom_clips_are_dropped(s):
    assert _keep_segment(s) is False


def test_the_strict_rule_can_be_switched_off(monkeypatch):
    phantom = seg(0.49, -0.89)
    assert _keep_segment(phantom) is False
    monkeypatch.setenv("STT_DROP_NSP", "1")
    assert _keep_segment(phantom) is True


def test_looping_text_is_dropped_even_with_the_rule_off(monkeypatch):
    monkeypatch.setenv("STT_DROP_NSP", "1")
    assert _keep_segment(seg(0.1, -0.2, 5.4)) is False
