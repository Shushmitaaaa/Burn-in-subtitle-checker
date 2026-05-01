"""Unit tests for audio_transcriber.py"""

import pytest
from audio_transcriber import TranscribedSegment


def test_transcribed_segment_midpoint():
    seg = TranscribedSegment(start=0.0, end=10.0, text="hello")
    assert seg.midpoint == 5.0


def test_transcribed_segment_midpoint_unequal():
    seg = TranscribedSegment(start=3.0, end=7.0, text="test")
    assert seg.midpoint == 5.0


def test_transcribed_segment_text():
    seg = TranscribedSegment(start=0.0, end=5.0, text="नमस्ते")
    assert seg.text == "नमस्ते"


def test_extract_audio_file_not_found():
    from audio_transcriber import extract_audio
    with pytest.raises(FileNotFoundError):
        extract_audio("nonexistent_video.mp4", "output.wav")


def test_transcribe_audio_file_not_found():
    from audio_transcriber import transcribe_audio
    with pytest.raises(FileNotFoundError):
        transcribe_audio("nonexistent_video.mp4")