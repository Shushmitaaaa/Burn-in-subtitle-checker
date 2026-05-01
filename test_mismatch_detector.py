"""Unit tests for mismatch_detector.py"""

import pytest
from mismatch_detector import (
    compute_similarity,
    detect_mismatches,
    generate_html_report,
    MismatchResult,
)


# --- compute_similarity tests ---

def test_identical_text():
    assert compute_similarity("hello world", "hello world") == 1.0


def test_empty_both():
    assert compute_similarity("", "") == 1.0


def test_empty_audio():
    assert compute_similarity("", "some subtitle") == 0.0


def test_empty_subtitle():
    assert compute_similarity("some audio", "") == 0.0


def test_partial_match():
    score = compute_similarity("वो कहाँ गई थी", "वो कहाँ गया था")
    assert 0.0 < score < 1.0


def test_exact_hindi_match():
    score = compute_similarity("ठीक है भाई", "ठीक है भाई")
    assert score == 1.0


# --- detect_mismatches tests ---

def test_detect_flags_low_score():
    segments = [
        {"timestamp": 10.2, "audio_text": "वो कहाँ गई थी", "subtitle_text": "वो कहाँ गया था"},
    ]
    results = detect_mismatches(segments, threshold=0.90)
    assert len(results) == 1
    assert results[0].flagged is True
    assert results[0].status == "REVIEW"


def test_detect_no_flag_high_score():
    segments = [
        {"timestamp": 45.7, "audio_text": "ठीक है भाई", "subtitle_text": "ठीक है भाई"},
    ]
    results = detect_mismatches(segments, threshold=0.75)
    assert results[0].flagged is False
    assert results[0].status == "OK"


def test_detect_empty_segments():
    results = detect_mismatches([])
    assert results == []


def test_invalid_threshold():
    with pytest.raises(ValueError):
        detect_mismatches([], threshold=1.5)


def test_invalid_threshold_negative():
    with pytest.raises(ValueError):
        detect_mismatches([], threshold=-0.1)


# --- generate_html_report tests ---

def test_generate_html_report_creates_file(tmp_path):
    results = [
        MismatchResult(
            timestamp=10.2,
            audio_text="वो कहाँ गई थी",
            subtitle_text="वो कहाँ गया था",
            score=0.61,
            flagged=True,
        ),
        MismatchResult(
            timestamp=45.7,
            audio_text="ठीक है भाई",
            subtitle_text="ठीक है भाई",
            score=1.0,
            flagged=False,
        ),
    ]
    output = tmp_path / "report.html"
    path = generate_html_report(results, str(output))
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert "REVIEW" in content
    assert "OK" in content
    assert "10.20s" in content