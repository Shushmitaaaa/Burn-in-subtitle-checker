"""
mismatch_detector.py
--------------------
Goal 3: Mismatch Detection & Report Generation

Compares transcribed audio text against OCR subtitle text
and flags segments where they diverge below a similarity threshold.
Generates a human-readable HTML report for reviewer use.

Supports Hindi, Kannada, and other Indic scripts.
"""

from dataclasses import dataclass
from typing import List
from rapidfuzz import fuzz


DEFAULT_THRESHOLD = 0.75


@dataclass
class MismatchResult:
    """Represents the comparison result for a single segment."""

    timestamp: float
    audio_text: str
    subtitle_text: str
    score: float
    flagged: bool

    @property
    def status(self) -> str:
        """Returns REVIEW if flagged, OK otherwise."""
        return "REVIEW" if self.flagged else "OK"


def compute_similarity(audio_text: str, subtitle_text: str) -> float:
    """
    Computes a normalized similarity score between two strings.

    Uses token_sort_ratio from rapidfuzz to handle word order
    differences between ASR output and subtitle text.

    Args:
        audio_text: Transcribed text from Whisper ASR.
        subtitle_text: OCR extracted subtitle text.

    Returns:
        Similarity score between 0.0 and 1.0.
    """
    if not audio_text and not subtitle_text:
        return 1.0
    if not audio_text or not subtitle_text:
        return 0.0

    score = fuzz.token_sort_ratio(audio_text.strip(), subtitle_text.strip())
    return round(score / 100, 4)


def detect_mismatches(
    segments: List[dict],
    threshold: float = DEFAULT_THRESHOLD,
) -> List[MismatchResult]:
    """
    Compares audio and subtitle text for each segment and flags mismatches.

    Args:
        segments: List of dicts with keys:
                  - 'timestamp' (float): segment midpoint in seconds
                  - 'audio_text' (str): transcribed audio text
                  - 'subtitle_text' (str): OCR extracted subtitle text
        threshold: Similarity score below which a segment is flagged.
                   Defaults to 0.75.

    Returns:
        List of MismatchResult objects.

    Raises:
        ValueError: If threshold is not between 0.0 and 1.0.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}")

    results = []
    for seg in segments:
        score = compute_similarity(seg["audio_text"], seg["subtitle_text"])
        results.append(
            MismatchResult(
                timestamp=seg["timestamp"],
                audio_text=seg["audio_text"],
                subtitle_text=seg["subtitle_text"],
                score=score,
                flagged=score < threshold,
            )
        )
    return results


def generate_html_report(
    results: List[MismatchResult],
    output_path: str = "mismatch_report.html",
) -> str:
    """
    Generates a human-readable HTML report of mismatch results.

    Args:
        results: List of MismatchResult objects.
        output_path: Path to save the HTML report.

    Returns:
        Path to the generated HTML file.
    """
    flagged_count = sum(1 for r in results if r.flagged)
    total = len(results)

    rows = ""
    for r in results:
        row_class = "flagged" if r.flagged else "ok"
        rows += f"""
        <tr class="{row_class}">
            <td>{r.timestamp:.2f}s</td>
            <td>{r.audio_text}</td>
            <td>{r.subtitle_text}</td>
            <td>{r.score:.2f} — {r.status}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Audio-Subtitle Mismatch Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 2rem; }}
        h1 {{ color: #333; }}
        .summary {{ margin-bottom: 1rem; color: #555; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        tr.flagged {{ background-color: #ffe5e5; }}
        tr.ok {{ background-color: #e5ffe5; }}
    </style>
</head>
<body>
    <h1>Audio-Subtitle Mismatch Report</h1>
    <p class="summary">Total segments: {total} | Flagged for review: {flagged_count}</p>
    <table>
        <thead>
            <tr>
                <th>Timestamp</th>
                <th>Audio Text</th>
                <th>Subtitle Text</th>
                <th>Match Score</th>
            </tr>
        </thead>
        <tbody>{rows}
        </tbody>
    </table>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    return output_path