"""
demo.py
-------
End-to-end demo for the Audio-Subtitle Mismatch Flagging Tool.

Pipeline:
  1. Transcribe audio from video using Whisper (audio_transcriber.py)
  2. Crop subtitle region from video frames (subtitle_checker/frame_utils.py)
  3. Detect mismatches and generate HTML report (mismatch_detector.py)

Usage:
    python demo.py <video_file> [language_code]

Example:
    python demo.py sample_hindi.mp4 hi

Known Limitations:
  - OCR step (Tesseract) requires system-level installation with Indic language
    packs. In this demo, subtitle text is extracted as a placeholder since
    Tesseract + Hindi pack setup is environment-dependent.
  - Whisper runs on CPU, so transcription may be slow for long videos.
  - yt-dlp requires a JS runtime (deno) for full YouTube format support.
"""

import sys
import os
import cv2

from audio_transcriber import transcribe_audio
from subtitle_checker.frame_utils import crop_subtitle_region
from mismatch_detector import detect_mismatches, generate_html_report


def extract_frame_at(video_path: str, timestamp: float):
    """Extract a single frame from the video at the given timestamp (seconds)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_number = int(timestamp * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def get_subtitle_text(frame) -> str:
    """
    Extract subtitle text from the cropped bottom region of a frame.

    NOTE: Full OCR requires Tesseract with Indic language packs installed.
    This demo returns a placeholder to demonstrate the pipeline structure.
    In production, replace this with:
        pytesseract.image_to_string(cropped, lang='hin')
    """
    if frame is None:
        return ""
    cropped = crop_subtitle_region(frame, crop_ratio=0.15)
    # Save cropped frame for visual proof in demo
    cv2.imwrite(f"cropped_subtitle_region.png", cropped)
    # Placeholder — swap with pytesseract call once Tesseract+Hindi pack is installed
    return "[OCR placeholder — Tesseract not configured in this environment]"


def main():
    if len(sys.argv) < 2:
        print("Usage: python demo.py <video_file> [language_code]")
        sys.exit(1)

    video_path = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.exists(video_path):
        print(f"Error: File not found — {video_path}")
        sys.exit(1)

    # Step 1: Audio Transcription
    print(f"\n[Step 1] Transcribing audio from: {video_path}")
    segments = transcribe_audio(video_path, language=language)
    print(f"  -> {len(segments)} segments transcribed.")

    # Step 2 + 3: Frame extraction, subtitle crop, mismatch detection
    print("\n[Step 2] Extracting frames and cropping subtitle regions...")
    mismatch_inputs = []
    for seg in segments:
        frame = extract_frame_at(video_path, seg.midpoint)
        subtitle_text = get_subtitle_text(frame)
        mismatch_inputs.append({
            "timestamp": seg.midpoint,
            "audio_text": seg.text,
            "subtitle_text": subtitle_text,
        })

    print(f"  -> Processed {len(mismatch_inputs)} segments.")

    # Step 3: Mismatch Detection
    print("\n[Step 3] Running mismatch detection...")
    results = detect_mismatches(mismatch_inputs, threshold=0.75)
    flagged = sum(1 for r in results if r.flagged)
    print(f"  -> {flagged}/{len(results)} segments flagged for review.")

    # Generate HTML Report
    report_path = "mismatch_report.html"
    generate_html_report(results, output_path=report_path)
    print(f"\n[Done] Report saved to: {report_path}")
    print(f"       Cropped subtitle frame saved to: cropped_subtitle_region.png")


if __name__ == "__main__":
    main()