"""
audio_transcriber.py — refined
--------------------
Goal 1: Audio Transcription Module

Extracts audio from a video file and transcribes it into
timed text segments using OpenAI Whisper.

Each segment contains:
    - start: segment start time in seconds
    - end:   segment end time in seconds
    - text:  transcribed text for that segment

Supports multilingual transcription including Hindi and Kannada.
"""

import os
import whisper
import subprocess
from dataclasses import dataclass
from typing import List


@dataclass
class TranscribedSegment:
    """Represents a single transcribed audio segment."""
    start: float
    end: float
    text: str

    @property
    def midpoint(self) -> float:
        """Returns the midpoint timestamp of the segment in seconds."""
        return (self.start + self.end) / 2


def extract_audio(video_path: str, audio_output_path: str) -> str:
    """
    Extracts the audio track from a video file using ffmpeg.

    Args:
        video_path: Path to the input video file.
        audio_output_path: Path where the extracted audio will be saved.

    Returns:
        Path to the extracted audio file.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If ffmpeg fails to extract audio.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        audio_output_path,
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to extract audio.\nError: {result.stderr}"
        )

    return audio_output_path


def transcribe_audio(
    video_path: str,
    model_size: str = "base",
    language: str = None,
) -> List[TranscribedSegment]:
    """
    Transcribes audio from a video file into timed text segments.

    Args:
        video_path: Path to the input video file.
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large').
                    Defaults to 'base' for lightweight usage.
        language: Language code (e.g. 'hi' for Hindi, 'kn' for Kannada).
                  If None, Whisper auto-detects the language.

    Returns:
        List of TranscribedSegment objects with start, end, and text.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If audio extraction fails.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    audio_path = video_path.rsplit(".", 1)[0] + "_audio.wav"

    try:
        extract_audio(video_path, audio_path)
        model = whisper.load_model(model_size)
        transcribe_options = {"language": language} if language else {}
        result = model.transcribe(audio_path, **transcribe_options)

        segments = [
            TranscribedSegment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
            )
            for seg in result["segments"]
        ]

        return segments

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python audio_transcriber.py <video_path> [language_code]")
        print("Example: python audio_transcriber.py video.mp4 hi")
        sys.exit(1)

    video = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"Transcribing: {video}")
    segments = transcribe_audio(video, language=lang)

    for seg in segments:
        print(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}")
        print(f"  Midpoint: {seg.midpoint:.2f}s")