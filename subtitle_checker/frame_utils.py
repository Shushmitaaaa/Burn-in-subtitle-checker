def crop_subtitle_region(frame, crop_ratio=0.15):
    """Return the bottom region of a video frame where subtitles are usually shown."""
    if frame is None:
        raise ValueError("frame cannot be None")

    if not 0 < crop_ratio <= 1:
        raise ValueError("crop_ratio must be greater than 0 and less than or equal to 1")

    frame_height = frame.shape[0]
    crop_start = int(frame_height * (1 - crop_ratio))

    return frame[crop_start:, :]
