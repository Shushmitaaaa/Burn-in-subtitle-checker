import numpy as np
import pytest

from subtitle_checker.frame_utils import crop_subtitle_region


def test_crop_subtitle_region_defaults_to_bottom_15_percent():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    cropped = crop_subtitle_region(frame)

    assert cropped.shape == (15, 200, 3)


def test_crop_subtitle_region_accepts_custom_ratio():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    cropped = crop_subtitle_region(frame, crop_ratio=0.20)

    assert cropped.shape == (20, 200, 3)


def test_crop_subtitle_region_rejects_invalid_ratio():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="crop_ratio"):
        crop_subtitle_region(frame, crop_ratio=0)
