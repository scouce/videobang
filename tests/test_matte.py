"""Synthetic tests for active-picture (matte) detection."""

import numpy as np
import pytest

from video_dsp.matte import (
    MatteCrop,
    detect_matte,
    dominant_crop,
    estimate_black_floor,
)


def _framed(height=120, width=160, bars=20, fill=0.0, seed=0):
    """Uniform ``fill`` border around a random-texture picture."""
    frame = np.full((height, width), fill, dtype=np.float32)
    generator = np.random.default_rng(seed)
    frame[bars : height - bars, bars : width - bars] = generator.uniform(
        0.20, 0.80, (height - 2 * bars, width - 2 * bars)
    )
    return frame


def _letterbox(height=120, width=160, bars=20):
    """Top/bottom bars only."""
    frame = _framed(height, width, bars=0)
    frame[:bars, :] = 0.0
    frame[height - bars :, :] = 0.0
    return frame


def test_pillarbox_is_detected():
    crop = detect_matte(_framed(bars=20))
    assert crop.key == (20, 20, 20, 20)


def test_letterbox_is_detected():
    crop = detect_matte(_letterbox(bars=18))
    assert crop.key == (18, 18, 0, 0)


def test_night_sky_with_detail_is_not_cropped():
    generator = np.random.default_rng(3)
    frame = generator.uniform(0.20, 0.80, (120, 160)).astype(np.float32)
    # Dark sky with grain and a few stars: dark but not flat.
    sky = 0.008 + generator.normal(0.0, 0.004, (45, 160))
    sky[5, 10] = 0.60
    sky[30, 120] = 0.45
    frame[:45, :] = np.clip(sky, 0.0, 1.0)
    assert detect_matte(frame).is_empty


def test_one_sided_bar_is_not_cropped():
    frame = _framed(bars=0)
    frame[:20, :] = 0.0
    assert detect_matte(frame).is_empty


def test_thick_bars_are_not_cropped():
    # 40 px top + 40 px bottom on 120 px is 66 % of the frame.
    assert detect_matte(_framed(bars=40)).is_empty


def test_fully_black_frame_is_not_a_matte():
    assert detect_matte(np.zeros((120, 160), dtype=np.float32)).is_empty


def test_limited_range_black_is_detected_relative_to_floor():
    floor = 16.0 / 255.0
    frame = _framed(bars=22, fill=floor)
    crop = detect_matte(frame, black_floor=floor)
    assert crop.key == (22, 22, 22, 22)


def test_black_floor_ignores_frames_without_bars():
    framed = _framed(bars=20)
    full = np.random.default_rng(7).uniform(0.03, 0.90, (120, 160)).astype(np.float32)
    assert estimate_black_floor([full, framed]) == 0.0


def test_black_floor_follows_limited_range():
    floor = 16.0 / 255.0
    full = np.random.default_rng(9).uniform(floor, 0.90, (120, 160)).astype(np.float32)
    full[:3, :] = floor  # 2.5 % of the frame sits exactly on the container black
    assert estimate_black_floor([full]) == pytest.approx(floor, abs=1e-6)


def test_crop_applies_and_reports_fractions():
    frame = _framed(height=120, width=160, bars=20)
    crop = MatteCrop(top=20, bottom=20, left=20, right=20)
    active = crop.apply(frame)
    assert active.shape == (80, 120)
    record = crop.as_dict(160, 120)
    assert record["has_matte"] is True
    assert record["fractions"]["top"] == 20 / 120
    assert record["active_area_fraction"] == (120 * 80) / (160 * 120)
    assert crop.fractions(160, 120)["left"] == 0.125


def test_dominant_crop_is_stable_and_deterministic():
    common = MatteCrop(20, 20, 20, 20)
    crops = [common] * 18 + [MatteCrop()] * 2
    assert dominant_crop(crops) == common
    assert dominant_crop([MatteCrop(10, 10, 0, 0), MatteCrop(10, 10, 0, 0)]) == MatteCrop(
        10, 10, 0, 0
    )
    assert dominant_crop([]) == MatteCrop()
