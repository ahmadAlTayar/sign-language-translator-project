import numpy as np
import pytest

from src.features.landmarks import LEFT_SHOULDER, RIGHT_SHOULDER
from src.features.normalize import normalize_landmarks

ASPECT = 16 / 9


def make_clip(n_frames=5, seed=0):
    """Random points in image coordinates, shoulders at fixed known positions."""
    rng = np.random.default_rng(seed)
    lm = rng.uniform(0.2, 0.8, size=(n_frames, 128, 3)).astype(np.float32)
    lm[:, LEFT_SHOULDER, :2] = (0.6, 0.5)   # signer's left shoulder appears on the image right
    lm[:, RIGHT_SHOULDER, :2] = (0.4, 0.5)
    mask = np.ones((n_frames, 128), dtype=bool)
    return lm, mask


def test_shoulders_map_to_plus_minus_half():
    lm, mask = make_clip()
    out = normalize_landmarks(lm, mask, ASPECT)
    np.testing.assert_allclose(out[:, LEFT_SHOULDER, :2], [[0.5, 0.0]] * 5, atol=1e-6)
    np.testing.assert_allclose(out[:, RIGHT_SHOULDER, :2], [[-0.5, 0.0]] * 5, atol=1e-6)


def test_known_point_after_aspect_center_and_scale():
    lm, mask = make_clip()
    lm[:, 0, :] = (0.5, 0.75, 0.1)
    out = normalize_landmarks(lm, mask, ASPECT)
    width = 0.2 * ASPECT                      # shoulder distance in image heights
    expected_x = (0.5 * ASPECT - 0.5 * ASPECT) / width
    expected_y = (0.75 - 0.5) / width
    expected_z = 0.1 * ASPECT / width
    np.testing.assert_allclose(out[0, 0], [expected_x, expected_y, expected_z], atol=1e-5)


def test_frame_mode_removes_body_sway_and_sample_mode_keeps_it():
    lm, mask = make_clip(n_frames=4)
    lm[:, :, 0] += np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float32)[:, None]  # body drifts right
    sample = normalize_landmarks(lm, mask, ASPECT, mode="sample")
    frame = normalize_landmarks(lm, mask, ASPECT, mode="frame")
    np.testing.assert_allclose(frame[:, LEFT_SHOULDER, :2], [[0.5, 0.0]] * 4, atol=1e-5)
    assert np.ptp(sample[:, LEFT_SHOULDER, 0]) > 0.1


def test_falls_back_when_no_frame_has_both_shoulders():
    lm, mask = make_clip()
    mask[:, RIGHT_SHOULDER] = False
    out = normalize_landmarks(lm, mask, ASPECT, fallback_center=(0.5, 0.5), fallback_width=0.25)
    expected = (lm[:, 0, :2] * [ASPECT, 1.0] - [0.5 * ASPECT, 0.5]) / 0.25
    np.testing.assert_allclose(out[:, 0, :2], expected, atol=1e-5)
    assert np.isfinite(out).all()


def test_frames_with_missing_shoulders_use_clip_reference_in_frame_mode():
    lm, mask = make_clip(n_frames=3)
    mask[1, LEFT_SHOULDER] = False
    lm[1, LEFT_SHOULDER] = np.nan
    out = normalize_landmarks(lm, mask, ASPECT, mode="frame")
    np.testing.assert_allclose(out[1, RIGHT_SHOULDER, :2], [-0.5, 0.0], atol=1e-5)


def test_tiny_shoulder_width_is_treated_as_failed_detection():
    lm, mask = make_clip()
    lm[:, LEFT_SHOULDER, :2] = lm[:, RIGHT_SHOULDER, :2] + 0.001
    out = normalize_landmarks(lm, mask, ASPECT, fallback_width=0.3, min_width=0.05)
    assert np.isfinite(out).all()
    assert np.abs(out).max() < 10


def test_none_mode_only_corrects_aspect():
    lm, mask = make_clip()
    out = normalize_landmarks(lm, mask, ASPECT, mode="none")
    np.testing.assert_allclose(out[..., 0], lm[..., 0] * ASPECT, rtol=1e-6)
    np.testing.assert_allclose(out[..., 1], lm[..., 1], rtol=1e-6)


def test_input_is_not_modified():
    lm, mask = make_clip()
    before = lm.copy()
    normalize_landmarks(lm, mask, ASPECT, mode="frame")
    np.testing.assert_array_equal(lm, before)


def test_unknown_mode_raises():
    lm, mask = make_clip()
    with pytest.raises(ValueError):
        normalize_landmarks(lm, mask, ASPECT, mode="per_video")
