"""Body-relative landmark normalization (chosen in notebook 03, Section 2).

Stored coordinates are MediaPipe image coordinates: x is a fraction of the image width, y a fraction
of the image height, and z is a relative depth on roughly the same scale as x. The steps are:

1. aspect: multiply x and z by width / height, so every axis is measured in image heights.
2. center: subtract the mid-shoulder point from x and y (MediaPipe z is already relative).
3. scale:  divide every axis by the shoulder width.

After this the signer's shoulders sit at about (+0.5, 0) and (-0.5, 0), whatever the camera
distance or framing was.
"""

from __future__ import annotations

import numpy as np

from src.features.landmarks import LEFT_SHOULDER, RIGHT_SHOULDER

MODES = ("sample", "frame", "none")


def normalize_landmarks(
    landmarks: np.ndarray,
    mask: np.ndarray,
    aspect: float,
    mode: str = "sample",
    fallback_center: tuple[float, float] = (0.546, 0.536),
    fallback_width: float = 0.30,
    min_width: float = 0.05,
) -> np.ndarray:
    """Return a normalized float32 copy of `landmarks` (T, 128, 3).

    mask:     (T, 128) bool, True where a point was detected. Undetected points are carried through
              unchanged in value (usually NaN); the caller is expected to mask them afterwards.
    aspect:   image width / height of the source video.
    mode:     "sample" uses one reference per clip (median over frames), "frame" one per frame
              (frames without both shoulders fall back to the clip reference), "none" stops after
              the aspect correction.
    fallback_center / fallback_width: used when no frame has both shoulders. The center is given
              in image coordinates (fractions of width and height), the width in image heights.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    out = landmarks.astype(np.float32, copy=True)
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    if mode == "none":
        return out

    left = out[:, LEFT_SHOULDER, :2]
    right = out[:, RIGHT_SHOULDER, :2]
    mid = (left + right) / 2
    width = np.linalg.norm(left - right, axis=-1)
    ok = mask[:, LEFT_SHOULDER] & mask[:, RIGHT_SHOULDER] & np.isfinite(width) & (width >= min_width)

    if ok.any():
        clip_center = np.median(mid[ok], axis=0)
        clip_width = float(np.median(width[ok]))
    else:
        clip_center = np.array([fallback_center[0] * aspect, fallback_center[1]], dtype=np.float32)
        clip_width = float(fallback_width)

    n_frames = out.shape[0]
    if mode == "sample":
        center = np.broadcast_to(clip_center, (n_frames, 2))
        scale = np.full(n_frames, clip_width, dtype=np.float32)
    else:
        center = np.where(ok[:, None], mid, clip_center)
        scale = np.where(ok, width, clip_width)

    out[..., :2] -= center[:, None, :]
    out /= scale[:, None, None]
    return out
