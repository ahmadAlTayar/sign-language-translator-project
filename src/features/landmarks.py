"""Landmark layout of the How2Sign cache and selection of the points fed to the model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Blocks inside the stored (T, 128, 3) arrays ("landmark_blocks" in preprocessing_config.json).
POSE = range(0, 33)
LEFT_HAND = range(33, 54)
RIGHT_HAND = range(54, 75)
FACE = range(75, 128)
NUM_STORED_POINTS = 128

# MediaPipe pose ids used as the body reference for normalization.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


def load_face_mesh_ids(dataset_dir: str | Path) -> list[int]:
    """MediaPipe face-mesh ids of the 53 stored face points, in storage order."""
    config = json.loads((Path(dataset_dir) / "preprocessing_config.json").read_text(encoding="utf-8"))
    ids = [int(i) for i in config["asl_face_landmarks"]]
    if len(ids) != len(FACE):
        raise ValueError(f"expected {len(FACE)} face ids in preprocessing_config.json, found {len(ids)}")
    return ids


def select_points(
    pose: list[int],
    face: str | list[int],
    face_mesh_ids: list[int],
) -> tuple[np.ndarray, dict[str, slice]]:
    """Choose which of the 128 stored points the model sees.

    Returns the indices into the stored arrays (output order: pose, left hand, right hand, face)
    and, for each block that is present, the slice it occupies in the selected output.
    """
    if len(set(pose)) != len(pose) or any(i not in POSE for i in pose):
        raise ValueError(f"pose ids must be unique values in 0..32, got {pose}")

    if face == "all":
        face_idx = list(FACE)
    elif face == "none":
        face_idx = []
    else:
        position = {mesh_id: FACE.start + k for k, mesh_id in enumerate(face_mesh_ids)}
        missing = [i for i in face if i not in position]
        if missing:
            raise ValueError(f"face ids {missing} are not among the stored face points {face_mesh_ids}")
        if len(set(face)) != len(face):
            raise ValueError(f"face ids must be unique, got {face}")
        face_idx = [position[i] for i in face]

    parts = [("pose", list(pose)), ("left_hand", list(LEFT_HAND)), ("right_hand", list(RIGHT_HAND)), ("face", face_idx)]
    indices: list[int] = []
    blocks: dict[str, slice] = {}
    for name, idx in parts:
        if idx:
            blocks[name] = slice(len(indices), len(indices) + len(idx))
            indices.extend(idx)
    return np.asarray(indices, dtype=np.int64), blocks
