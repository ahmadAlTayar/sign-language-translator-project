import numpy as np
import torch

from src.data.collate import collate_landmarks


def item(n_frames, key, n_points=5, n_coords=3):
    rng = np.random.default_rng(n_frames)
    mask = rng.random((n_frames, n_points)) > 0.3
    landmarks = np.where(mask[..., None], rng.normal(size=(n_frames, n_points, n_coords)), 0).astype(np.float32)
    return {"landmarks": landmarks, "mask": mask, "sentence": f"sentence {key}", "sample_key": key}


def test_pads_to_the_longest_clip_with_zeros_and_false_masks():
    batch = collate_landmarks([item(4, "a"), item(7, "b"), item(2, "c")])
    assert batch["landmarks"].shape == (3, 7, 5, 3)
    assert batch["landmarks"].dtype == torch.float32
    assert batch["landmark_mask"].shape == (3, 7, 5)
    assert batch["lengths"].tolist() == [4, 7, 2]
    assert batch["frame_mask"].sum(dim=1).tolist() == [4, 7, 2]
    assert batch["landmarks"][0, 4:].abs().sum() == 0
    assert not batch["landmark_mask"][2, 2:].any()


def test_keeps_values_and_order():
    items = [item(4, "a"), item(7, "b")]
    batch = collate_landmarks(items)
    np.testing.assert_array_equal(batch["landmarks"][1].numpy(), items[1]["landmarks"])
    np.testing.assert_array_equal(batch["landmark_mask"][0, :4].numpy(), items[0]["mask"])
    assert batch["sentences"] == ["sentence a", "sentence b"]
    assert batch["sample_keys"] == ["a", "b"]
