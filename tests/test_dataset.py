"""Checks against the real How2Sign cache. Skipped when the dataset is not on this machine."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data import How2SignLandmarks, build_dataloader, load_data_config
from src.data.metadata import build_index, load_excluded_keys, load_shard_overrides

CFG = load_data_config()
pytestmark = pytest.mark.skipif(
    not (CFG.dataset_dir / "metadata.parquet").exists(), reason="How2Sign landmark cache not found"
)


@pytest.fixture(scope="module")
def val_set():
    return How2SignLandmarks(CFG, "val")


def test_split_sizes_after_the_49_exclusions():
    sizes = {split: len(build_index(CFG, split)) for split in ("train", "val", "test")}
    assert sizes == {"train": 31088 - 45, "val": 1739 - 1, "test": 2349 - 3}


def test_excluded_samples_never_appear():
    excluded = load_excluded_keys(CFG.excluded_samples)
    assert len(excluded) == 49
    for split in ("train", "val", "test"):
        assert not set(build_index(CFG, split)["sample_key"]) & excluded


def test_test_split_can_be_kept_complete():
    cfg = replace(CFG, exclude_in_splits=["train", "val"])
    assert len(build_index(cfg, "test")) == 2349


def test_min_train_frames_filters_train_only():
    cfg = replace(CFG, min_train_frames=10)
    assert build_index(cfg, "train")["n_frames"].min() >= 10
    assert build_index(cfg, "val")["n_frames"].min() < 10


def test_shard_overrides_are_applied():
    overrides = load_shard_overrides(CFG.shard_overrides)
    index = build_index(CFG, "val").set_index("sample_key")
    for key, shard in overrides.items():
        assert index.loc[key, "shard_path"].endswith(shard)


def test_items_have_expected_shapes_and_no_bad_values(val_set):
    rng = np.random.default_rng(0)
    for i in rng.choice(len(val_set), size=25, replace=False):
        item = val_set[int(i)]
        x, mask = item["landmarks"], item["mask"]
        assert x.dtype == np.float32 and mask.dtype == bool
        assert x.shape == (val_set.lengths[i], 118, 3)
        assert mask.shape == x.shape[:2]
        assert np.isfinite(x).all()
        assert not x[~mask].any()               # undetected points are exactly zero
        assert isinstance(item["sentence"], str) and item["sentence"]


def test_shoulders_are_one_unit_apart_after_normalization(val_set):
    item = val_set[0]
    left, right = item["landmarks"][:, 11, :2], item["landmarks"][:, 12, :2]
    assert np.median(np.linalg.norm(left - right, axis=1)) == pytest.approx(1.0, abs=1e-3)


def test_long_clips_are_subsampled_to_max_frames():
    train_index = build_index(CFG, "train")
    long_key = train_index.loc[train_index["n_frames"] > CFG.max_frames, "sample_key"].iloc[0]
    dataset = How2SignLandmarks(CFG, "train")
    i = int(np.flatnonzero(dataset.index["sample_key"].to_numpy() == long_key)[0])
    assert len(dataset[i]["landmarks"]) == CFG.max_frames == dataset.lengths[i]


def test_face_none_and_no_z_change_the_shape():
    cfg = replace(CFG, landmarks=replace(CFG.landmarks, face="none", use_z=False))
    dataset = How2SignLandmarks(cfg, "val")
    assert dataset[0]["landmarks"].shape[1:] == (65, 2)
    assert "face" not in dataset.blocks


def test_loader_yields_padded_batches_in_length_order():
    loader = build_dataloader(CFG, "val", num_workers=0, batch_size=8)
    batches = [batch for _, batch in zip(range(3), loader)]
    for batch in batches:
        assert batch["landmarks"].shape[0] == 8
        assert batch["frame_mask"].sum(dim=1).tolist() == batch["lengths"].tolist()
    # evaluation order: shortest clips first, never decreasing
    lengths = pd.Series([n for batch in batches for n in batch["lengths"].tolist()])
    assert lengths.is_monotonic_increasing
