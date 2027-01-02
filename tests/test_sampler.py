import numpy as np
import pytest

from src.data.sampler import BucketBatchSampler

LENGTHS = np.random.default_rng(0).integers(1, 700, size=1003)


def padding_share(batches, lengths):
    padded = sum(len(b) * lengths[b].max() for b in batches)
    return 1 - sum(lengths[b].sum() for b in batches) / padded


@pytest.mark.parametrize("shuffle", [True, False])
def test_every_index_appears_exactly_once(shuffle):
    sampler = BucketBatchSampler(LENGTHS, batch_size=16, shuffle=shuffle, bucket_size_multiplier=10)
    seen = np.concatenate([np.array(b) for b in sampler])
    assert sorted(seen.tolist()) == list(range(len(LENGTHS)))
    assert len(list(sampler)) == len(sampler)


def test_drop_last_removes_only_the_partial_batch():
    sampler = BucketBatchSampler(LENGTHS, batch_size=16, drop_last=True, bucket_size_multiplier=10)
    batches = list(sampler)
    assert len(batches) == len(sampler) == len(LENGTHS) // 16
    assert all(len(b) == 16 for b in batches)


def test_bucketing_cuts_padding_compared_with_random_batches():
    sampler = BucketBatchSampler(LENGTHS, batch_size=16, bucket_size_multiplier=20)
    bucketed = [np.array(b) for b in sampler]
    perm = np.random.default_rng(1).permutation(len(LENGTHS))
    random_batches = [perm[i:i + 16] for i in range(0, len(perm), 16)]
    assert padding_share(bucketed, LENGTHS) < padding_share(random_batches, LENGTHS) / 2


def test_same_seed_and_epoch_give_same_order_and_epochs_differ():
    a = BucketBatchSampler(LENGTHS, batch_size=16, seed=3)
    b = BucketBatchSampler(LENGTHS, batch_size=16, seed=3)
    first_a, first_b = list(a), list(b)
    assert first_a == first_b
    assert list(a) != first_a          # epoch counter advanced
    a.set_epoch(0)
    assert list(a) == first_a          # set_epoch reproduces an earlier epoch


def test_evaluation_order_is_sorted_and_fixed():
    sampler = BucketBatchSampler(LENGTHS, batch_size=16, shuffle=False)
    flat = np.concatenate([np.array(b) for b in sampler])
    assert np.all(np.diff(LENGTHS[flat]) >= 0)
    assert list(sampler) == list(sampler)
