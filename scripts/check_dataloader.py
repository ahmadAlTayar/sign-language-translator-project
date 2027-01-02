"""Smoke check of the data pipeline: build a loader, pull some batches, show what the model will get.

Run from anywhere:
    python scripts/check_dataloader.py
    python scripts/check_dataloader.py --split val --batches 20 --workers 0
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data import build_dataloader, load_data_config  # noqa: E402
from src.data.config import DEFAULT_CONFIG  # noqa: E402
from src.text import TextTokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--workers", type=int, default=None, help="default: loader.num_workers from the config")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    tokenizer = TextTokenizer(cfg.text.tokenizer, cfg.text.max_tokens)
    loader = build_dataloader(cfg, args.split, num_workers=args.workers, tokenizer=tokenizer)
    dataset = loader.dataset
    print(f"split: {args.split} | samples: {len(dataset):,} | batches per epoch: {len(loader):,} | workers: {loader.num_workers}")
    print(f"points per frame: {dataset.num_points} x {dataset.num_coords} coords | blocks: "
          + ", ".join(f"{name} {s.start}-{s.stop - 1}" for name, s in dataset.blocks.items()))

    real = total = 0
    block_values = {name: [] for name in dataset.blocks}
    start = time.perf_counter()
    first_batch_s = None
    n_batches = 0
    for n_batches, batch in enumerate(loader, start=1):
        if first_batch_s is None:
            first_batch_s = time.perf_counter() - start
            print("\nfirst batch:")
            for key, value in batch.items():
                if torch.is_tensor(value):
                    print(f"  {key:14s} {tuple(value.shape)} {value.dtype}")
            print(f"  sentences[0]   {batch['sentences'][0][:90]!r}")
            print(f"  decoded[0]     {tokenizer.decode(batch['labels'][:1])[0][:90]!r}")

        x, frame_mask, point_mask = batch["landmarks"], batch["frame_mask"], batch["landmark_mask"]
        assert torch.isfinite(x).all(), "non-finite values in a batch"
        assert not x[~frame_mask].any(), "padding frames are not zero"
        assert not x[~point_mask].any(), "undetected points are not zero"
        real += int(frame_mask.sum())
        total += frame_mask.numel()
        if n_batches <= 10:
            for name, s in dataset.blocks.items():
                pts = x[:, :, s][point_mask[:, :, s]]
                block_values[name].append(pts[:, :2].numpy())
        if n_batches >= args.batches:
            break

    elapsed = time.perf_counter() - start
    steady = (elapsed - first_batch_s) / max(n_batches - 1, 1)
    print(f"\n{n_batches} batches in {elapsed:.1f} s (first batch {first_batch_s:.1f} s incl. worker start-up, "
          f"then {steady * 1000:.0f} ms per batch)")
    print(f"padding: {100 * (1 - real / total):.1f}% of frames in the batches")
    print(f"estimated time for one full epoch of loading: {steady * len(loader) / 60:.1f} min")

    print("\nnormalized x / y of detected points (first 10 batches), in shoulder widths:")
    for name, chunks in block_values.items():
        v = np.concatenate(chunks)
        p = np.percentile(v, [1, 50, 99], axis=0)
        print(f"  {name:10s} x p1/p50/p99 = {p[:, 0].round(2).tolist()}   y p1/p50/p99 = {p[:, 1].round(2).tolist()}")

    if torch.cuda.is_available():
        gpu = batch["landmarks"].to("cuda", non_blocking=True)
        print(f"\nlast batch moved to {torch.cuda.get_device_name(0)}: {tuple(gpu.shape)}")
    else:
        print("\nCUDA is not available: training would run on the CPU")


if __name__ == "__main__":
    main()
