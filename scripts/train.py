"""Train the gloss-free sign translator.

    python scripts/train.py                          # full training with configs/train.yaml
    python scripts/train.py --resume                 # continue from outputs/runs/<run_name>/last.pt
    python scripts/train.py --smoke                  # 200 steps + 3 val batches, to check everything runs
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.config import DEFAULT_TRAIN_CONFIG, load_train_config  # noqa: E402
from src.training.train import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_TRAIN_CONFIG))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="short run into outputs/runs/smoke_test")
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    if args.smoke:
        cfg = replace(cfg, run_name="smoke_test")
        train(cfg, max_steps=200, val_batches=3)
    else:
        train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
