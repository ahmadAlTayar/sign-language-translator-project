"""Training loop: bf16 mixed precision, AdamW with warmup + cosine decay, early stopping on a validation metric."""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from dataclasses import asdict

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.data import build_dataloader, load_data_config
from src.models import SignTranslator
from src.text import TextTokenizer
from src.training.config import TrainConfig
from src.training.evaluate import evaluate, sequence_loss, to_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, lr: float, frontend_lr: float, weight_decay: float) -> torch.optim.AdamW:
    """The new front-end learns faster than pretrained T5. No weight decay on biases, norms and scales."""
    groups: dict[tuple[bool, bool], list] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_frontend = name.startswith("frontend.")
        decay = param.ndim >= 2 and "norm" not in name.lower()
        groups.setdefault((is_frontend, decay), []).append(param)
    return torch.optim.AdamW(
        [
            {"params": params, "lr": frontend_lr if is_frontend else lr, "weight_decay": weight_decay if decay else 0.0}
            for (is_frontend, decay), params in groups.items()
        ],
        fused=torch.cuda.is_available(),
    )


def train(cfg: TrainConfig, *, resume: bool = False, max_steps: int | None = None, val_batches: int | None = None) -> dict:
    """Train and return the final state. max_steps / val_batches shorten a smoke run."""
    dcfg = load_data_config(cfg.data_config)
    if dcfg.text.tokenizer != cfg.model.pretrained:
        raise ValueError(f"tokenizer {dcfg.text.tokenizer!r} does not match the model {cfg.model.pretrained!r}")
    oc, ec, mc = cfg.training, cfg.evaluation, cfg.model
    set_seed(oc.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    precision = oc.precision if device.type == "cuda" else "fp32"

    tokenizer = TextTokenizer(dcfg.text.tokenizer, dcfg.text.max_tokens)
    train_loader = build_dataloader(dcfg, "train", tokenizer=tokenizer)
    val_loader = build_dataloader(dcfg, "val", tokenizer=tokenizer, batch_size=ec.batch_size)
    data = train_loader.dataset
    model = SignTranslator(
        data.blocks, data.num_coords, mc.pretrained, mc.part_dim, mc.conv_layers, mc.dropout, mc.motion, mc.hand_shape
    ).to(device)

    optimizer = build_optimizer(model, oc.lr, oc.frontend_lr, oc.weight_decay)
    total_steps = max_steps or oc.epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(oc.warmup_steps, total_steps // 10), total_steps)

    lower_is_better = oc.monitor == "val_loss"
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {"epoch": 0, "step": 0, "best": math.inf if lower_is_better else -math.inf, "best_epoch": 0, "best_bleu": -1.0}
    if resume and (run_dir / "last.pt").exists():
        ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state = ckpt["state"]
        print(f"resumed after epoch {state['epoch']} (best {oc.monitor} {state['best']:.4f} at epoch {state['best_epoch']})")
    (run_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")
    shutil.copy(cfg.data_config, run_dir / "data_config.yaml")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"device {device} ({precision}) | params {n_params:.1f} M | train {len(data):,} clips, "
          f"{len(train_loader)} steps/epoch | val {len(val_loader.dataset):,} clips | monitor {oc.monitor} | run dir {run_dir}")

    for epoch in range(state["epoch"], oc.epochs):
        model.train()
        train_loader.batch_sampler.set_epoch(epoch)
        running, seen, t0 = 0.0, 0, time.perf_counter()
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{oc.epochs}", leave=False)
        for batch in bar:
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                logits = model(batch["landmarks"], batch["landmark_mask"], batch["frame_mask"], labels=batch["labels"])
            loss = sequence_loss(logits, batch["labels"], oc.label_smoothing)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss became {loss.item()} at step {state['step']}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), oc.grad_clip)
            optimizer.step()
            scheduler.step()

            state["step"] += 1
            running += loss.item()
            seen += 1
            if state["step"] % oc.log_every == 0:
                bar.set_postfix(loss=f"{running / seen:.3f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            if max_steps and state["step"] >= max_steps:
                break

        train_loss, minutes = running / max(seen, 1), (time.perf_counter() - t0) / 60
        result = evaluate(model, val_loader, tokenizer, device, precision=precision,
                          max_new_tokens=ec.max_new_tokens, num_beams=ec.num_beams, max_batches=val_batches)
        state["epoch"] = epoch + 1
        value = result["loss"] if lower_is_better else result["bleu"]
        improved = value < state["best"] if lower_is_better else value > state["best"]
        if improved:
            state["best"], state["best_epoch"] = value, epoch + 1
        state["best_bleu"] = max(state["best_bleu"], result["bleu"])
        distinct = len(set(result["hypotheses"]))

        record = {"epoch": epoch + 1, "step": state["step"], "train_loss": round(train_loss, 4),
                  "val_loss": round(result["loss"], 4), "val_bleu": round(result["bleu"], 2),
                  "bleu_precisions": result["bleu_precisions"], "distinct_predictions": distinct,
                  "lr_t5": scheduler.get_last_lr()[0], "out_scale": round(model.frontend.out_scale.item(), 2),
                  "train_minutes": round(minutes, 1)}
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"epoch {epoch + 1:3d} | train loss {train_loss:.3f} | val loss {result['loss']:.3f} | "
              f"val BLEU {result['bleu']:5.2f} | distinct {distinct}/{len(result['hypotheses'])} "
              f"{'(best)' if improved else ''} | {minutes:.1f} min")
        for hyp, ref in list(zip(result["hypotheses"], result["references"]))[: ec.num_examples]:
            print(f"    ref:  {ref[:100]}\n    pred: {hyp[:100]}")

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "state": state, "train_config": asdict(cfg)}
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            torch.save({"model": model.state_dict(), "state": state, "train_config": asdict(cfg)}, run_dir / "best.pt")
            (run_dir / "best_val_predictions.tsv").write_text(
                "sample_key\treference\tprediction\n"
                + "".join(f"{k}\t{r}\t{h}\n" for k, r, h in zip(result["sample_keys"], result["references"], result["hypotheses"])),
                encoding="utf-8",
            )
        if max_steps and state["step"] >= max_steps:
            break
        if epoch + 1 - state["best_epoch"] >= oc.patience:
            print(f"no {oc.monitor} improvement for {oc.patience} epochs, stopping")
            break

    print(f"best {oc.monitor} {state['best']:.4f} at epoch {state['best_epoch']} (best val BLEU seen {state['best_bleu']:.2f}) "
          f"-> {run_dir / 'best.pt'}")
    return state
