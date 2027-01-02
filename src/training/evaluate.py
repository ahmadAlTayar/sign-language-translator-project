"""Translate a whole split and score it with BLEU."""

from __future__ import annotations

import sacrebleu
import torch
import torch.nn.functional as F

from src.text.tokenizer import IGNORE_INDEX


def sequence_loss(logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Mean cross-entropy over real tokens (labels padded with -100 are skipped)."""
    return F.cross_entropy(
        logits.flatten(0, 1).float(), labels.flatten(), ignore_index=IGNORE_INDEX, label_smoothing=label_smoothing
    )


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, *, precision="bf16", max_new_tokens=128, num_beams=1, max_batches=None) -> dict:
    """Validation loss (teacher forcing, no smoothing) and corpus BLEU of the generated sentences."""
    model.eval()
    hypotheses, references, keys = [], [], []
    loss_sum, token_count = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = to_device(batch, device)
        inputs = (batch["landmarks"], batch["landmark_mask"], batch["frame_mask"])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits = model(*inputs, labels=batch["labels"])
            ids = model.generate(*inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        n = int((batch["labels"] != IGNORE_INDEX).sum())
        loss_sum += float(sequence_loss(logits, batch["labels"])) * n
        token_count += n
        hypotheses += tokenizer.decode(ids.cpu())
        references += batch["sentences"]
        keys += batch["sample_keys"]

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {
        "loss": loss_sum / max(token_count, 1),
        "bleu": bleu.score,
        "bleu_precisions": [round(p, 2) for p in bleu.precisions],
        "hypotheses": hypotheses,
        "references": references,
        "sample_keys": keys,
    }
