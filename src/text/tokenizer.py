"""T5 tokenizer wrapper: English sentences <-> the label ids the T5 decoder is trained on."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from src.text.clean import clean_text

IGNORE_INDEX = -100  # label value that the loss skips


class TextTokenizer:
    """The tokenizer must match the pretrained model, so `name` is also the model to load later.

    The files are downloaded once on first use and cached by Hugging Face.
    """

    def __init__(self, name: str = "t5-small", max_tokens: int = 128):
        from transformers import AutoTokenizer  # slow import, only paid when text is needed

        if max_tokens < 2:
            raise ValueError("max_tokens must be at least 2 (one token plus end-of-sentence)")
        self.name = name
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)

    @property
    def pad_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def eos_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    def encode_batch(self, sentences: Sequence[str]) -> torch.Tensor:
        """Labels (B, L), each ending in end-of-sentence, padded with IGNORE_INDEX.

        Pass them to T5 as `labels=`; the model builds its own shifted decoder input.
        """
        encoded = self.tokenizer(
            [clean_text(s) for s in sentences],
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        return encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, IGNORE_INDEX)

    def decode(self, ids: torch.Tensor | Sequence[Sequence[int]]) -> list[str]:
        """Token ids (labels or model output) back to sentences."""
        ids = torch.as_tensor(ids)
        ids = ids.masked_fill(ids == IGNORE_INDEX, self.pad_id)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
