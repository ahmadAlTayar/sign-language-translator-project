"""Gloss-free sign language translator: landmark front-end -> pretrained T5 encoder-decoder -> English."""

from __future__ import annotations

import torch
from torch import nn

from src.models.frontend import LandmarkFrontend


class SignTranslator(nn.Module):
    """The front-end output replaces T5's word embeddings; the rest of T5 is the pretrained model.

    T5 uses relative position biases, so no position embedding has to be added to the landmarks.
    """

    def __init__(
        self,
        blocks: dict[str, slice],
        num_coords: int,
        pretrained: str = "t5-small",
        part_dim: int = 128,
        conv_layers: int = 2,
        dropout: float = 0.1,
        motion: bool = True,
        hand_shape: bool = True,
    ):
        super().__init__()
        from transformers import T5ForConditionalGeneration  # slow import, only paid when the model is built

        self.t5 = T5ForConditionalGeneration.from_pretrained(pretrained)
        # Start the front-end output at the same size as T5's word vectors (RMS about 23 for t5-small).
        word_rms = float(self.t5.get_input_embeddings().weight.detach().float().pow(2).mean().sqrt())
        self.frontend = LandmarkFrontend(
            blocks, num_coords, self.t5.config.d_model, part_dim, conv_layers, dropout, motion, hand_shape, word_rms
        )

    def encode(self, landmarks, landmark_mask, frame_mask) -> tuple[torch.Tensor, torch.Tensor]:
        return self.frontend(landmarks, landmark_mask, frame_mask)

    def forward(self, landmarks, landmark_mask, frame_mask, labels: torch.Tensor) -> torch.Tensor:
        """Decoder logits (B, L, vocab) for teacher-forced training. `labels` are padded with -100."""
        embeds, mask = self.encode(landmarks, landmark_mask, frame_mask)
        decoder_input_ids = self.t5.prepare_decoder_input_ids_from_labels(labels=labels)
        out = self.t5(inputs_embeds=embeds, attention_mask=mask.long(), decoder_input_ids=decoder_input_ids)
        return out.logits

    @torch.no_grad()
    def generate(self, landmarks, landmark_mask, frame_mask, max_new_tokens: int = 128, num_beams: int = 1) -> torch.Tensor:
        """Token ids of the predicted sentences; turn them into text with TextTokenizer.decode."""
        embeds, mask = self.encode(landmarks, landmark_mask, frame_mask)
        return self.t5.generate(
            inputs_embeds=embeds, attention_mask=mask.long(), max_new_tokens=max_new_tokens, num_beams=num_beams
        )
