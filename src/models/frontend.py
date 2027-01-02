"""Turn landmark frames into a shorter sequence of vectors that the T5 encoder reads instead of words."""

from __future__ import annotations

import torch
from torch import nn

HAND_BLOCKS = ("left_hand", "right_hand")
WRIST, MIDDLE_KNUCKLE = 0, 9  # MediaPipe hand point ids
MOTION_SCALE = 10.0  # frame-to-frame changes are ~0.05 shoulder widths; this brings them near 0.5


class LandmarkFrontend(nn.Module):
    """(B, T, P, C) landmarks -> (B, T / 2**conv_layers, d_model) vectors and their mask.

    1. Each body part (pose, hands, face) gets its own projection of
       - its coordinates and detection mask (so the model knows which points are missing),
       - if motion: how every point moved since the previous frame,
       - if hand_shape (hands only): the hand's points relative to its wrist, divided by the
         hand size, so finger shapes look the same wherever the hand is.
    2. The parts are joined and projected to the T5 width.
    3. Strided 1-D convolutions shorten the clip in time (4x with two layers).
    4. A learnable scale, started at the size of T5's word vectors, so the sign information is
       not drowned out inside the pretrained T5 encoder.
    """

    def __init__(
        self,
        blocks: dict[str, slice],
        num_coords: int,
        d_model: int,
        part_dim: int = 128,
        conv_layers: int = 2,
        dropout: float = 0.1,
        motion: bool = True,
        hand_shape: bool = True,
        out_scale: float = 1.0,
    ):
        super().__init__()
        self.blocks = {name: (s.start, s.stop) for name, s in blocks.items()}
        self.motion = motion
        self.hand_shape = hand_shape

        def input_size(name: str, n: int) -> int:
            size = n * num_coords + n
            if motion:
                size += n * num_coords
            if hand_shape and name in HAND_BLOCKS:
                size += n * num_coords
            return size

        self.parts = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(input_size(name, stop - start), part_dim), nn.GELU(), nn.LayerNorm(part_dim))
                for name, (start, stop) in self.blocks.items()
            }
        )
        self.fuse = nn.Sequential(nn.Linear(part_dim * len(self.blocks), d_model), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.ModuleList(nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2) for _ in range(conv_layers))
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_model)
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))
        self.dropout = nn.Dropout(dropout)

    def part_features(self, name: str, coords: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """coords (B, T, n, C), seen (B, T, n) -> (B, T, features). Missing points give zeros."""
        feats = [coords.flatten(2), seen.to(coords.dtype)]
        if self.motion:
            both = (seen[:, 1:] & seen[:, :-1]).unsqueeze(-1).to(coords.dtype)
            step = (coords[:, 1:] - coords[:, :-1]) * both * MOTION_SCALE
            feats.append(torch.cat([torch.zeros_like(coords[:, :1]), step], dim=1).flatten(2))
        if self.hand_shape and name in HAND_BLOCKS:
            wrist = coords[:, :, WRIST : WRIST + 1]
            size = (coords[:, :, MIDDLE_KNUCKLE, :2] - coords[:, :, WRIST, :2]).norm(dim=-1).clamp_min(1e-3)
            ok = seen & seen[:, :, WRIST : WRIST + 1] & seen[:, :, MIDDLE_KNUCKLE : MIDDLE_KNUCKLE + 1]
            relative = (coords - wrist) / size[..., None, None] * ok.unsqueeze(-1).to(coords.dtype)
            feats.append(relative.flatten(2))
        return torch.cat(feats, dim=-1)

    def forward(
        self, landmarks: torch.Tensor, landmark_mask: torch.Tensor, frame_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = []
        for name, (start, stop) in self.blocks.items():
            parts.append(self.parts[name](self.part_features(name, landmarks[:, :, start:stop], landmark_mask[:, :, start:stop])))
        x = self.fuse(torch.cat(parts, dim=-1))

        lengths = frame_mask.sum(dim=1)
        for conv in self.convs:
            x = x * frame_mask.unsqueeze(-1).to(x.dtype)  # keep padding from leaking into real frames
            x = self.act(conv(x.transpose(1, 2))).transpose(1, 2)
            lengths = (lengths + 1) // 2  # stride 2 with padding 2 and kernel 5 gives ceil(T / 2)
            frame_mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]

        x = self.dropout(self.norm(x) * self.out_scale) * frame_mask.unsqueeze(-1).to(x.dtype)
        return x, frame_mask
