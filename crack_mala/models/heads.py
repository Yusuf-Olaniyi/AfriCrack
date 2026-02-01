# mala/models/heads.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationHead(nn.Module):
    """
    Token-based segmentation head.

    Input:
        tokens: (B, N, D) where N = H * W
    Output:
        logits: (B, C, H, W)
    """
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        grid_size: tuple[int, int],
        upsample_scale: int = 1,
    ):
        super().__init__()
        self.H, self.W = grid_size
        self.num_classes = num_classes

        self.proj = nn.Linear(embed_dim, num_classes)

        self.upsample_scale = upsample_scale

    def forward(self, tokens: torch.Tensor):
        B, N, D = tokens.shape
        assert N == self.H * self.W, f"Expected {self.H*self.W} tokens, got {N}"

        logits = self.proj(tokens)              # (B, N, C)
        logits = logits.transpose(1, 2)         # (B, C, N)
        logits = logits.view(B, self.num_classes, self.H, self.W)

        if self.upsample_scale > 1:
            logits = F.interpolate(
                logits,
                scale_factor=self.upsample_scale,
                mode="bilinear",
                align_corners=False,
            )

        return logits
