# mala/utils/rope.py
import math
import torch
import torch.nn as nn

class RoPE(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 4))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer('angle', angle)

    def forward(self, slen):
        H, W = slen
        idx_h = torch.arange(H).to(self.angle)
        idx_w = torch.arange(W).to(self.angle)

        # Calculate sin/cos components for H and W separately
        # These will have shape (H, rope_dim_per_coord) and (W, rope_dim_per_coord)
        sin_h_comp = torch.sin(idx_h.unsqueeze(-1) * self.angle.unsqueeze(0))
        cos_h_comp = torch.cos(idx_h.unsqueeze(-1) * self.angle.unsqueeze(0))

        sin_w_comp = torch.sin(idx_w.unsqueeze(-1) * self.angle.unsqueeze(0))
        cos_w_comp = torch.cos(idx_w.unsqueeze(-1) * self.angle.unsqueeze(0))

        # Expand these components to (H, W, rope_dim_per_coord) to be compatible for concatenation
        sin_h = sin_h_comp.unsqueeze(1).repeat(1, W, 1)
        cos_h = cos_h_comp.unsqueeze(1).repeat(1, W, 1)

        sin_w = sin_w_comp.unsqueeze(0).repeat(H, 1, 1)
        cos_w = cos_w_comp.unsqueeze(0).repeat(H, 1, 1)

        sin = torch.cat([sin_h, sin_w], -1).flatten(0, 1)
        cos = torch.cat([cos_h, cos_w], -1).flatten(0, 1)

def rotate_every_two(x):
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)

def theta_shift(x, sin, cos):
    return x * cos + rotate_every_two(x) * sin