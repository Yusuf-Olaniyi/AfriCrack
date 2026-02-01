# mala/models/attention/vanilla.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from crack_mala.utils.rope import theta_shift



class VanillaSelfAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkvo = nn.Conv2d(dim, dim * 4, kernel_size=1)
        self.lepe = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, C, H, W)
        sin : (H*W, head_dim)
        cos : (H*W, head_dim)
        """
        B, C, H, W = x.shape
        HW = H * W

        # RoPE safety checks
        assert sin.shape == cos.shape, f"sin and cos must have same shape, got {sin.shape} vs {cos.shape}"

        assert sin.dim() == 2, f"sin/cos must be 2D tensors, got dim={sin.dim()}"

        assert sin.shape[0] == HW, f"RoPE length mismatch: expected {HW}, got {sin.shape[0]}"

        assert sin.shape[1] == self.head_dim, f"RoPE dim mismatch: expected {self.head_dim}, got {sin.shape[1]}"

        # QKV + output projection
        qkvo = self.qkvo(x)                    # (B, 4C, H, W)
        qkv = qkvo[:, :3*self.dim, :, :]
        o = qkvo[:, 3*self.dim:, :, :]

        # Local positional encoding
        lepe = self.lepe(qkv[:, 2*self.dim:, :, :])        # (B, C, H, W)

        # Reshape into heads
        q, k, v = rearrange(
            qkv,
            'b (m n d) h w -> m b n (h w) d',
            m=3,
            n=self.num_heads
        )

        # Apply RoPE
        q = theta_shift(q, sin, cos)
        k = theta_shift(k, sin, cos)

        # Vanilla attention
        attn = torch.softmax(
            self.scale * q @ k.transpose(-1, -2),
            dim=-1
        )

        res = attn @ v                         # (B, heads, HW, d)

        # Restore spatial layout
        res = rearrange(
            res,
            'b n (h w) d -> b (n d) h w',
            h=H, w=W
        )

        # LEPE + output gating
        res = res + lepe
        return self.proj(res * o)