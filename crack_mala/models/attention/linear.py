# mala/models/attention/linear.py
import torch
import torch.nn as nn
from einops import rearrange
from crack_mala.utils.rope import theta_shift

class LinearAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Q, K, V, output conv
        self.qkvo = nn.Conv2d(dim, dim * 4, kernel_size=1)
        # Local enhancement
        self.lepe = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        # Non-linearity for linear attention
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        sin, cos: RoPE positional embeddings, shape ((H*W), rope_dim)
        """
        B, C, H, W = x.shape

        # Compute Q, K, V, and output modulation O
        qkvo = self.qkvo(x)              # (B, 4*C, H, W)
        qkv = qkvo[:, :3*C, :, :]        # (B, 3*C, H, W)
        o = qkvo[:, 3*C:, :, :]          # (B, C, H, W)

        # Local enhancement from V
        lepe = self.lepe(qkv[:, 2*C:, :, :])  # (B, C, H, W)

        # Split into Q, K, V tensors
        q, k, v = rearrange(qkv, 'b (m n d) h w -> m b n (h w) d', m=3, n=self.num_heads)

        # Linear attention non-linearity
        q = self.elu(q) + 1
        k = self.elu(k) + 1

        # Precompute z (normalization term)
        z = q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) * self.scale

        # Apply RoPE
        q = theta_shift(q, sin, cos)
        k = theta_shift(k, sin, cos)

        # Linear attention core
        kv = (k.transpose(-2, -1) * (self.scale / (H * W)) ** 0.5) @ \
             (v * (self.scale / (H * W)) ** 0.5)

        res = q @ kv * (1 + 1/(z + 1e-6)) - z * v.mean(dim=2, keepdim=True)

        # Reshape back to (B, C, H, W)
        res = rearrange(res, 'b n (h w) d -> b (n d) h w', h=H, w=W)
        res = res + lepe

        # Final output modulation
        return self.proj(res * o)
