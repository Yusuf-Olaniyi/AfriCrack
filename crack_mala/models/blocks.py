# mala/models/blocks.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath

from .attention.factory import build_attention


class LayerNorm2d(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):
        # x: B C H W
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x

class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, activation_fn=F.gelu, dropout=0.0, activation_dropout=0.0, subconv=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.activation_fn = activation_fn
        self.activation_dropout_module = nn.Dropout(activation_dropout)
        self.dropout_module = nn.Dropout(dropout)

        self.fc1 = nn.Conv2d(self.embed_dim, ffn_dim, 1)
        self.fc2 = nn.Conv2d(ffn_dim, self.embed_dim, 1)
        self.dwconv = nn.Conv2d(ffn_dim, ffn_dim, 3, 1, 1, groups=ffn_dim) if subconv else None

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        self.dwconv.reset_parameters()

    def forward(self, x: torch.Tensor):
        '''
        x: (b h w c)
        '''
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.activation_dropout_module(x)
        if self.dwconv is not None:
            residual = x
            x = self.dwconv(x)
            x = x + residual
        x = self.fc2(x)
        x = self.dropout_module(x)
        return x
    
class Block(nn.Module):
    def __init__(self, attn_type, embed_dim, num_heads, ffn_dim, drop_path=0.0, layerscale=False, layer_init_value=1e-6):
        """
        Args:
            attn_type (str): 'l' for AddLinearAttention, 'v' for VanillaSelfAttention
            embed_dim (int): embedding dimension
            num_heads (int): number of attention heads
            ffn_dim (int): hidden dimension of FFN
            drop_path (float): stochastic depth rate
            layerscale (bool): whether to use LayerScale
            layer_init_value (float): initial gamma value for LayerScale
        """
        super().__init__()
        self.layerscale = layerscale

        self.norm1 = LayerNorm2d(embed_dim, eps=1e-6)
        self.norm2 = LayerNorm2d(embed_dim, eps=1e-6)

        self.attn = build_attention(
            attn_type=attn_type,
            dim=embed_dim,
            num_heads=num_heads
        )

        self.ffn = FeedForwardNetwork(embed_dim, ffn_dim)
        self.pos = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, groups=embed_dim)
        self.drop_path = DropPath(drop_path)

        if layerscale:
            self.gamma_1 = nn.Parameter(layer_init_value * torch.ones(1, embed_dim, 1, 1),requires_grad=True)
            self.gamma_2 = nn.Parameter(layer_init_value * torch.ones(1, embed_dim, 1, 1),requires_grad=True)

    def forward(self, x, sin, cos):
        x = x + self.pos(x)
        if self.layerscale:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), sin, cos))
            x = x + self.drop_path(self.gamma_2 * self.ffn(self.norm2(x)))
        else:
            x = x + self.drop_path(self.attn(self.norm1(x), sin, cos))
            x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x