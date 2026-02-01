# mala/models/attention/factory.py
from .linear import LinearAttention
from .vanilla import VanillaSelfAttention
from .resnet import ResNetAttention


def build_attention(attn_type: str, dim: int, num_heads: int, dropout: float = 0.0):
    attn_type = attn_type.lower()

    if attn_type == "linear":
        return LinearAttention(dim, num_heads)

    if attn_type == "vanilla":
        return VanillaSelfAttention(dim, num_heads)

    if attn_type == "resnet":
        return ResNetAttention(dim)

    raise ValueError(f"Unknown attention type: {attn_type}")
