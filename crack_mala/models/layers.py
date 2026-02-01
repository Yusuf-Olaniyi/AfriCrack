# mala/models/layers.py
import torch
import torch.nn as nn

from crack_mala.config import ModelConfig
from crack_mala.models.blocks import Block, LayerNorm2d
from crack_mala.utils.rope import RoPE


class TokenEmbedding(nn.Module):
    """Token embedding if you use integer token IDs (NLP-style)."""
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(token_ids)  # (B, N, D)


class PositionalEmbedding(nn.Module):
    """Learned positional embedding (fallback alternative to RoPE)."""
    def __init__(self, max_len: int, embed_dim: int):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        if N > self.pos.shape[1]:
            raise ValueError(f"Sequence length {N} > max_len {self.pos.shape[1]}")
        return x + self.pos[:, :N, :]


# class TransformerModel(nn.Module):
#     """
#     A minimal transformer encoder that supports:
#       - per-layer attention schedule
#       - RoPE (for vanilla attention)
#       - optional classification head

#     Input options:
#       1) token_ids: (B, N) if cfg.vocab_size is set
#       2) x: (B, N, D) if vocab_size is None (already-embedded tokens)
#     """
#     def __init__(self, cfg: ModelConfig, max_len: int = 2048):
#         super().__init__()
#         self.cfg = cfg
#         self.max_len = max_len

#         # Embedding path (optional)
#         if cfg.vocab_size is not None:
#             self.token_embed = TokenEmbedding(cfg.vocab_size, cfg.embed_dim)
#         else:
#             self.token_embed = None

#         # If not using RoPE, we provide learned positional embedding as a simple default.
#         self.pos_embed = None if cfg.use_rope else PositionalEmbedding(max_len=max_len, embed_dim=cfg.embed_dim)

#         # RoPE setup (applies to q,k inside vanilla attention)
#         self.rope = None
#         if cfg.use_rope:
#             self.rope = RotaryEmbedding(head_dim=cfg.embed_dim // cfg.num_heads, theta=cfg.rope_theta)

#         schedule = cfg.resolved_schedule()

#         def rope_fn(q, k):
#             # q,k: (B, H, N, hd)
#             cos, sin = self.rope.get_cos_sin(seq_len=q.shape[-2], device=q.device, dtype=q.dtype)
#             return apply_rope_to_qk(q, k, cos, sin)

#         self.blocks = nn.ModuleList([
#             Block(
#                 embed_dim=cfg.embed_dim,
#                 num_heads=cfg.num_heads,
#                 ffn_dim=cfg.ffn_dim,
#                 attn_type=schedule[i],
#                 attn_backend=cfg.attn_backend,
#                 dropout=cfg.dropout,
#                 use_rope=cfg.use_rope and schedule[i].lower() == "vanilla",
#                 rope_fn=rope_fn if (cfg.use_rope and schedule[i].lower() == "vanilla") else None,
#             )
#             for i in range(cfg.depth)
#         ])

#         self.norm = nn.LayerNorm(cfg.embed_dim)

#         # Optional head
#         self.num_classes = cfg.num_classes
#         if cfg.num_classes is not None:
#             self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim)) if cfg.pool == "cls" else None
#             self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)
#         else:
#             self.cls_token = None
#             self.head = None

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         If cfg.vocab_size is set, x should be token_ids (B, N) (dtype long).
#         Else x should be embeddings (B, N, D).
#         """
#         if self.token_embed is not None:
#             x = self.token_embed(x)

#         if self.head is not None and self.cfg.pool == "cls":
#             B = x.shape[0]
#             cls = self.cls_token.expand(B, -1, -1)  # (B,1,D)
#             x = torch.cat([cls, x], dim=1)          # (B,1+N,D)

#         if self.pos_embed is not None:
#             x = self.pos_embed(x)

#         for blk in self.blocks:
#             x = blk(x)

#         x = self.norm(x)

#         if self.head is None:
#             return x  # (B, N, D)

#         if self.cfg.pool == "cls":
#             pooled = x[:, 0]  # CLS token
#         else:
#             pooled = x.mean(dim=1)

#         return self.head(pooled)

class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),

            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),

            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),

            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),

            nn.Conv2d(embed_dim // 2, embed_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
        )

    def forward(self, x):
        return self.proj(x)
    
class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.
    Args:
            flags (list[str]): list of attention types per block ['l' or 'v']
            embed_dim (int): input channels
            out_dim (int): output channels after downsampling
            depth (int): number of blocks
            num_heads (int): attention heads
            ffn_dim (int): hidden dimension in FFN
            downsample (nn.Module, optional): PatchMerging module
    """
    def __init__(self, flags, embed_dim, out_dim, depth, num_heads, ffn_dim, drop_path=0.0,
                 downsample=None, layerscale=False, layer_init_value=1e-6):
        super().__init__()
        self.embed_dim = embed_dim
        self.RoPE = RoPE(embed_dim, num_heads)

        self.blocks = nn.ModuleList([
            Block(flags[i], embed_dim, num_heads, ffn_dim,
                  drop_path[i] if isinstance(drop_path, list) else drop_path,
                  layerscale, layer_init_value)
            for i in range(depth)
        ])

        self.downsample = downsample(dim=embed_dim, out_dim=out_dim) if downsample is not None else None

    def forward(self, x):
        B, C, H, W = x.size()
        sin, cos = self.RoPE((H, W))

        for blk in self.blocks:
            x = blk(x, sin, cos)

        if self.downsample:
            x_down = self.downsample(x)
            return x, x_down
        return x, x

class PatchMerging(nn.Module):
    """Downsample feature maps by 2x using conv + SyncBatchNorm."""

    def __init__(self, dim, out_dim):
        super().__init__()
        self.reduction = nn.Conv2d(dim, out_dim, 3, 2, 1)
        self.norm = nn.SyncBatchNorm(out_dim)

    def forward(self, x):
        x = self.reduction(x)
        x = self.norm(x)
        return x

class RankBoostLinearTransformerAttn(nn.Module):
    """MALA backbone."""

    # def __init__(self, in_chans=3, out_indices=(0,1,2,3), flagss=None,
    #              embed_dims=None, depths=None, num_heads=None, mlp_ratios=None,
    #              drop_path_rate=0.1, layerscales=None, layer_init_values=None, norm_eval=True):
    def __init__(self, cfg: ModelConfig, max_len: int = 2048):

        super().__init__()
        self.out_indices = cfg.out_indices
        self.norm_eval = cfg.norm_eval

        # defaults
        if cfg.flagss is None:
            default_flagss = [['l']*2, ['l']*2, ['v']*6, ['v']*2]
            flagss = []
            for stage_flags in default_flagss:
                converted_stage_flags = []
                for flag_char in stage_flags:
                    if flag_char == 'l':
                        converted_stage_flags.append('linear')
                    elif flag_char == 'v':
                        converted_stage_flags.append('vanilla')
                    else:
                        converted_stage_flags.append(flag_char) # Should not happen with default flags
                flagss.append(converted_stage_flags)

        if cfg.embed_dims is None:
            embed_dims = [96, 192, 384, 768]
        if cfg.depths is None:
            depths = [2,2,6,2]
        if cfg.num_heads is None:
            num_heads = [3,6,12,24]
        if cfg.mlp_ratios is None:
            mlp_ratios = [3,3,3,3]
        if cfg.layerscales is None:
            layerscales = [False]*4
        if cfg.layer_init_values is None:
            layer_init_values = [1e-6]*4

        self.patch_embed = PatchEmbed(cfg.in_chans, embed_dims[0])
        dpr = [x.item() for x in torch.linspace(0, cfg.drop_path_rate, sum(depths))]

        # Build layers
        self.layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            layer = BasicLayer(
                flags=flagss[i_layer],
                embed_dim=embed_dims[i_layer],
                out_dim=embed_dims[i_layer+1] if i_layer < len(depths)-1 else None,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                ffn_dim=int(mlp_ratios[i_layer]*embed_dims[i_layer]),
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer+1])],
                downsample=PatchMerging if i_layer < len(depths)-1 else None,
                layerscale=layerscales[i_layer],
                layer_init_value=layer_init_values[i_layer]
            )
            self.layers.append(layer)

        # Extra normalization for outputs
        self.extra_norms = nn.ModuleList([LayerNorm2d(d) for d in embed_dims])

    def forward(self, x):
        x = self.patch_embed(x)
        outs = []

        for i, layer in enumerate(self.layers):
            x_out, x = layer(x)
            if i in self.out_indices:
                x_out = self.extra_norms[i](x_out)
                outs.append(x_out)
        return tuple(outs)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
