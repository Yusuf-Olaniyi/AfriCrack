# mala/config.py
from dataclasses import dataclass, field
from typing import List, Union, Optional


@dataclass
class ModelConfig:
    # Core transformer dims
    embed_dim: int = 128
    num_heads: int = 4
    ffn_dim: int = 512
    depth: int = 6
    dropout: float = 0.0

    # Attention selection:
    # - string: "vanilla" | "linear" | "resnet"
    # - list: per-layer schedule like ["linear","linear","vanilla",...]
    attn_schedule: Union[str, List[str]] = "vanilla"

    # Backend for "vanilla" attention:
    # "torch" uses PyTorch SDPA
    # "flash" is an alias for torch SDPA (flash may be used automatically if available)
    # "xformers" uses xformers memory_efficient_attention if installed
    attn_backend: str = "torch"

    # Rotary position embedding (RoPE)
    use_rope: bool = False
    rope_theta: float = 10000.0

    # Input / output
    vocab_size: Optional[int] = None  # if using token IDs (NLP-like)
    num_classes: Optional[int] = None  # if doing classification head

    # Convenience: classify using CLS token or mean pool
    pool: str = "mean"  # "mean" | "cls"

    def resolved_schedule(self) -> List[str]:
        """Return a list of attention types of length = depth."""
        if isinstance(self.attn_schedule, str):
            return [self.attn_schedule] * self.depth
        if len(self.attn_schedule) != self.depth:
            raise ValueError(
                f"attn_schedule length {len(self.attn_schedule)} must equal depth {self.depth}"
            )
        return list(self.attn_schedule)
