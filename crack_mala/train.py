# mala/train.py
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from crack_mala.config import ModelConfig
from crack_mala.models.layers import RankBoostLinearTransformerAttn


def parse_args():
    p = argparse.ArgumentParser("mala training (minimal example)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Model
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--attn-backend", type=str, default="torch")
    p.add_argument("--attn-schedule", type=str, default="vanilla",
                   help='Either "vanilla" or comma list like "linear,linear,vanilla,vanilla,vanilla,vanilla"')
    p.add_argument("--use-rope", action="store_true")

    # Toy classification task
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=200)

    return p.parse_args()


def parse_schedule(attn_schedule_str: str, depth: int):
    s = attn_schedule_str.strip()
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) != depth:
            raise ValueError(f"Schedule length {len(parts)} != depth {depth}")
        return parts
    return s


def main():
    args = parse_args()
    device = torch.device(args.device)

    attn_schedule = parse_schedule(args.attn_schedule, args.depth)

    cfg = ModelConfig(
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        depth=args.depth,
        dropout=args.dropout,
        attn_schedule=attn_schedule,
        attn_backend=args.attn_backend,
        use_rope=args.use_rope,
        num_classes=args.num_classes,
        pool="mean",
        vocab_size=None,  # using continuous embeddings in this toy example
    )

    model = RankBoostLinearTransformerAttn(cfg, max_len=args.seq_len + 1).to(device)

    # Toy dataset: random sequences -> random labels
    X = torch.randn(args.steps * args.batch_size, args.seq_len, cfg.embed_dim)
    y = torch.randint(0, args.num_classes, (args.steps * args.batch_size,))
    ds = TensorDataset(X, y)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    step = 0
    for epoch in range(args.epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)  # (B, num_classes)
            loss = loss_fn(logits, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if step % 20 == 0:
                acc = (logits.argmax(dim=-1) == yb).float().mean().item()
                print(f"epoch={epoch} step={step} loss={loss.item():.4f} acc={acc:.3f}")
            step += 1

    print("Done.")


if __name__ == "__main__":
    main()
