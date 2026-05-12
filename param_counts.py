import argparse
from typing import Any, Dict, Optional

from src.model_dense import DenseModel
from src.model_moe import MoEModel
from src.utils import load_config


def get_vocab_size(config: Dict[str, Any]) -> int:
    tok_cfg = config.get("tokenizer", {})
    vocab_size = tok_cfg.get("vocab_size")
    if vocab_size is None:
        raise ValueError("tokenizer.vocab_size missing from config")
    return int(vocab_size)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Print total/active parameter counts for dense or MoE configs.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=str, help="Path to a YAML config (e.g. configs/moe.yaml).")
    src.add_argument(
        "--checkpoint",
        type=str,
        help="Path to a checkpoint .pt file (e.g. checkpoints/<run>/best.pt). Uses the saved config inside.",
    )
    p.add_argument(
        "--arch",
        type=str,
        choices=["dense", "moe"],
        help="Optional override. If omitted and using --checkpoint, arch is inferred from config.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint:
        import torch

        ckpt = torch.load(args.checkpoint, map_location="cpu")
        config = ckpt.get("config")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint does not contain a valid 'config' dict")
    else:
        config = load_config(args.config)

    vocab_size = get_vocab_size(config)

    arch = args.arch
    if arch is None:
        arch = "moe" if "moe" in config else "dense"

    if arch == "dense":
        model = DenseModel(config=config, vocab_size=vocab_size)
        total = int(model.num_params())
        active = total
    else:
        model = MoEModel(config=config, vocab_size=vocab_size)
        total = int(model.num_params())
        active = int(model.active_params_estimate())

    print(f"source: {args.checkpoint or args.config}")
    print(f"arch: {arch}")
    print(f"vocab_size: {vocab_size}")
    print(f"total_params: {total}")
    print(f"active_params_per_token: {active}")


if __name__ == "__main__":
    main()

