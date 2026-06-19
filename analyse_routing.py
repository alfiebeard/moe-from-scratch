#!/usr/bin/env python3
"""Routing specialisation analysis for the MoE.

Loads a trained checkpoint, runs NUM_BATCHES validation batches and
reports which tokens consistently route to the same expert at each layer.

After ``python train_moe.py``, set CHECKPOINT below to your
``checkpoints/<run_name>/best.pt``, then run ``python analyse_routing.py``.
"""

from collections import defaultdict
import torch

from src.data import get_batch, prepare_data
from src.model_moe import MoEModel

# --- Point at your local MoE checkpoint (from train_moe.py) ---
CHECKPOINT = "checkpoints/moe_20260428_213736/best.pt"
NUM_BATCHES = 500
BATCH_SIZE = 8
MIN_OCCURRENCES = 20
STRONG_THRESHOLD = 0.70
TOP_TOKENS_PER_EXPERT = 250
TOP_AMBIGUOUS_TOKENS = 100


def main() -> None:
    print(f"Loading checkpoint: {CHECKPOINT}")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    context_length = config["data"]["context_length"]

    print("Loading data (uses cache)...")
    data = prepare_data(config)
    tokenizer = data["tokenizer"]

    model = MoEModel(config=config, vocab_size=data["vocab_size"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n_layers = len(model.blocks)
    n_experts = model.blocks[0].ffn.num_experts

    # Hook storage: captured[layer_idx] holds top1_idx from the most recent forward
    captured: list[torch.Tensor | None] = [None] * n_layers

    def make_hook(layer_idx: int):
        def hook(module, inp, output):
            _, top1_idx = output
            captured[layer_idx] = top1_idx.detach().cpu()
        return hook

    for i, block in enumerate(model.blocks):
        block.ffn.router.register_forward_hook(make_hook(i))

    # Per-layer accumulator: token_id -> list of per-expert counts
    routing_counts: list[dict] = [
        defaultdict(lambda: [0] * n_experts) for _ in range(n_layers)
    ]

    total_decisions = NUM_BATCHES * BATCH_SIZE * context_length
    print(f"Running {NUM_BATCHES} batches ({total_decisions:,} token routing decisions per layer)...")

    with torch.no_grad():
        for _ in range(NUM_BATCHES):
            x, _ = get_batch(
                token_buffers=data["token_buffers"],
                split="dev",
                batch_size=BATCH_SIZE,
                context_length=context_length,
                device=torch.device("cpu"),
            )
            model(x)

            token_ids_flat = x.reshape(-1).tolist()  # [B*T]
            for layer_idx in range(n_layers):
                expert_ids = captured[layer_idx].tolist()  # type: ignore[union-attr]
                for tok_id, exp_id in zip(token_ids_flat, expert_ids):
                    routing_counts[layer_idx][tok_id][exp_id] += 1

    print(f"\n{'='*64}")
    print("Routing Specialisation Analysis")
    print(f"Checkpoint: {CHECKPOINT}  (step {ckpt['step']})")
    print(f"Token decisions per layer: {total_decisions:,}")
    print(f"Min occurrences filter   : {MIN_OCCURRENCES}")
    print(f"Strong preference cutoff : {STRONG_THRESHOLD:.0%}")
    print(f"{'='*64}")

    for layer_idx in range(n_layers):
        counts = routing_counts[layer_idx]

        qualified: list[tuple[float, int, int, str]] = []
        for tok_id, expert_cnts in counts.items():
            total = sum(expert_cnts)
            if total < MIN_OCCURRENCES:
                continue
            fracs = [c / total for c in expert_cnts]
            max_frac = max(fracs)
            preferred = fracs.index(max_frac)
            token_str = tokenizer.decode([tok_id])
            qualified.append((max_frac, preferred, total, token_str))

        qualified.sort(reverse=True)
        strong = [(f, e, n, t) for f, e, n, t in qualified if f >= STRONG_THRESHOLD]

        n_q = len(qualified)
        n_s = len(strong)
        print(f"\n--- Layer {layer_idx} ---")
        print(f"  Unique tokens seen (>={MIN_OCCURRENCES}x)   : {n_q}")
        print(f"  Strongly specialised (>{STRONG_THRESHOLD:.0%}) : {n_s} / {n_q}  ({n_s / max(n_q, 1) * 100:.1f}%)")

        for exp_id in range(n_experts):
            exp_tokens = [(f, n, t) for f, e, n, t in strong if e == exp_id]
            exp_tokens.sort(reverse=True)
            print(f"\n  Expert {exp_id} — top tokens by preference:")
            if not exp_tokens:
                print("    (none above threshold)")
            for frac, total, tok in exp_tokens[:TOP_TOKENS_PER_EXPERT]:
                print(f"    {repr(tok):25s}  {frac * 100:5.1f}%  (n={total:,})")

    # Summary table: tokens with no strong preference
    print(f"\n--- Ambiguous tokens (no layer shows strong preference) ---")
    # Collect tokens that are NOT strongly preferred in ANY layer
    strongly_routed = set()
    for layer_idx in range(n_layers):
        counts = routing_counts[layer_idx]
        for tok_id, expert_cnts in counts.items():
            total = sum(expert_cnts)
            if total < MIN_OCCURRENCES:
                continue
            fracs = [c / total for c in expert_cnts]
            if max(fracs) >= STRONG_THRESHOLD:
                strongly_routed.add(tok_id)

    # Most common tokens not in strongly_routed
    all_tok_totals: dict[int, int] = {}
    for layer_idx in range(n_layers):
        for tok_id, expert_cnts in routing_counts[layer_idx].items():
            all_tok_totals[tok_id] = all_tok_totals.get(tok_id, 0) + sum(expert_cnts)

    ambiguous = [
        (total, tok_id)
        for tok_id, total in all_tok_totals.items()
        if tok_id not in strongly_routed and total // n_layers >= MIN_OCCURRENCES
    ]
    ambiguous.sort(reverse=True)
    print(f"  {'token':25s}  {'total_seen':>10}")
    for total, tok_id in ambiguous[:TOP_AMBIGUOUS_TOKENS]:
        tok_str = tokenizer.decode([tok_id])
        print(f"  {repr(tok_str):25s}  {total // n_layers:>10,}")


if __name__ == "__main__":
    main()
