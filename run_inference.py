from pathlib import Path
from typing import Optional

import torch
from tokenizers import Tokenizer

from src.model_dense import DenseModel
from src.model_moe import MoEModel

# --- Swap inference defaults here (or pass through your own wrapper later) ---
# CKPT_PATH = "checkpoints/moe_3_domain_20260622_111522/best.pt"
# PROMPT = "Once upon a time"
CKPT_PATH = "checkpoints/moe_3_domain_20260624_160610/best.pt"  # coef=0.01
PROMPT    = "def train("
MAX_NEW_TOKENS = 120
TEMPERATURE = 0.8
TOP_K = 50

# Set to True to print a per-token routing table after generation (MoE only).
PRINT_ROUTING = True

# Device: set to "cuda", "mps", "cpu", or None.
# None = automatic — prefers CUDA, then Apple MPS (if available), else CPU.
DEVICE: Optional[str] = None


def pick_device(explicit: Optional[str]) -> torch.device:
    """Resolve runtime device; used only when you keep DEVICE=None for portable defaults."""
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_tokenizer_path(config: dict) -> Path:
    tokenizer_cfg = config["tokenizer"]
    if tokenizer_cfg.get("path"):
        return Path(tokenizer_cfg["path"])
    vocab_size = tokenizer_cfg["vocab_size"]
    if "datasets" in config["data"]:
        domains_slug = "_".join(sorted(ds["domain"] for ds in config["data"]["datasets"]))
        return Path(".cache/tokenizers") / f"mixed_{domains_slug}_bpe_{vocab_size}.json"
    return Path(".cache/tokenizers") / f"tinystories_bpe_{vocab_size}.json"


def _sample_next_token(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / temperature
    if top_k > 0:
        k = min(top_k, scaled.size(-1))
        values, _ = torch.topk(scaled, k)
        cutoff = values[..., -1, None]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _print_routing_trace(token_ids, routing_trace, prompt_len, tokenizer, n_layers):
    print("\n=== Routing trace (per BPE token) ===")
    layer_header = "  ".join(f"L{i}" for i in range(n_layers))
    print(f"  {'#':>4}  {'token':<20}  {layer_header}")
    print(f"  {'-'*4}  {'-'*20}  {'  '.join(['--'] * n_layers)}")
    for i, (tok_id, experts) in enumerate(zip(token_ids, routing_trace)):
        raw = tokenizer.id_to_token(tok_id).replace("Ġ", " ").replace("Ċ", "↵")
        marker = ">" if i >= prompt_len else " "
        expert_str = "  ".join(f"E{e}" for e in experts)
        print(f"{marker} {i:>4}  {repr(raw):<20}  {expert_str}")


def main() -> None:
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    config = ckpt["config"]

    tokenizer_path = _resolve_tokenizer_path(config)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()

    device = pick_device(DEVICE)
    is_moe = "moe" in config
    if is_moe:
        model = MoEModel(config=config, vocab_size=vocab_size)
    else:
        model = DenseModel(config=config, vocab_size=vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Register routing hooks (MoE only, when routing trace is requested)
    captured = []
    n_layers = 0
    if is_moe and PRINT_ROUTING:
        n_layers = len(model.blocks)
        captured = [None] * n_layers

        def make_hook(layer_idx):
            def hook(_module, _inp, output):
                _probs, top1_idx = output
                captured[layer_idx] = top1_idx.detach().cpu()
            return hook

        for i, block in enumerate(model.blocks):
            block.ffn.router.register_forward_hook(make_hook(i))

    context_length = config["data"]["context_length"]
    input_ids = tokenizer.encode(PROMPT).ids
    if len(input_ids) == 0:
        raise ValueError("Prompt produced no tokens")

    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    routing_trace = []  # routing_trace[i] = [expert_L0, expert_L1, ...] for token i

    with torch.no_grad():
        # First pass: run full prompt, capture routing for each prompt token position
        x_cond = x[:, -context_length:]
        outputs = model(x_cond)
        if captured:
            for pos in range(x_cond.shape[1]):
                routing_trace.append([int(captured[l][pos].item()) for l in range(n_layers)])

        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        next_token = _sample_next_token(logits[:, -1, :], temperature=TEMPERATURE, top_k=TOP_K)
        x = torch.cat([x, next_token], dim=1)
        if captured:
            routing_trace.append([int(captured[l][-1].item()) for l in range(n_layers)])

        for _ in range(MAX_NEW_TOKENS - 1):
            x_cond = x[:, -context_length:]
            outputs = model(x_cond)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            next_token = _sample_next_token(logits[:, -1, :], temperature=TEMPERATURE, top_k=TOP_K)
            x = torch.cat([x, next_token], dim=1)
            if captured:
                routing_trace.append([int(captured[l][-1].item()) for l in range(n_layers)])

    generated_ids = x[0].tolist()
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print("\n=== Generation ===")
    print(f"checkpoint: {CKPT_PATH}")
    print(f"prompt: {PROMPT!r}")
    print(f"new_tokens: {MAX_NEW_TOKENS} | temperature: {TEMPERATURE} | top_k: {TOP_K} | device: {device}")
    print("\n" + text + "\n")

    if is_moe and PRINT_ROUTING and routing_trace:
        _print_routing_trace(generated_ids, routing_trace, len(input_ids), tokenizer, n_layers)


if __name__ == "__main__":
    main()
