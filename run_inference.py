from pathlib import Path
from typing import Optional

import torch
from tokenizers import Tokenizer

from src.model_dense import DenseModel
from src.model_moe import MoEModel

# --- Swap inference defaults here (or pass through your own wrapper later) ---
CKPT_PATH = "checkpoints/moe_20260424_200407/best.pt"
PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 120
TEMPERATURE = 0.8
TOP_K = 50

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


def main() -> None:
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    config = ckpt["config"]

    tokenizer_path = _resolve_tokenizer_path(config)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()

    device = pick_device(DEVICE)
    if "moe" in config:
        model = MoEModel(config=config, vocab_size=vocab_size)
    else:
        model = DenseModel(config=config, vocab_size=vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    context_length = config["data"]["context_length"]
    input_ids = tokenizer.encode(PROMPT).ids
    if len(input_ids) == 0:
        raise ValueError("Prompt produced no tokens")

    x = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            x_cond = x[:, -context_length:]
            outputs = model(x_cond)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            next_logits = logits[:, -1, :]
            next_token = _sample_next_token(next_logits, temperature=TEMPERATURE, top_k=TOP_K)
            x = torch.cat([x, next_token], dim=1)

    generated_ids = x[0].tolist()
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print("\n=== Generation ===")
    print(f"checkpoint: {CKPT_PATH}")
    print(f"prompt: {PROMPT!r}")
    print(
        f"new_tokens: {MAX_NEW_TOKENS} | temperature: {TEMPERATURE} | top_k: {TOP_K} | "
        f"device: {device}"
    )
    print("\n" + text + "\n")


if __name__ == "__main__":
    main()
