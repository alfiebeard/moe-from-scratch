from pathlib import Path
from typing import Any, Dict, Iterable

import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from tqdm.auto import tqdm

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
DEFAULT_TOKENIZER_DIR = Path(".cache/tokenizers")
DEFAULT_TOKEN_BUFFER_DIR = Path(".cache/token-buffers")


def load_splits(
    dataset_name: str,
    train_split: str,
    test_split: str,
    dev_from_train_pct: float,
    split_seed: int,
) -> Dict[str, object]:
    # Train -> train/dev split, test unchanged
    dataset = load_dataset(dataset_name)
    train_dev = dataset[train_split].train_test_split(
        test_size=dev_from_train_pct,
        seed=split_seed,
    )
    return {
        "train": train_dev["train"],
        "dev": train_dev["test"],
        "test": dataset[test_split],
    }


def build_or_load_tokenizer(
    train_text_iter: Iterable[str],
    vocab_size: int,
    tokenizer_path: str | None = None,
) -> Tokenizer:
    # Reuse saved tokenizer when available
    path = _resolve_tokenizer_path(vocab_size=vocab_size, tokenizer_path=tokenizer_path)
    if path.exists():
        return Tokenizer.from_file(str(path))

    # Otherwise train a small byte-level BPE
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel()
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(train_text_iter, trainer=trainer)
    tokenizer.save(str(path))
    return tokenizer


def build_token_buffers(
    splits: Dict[str, object],
    tokenizer: Tokenizer,
    text_field: str = "text",
    cache_dir: str | Path | None = None,
) -> Dict[str, torch.Tensor]:
    # Add EOS between stories, then flatten each into 1D tokens
    # Example output: {"train": tensor([...]), "dev": tensor([...]), "test": tensor([...])}
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer is missing [EOS] token")

    cache_root = Path(cache_dir) if cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    token_buffers: Dict[str, torch.Tensor] = {}
    for split_name, split_data in splits.items():
        cache_path = cache_root / f"{split_name}.pt" if cache_root is not None else None
        if cache_path is not None and cache_path.exists():
            print(f"Loading cached token buffer: {cache_path}")
            token_buffers[split_name] = torch.load(cache_path, map_location="cpu")
            continue

        total_rows = len(split_data)
        progress = tqdm(split_data, total=total_rows, desc=f"Tokenizing {split_name}", unit="rows")
        ids = []
        for row in progress:
            text = row[text_field]
            ids.extend(tokenizer.encode(text).ids)
            ids.append(eos_id)
        buffer = torch.tensor(ids, dtype=torch.long)
        token_buffers[split_name] = buffer

        if cache_path is not None:
            torch.save(buffer, cache_path)
            print(f"Saved token buffer cache: {cache_path}")
    return token_buffers


def get_batch(
    token_buffers: Dict[str, torch.Tensor],
    split: str,
    batch_size: int,
    context_length: int,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Sample random windows from one split
    # Example output: x, y each have shape [B, T], where B = batch_size and T = context_length.
    # For B=8 and T=256, each tensor is [8, 256] (8 sequences, 256 tokens each).
    # Example row pair: x=[10,11,12,13], y=[11,12,13,14] (next-token shift by 1).
    if split not in token_buffers:
        raise KeyError(f"Unknown split '{split}'")

    tokens = token_buffers[split]
    min_len = context_length + 1
    if tokens.numel() < min_len:
        raise ValueError(f"Split '{split}' has {tokens.numel()} tokens; need at least {min_len}")

    max_start = tokens.numel() - context_length - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    # x is source, y is next-token target (shifted by 1).
    x = torch.stack([tokens[i : i + context_length] for i in starts])
    y = torch.stack([tokens[i + 1 : i + 1 + context_length] for i in starts])

    if device is not None:
        x = x.to(device)
        y = y.to(device)
    return x, y


def _resolve_tokenizer_path(vocab_size: int, tokenizer_path: str | None) -> Path:
    if tokenizer_path:
        path = Path(tokenizer_path)
    else:
        path = DEFAULT_TOKENIZER_DIR / f"tinystories_bpe_{vocab_size}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def prepare_data(config: Dict[str, Any]) -> Dict[str, Any]:
    # Shared data preparation for training scripts
    data_cfg = config["data"]
    tok_cfg = config["tokenizer"]

    # Build train/dev/test splits from config
    splits = load_splits(
        dataset_name=data_cfg["dataset_name"],
        train_split=data_cfg["train_split"],
        test_split=data_cfg["test_split"],
        dev_from_train_pct=data_cfg["dev_from_train_pct"],
        split_seed=data_cfg["split_seed"],
    )

    # Train tokenizer on train split only (or load from saved path)
    tokenizer = build_or_load_tokenizer(
        train_text_iter=(row["text"] for row in splits["train"]),
        vocab_size=tok_cfg["vocab_size"],
        tokenizer_path=tok_cfg.get("path"),
    )

    # Tokenize each split into flattened token buffers (with cache)
    dataset_slug = data_cfg["dataset_name"].replace("/", "_")
    cache_folder = (
        DEFAULT_TOKEN_BUFFER_DIR
        / f"{dataset_slug}_v{tok_cfg['vocab_size']}_dev{data_cfg['dev_from_train_pct']}_seed{data_cfg['split_seed']}"
    )
    token_buffers = build_token_buffers(splits=splits, tokenizer=tokenizer, cache_dir=cache_folder)

    return {
        "splits": splits,
        "tokenizer": tokenizer,
        "token_buffers": token_buffers,
        "split_sizes": {name: len(ds) for name, ds in splits.items()},
        "token_counts": {name: int(buf.numel()) for name, buf in token_buffers.items()},
        "vocab_size": tokenizer.get_vocab_size(),
    }
