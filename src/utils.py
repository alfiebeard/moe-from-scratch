import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("Config file is empty")
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML")

    pct = config["data"]["dev_from_train_pct"]
    if pct <= 0.0 or pct >= 1.0:
        raise ValueError("data.dev_from_train_pct must be between 0 and 1")
    if "moe" in config:
        moe = config["moe"]
        if moe["top_k"] > moe["num_experts"]:
            raise ValueError("moe.top_k cannot be greater than moe.num_experts")

    return config


def save_checkpoint(model, optimizer, step, config, path):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config": config,
    }
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, str(save_path))


def load_checkpoint(path, model, optimizer=None):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint.get("step", 0))


class MetricsLogger:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "metrics.json"
        self._rows = []

    def log(self, **values):
        self._rows.append(values)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self._rows, f, indent=2)
