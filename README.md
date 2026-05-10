# Mixture of Experts (MoE) from Scratch

<!--
  Banner asset: save as docs/images/readme-banner.png (repo ships docs/images/ only).
  Suggested source from the post's figures: transformer_moe_focus.png — highlights MoE replacing FFN blocks.
  Alternative: ffn_vs_moe.png — side-by-side dense FFN vs MoE block.
  Until that file exists, GitHub may show a broken image tile—safe to ignore locally or comment out the <p> block.
-->
<p align="center">
  <img src="docs/images/readme-banner.png" alt="Transformer stack with MoE layers replacing feed-forward blocks" width="720" />
</p>

Companion code for the blog post **[Mixture of Experts (MoE) from Scratch](https://example.com/blog/moe-from-scratch)** — replace the URL when the article is live.

For years the default story was “scale is all you need”: more data, more compute, more parameters. In a **dense** transformer, though, essentially **every parameter participates in every token prediction**, so capacity and per-step compute climb together. That raises a different question: *do we need the whole network on every forward pass?*

**Mixture-of-Experts** models relax that coupling: they keep the transformer backbone but swap dense feed-forward blocks for **sparse MoE layers**—a router sends each token to only a handful of small expert FFNs. Total parameter count can grow dramatically while **active** compute per token stays modest, which is why MoEs show up in many large open-weight LLMs today.

This repository is the **from-scratch PyTorch implementation** behind that walkthrough: a decoder LM on TinyStories, a dense baseline for comparison, routing/load-balance metrics, and the training plots you’d want before debugging your own MoE.

---

## Install

Requires [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

If resolution fails on **torch** for your OS (unusual CPU/OS combos), install the CPU/GPU wheel [from PyTorch](https://pytorch.org), then align `torch` in `pyproject.toml` or pin in `uv.lock` for your machine.

Training and inference use the dependencies above. To plot metrics (`plot_metrics.py`), install the optional plotting stack:

```bash
uv sync --extra plot
```

Activate the virtualenv if you prefer not to prefix commands with `uv run`:

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Editable install (optional): `uv pip install -e .` puts the `src` package on your path while you hack on modules.

## Run

```bash
python train_dense.py    # configs/dense.yaml
python train_moe.py      # configs/moe.yaml
python run_inference.py  # edit defaults at top of file (checkpoint path, prompt, device)
python plot_metrics.py <run_dir_name>   # e.g. moe_20260428_213736 (folder under runs/)
```

Lockfile: `uv.lock` pins the resolved environment—commit it. After editing dependencies in `pyproject.toml`, run `uv lock` (or use `uv add` / `uv remove`).

### Dependency drift (plotting)

`plot_metrics.py` imports **matplotlib**, which is not part of the core training stack. Keeping it in `[project.optional-dependencies]` under `plot` avoids installing it when you only train. If `plot_metrics.py` fails with `ModuleNotFoundError: matplotlib`, run `uv sync --extra plot`.

### Inference device

In `run_inference.py`, set **`DEVICE`** (see the block at the top). Use **`None` for auto**: CUDA when available, else Apple **MPS**, else **CPU**. That order matches what most people want on servers (GPU), Mac laptops (MPS) and everywhere else (CPU). Override with `"cuda"`, `"mps"`, or `"cpu"` when you need a fixed backend.

## Layout

| Path | Role |
|------|------|
| `src/` | Models, data loading, metrics utilities |
| `configs/` | Training YAML |
| `train_dense.py`, `train_moe.py` | Entry points |
| `run_inference.py` | Load checkpoint and generate text |
| `plot_metrics.py` | Plot `runs/<name>/metrics.json` (needs `--extra plot`) |
| `POST_VISUALS.md` | Notes on figures and logging for write-ups |

Generated locally (gitignored): `runs/`, `checkpoints/`, `.cache/`, `plots/**/*.png`.

## License

MIT, see `LICENSE`.
