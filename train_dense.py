from pathlib import Path
from datetime import datetime
from time import perf_counter
import torch
import torch.nn.functional as F

from src.data import get_batch, prepare_data
from src.model_dense import DenseModel
from src.utils import MetricsLogger, load_config, save_checkpoint, set_seed

CONFIG_PATH = "configs/dense.yaml"


def main() -> None:
    # 1. Load config and setup
    config = load_config(CONFIG_PATH)
    data_cfg = config["data"]
    train_cfg = config["train"]
    set_seed(config["seed"])
    device = torch.device(config["device"])

    # 2. Prepare data
    data_artifacts = prepare_data(config)
    dataset_name = data_cfg["dataset_name"]
    context_length = data_cfg["context_length"]
    batch_size = train_cfg["batch_size"]
    split_sizes = data_artifacts["split_sizes"]

    print("\n=== Dataset and Tokenizer Summary ===")
    print(f"dataset: {dataset_name}")
    print(f"vocab_size: {data_artifacts['vocab_size']}")
    print(f"context_length: {context_length} | batch_size: {batch_size}")
    print(
        f"train rows={split_sizes['train']:,} | "
        f"dev rows={split_sizes['dev']:,} | "
        f"test rows={split_sizes['test']:,}\n"
    )

    # 3. Initialize and train model
    model = DenseModel(config=config, vocab_size=data_artifacts["vocab_size"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    run_id = f"dense_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path("runs") / run_id
    ckpt_dir = Path("checkpoints") / run_id
    logger = MetricsLogger(run_dir=run_dir)
    eval_batches = int(train_cfg["eval_batches"])
    heartbeat_every = max(1, train_cfg["eval_every"] // 5)
    best_val_loss = float("inf")
    start_time = perf_counter()

    print("=== Training Start ===")
    print(f"run_id: {run_id}")
    print(f"model_params: {model.num_params():,} trainable parameters")
    print(f"total_steps: {train_cfg['total_steps']}")
    print(f"eval_every: {train_cfg['eval_every']} | eval_batches: {eval_batches}")
    print(f"progress_heartbeat: every {heartbeat_every} steps")
    print(f"device: {device}\n")
    print("=== Eval Logs (every eval_every steps) ===")

    for step in range(1, train_cfg["total_steps"] + 1):
        model.train()
        x, y = get_batch(
            token_buffers=data_artifacts["token_buffers"],
            split="train",
            batch_size=train_cfg["batch_size"],
            context_length=data_cfg["context_length"],
            device=device,
        )
        logits = model(x)
        vocab_size = logits.size(-1)
        # Flatten token-wise so CE is applied across every token in the batch
        train_loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()

        if step % heartbeat_every == 0 and step % train_cfg["eval_every"] != 0:
            elapsed_s = int(perf_counter() - start_time)
            progress_pct = (100.0 * step) / train_cfg["total_steps"]
            print(
                f"[progress] step {step:5d}/{train_cfg['total_steps']} "
                f"({progress_pct:5.1f}%) | elapsed {elapsed_s}s"
            )

        if step % train_cfg["eval_every"] != 0:
            continue

        model.eval()
        val_losses = []
        with torch.no_grad():
            for _ in range(eval_batches):
                x_val, y_val = get_batch(
                    token_buffers=data_artifacts["token_buffers"],
                    split="dev",
                    batch_size=train_cfg["batch_size"],
                    context_length=data_cfg["context_length"],
                    device=device,
                )
                val_logits = model(x_val)
                val_loss = F.cross_entropy(val_logits.view(-1, val_logits.size(-1)), y_val.view(-1))
                val_losses.append(float(val_loss.item()))

        avg_val_loss = sum(val_losses) / len(val_losses)
        perplexity = float(torch.exp(torch.tensor(avg_val_loss)).item())
        logger.log(
            step=step,
            train_loss=float(train_loss.item()),
            val_loss=avg_val_loss,
            perplexity=perplexity,
        )
        print(
            f"step {step:5d} | train_loss {train_loss.item():.4f} "
            f"| val_loss {avg_val_loss:.4f} | ppl {perplexity:.2f}"
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=step,
            config=config,
            path=ckpt_dir / "last.pt",
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                config=config,
                path=ckpt_dir / "best.pt",
            )

    total_training_time_s = perf_counter() - start_time
    logger.log(
        event="training_end",
        total_training_time_seconds=total_training_time_s,
    )

    print("\nDense baseline training complete")
    print(f"Total training time: {total_training_time_s:.2f}s")
    print(f"Metrics: {logger.path}")
    print(f"Checkpoints: {ckpt_dir}\n")


if __name__ == "__main__":
    main()
