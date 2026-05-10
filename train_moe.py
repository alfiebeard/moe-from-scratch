from pathlib import Path
from datetime import datetime
from time import perf_counter
import torch
import torch.nn.functional as F

from src.data import get_batch, prepare_data
from src.model_moe import MoEModel
from src.utils import MetricsLogger, load_config, save_checkpoint, set_seed

CONFIG_PATH = "configs/moe.yaml"


def main() -> None:
    # 1. Load config and setup
    config = load_config(CONFIG_PATH)
    data_cfg = config["data"]
    train_cfg = config["train"]
    moe_cfg = config["moe"]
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
    model = MoEModel(config=config, vocab_size=data_artifacts["vocab_size"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    run_id = f"moe_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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
    print(f"active_params_estimate: {model.active_params_estimate():,}")
    print(f"total_steps: {train_cfg['total_steps']}")
    print(f"eval_every: {train_cfg['eval_every']} | eval_batches: {eval_batches}")
    print(f"progress_heartbeat: every {heartbeat_every} steps")
    print(f"device: {device}")
    print(
        f"moe: experts={moe_cfg['num_experts']} top_k={moe_cfg['top_k']} "
        f"aux_coef={moe_cfg['load_balance_coef']}\n"
    )
    print("=== Eval Logs (every eval_every steps) ===")

    for step in range(0, train_cfg["total_steps"] + 1):
        model.train()
        x, y = get_batch(
            token_buffers=data_artifacts["token_buffers"],
            split="train",
            batch_size=train_cfg["batch_size"],
            context_length=data_cfg["context_length"],
            device=device,
        )

        # Forward pass
        logits, aux_loss, _ = model(x)

        # Compute loss
        vocab_size = logits.size(-1)
        # Flatten token-wise so CE is applied across every token in the batch
        ce_loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        total_loss = ce_loss + moe_cfg["load_balance_coef"] * aux_loss

        # Backward pass and optimization
        if step > 0:
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            optimizer.step()

        # Log progress
        if step > 0 and step % heartbeat_every == 0 and step % train_cfg["eval_every"] != 0:
            elapsed_s = int(perf_counter() - start_time)
            progress_pct = (100.0 * step) / train_cfg["total_steps"]
            print(
                f"[progress] step {step:5d}/{train_cfg['total_steps']} "
                f"({progress_pct:5.1f}%) | elapsed {elapsed_s}s"
            )

        # Skip evaluation if not on eval step
        if step != 0 and step % train_cfg["eval_every"] != 0:
            continue

        # Evaluation loop
        model.eval()
        val_losses = []
        val_entropies = []
        val_per_layer_usages = []
        with torch.no_grad():
            for _ in range(eval_batches):
                x_val, y_val = get_batch(
                    token_buffers=data_artifacts["token_buffers"],
                    split="dev",
                    batch_size=train_cfg["batch_size"],
                    context_length=data_cfg["context_length"],
                    device=device,
                )
                val_logits, _, val_routing_stats = model(x_val)
                val_loss = F.cross_entropy(val_logits.view(-1, val_logits.size(-1)), y_val.view(-1))
                val_losses.append(float(val_loss.item()))
                val_entropies.append(float(val_routing_stats["routing_entropy"].item()))
                val_per_layer_usages.append(val_routing_stats["per_layer_usage"])

        avg_val_loss = sum(val_losses) / len(val_losses)
        perplexity = float(torch.exp(torch.tensor(avg_val_loss)).item())
        avg_entropy = sum(val_entropies) / len(val_entropies)
        mean_per_layer_usage = torch.stack(val_per_layer_usages).mean(dim=0)
        min_usage = float(mean_per_layer_usage.min().item())
        max_usage = float(mean_per_layer_usage.max().item())
        dead_expert_frac = float((mean_per_layer_usage < 0.01).float().mean().item())
        logger.log(
            step=step,
            train_ce_loss=float(ce_loss.item()),
            train_aux_loss=float(aux_loss.item()),
            train_total_loss=float(total_loss.item()),
            val_loss=avg_val_loss,
            perplexity=perplexity,
            routing_entropy=avg_entropy,
            per_layer_usage=mean_per_layer_usage.tolist(),
            min_usage=min_usage,
            max_usage=max_usage,
            dead_expert_frac=dead_expert_frac,
        )
        print(
            f"step {step:5d} | ce {ce_loss.item():.4f} | aux {aux_loss.item():.4f} "
            f"| total {total_loss.item():.4f} | val {avg_val_loss:.4f} "
            f"| ppl {perplexity:.2f} | ent {avg_entropy:.3f} "
            f"| usage[min {min_usage * 100:.1f}% max {max_usage * 100:.1f}% dead_frac {dead_expert_frac:.2f}]"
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

    print("\nMoE training complete")
    print(f"Total training time: {total_training_time_s:.2f}s")
    print(f"Metrics: {logger.path}")
    print(f"Checkpoints: {ckpt_dir}\n")


if __name__ == "__main__":
    main()
