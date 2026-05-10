import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MoE training metrics.")
    parser.add_argument(
        "run_name",
        type=str,
        help="Run directory name inside runs/, e.g. moe_20260425_145231_4experts_load0.01",
    )
    return parser.parse_args()


def load_metric_rows(run_dir: Path) -> List[Dict]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    with metrics_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    # Keep only training/eval rows (ignore event-only rows like training_end).
    step_rows = [row for row in rows if isinstance(row, dict) and "step" in row]
    if not step_rows:
        raise ValueError(f"No step rows found in {metrics_path}")
    return step_rows


def get_series(rows: List[Dict], key: str) -> Tuple[List[int], List[float]]:
    xs, ys = [], []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        xs.append(int(row["step"]))
        ys.append(float(value))
    return xs, ys


def save_line_plot(
    series: List[Tuple[List[int], List[float], str]],
    title: str,
    y_label: str,
    output_path: Path,
    y_limits: Tuple[float, float] = None,
) -> None:
    plt.figure(figsize=(8, 5))
    for x, y, label in series:
        if x and y:
            plt.plot(x, y, marker="o", linewidth=2, markersize=3, label=label)
    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel(y_label)
    plt.grid(alpha=0.3)
    if y_limits is not None:
        plt.ylim(*y_limits)
    if len(series) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_loss(rows: List[Dict], out_dir: Path) -> None:
    train_x, train_y = get_series(rows, "train_ce_loss")
    val_x, val_y = get_series(rows, "val_loss")
    save_line_plot(
        series=[(train_x, train_y, "train_ce_loss"), (val_x, val_y, "val_loss")],
        title="Train CE Loss and Validation Loss",
        y_label="Loss",
        output_path=out_dir / "loss_train_ce_and_val.png",
    )


def plot_perplexity(rows: List[Dict], out_dir: Path) -> None:
    x, y = get_series(rows, "perplexity")
    save_line_plot(
        series=[(x, y, "perplexity")],
        title="Perplexity Over Training",
        y_label="Perplexity",
        output_path=out_dir / "perplexity.png",
    )


def plot_dead_expert_fraction(rows: List[Dict], out_dir: Path) -> None:
    x, y = get_series(rows, "dead_expert_frac")
    save_line_plot(
        series=[(x, y, "dead_expert_frac")],
        title="Dead Expert Fraction Over Training",
        y_label="Dead Expert Fraction",
        output_path=out_dir / "dead_expert_fraction.png",
        y_limits=(0.0, 1.0),
    )


def infer_num_experts(rows: List[Dict]) -> int:
    for row in rows:
        per_layer_usage = row.get("per_layer_usage")
        if not per_layer_usage:
            continue
        first_layer = per_layer_usage[0]
        if isinstance(first_layer, list) and first_layer:
            return len(first_layer)
    return 2


def plot_routing_entropy(rows: List[Dict], out_dir: Path, num_experts: int) -> None:
    x, y = get_series(rows, "routing_entropy")
    if not x:
        return
    max_entropy = float(np.log(num_experts))
    save_line_plot(
        series=[(x, y, "routing_entropy")],
        title="Routing Entropy Over Training",
        y_label="Entropy",
        output_path=out_dir / "routing_entropy.png",
        y_limits=(0.0, max_entropy),
    )


def plot_min_max_usage(rows: List[Dict], out_dir: Path, num_experts: int) -> None:
    min_x, min_y = get_series(rows, "min_usage")
    max_x, max_y = get_series(rows, "max_usage")
    if not min_x and not max_x:
        return
    expected = 1.0 / float(num_experts)
    save_line_plot(
        series=[(min_x, min_y, "min_usage"), (max_x, max_y, "max_usage")],
        title=f"Min/Max Expert Usage Over Training (uniform={expected:.3f})",
        y_label="Usage Share",
        output_path=out_dir / "min_max_usage.png",
        y_limits=(0.0, 1.0),
    )


def plot_usage_deviation(rows: List[Dict], out_dir: Path, num_experts: int) -> None:
    min_x, min_y = get_series(rows, "min_usage")
    max_x, max_y = get_series(rows, "max_usage")
    if not min_x and not max_x:
        return
    expected = 1.0 / float(num_experts)
    min_dev = [value - expected for value in min_y]
    max_dev = [value - expected for value in max_y]
    max_abs_dev = max(max(abs(v) for v in min_dev), max(abs(v) for v in max_dev))
    limit = max(0.02, max_abs_dev * 1.15)
    save_line_plot(
        series=[(min_x, min_dev, "min_usage - uniform"), (max_x, max_dev, "max_usage - uniform")],
        title="Usage Deviation from Uniform Routing",
        y_label="Deviation",
        output_path=out_dir / "usage_deviation_from_uniform.png",
        y_limits=(-limit, limit),
    )


def plot_final_usage_heatmap(rows: List[Dict], out_dir: Path, num_experts: int) -> None:
    final_usage = None
    final_step = None
    for row in rows:
        if "per_layer_usage" in row:
            final_usage = row["per_layer_usage"]
            final_step = row["step"]

    if final_usage is None:
        return

    usage = np.array(final_usage, dtype=float)
    if usage.ndim != 2:
        return

    expected = 1.0 / float(num_experts)
    max_abs_dev = float(np.max(np.abs(usage - expected)))
    color_limit = max(0.05, max_abs_dev * 1.15)
    vmin = expected - color_limit
    vmax = expected + color_limit

    plt.figure(figsize=(8, 4.5))
    im = plt.imshow(usage, cmap="coolwarm", aspect="auto", vmin=vmin, vmax=vmax)
    plt.colorbar(im, label=f"Usage Share (centered at uniform={expected:.3f})")
    plt.title(f"Per-Layer Expert Usage (Final Eval @ step {final_step})")
    plt.xlabel("Expert Index")
    plt.ylabel("Layer Index")
    plt.xticks(np.arange(usage.shape[1]))
    plt.yticks(np.arange(usage.shape[0]))
    for i in range(usage.shape[0]):
        for j in range(usage.shape[1]):
            plt.text(j, i, f"{usage[i, j]:.3f}", ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(out_dir / "per_layer_usage_heatmap_final.png", dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    run_name = args.run_name
    run_dir = Path("runs") / run_name
    out_dir = Path("plots") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_metric_rows(run_dir=run_dir)
    num_experts = infer_num_experts(rows=rows)

    plot_loss(rows=rows, out_dir=out_dir)
    plot_perplexity(rows=rows, out_dir=out_dir)
    plot_dead_expert_fraction(rows=rows, out_dir=out_dir)
    plot_routing_entropy(rows=rows, out_dir=out_dir, num_experts=num_experts)
    plot_min_max_usage(rows=rows, out_dir=out_dir, num_experts=num_experts)
    plot_usage_deviation(rows=rows, out_dir=out_dir, num_experts=num_experts)
    plot_final_usage_heatmap(rows=rows, out_dir=out_dir, num_experts=num_experts)

    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
