import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MoE training metrics.")
    parser.add_argument(
        "run_names",
        nargs="+",
        type=str,
        help=(
            "One or more run directory names inside runs/. "
            "Examples: moe_3_domain_20260624_160610 "
            "or moe_3_domain_... dense_..."
        ),
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="If provided with multiple run_names, save combined comparison plots and print a markdown table.",
    )
    return parser.parse_args()


def load_all_rows(run_dir: Path) -> List[Dict]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    with metrics_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    if not rows:
        raise ValueError(f"Empty metrics.json: {metrics_path}")
    return [row for row in rows if isinstance(row, dict)]


def load_step_rows(run_dir: Path) -> List[Dict]:
    rows = load_all_rows(run_dir=run_dir)
    step_rows = [row for row in rows if "step" in row]
    if not step_rows:
        raise ValueError(f"No step rows found in {run_dir / 'metrics.json'}")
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
    line_styles: Optional[Dict[str, Dict]] = None,
) -> None:
    plt.figure(figsize=(8, 5))
    for x, y, label in series:
        if x and y:
            style = (line_styles or {}).get(label, {})
            plt.plot(
                x,
                y,
                marker=style.get("marker", "o"),
                linewidth=style.get("linewidth", 2),
                markersize=style.get("markersize", 3),
                linestyle=style.get("linestyle", "-"),
                color=style.get("color"),
                alpha=style.get("alpha", 1.0),
                label=label,
            )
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


def extract_config_stem(run_name: str) -> str:
    """Strip _YYYYMMDD_HHMMSS timestamp suffix to get the config stem."""
    return re.sub(r"_\d{8}_\d{6}$", "", run_name)


def pick_first_key(rows: List[Dict], keys: List[str]) -> Optional[str]:
    for key in keys:
        x, y = get_series(rows, key)
        if x and y:
            return key
    return None


def plot_loss(rows: List[Dict], out_dir: Path, stem: str = "") -> None:
    train_key = pick_first_key(rows, ["train_loss", "train_ce_loss", "train_total_loss"])
    train_x, train_y = get_series(rows, train_key) if train_key else ([], [])
    val_x, val_y = get_series(rows, "val_loss")
    filename = f"training_curve_{stem}.png" if stem else "training_curve.png"
    save_line_plot(
        series=[(train_x, train_y, train_key or "train"), (val_x, val_y, "val_loss")],
        title="Train CE Loss and Validation Loss",
        y_label="Loss",
        output_path=out_dir / filename,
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


def plot_routing_entropy(rows: List[Dict], out_dir: Path, num_experts: int, stem: str = "") -> None:
    x, y = get_series(rows, "routing_entropy")
    if not x:
        return
    max_entropy = float(np.log(num_experts))
    filename = f"router_entropy_{stem}.png" if stem else "routing_entropy.png"
    label = stem if stem else "routing_entropy"
    save_line_plot(
        series=[(x, y, label)],
        title="Routing Entropy Over Training",
        y_label="Entropy",
        output_path=out_dir / filename,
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


def get_training_time_seconds(all_rows: List[Dict]) -> Optional[float]:
    for row in all_rows:
        if row.get("event") == "training_end":
            value = row.get("total_training_time_seconds")
            if value is None:
                return None
            return float(value)
    return None


def get_param_counts(all_rows: List[Dict]) -> Tuple[Optional[int], Optional[int]]:
    """Reads optional { event: param_counts, total_params, active_params_per_token } rows."""
    for row in all_rows:
        if row.get("event") != "param_counts":
            continue
        total = row.get("total_params")
        active = row.get("active_params_per_token")
        if total is None and active is None:
            continue
        return (
            int(total) if total is not None else None,
            int(active) if active is not None else None,
        )
    return None, None


def summarize_run(run_name: str) -> Dict[str, Optional[float]]:
    run_dir = Path("runs") / run_name
    all_rows = load_all_rows(run_dir=run_dir)
    step_rows = [row for row in all_rows if "step" in row]

    _, val_loss = get_series(step_rows, "val_loss")
    best_val = float(min(val_loss)) if val_loss else None
    final_val = float(val_loss[-1]) if val_loss else None

    steps, _ = get_series(step_rows, "val_loss")
    final_step = int(steps[-1]) if steps else None

    total_time_s = get_training_time_seconds(all_rows=all_rows)
    ms_per_step = None
    if total_time_s is not None and final_step:
        ms_per_step = (float(total_time_s) / float(final_step)) * 1000.0

    return {
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "final_step": float(final_step) if final_step is not None else None,
        "total_training_time_seconds": total_time_s,
        "ms_per_step": ms_per_step,
    }


def print_markdown_comparison_table(run_a: str, run_b: str) -> None:
    a = summarize_run(run_a)
    b = summarize_run(run_b)
    total_a, active_a = get_param_counts(load_all_rows(Path("runs") / run_a))
    total_b, active_b = get_param_counts(load_all_rows(Path("runs") / run_b))

    def fmt(x: Optional[float], digits: int = 3) -> str:
        if x is None:
            return "—"
        return f"{x:.{digits}f}"

    def fmt_int(x: Optional[int]) -> str:
        if x is None:
            return "—"
        return f"{x:,}"

    print("")
    print("| Metric | Run A | Run B |")
    print("|---|---:|---:|")
    print(f"| Total parameters | {fmt_int(total_a)} | {fmt_int(total_b)} |")
    print(f"| Active params / token | {fmt_int(active_a)} | {fmt_int(active_b)} |")
    print(f"| Final step | {fmt(a['final_step'], 0)} | {fmt(b['final_step'], 0)} |")
    print(f"| Best val loss | {fmt(a['best_val_loss'])} | {fmt(b['best_val_loss'])} |")
    print(f"| Final val loss | {fmt(a['final_val_loss'])} | {fmt(b['final_val_loss'])} |")
    print(f"| Total training time (s) | {fmt(a['total_training_time_seconds'], 1)} | {fmt(b['total_training_time_seconds'], 1)} |")
    print(f"| ms/step (approx) | {fmt(a['ms_per_step'], 3)} | {fmt(b['ms_per_step'], 3)} |")
    print("")
    print("Note: ms/step is derived from total_training_time_seconds / final_step and is only comparable if both runs logged at the same cadence.")
    print("")


def comparison_legend_prefix(run_name: str) -> str:
    """Short label for compare plots: Dense for dense_* runs, config stem otherwise."""
    if run_name.lower().startswith("dense"):
        return "Dense"
    return extract_config_stem(run_name)


def plot_loss_comparison(run_names: List[str], out_dir: Path) -> None:
    series: List[Tuple[List[int], List[float], str]] = []
    styles: Dict[str, Dict] = {}
    stems = [extract_config_stem(r) for r in run_names]

    for i, (run_name, stem) in enumerate(zip(run_names, stems)):
        rows = load_step_rows(run_dir=Path("runs") / run_name)
        train_key = pick_first_key(rows, ["train_loss", "train_ce_loss", "train_total_loss"])
        color = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]

        if train_key:
            x, y = get_series(rows, train_key)
            if x:
                lbl = f"{stem} train"
                series.append((x, y, lbl))
                styles[lbl] = {"color": color, "linestyle": "-"}

        x, y = get_series(rows, "val_loss")
        if x:
            lbl = f"{stem} val"
            series.append((x, y, lbl))
            styles[lbl] = {"color": color, "linestyle": "--"}

    stems_str = "_vs_".join(stems)
    save_line_plot(
        series=series,
        title="Training Loss Comparison",
        y_label="Loss",
        output_path=out_dir / f"training_curve_{stems_str}.png",
        line_styles=styles,
    )


def plot_routing_entropy_comparison(run_names: List[str], out_dir: Path) -> None:
    series: List[Tuple[List[int], List[float], str]] = []
    styles: Dict[str, Dict] = {}
    stems = [extract_config_stem(r) for r in run_names]

    for i, (run_name, stem) in enumerate(zip(run_names, stems)):
        rows = load_step_rows(run_dir=Path("runs") / run_name)
        x, y = get_series(rows, "routing_entropy")
        if not x:
            continue
        series.append((x, y, stem))
        styles[stem] = {"color": DEFAULT_COLORS[i % len(DEFAULT_COLORS)], "linestyle": "-"}

    if not series:
        return

    stems_str = "_vs_".join(stems)
    save_line_plot(
        series=series,
        title="Routing Entropy Comparison",
        y_label="Entropy (nats)",
        output_path=out_dir / f"router_entropy_{stems_str}.png",
        line_styles=styles,
    )


def plot_speed_vs_loss(run_a: str, run_b: str, out_dir: Path) -> None:
    a = summarize_run(run_a)
    b = summarize_run(run_b)

    xs, ys, labels = [], [], []
    for run_name, s in [(run_a, a), (run_b, b)]:
        if s["ms_per_step"] is None or s["best_val_loss"] is None:
            continue
        xs.append(float(s["ms_per_step"]))
        ys.append(float(s["best_val_loss"]))
        labels.append(comparison_legend_prefix(run_name))

    if not xs:
        return

    plt.figure(figsize=(7, 4.5))
    plt.scatter(xs, ys, s=70)
    for x, y, label in zip(xs, ys, labels):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6))
    plt.title("Reality Check: Speed vs Quality")
    plt.xlabel("ms/step (approx)")
    plt.ylabel("Best val loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "speed_vs_best_val_loss.png", dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    run_names = args.run_names

    if len(run_names) == 1:
        run_name = run_names[0]
        stem = extract_config_stem(run_name)
        run_dir = Path("runs") / run_name
        out_dir = Path("plots") / run_name
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = load_step_rows(run_dir=run_dir)
        num_experts = infer_num_experts(rows=rows)

        plot_loss(rows=rows, out_dir=out_dir, stem=stem)
        plot_perplexity(rows=rows, out_dir=out_dir)
        plot_dead_expert_fraction(rows=rows, out_dir=out_dir)
        plot_routing_entropy(rows=rows, out_dir=out_dir, num_experts=num_experts, stem=stem)
        plot_min_max_usage(rows=rows, out_dir=out_dir, num_experts=num_experts)
        plot_usage_deviation(rows=rows, out_dir=out_dir, num_experts=num_experts)
        plot_final_usage_heatmap(rows=rows, out_dir=out_dir, num_experts=num_experts)

        print(f"Saved plots to: {out_dir}")
        return

    # Multiple runs: comparison
    stems = [extract_config_stem(r) for r in run_names]
    out_dir = Path("plots") / f"compare_{'_vs_'.join(stems)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        if len(run_names) == 2:
            print_markdown_comparison_table(run_names[0], run_names[1])
            plot_speed_vs_loss(run_names[0], run_names[1], out_dir=out_dir)
        plot_loss_comparison(run_names, out_dir=out_dir)
        plot_routing_entropy_comparison(run_names, out_dir=out_dir)

    print(f"Saved comparison plots to: {out_dir}")


if __name__ == "__main__":
    main()
