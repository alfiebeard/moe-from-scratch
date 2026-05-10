# Post Visuals: "Amaze Bundle" for MoE-From-Scratch

This document is a practical guide to creating a high-impact visual bundle for your project:

1. Expert specialization heatmaps across training
2. Routing Sankey flow diagram
3. Dense vs MoE training curves
4. Pareto plot (speed vs quality)
5. Token-level case study strip

If you log the right signals once, you can generate all of these cleanly.

---

## 1) Expert Specialization Heatmap (Across Training)

### What it is
A matrix showing which experts handle which token categories, repeated at multiple checkpoints.

- Rows: experts
- Columns: token categories (or token clusters)
- Color: routing mass to each expert

### Why it works
This figure shows specialization emerging over time:
- Early training: diffuse, low-contrast heatmap
- Later training: crisp blocks and clear preferences

### What to log
At selected checkpoints, collect token-level routing:

- `run_id`
- `step`
- `split` (train/val)
- `sample_id`
- `position`
- `token_id`
- `token_text` (optional but useful)
- `expert_id` (top-1 route)
- `route_prob` (top-1 probability)

### Token categories (post-processing)
Create categories such as:
- frequent
- rare
- punctuation
- numeric
- capitalized/name-like
- sentence-start / sentence-end
- subword fragments

### How to build
1. Choose 3-5 checkpoints (e.g. `1k`, `5k`, `20k`, `final`).
2. Aggregate routing by `(token_category, expert_id)` at each checkpoint.
3. Normalize (e.g. `P(expert | category)` or `% category tokens routed to expert`).
4. Plot one heatmap per checkpoint using the same color scale.

### What it can show
- Step 1k: flat/blurred expert usage
- Step 20k: experts start separating by token type
- Final: stable specialization (e.g., punctuation expert, rare-token expert)

### Caption idea
"Experts self-organize from uniform routing into stable linguistic specialization."

---

## 2) Routing Sankey (Token Type -> Expert)

### What it is (simple explanation)
A flow chart:
- Left side: token groups
- Right side: experts
- Flow width: how many tokens route along that connection

If a line is thick, many tokens in that group route to that expert.

### Why it works
It turns routing into a visual story and makes non-random structure obvious.

### What to log
From a validation set or large batch:
- `token_category`
- `expert_id`
- `count` (or summed routing weight)

You can derive this by aggregating token-level logs.

### How to build
1. Aggregate counts by `(token_category, expert_id)`.
2. Keep only top flows (e.g. top 20-40 edges) for readability.
3. Plot with Plotly Sankey.
4. Use consistent category/expert color palette.

### What it can show
- Rare tokens mostly route to a few specialists
- Function words spread more broadly
- Numeric/punctuation flows concentrate in specific experts

### Interpretation
"Routing is structured and specialized, not random."

### Caption idea
"Different linguistic token families route into distinct expert circuits."

---

## 3) Dense vs MoE Training Curves

### What it is
Training and validation trajectories for dense baseline versus MoE.

### Why it works
This is the hard-evidence panel that supports interpretability visuals.

### What to log (per step, per run)
- `run_id`
- `model_type` (`dense` / `moe`)
- `seed`
- `step`
- `train_loss`
- `val_loss`
- `val_ppl` (or compute as `exp(val_loss)`)

### How to build
1. Run multiple seeds per setup (ideally 3+).
2. Align curves by step.
3. Plot mean line + standard deviation band.
4. Separate panels for loss and perplexity, or overlay carefully.

### What it can show
- MoE reaches target perplexity in fewer steps
- Better final val loss at comparable budget

### Caption idea
"MoE converges faster and reaches stronger validation quality."

---

## 4) Pareto Plot (Speed vs Quality)

### What it is
A scatter plot where each point is a model configuration:
- X-axis: speed/efficiency (`tokens_per_sec` or normalized compute)
- Y-axis: quality (`val_ppl` or `val_loss`; lower is better)

### Why it works
It answers the practical question:
"What is my best quality-efficiency tradeoff?"

### What to log (one summary row per config)
- `run_id`
- `config_name`
- `model_type`
- `final_val_ppl`
- `avg_tokens_per_sec`
- optional: `gpu_mem_gb`, `params_total`, `params_active`

Configurations can include:
- dense sizes (small/med/large)
- MoE `num_experts`
- top-1 vs top-2 routing
- different capacity factors

### How to build
1. Train/evaluate each config.
2. Collect final quality + average throughput.
3. Plot points by configuration.
4. Highlight the Pareto frontier (points not dominated by others).

### What "Pareto frontier" means
A point is Pareto-optimal if no other point is both:
- faster (more right on X), and
- better quality (lower on Y)

### What it can show
- MoE top-1: fastest region
- MoE top-2: best quality region
- Dense baseline: often dominated at equal quality or speed

### Caption idea
"MoE shifts the quality-efficiency frontier outward."

---

## 5) Token-Level Case Study Strip

### What it is
A single generated sentence with per-token expert annotations.

- Top row: tokens
- Bottom strip: expert color per token
- Optional overlay: routing confidence

### Why it works
It is highly interpretable and social-media friendly.

### What to log
For selected prompt generations:
- `prompt`
- generated `token_text`
- per token: `expert_id`, `route_prob`

### What it can show
- Expert switches with linguistic context (narrative vs dialogue, etc.)
- High-confidence routing on structured spans

### Caption idea
"Expert selection shifts token-by-token as context changes."

---

## Unified Logging Schema (Collect Once, Use Everywhere)

Implement these three tables and you can create the entire bundle:

### A) Token-routing table
For heatmap, Sankey, and case-study strip:

- `run_id, step, split, sample_id, position, token_id, token_text, token_category, expert_id, route_prob`

### B) Step-metrics table
For training curves:

- `run_id, model_type, seed, step, train_loss, val_loss, val_ppl, tokens_per_sec`

### C) Run-summary table
For Pareto:

- `run_id, config_name, model_type, final_val_ppl, avg_tokens_per_sec, params_total, params_active`

---

## Recommended Release Order (Maximum Impact)

1. **Hero**: Routing Sankey (attention-grabber)
2. **Proof**: Dense vs MoE curves
3. **Practical value**: Pareto plot
4. **Interpretability depth**: Heatmap sequence across checkpoints
5. **Human-readable close**: Token-level case strip

This sequence tells a full story: compelling visuals, better performance, better tradeoffs, and clear interpretability.

---

## Visual Design Guidelines (Make It Look Premium)

- Use a dark theme with high contrast.
- Keep one consistent color system across all figures.
- Use sparse labels and annotate only key deltas.
- Export static plots as SVG and social-ready images as high-res PNG.
- Keep animations short and purposeful (no noisy motion).

Suggested palette direction:
- Background: near-black/navy
- 6-8 vivid expert colors
- 1 highlight color for annotations/frontier

---

## Minimal Build Checklist

- [ ] Add routing logs at selected checkpoints
- [ ] Add per-step metrics (loss/perplexity/throughput)
- [ ] Add per-run summary row at end of training
- [ ] Build a small post-processing script for token categories
- [ ] Generate heatmaps + Sankey + curves + Pareto + case strip
- [ ] Standardize theme, titles, and captions

When these are all in place, you have a complete "Amaze Bundle" ready for README, post threads, or a mini project report.
