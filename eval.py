# Evaluation script — computes metrics on val or test split from a checkpoint.
#
# Purpose:
#   Load a saved checkpoint, run it over a data split, and report loss,
#   perplexity, and (for MoE checkpoints) routing statistics. Keeps
#   evaluation logic in one place so dense and MoE results are computed
#   identically and are directly comparable.
#
# What to build:
#   1. Parse arguments: --ckpt (path to checkpoint), --split (val or test)
#   2. Load checkpoint — infer model type (dense vs MoE) from saved config
#   3. Reconstruct model from saved config and load weights
#   4. Build the requested data split via src/data.py
#   5. Run model in eval mode (no grad) over the full split
#   6. Compute and report:
#      a. Average cross-entropy loss
#      b. Perplexity (exp of loss)
#      c. If MoE: per-expert token share and routing entropy
#   7. Print results to stdout and optionally save to a JSON file
#
# Important: never use the test split during development. Only run test
# once configs are frozen and you're doing final reporting.
