import torch
import torch.nn as nn

from src.layers import MoELayer, PositionalEmbedding, TokenEmbedding, TransformerBlock


class MoEModel(nn.Module):
    """Dense-style decoder with MoE replacing FFN blocks"""

    def __init__(self, config: dict, vocab_size: int) -> None:
        super().__init__()
        model_cfg = config["model"]
        data_cfg = config["data"]
        moe_cfg = config["moe"]

        self.context_length = data_cfg["context_length"]
        self.d_model = model_cfg["d_model"]

        self.token_embedding = TokenEmbedding(vocab_size=vocab_size, d_model=self.d_model)
        self.position_embedding = PositionalEmbedding(
            context_length=self.context_length,
            d_model=self.d_model,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.d_model,
                    n_heads=model_cfg["n_heads"],
                    context_length=self.context_length,
                    ffn_module=MoELayer(
                        d_model=self.d_model,
                        hidden_dim=model_cfg["ffn_hidden"],
                        num_experts=moe_cfg["num_experts"],
                        capacity_factor=moe_cfg["capacity_factor"],
                    ),
                )
                for _ in range(model_cfg["n_layers"])
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(f"seq_len ({seq_len}) exceeds context_length ({self.context_length})")

        x = self.token_embedding(input_ids)
        pos = self.position_embedding(seq_len=seq_len, device=input_ids.device)
        x = x + pos.unsqueeze(0)

        aux_losses = []
        usages = []
        entropies = []
        for block in self.blocks:
            x = block(x)
            moe_layer = block.ffn
            aux_losses.append(moe_layer.last_aux_loss)
            usages.append(moe_layer.last_routing_stats["expert_usage"])
            entropies.append(moe_layer.last_routing_stats["routing_entropy"])

        x = self.final_norm(x)
        logits = self.lm_head(x)
        aux_loss_total = torch.stack(aux_losses).sum()
        # Per-layer usage keeps expert identity layer-local; derived scalars are permutation-invariant
        per_layer_usage = torch.stack(usages)
        routing_stats = {
            "per_layer_usage": per_layer_usage,
            "routing_entropy": torch.stack(entropies).mean(),
            "min_usage": per_layer_usage.min(),
            "max_usage": per_layer_usage.max(),
            "dead_expert_frac": (per_layer_usage < 0.01).float().mean(),
        }
        return logits, aux_loss_total, routing_stats

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_params_estimate(self) -> int:
        # For top-1 routing, one expert path is active per token
        total = self.num_params()
        experts_total = 0
        for block in self.blocks:
            experts_total += sum(p.numel() for expert in block.ffn.experts for p in expert.parameters())
        shared = total - experts_total
        per_expert = experts_total // self.blocks[0].ffn.num_experts if experts_total > 0 else 0
        return shared + per_expert
