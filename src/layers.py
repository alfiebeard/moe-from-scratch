import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class PositionalEmbedding(nn.Module):
    def __init__(self, context_length: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(context_length, d_model)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device, dtype=torch.long)
        return self.embedding(positions)


class MaskedSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, context_length: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Register once so mask always follows model device
        self.register_buffer(
            "mask",
            # True above diagonal = block future positions, False elsewhere = allowed attention
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(self.mask[:seq_len, :seq_len], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = attn_weights @ v

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.out_proj(attn_output)


class FFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        ffn_module: nn.Module,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MaskedSelfAttention(d_model=d_model, n_heads=n_heads, context_length=context_length)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = ffn_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Expert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Router(nn.Module):
    def __init__(self, d_model: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.proj = nn.Linear(d_model, num_experts)

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj(x_flat)
        probs = torch.softmax(logits, dim=-1)
        # Hard top-1 routing: choose one highest-probability expert per token
        top1_idx = torch.argmax(probs, dim=-1)
        return probs, top1_idx


class MoELayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        num_experts: int,
        capacity_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        # TODO: Enforce per-expert capacity in routing; currently top-1 has no hard token cap
        self.capacity_factor = capacity_factor
        self.router = Router(d_model=d_model, num_experts=num_experts)
        self.experts = nn.ModuleList(
            [Expert(d_model=d_model, hidden_dim=hidden_dim) for _ in range(num_experts)]
        )
        self.last_aux_loss = torch.tensor(0.0)
        self.last_routing_stats: dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        # Flatten [B,T,D] -> [B*T,D] so router picks an expert per token (no token mixing)
        x_flat = x.reshape(batch_size * seq_len, d_model)
        probs, top1_idx = self.router(x_flat)

        # Simple top-1 dispatch and scatter back to original token order
        out_flat = torch.zeros_like(x_flat)
        expert_counts = torch.bincount(top1_idx, minlength=self.num_experts).float()
        for expert_id, expert in enumerate(self.experts):
            token_mask = top1_idx == expert_id
            if token_mask.any():
                # Gather this expert's tokens, run expert MLP, scatter back to matching token rows
                out_flat[token_mask] = expert(x_flat[token_mask])

        # Load-balancing loss (Switch-style): penalize skewed routing
        tokens_per_expert = expert_counts / expert_counts.sum().clamp_min(1.0)
        mean_router_prob = probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * mean_router_prob)

        # Routing stats are used by MoEModel/trainer for logging.
        routing_entropy = -torch.sum(probs * torch.log(probs.clamp_min(1e-9)), dim=-1).mean()
        self.last_aux_loss = aux_loss
        self.last_routing_stats = {
            "expert_usage": tokens_per_expert.detach(),
            "routing_entropy": routing_entropy.detach(),
        }

        return out_flat.view(batch_size, seq_len, d_model)
