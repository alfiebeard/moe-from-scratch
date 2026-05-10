import torch
import torch.nn as nn

from src.layers import FFN, PositionalEmbedding, TokenEmbedding, TransformerBlock


class DenseModel(nn.Module):
    """Minimal decoder-only dense transformer baseline"""

    def __init__(self, config: dict, vocab_size: int) -> None:
        super().__init__()
        model_cfg = config["model"]
        data_cfg = config["data"]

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
                    ffn_module=FFN(d_model=self.d_model, hidden_dim=model_cfg["ffn_hidden"]),
                )
                for _ in range(model_cfg["n_layers"])
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(f"seq_len ({seq_len}) exceeds context_length ({self.context_length})")

        x = self.token_embedding(input_ids)
        pos = self.position_embedding(seq_len=seq_len, device=input_ids.device)
        x = x + pos.unsqueeze(0)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        return self.lm_head(x)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
