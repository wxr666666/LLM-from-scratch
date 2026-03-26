from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .block import TransformerBlock
from .rmsnorm import RMSNorm


@dataclass
class TransformerConfig:
    vocab_size: int
    max_seq_len: int
    d_model: int
    n_layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn_hidden: int
    dropout: float = 0.0
    tie_embeddings: bool = True
    bias: bool = False
    gradient_checkpointing: bool = False
    use_flash_attention: bool = True
    flash_attention_deterministic: bool = False


class TransformerLM(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.tok_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                q_heads=config.q_heads,
                kv_heads=config.kv_heads,
                head_dim=config.head_dim,
                ffn_hidden=config.ffn_hidden,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
                bias=config.bias,
                use_flash_attention=config.use_flash_attention,
                flash_attention_deterministic=config.flash_attention_deterministic,
            )
            for _ in range(config.n_layers)
        ])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embed.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok_embed(input_ids)
        for block in self.blocks:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
