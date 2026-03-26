import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .mlp import SwiGLU
from .rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        ffn_hidden: int,
        max_seq_len: int,
        dropout: float = 0.0,
        bias: bool = False,
        use_flash_attention: bool = True,
        flash_attention_deterministic: bool = False,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
            bias=bias,
            use_flash_attention=use_flash_attention,
            flash_attention_deterministic=flash_attention_deterministic,
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, hidden_dim=ffn_hidden, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x
