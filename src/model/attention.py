import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding

try:
    from flash_attn import flash_attn_func
    _FLASH_ATTN_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover - optional dependency
    flash_attn_func = None
    _FLASH_ATTN_IMPORT_ERROR = e


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        dropout: float = 0.0,
        bias: bool = False,
        use_flash_attention: bool = True,
        flash_attention_deterministic: bool = False,
    ):
        super().__init__()
        if d_model != q_heads * head_dim:
            raise ValueError(f"d_model must equal q_heads * head_dim, got {d_model} vs {q_heads}*{head_dim}")
        if q_heads % kv_heads != 0:
            raise ValueError(f"q_heads must be divisible by kv_heads, got {q_heads} and {kv_heads}")

        self.d_model = d_model
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.group_size = q_heads // kv_heads
        self.dropout = dropout
        self.use_flash_attention = use_flash_attention
        self.flash_attention_deterministic = flash_attention_deterministic
        self._flash_runtime_disabled = False
        self._warned_runtime_fallback = False

        self.wq = nn.Linear(d_model, q_heads * head_dim, bias=bias)
        self.wk = nn.Linear(d_model, kv_heads * head_dim, bias=bias)
        self.wv = nn.Linear(d_model, kv_heads * head_dim, bias=bias)
        self.wo = nn.Linear(q_heads * head_dim, d_model, bias=bias)

        self.rope = RotaryEmbedding(dim=head_dim, max_position_embeddings=max_seq_len)

        if self.use_flash_attention and flash_attn_func is None:
            warnings.warn(
                "FlashAttention requested but flash-attn is not importable. "
                f"Falling back to PyTorch SDPA. Import error: {_FLASH_ATTN_IMPORT_ERROR}",
                stacklevel=2,
            )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size == 1:
            return x
        return x.repeat_interleave(self.group_size, dim=1)

    def _flash_attention_available_for(self, x: torch.Tensor) -> bool:
        return (
            self.use_flash_attention
            and not self._flash_runtime_disabled
            and flash_attn_func is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and self.head_dim <= 256
        )

    def _forward_flash(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        try:
            return flash_attn_func(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=None,
                causal=True,
                window_size=(-1, -1),
                alibi_slopes=None,
                deterministic=self.flash_attention_deterministic,
            )
        except Exception as e:
            self._flash_runtime_disabled = True
            if not self._warned_runtime_fallback:
                warnings.warn(
                    "FlashAttention runtime call failed once and has been disabled for this module. "
                    f"Falling back to PyTorch SDPA. Runtime error: {e}",
                    stacklevel=2,
                )
                self._warned_runtime_fallback = True
            return self._forward_sdpa(q, k, v)

    def _forward_sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = q.transpose(1, 2)
        k = self._repeat_kv(k.transpose(1, 2))
        v = self._repeat_kv(v.transpose(1, 2))
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return y.transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        bsz, seqlen, _ = x.shape
        q = self.wq(x).view(bsz, seqlen, self.q_heads, self.head_dim)
        k = self.wk(x).view(bsz, seqlen, self.kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seqlen, self.kv_heads, self.head_dim)

        q, k = self.rope(q.transpose(1, 2), k.transpose(1, 2))
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()

        if self._flash_attention_available_for(q):
            y = self._forward_flash(q, k, v)
        else:
            y = self._forward_sdpa(q, k, v)

        y = y.view(bsz, seqlen, self.q_heads * self.head_dim)
        return self.wo(y)
