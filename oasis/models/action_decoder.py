"""
action_decoder.py

OASIS Action Decoder (Paper Section 4.4 & Appendix A.1).

A 2-block Transformer that initializes H = NUM_ACTIONS_CHUNK learnable action queries
(q_act), applies RoPE self-attention and cross-attention over h_ctx = [h_traj, h_state],
and decodes executable 6-DoF relative actions and gripper commands A_t.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Apply rotary position embeddings to q, k of shape [B, num_heads, T, head_dim]."""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).reshape_as(x)

    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RotaryPositionEmbedding(nn.Module):
    """1D Rotary Position Embedding (RoPE) for temporal query sequences."""

    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        assert dim % 2 == 0, "RoPE head_dim must be even."
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: dict = {}

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        key = (seq_len, device, dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq.to(device=device))
        emb = torch.cat([freqs, freqs], dim=-1)
        out = (emb.cos().to(dtype), emb.sin().to(dtype))
        if len(self._cache) < 16:
            self._cache[key] = out
        return out


class ActionDecoderBlock(nn.Module):
    """Pre-LN Transformer block for the OASIS Action Decoder: Self-Attention (RoPE) -> Cross-Attention -> FFN."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1, use_sdpa: bool = False):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads."
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.use_sdpa = use_sdpa

        self.norm1 = nn.LayerNorm(dim)
        self.qkv_self = nn.Linear(dim, dim * 3)
        self.o_proj_self = nn.Linear(dim, dim)

        self.norm_action = nn.LayerNorm(dim)
        self.q_action = nn.Linear(dim, dim)
        self.kv_action = nn.Linear(dim, dim * 2)
        self.o_proj_action = nn.Linear(dim, dim)

        self.rope = RotaryPositionEmbedding(self.head_dim)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def forward(
        self,
        x: torch.Tensor,
        traj_hidden: Optional[torch.Tensor] = None,
        state_token: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, seq_len, _ = x.shape

        # Context h_ctx = [h_traj, h_state]
        context = traj_hidden
        if state_token is not None:
            if state_token.ndim == 2:
                state_token = state_token.unsqueeze(1)
            context = torch.cat([context, state_token], dim=1) if context is not None else state_token

        # Pre-LN Self-Attention with RoPE
        q, k, v = self.qkv_self(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        cos, sin = self.rope(seq_len, q.device, q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if self.use_sdpa:
            self_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            self_weights = F.softmax((q @ k.transpose(-2, -1)) / self.scale, dim=-1)
            self_out = self_weights @ v
        hidden = self.o_proj_self(self._merge_heads(self_out)) + x

        # Pre-LN Cross-Attention over h_ctx = [h_traj, h_state]
        if context is not None:
            q_ctx = self._split_heads(self.q_action(self.norm_action(hidden)))
            k_ctx, v_ctx = self.kv_action(context).chunk(2, dim=-1)
            k_ctx, v_ctx = self._split_heads(k_ctx), self._split_heads(v_ctx)
            if self.use_sdpa:
                cross_out = F.scaled_dot_product_attention(q_ctx, k_ctx, v_ctx, dropout_p=0.0, is_causal=False)
            else:
                cross_weights = F.softmax((q_ctx @ k_ctx.transpose(-2, -1)) / self.scale, dim=-1)
                cross_out = cross_weights @ v_ctx
            hidden = hidden + self.o_proj_action(self._merge_heads(cross_out))

        return hidden + self.ffn(self.norm2(hidden))


class ActionDecoder(nn.Module):
    """
    OASIS Action Decoder (Paper Section 4.4):
      - H = NUM_ACTIONS_CHUNK learnable action queries (q_act)
      - 2-block Transformer cross-attending to [h_traj, h_state]
      - Outputs continuous action chunk A_t of shape [B, NUM_ACTIONS_CHUNK, ACTION_DIM]
    """

    def __init__(
        self,
        input_dim: int = 896,
        hidden_dim: int = 896,
        action_dim: int = ACTION_DIM,
        num_blocks: int = 2,
        use_action_query_noise: bool = True,
        learnable_action_query_noise: bool = False,
        use_sdpa: bool = False,
        freeze_internal_proprio_proj: bool = False,
    ):
        super().__init__()
        self.llm_dim = input_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.horizon = NUM_ACTIONS_CHUNK
        self.num_blocks = num_blocks
        self.use_action_query_noise = use_action_query_noise

        self.action_queries = nn.Parameter(torch.randn(1, self.horizon, self.llm_dim) / math.sqrt(self.llm_dim))
        self.action_perturbations = None
        if learnable_action_query_noise:
            self.action_perturbations = nn.Parameter(torch.empty_like(self.action_queries))
            nn.init.normal_(self.action_perturbations, std=0.02)
        self.blocks = nn.ModuleList(
            [ActionDecoderBlock(dim=self.llm_dim, use_sdpa=use_sdpa) for _ in range(self.num_blocks)]
        )
        self.proprio_proj = nn.Linear(PROPRIO_DIM, self.llm_dim)
        if freeze_internal_proprio_proj:
            for p in self.proprio_proj.parameters():
                p.requires_grad_(False)
        self.out_proj = nn.Linear(self.llm_dim, self.action_dim)

    def forward(
        self,
        traj_hidden_states: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        proprio_projector: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        bsz, horizon, dim = traj_hidden_states.shape
        assert horizon == self.horizon, f"horizon mismatch: got {horizon}, expected {self.horizon}"
        assert dim == self.llm_dim, f"dim mismatch: got {dim}, expected {self.llm_dim}"

        state_token = None
        if proprio is not None:
            proprio = proprio.reshape(bsz, -1).to(traj_hidden_states.dtype)
            state_token = proprio_projector(proprio) if proprio_projector is not None else self.proprio_proj(proprio)
            state_token = state_token.unsqueeze(1)

        target_dtype = traj_hidden_states.dtype
        x = self.action_queries.to(dtype=target_dtype).expand(bsz, self.horizon, -1).contiguous()
        if self.use_action_query_noise and self.training:
            if self.action_perturbations is None:
                noise = x.new_empty((self.horizon, self.llm_dim)).normal_(std=0.02)
            else:
                noise = self.action_perturbations.to(dtype=target_dtype)
            x = x + noise

        for blk in self.blocks:
            x = blk(x, traj_hidden=traj_hidden_states, state_token=state_token)

        return self.out_proj(x)

    predict_action = forward
