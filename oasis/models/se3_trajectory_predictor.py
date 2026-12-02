"""
se3_trajectory_predictor.py

OASIS 3D-Aware Metric-Depth Fusion & SE(3) Trajectory Predictor (Paper Sections 4.2 & 4.3).

Components:
  - MultiHeadInstructionPooler: Multi-head attention pooler producing N_l language tokens (h_t^l)
                                from VLM text hidden states.
  - TrajectoryDecoderBlock:     Pre-LN Transformer block (RoPE Self-Attention -> Cross-Attention -> FFN).
  - SE3TrajectoryDecoder:       4-block Transformer operating on H learnable trajectory queries (q_traj)
                                over the 3D-aware representation h_t^{3D} to produce pose-supervised
                                hidden states (h_traj) and camera-frame SE(3) pose vectors (T_t^c).
  - SE3TrajectoryPredictor:     Fuses frozen Depth Anything 3 (DA3METRIC-LARGE) metric-depth tokens (h_t^d),
                                pooled language tokens (h_t^l), and VLM visual/query tokens into h_t^{3D},
                                then invokes SE3TrajectoryDecoder.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from oasis.models.action_decoder import RotaryPositionEmbedding, apply_rope
from prismatic.models.depth_anything_v3_encoder import DepthAnythingV3Encoder
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK


class MultiHeadInstructionPooler(nn.Module):
    """
    Multi-head attention pooler producing N_l = `num_heads` language tokens (h_t^l)
    from VLM text hidden states for the OASIS 3D-aware Feature Encoder.
    """

    def __init__(self, dim: int, num_heads: int = 2, scale_dot_product: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale_dot_product = bool(scale_dot_product)
        init_scale = 0.25 if self.scale_dot_product else 1.0
        self.queries = nn.Parameter(torch.randn(num_heads, dim) * init_scale)
        self.ln = nn.LayerNorm(dim)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        device, dtype = hidden.device, hidden.dtype
        mask_bool = mask if mask.dtype == torch.bool else mask.to(dtype=torch.bool)
        mask_float = mask_bool.to(dtype=dtype)

        if self.scale_dot_product:
            q_f32 = self.queries.to(device=device, dtype=torch.float32)
            scores = torch.einsum("btd,hd->bth", hidden.float(), q_f32) / math.sqrt(self.dim)
            scores = scores.masked_fill(~mask_bool.unsqueeze(-1), -1e9)
            attn = torch.softmax(scores, dim=1) * mask_bool.unsqueeze(-1).float()
            attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
            instr_tokens = torch.einsum("bth,btd->bhd", attn.to(dtype=dtype), hidden)
            ln_dtype = self.ln.weight.dtype
            if instr_tokens.dtype != ln_dtype:
                return self.ln(instr_tokens.to(dtype=ln_dtype)).to(dtype=dtype)
            return self.ln(instr_tokens)

        q = self.queries.to(device=device, dtype=dtype)
        scores = torch.einsum("btd,hd->bth", hidden, q)
        scores = scores.masked_fill(~mask_bool.unsqueeze(-1), -1e9)

        attn = torch.softmax(scores, dim=1) * mask_float.unsqueeze(-1)
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)

        instr_tokens = torch.einsum("bth,btd->bhd", attn, hidden)
        ln_dtype = self.ln.weight.dtype
        if instr_tokens.dtype != ln_dtype:
            return self.ln(instr_tokens.to(dtype=ln_dtype)).to(dtype=dtype)
        return self.ln(instr_tokens)


class TrajectoryDecoderBlock(nn.Module):
    """Pre-LN Transformer block for SE(3) trajectory queries: Self-Attention (RoPE) -> Cross-Attention -> FFN."""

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

        self.rope = RotaryPositionEmbedding(self.head_dim)

        self.norm_task = nn.LayerNorm(dim)
        self.q_task = nn.Linear(dim, dim)
        self.kv_task = nn.Linear(dim, dim * 2)
        self.o_proj_task = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, seq_len, _ = x.shape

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

        # Pre-LN Cross-Attention over 3D-aware representation h_t^{3D}
        if context is not None:
            q_ctx = self._split_heads(self.q_task(self.norm_task(hidden)))
            k_ctx, v_ctx = self.kv_task(context).chunk(2, dim=-1)
            k_ctx, v_ctx = self._split_heads(k_ctx), self._split_heads(v_ctx)
            if self.use_sdpa:
                cross_out = F.scaled_dot_product_attention(q_ctx, k_ctx, v_ctx, dropout_p=0.0, is_causal=False)
            else:
                cross_weights = F.softmax((q_ctx @ k_ctx.transpose(-2, -1)) / self.scale, dim=-1)
                cross_out = cross_weights @ v_ctx
            hidden = hidden + self.o_proj_task(self._merge_heads(cross_out))

        return hidden + self.ffn(self.norm2(hidden))


class SE3TrajectoryDecoder(nn.Module):
    """
    4-block Transformer core of the OASIS SE(3) Trajectory Predictor (Paper Section 4.3).
    """

    def __init__(
        self,
        input_dim: int = 896,
        hidden_dim: int = 896,
        action_dim: int = ACTION_DIM,
        num_task_tokens: int = 512,
        num_blocks: int = 4,
        use_sdpa: bool = False,
    ):
        super().__init__()
        self.llm_dim = input_dim
        self.action_dim = action_dim
        self.horizon = NUM_ACTIONS_CHUNK
        self.num_blocks = num_blocks

        self.traj_queries = nn.Parameter(torch.randn(1, self.horizon, self.llm_dim) / math.sqrt(self.llm_dim))
        self.blocks = nn.ModuleList(
            [TrajectoryDecoderBlock(dim=self.llm_dim, use_sdpa=use_sdpa) for _ in range(self.num_blocks)]
        )
        self.out_proj = nn.Linear(self.llm_dim, self.action_dim)

    def forward(self, context_tokens: torch.Tensor):
        bsz, _, dim = context_tokens.shape
        assert dim == self.llm_dim, f"dim mismatch: context_dim={dim}, llm_dim={self.llm_dim}"

        x = self.traj_queries.to(dtype=context_tokens.dtype).expand(bsz, self.horizon, -1).contiguous()
        for blk in self.blocks:
            x = blk(x, context=context_tokens)

        traj_hidden = x
        traj = self.out_proj(traj_hidden)
        return traj, traj_hidden

    predict_traj = forward


class SE3TrajectoryPredictor(nn.Module):
    """
    OASIS 3D-Aware Metric-Depth Fusion & SE(3) Trajectory Predictor (Paper Sections 4.2 & 4.3).
    """

    def __init__(
        self,
        input_dim: int = 896,
        hidden_dim: int = 896,
        action_dim: int = ACTION_DIM,
        num_task_tokens: int = 512,
        depth_encoder_name: str = "vitl",
        depth_ckpt_path: Optional[str] = None,
        freeze_depth_backbone: bool = True,
        freeze_depth_head: bool = True,
        num_instr_heads: int = 2,
        instr_pooler_scale: bool = False,
        instr_prefix_tokens: int = 0,
        num_blocks: int = 4,
        use_sdpa: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.num_task_tokens = num_task_tokens
        self.train_backbone = not freeze_depth_backbone
        self.train_head = not freeze_depth_head
        self.num_instr_heads = num_instr_heads
        self.instr_pooler_scale = bool(instr_pooler_scale)
        self.instr_prefix_tokens = int(instr_prefix_tokens)

        if depth_encoder_name != "vitl":
            raise ValueError("Depth Anything 3 only supports `vitl` (DA3METRIC-LARGE).")

        self.depth_encoder = DepthAnythingV3Encoder.from_pretrained(depth_ckpt_path)
        for p in self.depth_encoder.model.backbone.parameters():
            p.requires_grad_(self.train_backbone)
        for p in self.depth_encoder.model.head.parameters():
            p.requires_grad_(self.train_head)
        if not self.train_backbone:
            self.depth_encoder.model.backbone.eval()
        if not self.train_head:
            self.depth_encoder.model.head.eval()

        self.depth_proj = nn.Linear(self.depth_encoder.feat_dim, input_dim)
        self.depth_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.instr_pooler = MultiHeadInstructionPooler(
            dim=input_dim,
            num_heads=num_instr_heads,
            scale_dot_product=self.instr_pooler_scale,
        )

        self.traj_head = SE3TrajectoryDecoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            num_task_tokens=num_task_tokens + 16,
            num_blocks=num_blocks,
            use_sdpa=use_sdpa,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_backbone and not self.train_head:
            self.depth_encoder.eval()
        else:
            if not self.train_backbone:
                self.depth_encoder.model.backbone.eval()
            if not self.train_head:
                self.depth_encoder.model.head.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        task_actions_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        instr_mask: torch.Tensor,
    ):
        _, n_total, _ = task_actions_hidden_states.shape
        device = task_actions_hidden_states.device
        dtype = task_actions_hidden_states.dtype

        if images.dim() == 4:
            images = images.unsqueeze(1)
        depth_param = next(self.depth_encoder.parameters(), None)
        depth_dtype = depth_param.dtype if depth_param is not None else dtype
        images = images.to(device=device, dtype=depth_dtype)

        if not self.train_backbone and not self.train_head:
            with torch.no_grad():
                depth_feat = self.depth_encoder(images)
            depth_feat = depth_feat.detach()
        else:
            depth_feat = self.depth_encoder(images)

        if depth_feat.dim() == 5:
            depth_feat = depth_feat.squeeze(1)

        depth_tokens = self.depth_pool(depth_feat).flatten(2).permute(0, 2, 1)
        depth_proj = self.depth_proj(depth_tokens).to(dtype)

        assert self.num_task_tokens <= n_total, f"num_task_tokens={self.num_task_tokens} > n_total={n_total}"
        visual_tokens = task_actions_hidden_states[:, : self.num_task_tokens, :].to(dtype)
        query_tokens = task_actions_hidden_states[:, self.num_task_tokens :, :].to(dtype)

        effective_instr_mask = instr_mask.to(device=device)
        if self.instr_prefix_tokens > 0 and effective_instr_mask.shape[1] > self.instr_prefix_tokens:
            effective_instr_mask = effective_instr_mask.clone()
            effective_instr_mask[:, : self.instr_prefix_tokens] = 0

        instr_tokens = self.instr_pooler(
            text_hidden_states.to(device=device, dtype=dtype),
            effective_instr_mask,
        ).to(dtype)

        # 3D-aware representation h_t^{3D} = [h_t^l, h_t^v, h_t^d, h_t^q]
        context_tokens = torch.cat([instr_tokens, visual_tokens, depth_proj, query_tokens], dim=1)
        return self.traj_head(context_tokens=context_tokens)
