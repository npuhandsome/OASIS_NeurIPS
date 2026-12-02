"""
pipeline.py

Shared three-stage OASIS prediction pipeline used by both training and inference.

Stage 1 (3D-aware Feature Encoder):
    Extracts visual hidden states (h_t^v), language hidden states + prompt mask,
    and 64 action-query hidden states from the Prismatic Qwen2.5-0.5B VLM.
Stage 2 (SE(3) Trajectory Predictor):
    Fuses frozen DA3METRIC-LARGE metric-depth tokens (h_t^d) and pooled language
    tokens (h_t^l) with VLM features to predict an 8-step camera-frame SE(3)
    trajectory T_t^c and pose-supervised hidden states h_traj.
Stage 3 (Action Decoder):
    Cross-attends to [h_traj, h_state] to decode executable 6-DoF relative actions
    and gripper commands A_t.
"""

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from prismatic.vla.constants import NUM_TOKENS


@dataclass
class OASISVLMContext:
    """Multimodal VLM hidden states extracted in Stage 1."""

    visual_hidden_states: torch.Tensor
    action_query_hidden_states: torch.Tensor
    vlm_visual_action_tokens: torch.Tensor
    text_hidden_states: torch.Tensor
    instr_mask: torch.Tensor


@dataclass
class OASISPrediction:
    """Outputs of Stage 2 (SE(3) Trajectory Predictor) and Stage 3 (Action Decoder)."""

    predicted_trajs: torch.Tensor
    traj_hidden_states: torch.Tensor
    predicted_actions: torch.Tensor
    vlm_context: OASISVLMContext


def _prepare_rgb_images(
    images: Union[torch.Tensor, Image.Image],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if isinstance(images, torch.Tensor):
        img_tensor = images.unsqueeze(0) if images.dim() == 3 else images
    else:
        img_tensor = transforms.ToTensor()(images).unsqueeze(0)
    return img_tensor.to(device=device, dtype=dtype)


def extract_vlm_context(
    last_hidden_state: torch.Tensor,
    num_patches: int,
    text_attention_mask: torch.Tensor,
    action_token_mask: Optional[torch.Tensor] = None,
    action_indices: Optional[torch.Tensor] = None,
) -> OASISVLMContext:
    """
    Slice Prismatic VLM hidden states (`[BOS][patches * num_patches][text * T_text]`)
    into visual tokens, action-query tokens, language hidden states, and instruction mask.
    """
    batch_size, seq_len, hidden_dim = last_hidden_state.shape
    device = last_hidden_state.device
    dtype = last_hidden_state.dtype

    text_start = 1 + num_patches
    t_text = min(seq_len - text_start, text_attention_mask.shape[1])
    if action_token_mask is not None:
        t_text = min(t_text, action_token_mask.shape[1])

    visual_hidden_states = last_hidden_state[:, 1 : 1 + num_patches, :].to(dtype)
    text_hidden_states = last_hidden_state[:, text_start : text_start + t_text, :]

    text_attn = text_attention_mask[:, :t_text].to(device=device, dtype=torch.bool)

    if action_indices is not None:
        idx = action_indices.to(device=device, dtype=torch.long)
        action_query_hidden_states = text_hidden_states.gather(
            1, idx.unsqueeze(-1).expand(-1, -1, hidden_dim)
        ).to(dtype)
        act_mask = torch.zeros((batch_size, t_text), dtype=torch.bool, device=device)
        act_mask.scatter_(1, idx, True)
    else:
        assert action_token_mask is not None, "Either `action_token_mask` or `action_indices` must be provided."
        act_mask = action_token_mask[:, :t_text].to(device=device, dtype=torch.bool)
        counts = act_mask.sum(dim=1)
        assert torch.all(counts == counts[0]), f"Action token count differs across batch: {counts.tolist()}"
        num_action_tokens = int(counts[0].item())
        assert num_action_tokens == NUM_TOKENS, f"Expected {NUM_TOKENS} action tokens, got {num_action_tokens}"

        idx = act_mask.nonzero(as_tuple=False)[:, 1].view(batch_size, num_action_tokens)
        action_query_hidden_states = text_hidden_states.gather(
            1, idx.unsqueeze(-1).expand(-1, -1, hidden_dim)
        ).to(dtype)

    vlm_visual_action_tokens = torch.cat((visual_hidden_states, action_query_hidden_states), dim=1)
    instr_mask = ((~act_mask) & text_attn).to(dtype=dtype)

    return OASISVLMContext(
        visual_hidden_states=visual_hidden_states,
        action_query_hidden_states=action_query_hidden_states,
        vlm_visual_action_tokens=vlm_visual_action_tokens,
        text_hidden_states=text_hidden_states,
        instr_mask=instr_mask,
    )


def predict_trajectory_and_action(
    last_hidden_state: torch.Tensor,
    num_patches: int,
    text_attention_mask: torch.Tensor,
    action_token_mask: Optional[torch.Tensor],
    images: Union[torch.Tensor, Image.Image],
    traj_predictor: nn.Module,
    action_decoder: nn.Module,
    proprio: Optional[torch.Tensor] = None,
    proprio_projector: Optional[nn.Module] = None,
    action_indices: Optional[torch.Tensor] = None,
) -> OASISPrediction:
    """Run Stage 1 extraction -> Stage 2 SE(3) Trajectory Predictor -> Stage 3 Action Decoder."""
    vlm_ctx = extract_vlm_context(
        last_hidden_state=last_hidden_state,
        num_patches=num_patches,
        text_attention_mask=text_attention_mask,
        action_token_mask=action_token_mask,
        action_indices=action_indices,
    )
    predicted_trajs, traj_hidden_states = traj_predictor(
        images=_prepare_rgb_images(images, device=last_hidden_state.device, dtype=last_hidden_state.dtype),
        task_actions_hidden_states=vlm_ctx.vlm_visual_action_tokens,
        text_hidden_states=vlm_ctx.text_hidden_states,
        instr_mask=vlm_ctx.instr_mask,
    )

    predicted_actions = action_decoder(
        traj_hidden_states,
        proprio=proprio,
        proprio_projector=proprio_projector,
    )

    return OASISPrediction(
        predicted_trajs=predicted_trajs,
        traj_hidden_states=traj_hidden_states,
        predicted_actions=predicted_actions,
        vlm_context=vlm_ctx,
    )
