"""
oasis_vlm.py

Clean Prismatic / OpenVLA-based VLM wrapper for OASIS (Stage 1 of Paper Section 4.2).

Wraps:
  - Fused DinoSigLIP vision backbone (DINOv2 ViT-L/14 + SigLIP ViT-SO400M/14)
  - Prismatic MLP multimodal projector
  - Qwen2.5-0.5B language model (causal attention over multimodal + query sequence)
  - 64 learnable action query embeddings (`action_queries`) injected at action token positions

Designed for strictly read-only Hugging Face loading (`trust_remote_code=False`) and 100%
state_dict compatibility with merged OASIS checkpoints and Prismatic Qwen2.5-0.5B weights.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from timm.models.vision_transformer import LayerScale
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoModelForVision2Seq,
    AutoProcessor,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import ModelOutput

from oasis.data.preprocessing import unnormalize_from_stats
from oasis.models.pipeline import predict_trajectory_and_action
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig, PrismaticConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.load import load as load_prismatic_vlm
from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
from prismatic.vla.constants import (
    ACTION_DIM,
    NUM_ACTIONS_CHUNK,
    NUM_TOKENS,
    STOP_INDEX,
)

# Mapping from native Prismatic VLM checkpoint keys to Hugging Face module attribute paths
PRISMATIC_TO_HF_KEY_MAP: Tuple[Tuple[str, str], ...] = (
    ("vision_backbone.dino_featurizer", "vision_backbone.featurizer"),
    ("vision_backbone.siglip_featurizer", "vision_backbone.fused_featurizer"),
    ("llm_backbone.llm", "language_model"),
    ("projector.projector.0", "projector.fc1"),
    ("projector.projector.2", "projector.fc2"),
    ("projector.projector.4", "projector.fc3"),
    ("gamma", "scale_factor"),
)


def _unpack_single(fn: Callable[..., Tuple[Any, ...]]) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    return _wrapped


def _layerscale_forward(self: LayerScale, x: torch.Tensor) -> torch.Tensor:
    return x.mul_(self.scale_factor) if self.inplace else x * self.scale_factor


def _patch_layerscale_for_hf(module: LayerScale) -> None:
    """Rename `gamma` -> `scale_factor` because HF Transformers reserves `gamma` for LayerNorm."""
    module.scale_factor = nn.Parameter(module.gamma.clone())
    module.forward = _layerscale_forward.__get__(module, LayerScale)
    del module.gamma


class OASISVisionBackbone(nn.Module):
    """Prismatic multi-view fused vision backbone (DINOv2 + SigLIP) with HF-safe LayerScale."""

    def __init__(
        self,
        use_fused_vision_backbone: bool,
        image_sizes: List[int],
        timm_model_ids: List[str],
        timm_override_act_layers: List[Optional[str]],
    ) -> None:
        super().__init__()
        if len(timm_model_ids) > 2:
            raise ValueError("Prismatic vision backbone supports at most 2 fused encoders.")

        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.num_images_in_input = 1

        self.featurizer = self._build_vit(timm_model_ids[0], image_sizes[0], timm_override_act_layers[0])
        self.embed_dim = self.featurizer.embed_dim

        if self.use_fused_vision_backbone:
            self.fused_featurizer = self._build_vit(timm_model_ids[1], image_sizes[1], timm_override_act_layers[1])
            self.embed_dim += self.fused_featurizer.embed_dim

        for sub in self.modules():
            if isinstance(sub, LayerScale):
                _patch_layerscale_for_hf(sub)

    @staticmethod
    def _build_vit(model_id: str, img_size: int, act_layer: Optional[str]) -> nn.Module:
        vit = timm.create_model(model_id, pretrained=False, num_classes=0, img_size=img_size, act_layer=act_layer)
        num_blocks = len(vit.blocks)
        vit.forward = _unpack_single(partial(vit.get_intermediate_layers, n={num_blocks - 2}))
        return vit

    def get_num_patches(self) -> int:
        return self.featurizer.patch_embed.num_patches

    def get_num_images_in_input(self) -> int:
        return self.num_images_in_input

    def set_num_images_in_input(self, num_images_in_input: int) -> None:
        self.num_images_in_input = num_images_in_input

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.num_images_in_input == 1:
            if not self.use_fused_vision_backbone:
                return self.featurizer(pixel_values)
            img_a, img_b = torch.split(pixel_values, [3, 3], dim=1)
            return torch.cat([self.featurizer(img_a), self.fused_featurizer(img_b)], dim=2)

        assert self.use_fused_vision_backbone, "Multi-view inputs require a fused DinoSigLIP backbone."
        bsz = pixel_values.shape[0]
        view_chunks = torch.split(pixel_values, [6] * self.num_images_in_input, dim=1)
        if bsz > 1:
            img_a = torch.cat([view[:, :3] for view in view_chunks], dim=0)
            img_b = torch.cat([view[:, 3:] for view in view_chunks], dim=0)
            combined = torch.cat([self.featurizer(img_a), self.fused_featurizer(img_b)], dim=2)
            return torch.cat(torch.split(combined, bsz, dim=0), dim=1)

        view_patches = []
        for view in view_chunks:
            img_a, img_b = torch.split(view, [3, 3], dim=1)
            view_patches.append(torch.cat([self.featurizer(img_a), self.fused_featurizer(img_b)], dim=2))
        return torch.cat(view_patches, dim=1)


class OASISProjector(nn.Module):
    """Prismatic MLP projector mapping visual patch embeddings into the LLM hidden space."""

    def __init__(self, use_fused_vision_backbone: bool, vision_dim: int, llm_dim: int) -> None:
        super().__init__()
        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim

        if not self.use_fused_vision_backbone:
            self.fc1 = nn.Linear(vision_dim, llm_dim, bias=True)
            self.act_fn1 = nn.GELU()
            self.fc2 = nn.Linear(llm_dim, llm_dim, bias=True)
        else:
            hidden_dim = 4 * vision_dim
            self.fc1 = nn.Linear(vision_dim, hidden_dim, bias=True)
            self.act_fn1 = nn.GELU()
            self.fc2 = nn.Linear(hidden_dim, llm_dim, bias=True)
            self.act_fn2 = nn.GELU()
            self.fc3 = nn.Linear(llm_dim, llm_dim, bias=True)

    def forward(self, img_patches: torch.Tensor) -> torch.Tensor:
        x = self.act_fn1(self.fc1(img_patches))
        x = self.fc2(x)
        if self.use_fused_vision_backbone:
            x = self.fc3(self.act_fn2(x))
        return x


@dataclass
class OASISVLMOutput(ModelOutput):
    """Output container matching Hugging Face CausalLMOutputWithPast plus projector features."""

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    projector_features: Optional[torch.FloatTensor] = None


class OASISVLMForActionPrediction(PreTrainedModel):
    """
    Prismatic Qwen2.5-0.5B VLM backbone with 64 learnable action query embeddings for OASIS.

    Attribute names (`vision_backbone`, `projector`, `language_model`, `action_queries`)
    match saved `model.safetensors` checkpoints directly.
    """

    config_class: PretrainedConfig = OpenVLAConfig
    base_model_prefix: str = "model"
    supports_gradient_checkpointing: bool = True
    _no_split_modules: ClassVar[List[str]] = ["OASISProjector"]
    _skip_keys_device_placement: str = "past_key_values"
    _supports_flash_attn_2: bool = True

    def __init__(self, config: OpenVLAConfig) -> None:
        super().__init__(config)
        if config.use_fused_vision_backbone is None:
            raise ValueError("Missing `use_fused_vision_backbone` in config.")

        self.vision_backbone = OASISVisionBackbone(
            config.use_fused_vision_backbone,
            config.image_sizes,
            config.timm_model_ids,
            config.timm_override_act_layers,
        )
        self.projector = OASISProjector(
            config.use_fused_vision_backbone,
            vision_dim=self.vision_backbone.embed_dim,
            llm_dim=config.text_config.hidden_size,
        )
        self.language_model = AutoModelForCausalLM.from_config(
            config.text_config,
            attn_implementation=config._attn_implementation,
        )

        self.vocab_size = config.text_config.vocab_size - config.pad_to_multiple_of
        self.pad_token_id = config.pad_token_id
        self.llm_dim = config.text_config.hidden_size
        self.norm_stats: Dict[str, Dict[str, Any]] = config.norm_stats or {}

        # 64 learnable action query tokens injected at action token slots
        self.action_queries = nn.Embedding(NUM_TOKENS, self.llm_dim)
        self.action_queries.weight.data.zero_()

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = getattr(self.config, "initializer_range", self.config.text_config.initializer_range)
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @property
    def _supports_sdpa(self) -> bool:
        return self.language_model._supports_sdpa

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.language_model.set_output_embeddings(new_embeddings)

    def get_decoder(self) -> nn.Module:
        return self.language_model.get_decoder()

    def set_decoder(self, decoder: nn.Module) -> None:
        self.language_model.set_decoder(decoder)

    def tie_weights(self) -> None:
        self.language_model.tie_weights()

    @staticmethod
    def _compute_action_mask(labels: torch.Tensor) -> torch.Tensor:
        return get_current_action_mask(labels) | get_next_actions_mask(labels)

    @staticmethod
    def _inject_action_queries(
        input_embeddings: torch.Tensor,
        action_mask: Optional[torch.Tensor],
        action_queries: torch.Tensor,
        action_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replace embeddings at action slots with `action_queries`."""
        if action_indices is not None:
            idx = action_indices.to(device=input_embeddings.device, dtype=torch.long)
            return input_embeddings.scatter(
                1,
                idx.unsqueeze(-1).expand(-1, -1, input_embeddings.shape[-1]),
                action_queries.to(dtype=input_embeddings.dtype),
            )
        assert action_mask is not None, "Either `action_mask` or `action_indices` must be provided."
        if not torch.all(action_mask.sum(dim=1) == action_queries.shape[1]):
            raise ValueError("Each example must reserve one slot per action query")
        return input_embeddings.masked_scatter(
            action_mask.unsqueeze(-1),
            action_queries.to(dtype=input_embeddings.dtype),
        )

    @staticmethod
    def _assemble_multimodal_sequence(
        input_embeddings: torch.Tensor,
        patch_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Insert projected visual patches immediately after the leading token: [BOS][patches][text...]."""
        multimodal_embeds = torch.cat(
            [input_embeddings[:, :1, :], patch_embeddings, input_embeddings[:, 1:, :]], dim=1
        )
        if attention_mask is None:
            return multimodal_embeds, None

        patch_mask = torch.ones(
            (patch_embeddings.shape[0], patch_embeddings.shape[1]),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        multimodal_mask = torch.cat([attention_mask[:, :1], patch_mask, attention_mask[:, 1:]], dim=1)
        return multimodal_embeds, multimodal_mask

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        use_cache: Optional[bool] = False,
        return_dict: Optional[bool] = True,
        action_mask: Optional[torch.Tensor] = None,
        action_indices: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        **unused_kwargs: Any,
    ) -> OASISVLMOutput:
        """Run multimodal VLM forward pass returning hidden states for the OASIS trajectory/action heads."""
        assert input_ids is not None and pixel_values is not None, (
            "OASIS multimodal forward expects `input_ids` and `pixel_values`."
        )
        if action_indices is None:
            if action_mask is None:
                assert labels is not None, (
                    "OASIS multimodal forward expects `action_indices`, `action_mask`, or `labels`."
                )
                action_mask = self._compute_action_mask(labels)
            else:
                action_mask = action_mask.to(device=input_ids.device, dtype=torch.bool)
                assert action_mask.shape == input_ids.shape, (
                    f"`action_mask` shape {tuple(action_mask.shape)} must match `input_ids` shape {tuple(input_ids.shape)}."
                )

        input_embeddings = self.get_input_embeddings()(input_ids)

        patch_features = self.vision_backbone(pixel_values)
        projected_patches = self.projector(patch_features)

        queries = self.action_queries.weight.unsqueeze(0).expand(input_embeddings.shape[0], -1, -1)
        input_embeddings = self._inject_action_queries(
            input_embeddings, action_mask, queries, action_indices=action_indices
        )

        multimodal_embeds, multimodal_mask = self._assemble_multimodal_sequence(
            input_embeddings, projected_patches, attention_mask
        )

        if not return_logits and hasattr(self.language_model, "model"):
            want_all_hidden = bool(output_hidden_states) if output_hidden_states is not None else False
            base_out = self.language_model.model(
                input_ids=None,
                attention_mask=multimodal_mask,
                inputs_embeds=multimodal_embeds,
                use_cache=False,
                output_attentions=bool(output_attentions),
                output_hidden_states=want_all_hidden,
                return_dict=True,
            )
            hidden_states = base_out.hidden_states if want_all_hidden else (base_out.last_hidden_state,)
            return OASISVLMOutput(
                loss=None,
                logits=None,
                past_key_values=base_out.past_key_values,
                hidden_states=hidden_states,
                attentions=base_out.attentions,
                projector_features=projected_patches,
            )

        lm_out = self.language_model(
            input_ids=None,
            attention_mask=multimodal_mask,
            inputs_embeds=multimodal_embeds,
            labels=None,
            use_cache=False,
            output_attentions=bool(output_attentions),
            output_hidden_states=True if output_hidden_states is None else output_hidden_states,
            return_dict=True,
        )
        return OASISVLMOutput(
            loss=lm_out.loss,
            logits=lm_out.logits,
            past_key_values=lm_out.past_key_values,
            hidden_states=lm_out.hidden_states,
            attentions=lm_out.attentions,
            projector_features=projected_patches,
        )

    def _resolve_unnorm_key(self, unnorm_key: Optional[str]) -> str:
        if unnorm_key is None or unnorm_key == "":
            assert len(self.norm_stats) == 1, (
                f"Multiple norm_stats keys found ({list(self.norm_stats.keys())}); specify `unnorm_key` explicitly."
            )
            return next(iter(self.norm_stats.keys()))
        for candidate in (
            unnorm_key,
            f"{unnorm_key}_w_traj",
            f"{unnorm_key}_no_noops",
            f"{unnorm_key}_w_traj_no_noops",
        ):
            if candidate in self.norm_stats:
                return candidate
        assert unnorm_key in self.norm_stats, (
            f"unnorm_key `{unnorm_key}` not in norm_stats ({list(self.norm_stats.keys())})."
        )
        return unnorm_key

    @torch.inference_mode()
    def predict_action(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.FloatTensor,
        image: Union[Image.Image, torch.Tensor],
        traj_predictor: nn.Module,
        action_decoder: nn.Module,
        proprio: Optional[Union[np.ndarray, torch.Tensor]] = None,
        proprio_projector: Optional[nn.Module] = None,
        unnorm_key: Optional[str] = None,
        align_vlm_text_mask: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run full OASIS three-stage inference and return unnormalized `(actions, predicted_trajs)`
        of shape `(NUM_ACTIONS_CHUNK, ACTION_DIM)`.
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device

        # Append NUM_TOKENS action placeholder slots (+ optional trailing STOP token when align_vlm_text_mask=False)
        placeholder_ids = torch.ones((batch_size, NUM_TOKENS), device=device, dtype=input_ids.dtype)
        if align_vlm_text_mask:
            full_input_ids = torch.cat([input_ids, placeholder_ids], dim=-1)
        else:
            stop_ids = torch.full((batch_size, 1), STOP_INDEX, device=device, dtype=input_ids.dtype)
            full_input_ids = torch.cat([input_ids, placeholder_ids, stop_ids], dim=-1)

        mask_ext = torch.ones(
            (batch_size, full_input_ids.shape[-1] - attention_mask.shape[-1]),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        full_attention_mask = torch.cat([attention_mask, mask_ext], dim=-1)

        # Mark the 64 action-query slots directly (starting at input_ids.shape[1])
        query_start = input_ids.shape[1]
        action_mask = torch.zeros_like(full_input_ids, dtype=torch.bool)
        action_mask[:, query_start : query_start + NUM_TOKENS] = True

        vlm_out = self.forward(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            pixel_values=pixel_values,
            action_mask=action_mask,
            output_hidden_states=False,
            return_dict=True,
        )

        proprio_tensor = None
        if proprio_projector is not None and proprio is not None:
            proprio_tensor = torch.as_tensor(proprio, device=pixel_values.device, dtype=pixel_values.dtype)

        num_patches = self.vision_backbone.get_num_patches() * self.vision_backbone.get_num_images_in_input()
        if align_vlm_text_mask:
            t_attn = full_attention_mask[:, 1:]
            a_mask = action_mask[:, 1:]
        else:
            t_attn = full_attention_mask
            a_mask = action_mask
        oasis_out = predict_trajectory_and_action(
            last_hidden_state=vlm_out.hidden_states[-1],
            num_patches=num_patches,
            text_attention_mask=t_attn,
            action_token_mask=a_mask,
            images=image,
            traj_predictor=traj_predictor,
            action_decoder=action_decoder,
            proprio=proprio_tensor,
            proprio_projector=proprio_projector,
        )

        norm_actions = oasis_out.predicted_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().numpy()
        norm_trajs = oasis_out.predicted_trajs.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().numpy()

        resolved_key = self._resolve_unnorm_key(unnorm_key)
        actions = unnormalize_from_stats(norm_actions, self.norm_stats[resolved_key]["action"])
        predicted_trajs = unnormalize_from_stats(norm_trajs, self.norm_stats[resolved_key]["camera_ee_pose"])
        return actions, predicted_trajs

    @torch.inference_mode()
    def predict_action_batch(
        self,
        prompt_input_ids: List[torch.LongTensor],
        pixel_values: torch.Tensor,
        rgb_images: torch.Tensor,
        traj_predictor: nn.Module,
        action_decoder: nn.Module,
        proprio: Optional[Union[np.ndarray, torch.Tensor]] = None,
        proprio_projector: Optional[nn.Module] = None,
        unnorm_key: Optional[str] = None,
        pad_token_id: Optional[int] = None,
        fixed_max_prompt_len: Optional[int] = None,
        compiled_language_model: Optional[nn.Module] = None,
        align_vlm_text_mask: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batched OASIS three-stage inference for mixed-length prompts.

        Right-pads each sample's `[prompt_i, placeholder_actions(NUM_TOKENS), STOP_INDEX]` so that:
          - Position 0 is always the first prompt token (matching `_assemble_multimodal_sequence`),
          - Under causal Qwen2 attention, every valid token sees the exact same prefix and RoPE
            position_id as single-sample `predict_action`,
          - `vlm_text_attention_mask` zeros out `STOP_INDEX` and trailing padding so `instr_mask`
            covers strictly the `L_i` prompt tokens (matching `B=1` `extract_vlm_context`).

        Returns:
            Tuple `(actions, predicted_trajs)` of shape `(batch_size, NUM_ACTIONS_CHUNK, ACTION_DIM)`.
        """
        batch_size = len(prompt_input_ids)
        assert batch_size >= 1, "predict_action_batch received an empty batch!"

        device = pixel_values.device
        if pad_token_id is None:
            pad_token_id = getattr(self.config.text_config, "eos_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(self.config, "pad_token_id", 0)

        lengths = [int(ids.numel()) for ids in prompt_input_ids]
        max_prompt_len = max(lengths)
        if fixed_max_prompt_len is not None and fixed_max_prompt_len >= max_prompt_len:
            max_prompt_len = int(fixed_max_prompt_len)
        append_stop = not align_vlm_text_mask
        max_seq_len = max_prompt_len + NUM_TOKENS + (1 if append_stop else 0)

        full_input_ids = torch.full((batch_size, max_seq_len), int(pad_token_id), dtype=torch.long)
        full_attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
        action_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
        vlm_text_attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

        for i, p_ids in enumerate(prompt_input_ids):
            p_ids_1d = p_ids.reshape(-1).to(dtype=torch.long, device="cpu")
            prompt_len = p_ids_1d.shape[0]
            full_input_ids[i, :prompt_len] = p_ids_1d
            full_input_ids[i, prompt_len : prompt_len + NUM_TOKENS] = 1
            if append_stop:
                full_input_ids[i, prompt_len + NUM_TOKENS] = STOP_INDEX
                full_attention_mask[i, : prompt_len + NUM_TOKENS + 1] = 1
            else:
                full_attention_mask[i, : prompt_len + NUM_TOKENS] = 1
            action_mask[i, prompt_len : prompt_len + NUM_TOKENS] = True
            vlm_text_attention_mask[i, : prompt_len + NUM_TOKENS] = 1

        full_input_ids = full_input_ids.to(device=device, non_blocking=True)
        full_attention_mask = full_attention_mask.to(device=device, non_blocking=True)
        action_mask = action_mask.to(device=device, non_blocking=True)
        vlm_text_attention_mask = vlm_text_attention_mask.to(device=device, non_blocking=True)

        input_embeddings = self.get_input_embeddings()(full_input_ids)
        patch_features = self.vision_backbone(pixel_values)
        projected_patches = self.projector(patch_features)

        queries = self.action_queries.weight.unsqueeze(0).expand(batch_size, -1, -1)
        input_embeddings = self._inject_action_queries(input_embeddings, action_mask, queries)

        multimodal_embeds, multimodal_mask = self._assemble_multimodal_sequence(
            input_embeddings, projected_patches, full_attention_mask
        )

        if compiled_language_model is not None:
            lm_out = compiled_language_model(
                input_ids=None,
                attention_mask=multimodal_mask,
                inputs_embeds=multimodal_embeds,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=not hasattr(compiled_language_model, "layers"),
                return_dict=True,
            )
            last_hidden_state = (
                lm_out.last_hidden_state
                if hasattr(lm_out, "last_hidden_state") and lm_out.last_hidden_state is not None
                else lm_out.hidden_states[-1]
            )
        elif hasattr(self.language_model, "model"):
            base_out = self.language_model.model(
                input_ids=None,
                attention_mask=multimodal_mask,
                inputs_embeds=multimodal_embeds,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            last_hidden_state = base_out.last_hidden_state
        else:
            lm_out = self.language_model(
                input_ids=None,
                attention_mask=multimodal_mask,
                inputs_embeds=multimodal_embeds,
                labels=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden_state = lm_out.hidden_states[-1]

        proprio_tensor = None
        if proprio_projector is not None and proprio is not None:
            if not isinstance(proprio, torch.Tensor):
                proprio = torch.as_tensor(proprio, dtype=torch.float32)
            proprio_tensor = proprio.to(device=pixel_values.device, dtype=pixel_values.dtype)

        num_patches = self.vision_backbone.get_num_patches() * self.vision_backbone.get_num_images_in_input()
        if align_vlm_text_mask:
            t_attn = vlm_text_attention_mask[:, 1:]
            a_mask = action_mask[:, 1:]
        else:
            t_attn = vlm_text_attention_mask
            a_mask = action_mask
        oasis_out = predict_trajectory_and_action(
            last_hidden_state=last_hidden_state,
            num_patches=num_patches,
            text_attention_mask=t_attn,
            action_token_mask=a_mask,
            images=rgb_images,
            traj_predictor=traj_predictor,
            action_decoder=action_decoder,
            proprio=proprio_tensor,
            proprio_projector=proprio_projector,
        )

        norm_actions = (
            oasis_out.predicted_actions.reshape(batch_size, NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().numpy()
        )
        norm_trajs = (
            oasis_out.predicted_trajs.reshape(batch_size, NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().numpy()
        )

        resolved_key = self._resolve_unnorm_key(unnorm_key)
        actions = unnormalize_from_stats(norm_actions, self.norm_stats[resolved_key]["action"])
        predicted_trajs = unnormalize_from_stats(norm_trajs, self.norm_stats[resolved_key]["camera_ee_pose"])
        return actions, predicted_trajs


def register_oasis_auto_classes() -> None:
    """Register OASIS classes with Hugging Face AutoClasses for strictly read-only local loading."""
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OASISVLMForActionPrediction)


def convert_prismatic_state_dict(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename native Prismatic VLM keys to match `OASISVLMForActionPrediction`."""
    converted: Dict[str, torch.Tensor] = {}
    for key, tensor in raw_state_dict.items():
        new_key = key
        for old_sub, new_sub in PRISMATIC_TO_HF_KEY_MAP:
            if old_sub in new_key:
                new_key = new_key.replace(old_sub, new_sub)
        converted[new_key] = tensor
    return converted


def load_base_prismatic_vlm_into_oasis(
    vlm_path: Union[str, Path],
    config_dir: Union[str, Path],
    hf_token: Optional[str] = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: Optional[str] = None,
) -> Tuple[OASISVLMForActionPrediction, Dict[str, torch.Tensor]]:
    """
    Load a pretrained Prismatic Qwen2.5-0.5B VLM (`Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b`)
    into a fresh `OASISVLMForActionPrediction` instance without mutating files on disk.
    """
    register_oasis_auto_classes()
    native_vlm = load_prismatic_vlm(str(vlm_path), hf_token=hf_token, load_for_training=True)
    hf_state_dict = convert_prismatic_state_dict(native_vlm.state_dict())
    del native_vlm

    config = AutoConfig.from_pretrained(str(Path(config_dir) / "config.json"))
    from_config_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation
        from_config_kwargs["attn_implementation"] = attn_implementation
    vlm = AutoModelForVision2Seq.from_config(config, **from_config_kwargs)
    vlm.load_state_dict(hf_state_dict, strict=False)
    return vlm, hf_state_dict
