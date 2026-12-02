"""
policy.py

Unified read-only OASIS inference facade combining:
  - OASISVLMForActionPrediction (Prismatic Qwen2.5-0.5B + DinoSigLIP + 64 action queries)
  - ProprioProjector
  - SE3TrajectoryPredictor (frozen DA3METRIC-LARGE + 4-block Transformer)
  - ActionDecoder (2-block Transformer)
"""

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

from oasis.data.preprocessing import build_qwen_prompt, normalize_proprio, prepare_images_for_policy
from oasis.models.action_decoder import ActionDecoder
from oasis.models.oasis_vlm import OASISVLMForActionPrediction, register_oasis_auto_classes
from oasis.models.se3_trajectory_predictor import SE3TrajectoryPredictor
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM


def _find_single_checkpoint(checkpoint_dir: Union[str, Path], pattern: str) -> str:
    ckpt_dir = str(checkpoint_dir)
    assert os.path.isdir(ckpt_dir), f"Checkpoint directory not found: {ckpt_dir}"
    matches = sorted(
        os.path.join(ckpt_dir, name)
        for name in os.listdir(ckpt_dir)
        if pattern in name and "checkpoint" in name
    )
    assert len(matches) == 1, f"Expected exactly 1 `{pattern}` checkpoint in {ckpt_dir}, found {len(matches)}."
    return matches[0]


def _load_module_state_dict(path: str) -> Dict[str, torch.Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {(k[7:] if k.startswith("module.") else k): v for k, v in raw.items()}


def parse_inference_dtype(inference_dtype: str = "bfloat16") -> Tuple[str, torch.dtype]:
    """Parse inference precision mode string into `(canonical_mode, torch.dtype)` without side effects."""
    raw = str(inference_dtype).strip().lower()
    if raw in ("bfloat16", "bf16"):
        return "bfloat16", torch.bfloat16
    if raw in ("float32", "fp32"):
        return "float32", torch.float32
    if raw == "tf32":
        return "tf32", torch.float32
    if raw in ("float16", "fp16"):
        return "float16", torch.float16
    raise ValueError(f"Unsupported inference_dtype: {raw!r} (expected bfloat16, float32, tf32, or float16)")


def get_inference_backend_state() -> Dict[str, Any]:
    """Return a snapshot of active PyTorch CUDA/cuDNN precision and determinism flags."""
    cuda_matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn.version(),
        "matmul_allow_tf32": bool(cuda_matmul.allow_tf32),
        "cudnn_allow_tf32": bool(cudnn.allow_tf32),
        "cudnn_deterministic": bool(cudnn.deterministic),
        "cudnn_benchmark": bool(cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "bf16_reduced_precision_reduction": bool(getattr(cuda_matmul, "allow_bf16_reduced_precision_reduction", True)),
        "fp16_reduced_precision_reduction": bool(getattr(cuda_matmul, "allow_fp16_reduced_precision_reduction", True)),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def configure_inference_backend(
    inference_dtype: str = "bfloat16",
    deterministic: bool = False,
) -> Tuple[str, torch.dtype, Dict[str, Any]]:
    """Explicitly configure all CUDA/cuDNN precision & determinism flags for the requested mode."""
    mode, dtype = parse_inference_dtype(inference_dtype)
    allow_tf32 = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True)
    else:
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.use_deterministic_algorithms(False)

    return mode, dtype, get_inference_backend_state()


def resolve_inference_dtype(inference_dtype: str = "bfloat16", deterministic: bool = False) -> torch.dtype:
    """Resolve model inference dtype from string (`bfloat16`, `float32`, `tf32`, `float16`) and configure backend."""
    _, dtype, _ = configure_inference_backend(inference_dtype, deterministic=deterministic)
    return dtype


def resolve_traj_rotation_repr(checkpoint_dir: Union[str, Path], requested: str = "auto") -> str:
    """Resolve trajectory rotation representation (`euler` or `axis_angle`), auto-reading `oasis_meta.json` when requested='auto'."""
    key = str(requested).strip().lower()
    if key in ("euler", "axis_angle"):
        return key
    if key != "auto":
        raise ValueError(
            f"Invalid traj_rotation_repr='{requested}'. Expected 'auto', 'euler', or 'axis_angle'."
        )
    meta_path = os.path.join(str(checkpoint_dir), "oasis_meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        meta_repr = str(meta.get("traj_rotation_repr", "")).strip().lower()
        if meta_repr in ("euler", "axis_angle"):
            return meta_repr
    return "euler"


class OASISPolicy:
    """Strictly read-only OASIS policy loader & inference wrapper."""

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        depth_ckpt_path: Union[str, Path] = "pretrained_models/DA3METRIC-LARGE",
        depth_encoder_name: str = "vitl",
        num_images_in_input: int = 2,
        use_proprio: bool = True,
        proprio_dim: int = PROPRIO_DIM,
        center_crop: bool = True,
        unnorm_key: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        inference_dtype: str = "bfloat16",
        deterministic: bool = False,
    ) -> None:
        self.checkpoint_dir = str(checkpoint_dir)
        self.num_images_in_input = num_images_in_input
        self.use_proprio = use_proprio
        self.center_crop = center_crop
        self.inference_dtype = inference_dtype
        self.deterministic = deterministic
        self.inference_mode, self.dtype, self.backend_state = configure_inference_backend(
            inference_dtype, deterministic=deterministic
        )
        self.device = torch.device(device) if device is not None else (
            torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
        )

        register_oasis_auto_classes()

        # 1. Load VLM backbone read-only from installed `oasis` / `prismatic` package
        self.vlm: OASISVLMForActionPrediction = AutoModelForVision2Seq.from_pretrained(
            self.checkpoint_dir,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=False,
            trust_remote_code=False,
        )
        self.vlm.vision_backbone.set_num_images_in_input(self.num_images_in_input)
        self.vlm.eval().to(device=self.device, dtype=self.dtype)

        stats_path = os.path.join(self.checkpoint_dir, "dataset_statistics.json")
        if os.path.isfile(stats_path):
            with open(stats_path, "r") as f:
                self.vlm.norm_stats = json.load(f)

        self.processor = AutoProcessor.from_pretrained(self.checkpoint_dir, trust_remote_code=False)
        self.unnorm_key = self._resolve_unnorm_key(unnorm_key)

        llm_dim = self.vlm.llm_dim

        # 2. Load ProprioProjector
        self.proprio_projector: Optional[ProprioProjector] = None
        if self.use_proprio:
            self.proprio_projector = ProprioProjector(llm_dim=llm_dim, proprio_dim=proprio_dim)
            prop_path = _find_single_checkpoint(self.checkpoint_dir, "proprio_projector")
            self.proprio_projector.load_state_dict(_load_module_state_dict(prop_path))
            self.proprio_projector.to(device=self.device, dtype=self.dtype).eval()

        # 3. Load SE(3) Trajectory Predictor (Stage 2)
        traj_path = _find_single_checkpoint(self.checkpoint_dir, "traj_predict_head")
        traj_sd = _load_module_state_dict(traj_path)

        oasis_meta: Dict[str, Any] = {}
        meta_path = os.path.join(self.checkpoint_dir, "oasis_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r") as f:
                oasis_meta = json.load(f)

        inferred_instr_heads = (
            int(traj_sd["instr_pooler.queries"].shape[0])
            if "instr_pooler.queries" in traj_sd
            else int(oasis_meta.get("num_instr_heads", 2))
        )
        self.align_vlm_text_mask = bool(oasis_meta.get("align_vlm_text_mask", False))
        self.traj_rotation_repr = resolve_traj_rotation_repr(self.checkpoint_dir, "auto")

        self.traj_predictor = SE3TrajectoryPredictor(
            input_dim=llm_dim,
            hidden_dim=llm_dim,
            action_dim=ACTION_DIM,
            num_task_tokens=self.vlm.vision_backbone.get_num_patches() * self.num_images_in_input,
            depth_encoder_name=depth_encoder_name,
            depth_ckpt_path=str(depth_ckpt_path),
            num_instr_heads=inferred_instr_heads,
            instr_pooler_scale=bool(oasis_meta.get("instr_pooler_scale", False)),
            instr_prefix_tokens=int(oasis_meta.get("instr_prefix_tokens", 0)),
            num_blocks=4,
        )
        missing, unexpected = self.traj_predictor.load_state_dict(traj_sd, strict=False)
        assert not unexpected, f"Unexpected keys in SE3TrajectoryPredictor checkpoint: {unexpected[:5]}"
        non_depth_missing = [k for k in missing if not k.startswith("depth_encoder.")]
        assert not non_depth_missing, f"Missing keys in SE3TrajectoryPredictor checkpoint: {non_depth_missing[:5]}"
        self.traj_predictor.to(device=self.device, dtype=self.dtype).eval()

        # 4. Load Action Decoder (Stage 3)
        act_path = _find_single_checkpoint(self.checkpoint_dir, "action_head")
        act_sd = _load_module_state_dict(act_path)
        self.action_decoder = ActionDecoder(
            input_dim=llm_dim,
            hidden_dim=llm_dim,
            action_dim=ACTION_DIM,
            num_blocks=2,
            learnable_action_query_noise="action_perturbations" in act_sd,
        )
        self.action_decoder.load_state_dict(act_sd, strict=True)
        self.action_decoder.to(device=self.device, dtype=self.dtype).eval()

    def _resolve_unnorm_key(self, unnorm_key: Optional[str]) -> str:
        stats = self.vlm.norm_stats
        if unnorm_key:
            for candidate in (
                unnorm_key,
                f"{unnorm_key}_w_traj",
                f"{unnorm_key}_no_noops",
                f"{unnorm_key}_w_traj_no_noops",
            ):
                if candidate in stats:
                    return candidate
            assert unnorm_key in stats, f"unnorm_key `{unnorm_key}` not found in {list(stats.keys())}."
        assert len(stats) == 1, f"Multiple norm_stats keys ({list(stats.keys())}); pass `unnorm_key` explicitly."
        return next(iter(stats.keys()))

    @property
    def norm_stats(self) -> Dict[str, Any]:
        return self.vlm.norm_stats

    @torch.inference_mode()
    def predict(
        self,
        obs: Dict[str, Any],
        instruction: str,
        num_steps: int = NUM_ACTIONS_CHUNK,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Predict an executable action chunk and camera-frame SE(3) trajectory from an observation dict.

        Args:
            obs: Dict with `full_image` (uint8 HxWx3), optional `wrist_image` (uint8 HxWx3),
                 and optional `state` (float32 proprio vector).
            instruction: Natural language manipulation instruction.
            num_steps: Number of open-loop steps to return (default: NUM_ACTIONS_CHUNK = 8).

        Returns:
            Tuple `(actions_list, trajs_list)`, each a list of `num_steps` arrays of shape `(ACTION_DIM,)`.
        """
        raw_images = [obs["full_image"]]
        if self.num_images_in_input > 1:
            raw_images.extend(obs[k] for k in obs.keys() if "wrist" in k and obs[k] is not None)
        if len(raw_images) != self.num_images_in_input:
            raise ValueError(
                f"OASISPolicy configured with num_images_in_input={self.num_images_in_input}, "
                f"but received {len(raw_images)} image(s) (keys={list(obs.keys())}). "
                "Provide matching wrist image(s) or initialize with --num_images_in_input 1."
            )

        pil_images = prepare_images_for_policy(raw_images, center_crop=self.center_crop)
        primary_pil = pil_images[0]
        extra_pils = pil_images[1:]

        prompt = build_qwen_prompt(instruction)
        inputs = self.processor(prompt, primary_pil).to(self.device, dtype=self.dtype)

        if extra_pils:
            extra_pixels = [
                self.processor(prompt, img).to(self.device, dtype=self.dtype)["pixel_values"]
                for img in extra_pils
            ]
            inputs["pixel_values"] = torch.cat([inputs["pixel_values"]] + extra_pixels, dim=1)

        proprio = None
        if self.use_proprio:
            if obs.get("state") is not None:
                proprio_stats = self.vlm.norm_stats[self.unnorm_key]["proprio"]
                proprio = normalize_proprio(np.asarray(obs["state"], dtype=np.float32), proprio_stats)
            elif not getattr(self, "_warned_missing_proprio", False):
                self._warned_missing_proprio = True
                warnings.warn(
                    "OASISPolicy initialized with use_proprio=True, but observation is missing 'state'; "
                    "running ActionDecoder without proprioception.",
                    RuntimeWarning,
                )

        actions, trajs = self.vlm.predict_action(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image=primary_pil,
            traj_predictor=self.traj_predictor,
            action_decoder=self.action_decoder,
            proprio=proprio,
            proprio_projector=self.proprio_projector,
            unnorm_key=self.unnorm_key,
            align_vlm_text_mask=self.align_vlm_text_mask,
        )

        horizon = min(len(actions), num_steps)
        return [actions[i] for i in range(horizon)], [trajs[i] for i in range(horizon)]

    @torch.inference_mode()
    def predict_batch(
        self,
        prompt_input_ids: List[torch.LongTensor],
        pixel_values: torch.Tensor,
        rgb_images: torch.Tensor,
        proprio: Optional[Union[np.ndarray, torch.Tensor]] = None,
        pad_token_id: Optional[int] = None,
        fixed_max_prompt_len: Optional[int] = None,
        compiled_language_model: Optional[torch.nn.Module] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched OASIS inference over pre-processed GPU tensors."""
        return self.vlm.predict_action_batch(
            prompt_input_ids=prompt_input_ids,
            pixel_values=pixel_values,
            rgb_images=rgb_images,
            traj_predictor=self.traj_predictor,
            action_decoder=self.action_decoder,
            proprio=proprio,
            proprio_projector=self.proprio_projector,
            unnorm_key=self.unnorm_key,
            pad_token_id=pad_token_id,
            fixed_max_prompt_len=fixed_max_prompt_len,
            compiled_language_model=compiled_language_model,
            align_vlm_text_mask=self.align_vlm_text_mask,
        )
