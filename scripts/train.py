"""
train.py

End-to-end DDP + LoRA training script for OASIS (NeurIPS 2026).

Architecture (Paper Section 4):
  1. 3D-aware Feature Encoder: LoRA-tuned Prismatic Qwen2.5-0.5B VLM (with 64 action queries)
     + frozen Depth Anything 3 (DA3METRIC-LARGE) metric-depth encoder.
  2. SE(3) Trajectory Predictor: 4-block Transformer supervising camera-frame SE(3) trajectories (L_traj).
  3. Action Decoder: 2-block Transformer decoding 8-step 6-DoF relative actions + gripper (L_act).

Total objective (Eq. 13):
    L_total = lambda * L_traj + L_act   (default lambda = 0.1)
"""

import contextlib
import functools
import inspect
import json
import math
import os
import queue
import sys
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Type, Union

import draccus
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.data.preprocessing import compute_qwen_text_prefix_tokens
from oasis.models.action_decoder import ActionDecoder
from oasis.models.oasis_vlm import (
    load_base_prismatic_vlm_into_oasis,
    register_oasis_auto_classes,
)
from oasis.models.pipeline import predict_trajectory_and_action
from oasis.models.se3_trajectory_predictor import SE3TrajectoryPredictor
from oasis.training_checkpoint import read_training_checkpoint, restore_training_checkpoint, save_training_checkpoint
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.models.projectors import ProprioProjector
from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    NUM_ACTIONS_CHUNK,
    PROPRIO_DIM,
)
from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

os.environ["TOKENIZERS_PARALLELISM"] = "false"


DEFAULT_MAX_STEPS_BY_DATASET = {
    "libero_spatial": 50_000,
    "libero_object": 50_000,
    "libero_goal": 50_000,
    "libero_10": 100_000,
    "calvin": 100_000,
}
MAX_TRAINING_STEPS = 100_000


@dataclass
class TrainConfig:
    # fmt: off
    # Pretrained backbones
    config_dir: str = "pretrained_models/configs"
    vlm_path: str = "pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"
    depth_encoder_name: str = "vitl"
    depth_ckpt_path: str = "pretrained_models/DA3METRIC-LARGE"
    freeze_depth_backbone: bool = True
    freeze_depth_head: bool = True
    hf_token: Optional[str] = None

    # Dataset & output
    data_root_dir: Path = Path("datasets/rlds")
    dataset_name: str = "libero_spatial_w_traj"
    run_root_dir: Path = Path("runs")
    shuffle_buffer_size: int = 100_000
    image_aug: bool = True
    num_images_in_input: int = 2
    use_proprio: bool = True

    # OASIS architecture & loss
    traj_lambda: float = 0.1
    traj_rotation_repr: str = "axis_angle"               # "axis_angle" (default) or "euler"
    use_action_query_noise: bool = False
    traj_num_blocks: int = 4
    action_num_blocks: int = 2
    num_instr_heads: int = 4
    instr_pooler_scale: bool = True
    instr_pooler_strip_prefix: bool = True

    # Optimization (cosine schedule + 1k warmup + lr_end=1e-5; only max_steps distinguishes 50k vs 100k)
    batch_size: int = 16
    grad_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    adam_beta2: float = 0.999
    weight_decay: float = 0.01
    lr_schedule: str = "cosine"                          # "cosine" or "constant"
    lr_warmup_steps: int = 1_000
    lr_total_steps: Optional[int] = None                 # Defaults to max_steps
    lr_end: float = 1e-5
    max_grad_norm: float = 1.0                           # Max L2 grad norm (clipped separately on shared DDP & local heads; 0 disables)
    max_steps: Optional[int] = None                      # Defaults: 50k (spatial/object/goal), 100k (libero_10/calvin)

    # LoRA
    lora_rank: int = 64
    lora_dropout: float = 0.0
    merge_lora_during_training: bool = False

    # Checkpointing & validation
    save_freq: int = 10_000
    save_latest_checkpoint_only: bool = False
    resume_dir: Optional[str] = None
    resume_step: Optional[int] = None
    use_val_set: bool = False
    val_freq: int = 10_000
    val_time_limit: int = 180

    # Logging
    use_swanlab: bool = False
    swanlab_entity: str = "local"
    swanlab_project: str = "oasis"
    swanlab_mode: str = "local"                          # "local", "cloud", or "disabled"
    swanlab_log_freq: int = 10
    run_id_note: Optional[str] = None
    run_id_override: Optional[str] = None

    # Tier 1 performance optimizations (ON by default; mathematically equivalent to reference path)
    fast_pipeline: bool = True                           # Deferred GPU uint8 image norm, pin_memory, prefetch
    prefetch_batches: int = 2                            # Background CPU prefetch queue depth (0 disables thread)
    traj_read_threads: int = 4                           # TFDS trajectory read threads (used when fast_pipeline=True)
    traj_transform_threads: int = 4                      # TFDS trajectory transform threads (used when fast_pipeline=True)

    # Tier 2 opt-in kernel / compiler optimizations (independent CLI switches for controlled A/B validation)
    use_flash_attn: bool = False                         # Enable FlashAttention-2 on Qwen2 when flash_attn is installed
    use_sdpa_heads: bool = False                         # Enable F.scaled_dot_product_attention in trajectory/action heads
    cudnn_benchmark: bool = False                        # Override DA3's import-time cudnn.benchmark=False
    allow_tf32: bool = False                             # Enable Ampere+ TF32 matmul & cuDNN paths
    fused_adamw: bool = False                            # Use CUDA fused AdamW (grouped by dtype for Torch 2.2 safety)
    exclude_unused_lora: bool = False                    # Exclude lm_head/unused ViT tail from LoRA & enable static_graph
    compile_depth: bool = False                          # torch.compile frozen DA3 depth_encoder (mode="default")
    grad_checkpointing: str = "none"                     # "none", "vision", or "full" (use_reentrant=False)
    # fmt: on

    def __post_init__(self) -> None:
        if self.traj_rotation_repr not in ("axis_angle", "euler"):
            raise ValueError(
                f"traj_rotation_repr must be 'axis_angle' or 'euler', got {self.traj_rotation_repr!r}"
            )
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(f"lr_schedule must be 'cosine' or 'constant', got {self.lr_schedule!r}")
        base_dataset = self.dataset_name.removesuffix("_w_traj")
        if self.max_steps is None:
            self.max_steps = DEFAULT_MAX_STEPS_BY_DATASET.get(base_dataset, 50_000)
        if self.lr_total_steps is None:
            self.lr_total_steps = self.max_steps
        if not 1 <= self.max_steps <= MAX_TRAINING_STEPS:
            raise ValueError(f"max_steps must be between 1 and {MAX_TRAINING_STEPS}")
        if self.lr_warmup_steps < 0:
            raise ValueError("lr_warmup_steps must be non-negative")
        if self.save_freq < 1:
            raise ValueError("save_freq must be positive")
        if self.resume_step is not None and not self.resume_dir:
            raise ValueError("--resume_step requires --resume_dir")
        if self.resume_step is not None and self.resume_step < 0:
            raise ValueError("--resume_step must be non-negative")
        if self.grad_checkpointing not in ("none", "vision", "full"):
            raise ValueError(f"grad_checkpointing must be 'none', 'vision', or 'full', got {self.grad_checkpointing!r}")
        if self.prefetch_batches < 0:
            raise ValueError("prefetch_batches must be non-negative")
        if self.num_instr_heads < 1:
            raise ValueError("num_instr_heads must be positive")
        if self.max_grad_norm < 0.0:
            raise ValueError("max_grad_norm must be non-negative")


def _strip_ddp_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}


def _weight_only_component(directory: Path, name: str, step: int) -> Path | None:
    for suffix in (f"{step}_checkpoint.pt", "latest_checkpoint.pt", "checkpoint.pt"):
        path = directory / f"{name}--{suffix}"
        if path.is_file():
            return path
    return None


def _load_weight_only_adapter(vlm, directory: Path, step: int):
    from safetensors import safe_open

    queries = _weight_only_component(directory, "action_queries", step)
    if queries:
        weight = torch.load(queries, map_location="cpu", weights_only=True)["action_queries.weight"]
    else:
        key = "action_queries.weight"
        weights_path = directory / "model.safetensors"
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weights_path = directory / json.loads(index.read_text())["weight_map"][key]
        if not weights_path.is_file():
            raise FileNotFoundError(f"No saved action queries or merged weights for step {step} in {directory}")
        with safe_open(weights_path, framework="pt") as weights:
            weight = weights.get_tensor(key)
    vlm.action_queries.load_state_dict({"weight": weight})
    return PeftModel.from_pretrained(vlm, str(directory / "lora_adapter"), is_trainable=True)


def _build_run_id(cfg: TrainConfig) -> str:
    if cfg.run_id_override:
        return cfg.run_id_override
    run_id = (
        f"oasis+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
        f"+lora-r{cfg.lora_rank}"
    )
    if cfg.image_aug:
        run_id += "--image_aug"
    if cfg.run_id_note:
        run_id += f"--{cfg.run_id_note}"
    return run_id


class GPUImageNormalizer:
    """Vectorized GPU equivalent of `PrismaticImageProcessor.apply_transform` for pre-resized uint8 batches."""

    def __init__(self, tvf_normalize_params: List[dict], device: torch.device) -> None:
        self.means = [
            torch.tensor(p["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            for p in tvf_normalize_params
        ]
        self.stds = [
            torch.tensor(p["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            for p in tvf_normalize_params
        ]

    def _normalize_view(self, img_f32: torch.Tensor) -> torch.Tensor:
        parts = [(img_f32 - mean) / std for mean, std in zip(self.means, self.stds)]
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    @torch.no_grad()
    def prepare(
        self,
        batch: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_primary = batch.get("raw_primary_uint8")
        if raw_primary is None:
            pixel_values = batch["pixel_values"].to(device=device, dtype=dtype, non_blocking=True)
            images = batch["images"].to(device=device, dtype=dtype, non_blocking=True)
            return pixel_values, images

        primary_u8 = raw_primary.to(device=device, non_blocking=True)
        primary_f32 = primary_u8.permute(0, 3, 1, 2).to(dtype=torch.float32).div(255.0)
        pixel_parts = [self._normalize_view(primary_f32)]

        raw_wrist = batch.get("raw_wrist_uint8")
        if raw_wrist is not None:
            wrist_u8 = raw_wrist.to(device=device, non_blocking=True)  # [B, N_w, H, W, 3]
            bsz, n_wrist, h, w, c = wrist_u8.shape
            wrist_f32 = wrist_u8.reshape(bsz * n_wrist, h, w, c).permute(0, 3, 1, 2).to(dtype=torch.float32).div(255.0)
            wrist_norm = self._normalize_view(wrist_f32)
            pixel_parts.append(wrist_norm.reshape(bsz, n_wrist * wrist_norm.shape[1], h, w))

        pixel_values = torch.cat(pixel_parts, dim=1) if len(pixel_parts) > 1 else pixel_parts[0]
        return pixel_values.to(dtype=dtype), primary_f32.to(dtype=dtype)


class _BackgroundBatchPrefetcher:
    """Single-thread background prefetcher overlapping CPU collation/pinning with GPU compute without forking TF."""

    _SENTINEL = object()

    def __init__(self, iterable, maxsize: int = 2) -> None:
        self._iterable = iterable
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, maxsize))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _worker(self) -> None:
        try:
            for item in self._iterable:
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if self._stop.is_set():
                    break
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._queue.put(exc, timeout=0.2)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    self._queue.put(self._SENTINEL, timeout=0.2)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def __iter__(self) -> Iterator:
        self._thread = threading.Thread(target=self._worker, daemon=True, name="oasis-batch-prefetcher")
        self._thread.start()
        try:
            while True:
                item = self._queue.get()
                if item is self._SENTINEL:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _get_active_lora_target_modules(vlm: nn.Module) -> List[str]:
    """Return exact active nn.Linear module names for PEFT 0.11.1+ excluding unused lm_head and ViT tail blocks."""
    excluded_prefixes = ["language_model.lm_head"]
    vb = getattr(vlm, "vision_backbone", None)
    if vb is not None:
        for attr in ("featurizer", "fused_featurizer"):
            vit = getattr(vb, attr, None)
            if vit is None:
                continue
            if hasattr(vit, "blocks") and len(vit.blocks) > 0:
                excluded_prefixes.append(f"vision_backbone.{attr}.blocks.{len(vit.blocks) - 1}")
            if getattr(vit, "attn_pool", None) is not None:
                excluded_prefixes.append(f"vision_backbone.{attr}.attn_pool")

    targets: List[str] = []
    for name, mod in vlm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(name == pref or name.startswith(pref + ".") for pref in excluded_prefixes):
            continue
        targets.append(name)
    return targets


def _enable_vision_grad_checkpointing(vision_backbone: nn.Module) -> None:
    """Wrap timm ViT block forwards with use_reentrant=False checkpointing (Torch 2.2 + LoRA + DDP safe)."""

    def _wrap_block(blk: nn.Module) -> None:
        orig_forward = blk.forward

        @functools.wraps(orig_forward)
        def _ckpt_forward(x: torch.Tensor, *args, **kwargs):
            if blk.training and torch.is_grad_enabled():
                return ckpt_utils.checkpoint(orig_forward, x, *args, use_reentrant=False, **kwargs)
            return orig_forward(x, *args, **kwargs)

        blk.forward = _ckpt_forward

    for attr in ("featurizer", "fused_featurizer"):
        vit = getattr(vision_backbone, attr, None)
        if vit is not None and hasattr(vit, "blocks"):
            for blk in vit.blocks:
                _wrap_block(blk)


def _broadcast_module_state(module: nn.Module, src: int = 0) -> None:
    """Synchronize initial parameters and buffers from rank 0 without wrapping in DDP."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return
    for tensor in module.parameters():
        dist.broadcast(tensor.data, src=src)
    for tensor in module.buffers():
        dist.broadcast(tensor.data, src=src)


def _build_adamw(
    trainable_params: List[nn.Parameter],
    lr: float,
    beta2: float,
    weight_decay: float,
    fused: bool = False,
) -> AdamW:
    """Construct AdamW with optional dtype-grouped CUDA fused kernels (compatible with PyTorch 2.2 and 2.9)."""
    kwargs = {"lr": lr, "betas": (0.9, beta2), "weight_decay": weight_decay}
    if not fused:
        return AdamW(trainable_params, **kwargs)

    supports_fused = "fused" in inspect.signature(AdamW.__init__).parameters
    all_cuda = bool(trainable_params) and all(p.is_cuda for p in trainable_params)
    if supports_fused and all_cuda:
        by_dtype: Dict[torch.dtype, List[nn.Parameter]] = {}
        for p in trainable_params:
            by_dtype.setdefault(p.dtype, []).append(p)
        param_groups = [{"params": params} for params in by_dtype.values()]
        return AdamW(param_groups, fused=True, **kwargs)

    warnings.warn("fused_adamw requested but unavailable (requires CUDA parameters); falling back to standard AdamW.")
    return AdamW(trainable_params, **kwargs)


_FP32_MASTER_PARAM_KEYWORDS = (
    "instr_pooler.",
    "traj_queries",
    "action_queries",
    "action_perturbations",
)


def _use_fp32_master_weight(param_name: str, param: nn.Parameter) -> bool:
    """Keep small pooler/query embeddings in FP32 master precision to prevent BF16 ULP freeze."""
    if not param.requires_grad:
        return False
    return any(
        param_name == kw or param_name.endswith(f".{kw}") or kw in param_name
        for kw in _FP32_MASTER_PARAM_KEYWORDS
    )


def _move_module_with_fp32_master_weights(module: nn.Module, device_id: Union[int, torch.device]) -> nn.Module:
    """Move `module` to `device_id`, keeping pooler/query params in FP32 and Linear/backbone weights in BF16."""
    module = module.to(device=device_id)
    for name, param in module.named_parameters():
        if not param.is_floating_point():
            continue
        target_dtype = torch.float32 if _use_fp32_master_weight(name, param) else torch.bfloat16
        if param.dtype != target_dtype:
            param.data = param.data.to(dtype=target_dtype)
    for buf_name, buf in module.named_buffers():
        if buf.is_floating_point() and buf_name.startswith("depth_encoder.") and buf.dtype != torch.bfloat16:
            buf.data = buf.data.to(dtype=torch.bfloat16)
    return module


@torch.no_grad()
def _clip_grad_norm(parameters: List[nn.Parameter], max_norm: float) -> Optional[torch.Tensor]:
    """Compute global L2 norm in FP32 across mixed-dtype gradients and clip in-place without BF16 overflow."""
    if max_norm <= 0.0:
        return None
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return None
    norms = [torch.linalg.vector_norm(g.detach(), ord=2, dtype=torch.float32) for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(norms), ord=2, dtype=torch.float32)
    clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(clip_coef.to(dtype=g.dtype))
    return total_norm


def _state_dict_to_bf16_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: (v.detach().to(dtype=torch.bfloat16, device="cpu") if v.is_floating_point() else v.detach().cpu())
        for k, v in state_dict.items()
    }


def _init_head_module(
    cls: Type[nn.Module],
    name: str,
    kwargs: dict,
    device_id: int,
    resume_dir: Optional[str],
    resume_step: Optional[int],
) -> nn.Module:
    module = cls(**kwargs)
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"[OASIS] trainable params in {name}: {trainable:,}")

    if resume_dir is not None and resume_step is not None:
        ckpt_path = _weight_only_component(Path(resume_dir), name, resume_step)
        if ckpt_path is None:
            raise FileNotFoundError(f"No {name} weights for step {resume_step} in {resume_dir}")
        state = _strip_ddp_prefix(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        if name == "action_head" and module.action_perturbations is None:
            state.pop("action_perturbations", None)
        missing, unexpected = module.load_state_dict(state, strict=False)
        assert not unexpected, f"Unexpected keys in {ckpt_path}: {unexpected[:5]}"
        if name == "action_head" and "action_perturbations" in missing:
            print("[OASIS] Initializing learned query noise for a checkpoint saved without it.")
            missing = [k for k in missing if k != "action_perturbations"]
        non_depth_missing = [k for k in missing if not k.startswith("depth_encoder.")]
        assert not non_depth_missing, f"Missing keys in {ckpt_path}: {non_depth_missing[:5]}"
        print(f"[OASIS] Resumed {name} from {ckpt_path}")

    return _move_module_with_fp32_master_weights(module, device_id)


def _init_ddp_head(
    cls: Type[nn.Module],
    name: str,
    kwargs: dict,
    device_id: int,
    resume_dir: Optional[str],
    resume_step: Optional[int],
    find_unused_parameters: bool = False,
) -> DDP:
    module = _init_head_module(cls, name, kwargs, device_id, resume_dir, resume_step)
    return DDP(module, device_ids=[device_id], find_unused_parameters=find_unused_parameters, gradient_as_bucket_view=True)


def _init_local_head(
    cls: Type[nn.Module],
    name: str,
    kwargs: dict,
    device_id: int,
    resume_dir: Optional[str],
    resume_step: Optional[int],
) -> nn.Module:
    module = _init_head_module(cls, name, kwargs, device_id, resume_dir, resume_step)
    _broadcast_module_state(module, src=0)
    return module


def _compute_lr(completed_steps: int, peak_lr: float, cfg: TrainConfig) -> float:
    """Learning rate for the next optimizer update (the first update has index zero)."""
    warmup = cfg.lr_warmup_steps
    if completed_steps < warmup:
        return peak_lr * completed_steps / warmup
    if cfg.lr_schedule == "cosine":
        decay_steps = max(1, cfg.lr_total_steps - warmup)
        progress = min(1.0, (completed_steps - warmup) / decay_steps)
        return cfg.lr_end + 0.5 * (peak_lr - cfg.lr_end) * (1.0 + math.cos(math.pi * progress))
    return peak_lr


def run_oasis_step(
    vlm: nn.Module,
    traj_predictor: nn.Module,
    action_decoder: nn.Module,
    proprio_projector: Optional[nn.Module],
    batch: Dict[str, torch.Tensor],
    device_id: int,
    num_patches: int,
    traj_lambda: float,
    image_normalizer: Optional[GPUImageNormalizer] = None,
    compute_metrics: bool = True,
    return_tensor_metrics: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one forward pass through VLM -> SE3TrajectoryPredictor -> ActionDecoder and compute L_total."""
    device = torch.device(f"cuda:{device_id}") if isinstance(device_id, int) else torch.device(device_id)
    gt_trajs = batch["camera_ee_pose"].to(device, dtype=torch.float32, non_blocking=True)
    gt_actions = batch["actions"].to(device, dtype=torch.float32, non_blocking=True)
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    action_indices = batch.get("action_indices")
    if action_indices is not None:
        action_indices = action_indices.to(device, non_blocking=True)
        labels = None
    else:
        labels = batch["labels"].to(device, non_blocking=True)

    if image_normalizer is not None:
        pixel_values, rgb_images = image_normalizer.prepare(batch, device=device, dtype=torch.bfloat16)
    else:
        pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
        rgb_images = batch["images"].to(device, dtype=torch.bfloat16, non_blocking=True)

    proprio = (
        batch["proprio"].to(device, dtype=torch.bfloat16, non_blocking=True)
        if proprio_projector is not None
        else None
    )

    autocast_ctx = (
        torch.autocast(device.type, dtype=torch.bfloat16)
        if device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        vlm_out = vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            output_hidden_states=False,
            use_cache=False,
            action_indices=action_indices,
            return_logits=False,
        )

    t_text = input_ids.shape[1] - 1
    if action_indices is not None:
        action_token_mask = None
        action_indices_text = action_indices - 1
    else:
        gt_token_ids = labels[:, 1:]
        action_token_mask = get_current_action_mask(gt_token_ids) | get_next_actions_mask(gt_token_ids)
        action_indices_text = None

    oasis_out = predict_trajectory_and_action(
        last_hidden_state=vlm_out.hidden_states[-1],
        num_patches=num_patches,
        text_attention_mask=attention_mask[:, 1 : 1 + t_text],
        action_token_mask=action_token_mask,
        images=rgb_images,
        traj_predictor=traj_predictor,
        action_decoder=action_decoder,
        proprio=proprio,
        proprio_projector=proprio_projector,
        action_indices=action_indices_text,
    )

    pred_trajs_f32 = oasis_out.predicted_trajs.float()
    pred_actions_f32 = oasis_out.predicted_actions.float()

    l1 = nn.L1Loss()
    traj_loss = l1(pred_trajs_f32, gt_trajs)
    action_loss = l1(pred_actions_f32, gt_actions)
    total_loss = traj_lambda * traj_loss + action_loss

    if not compute_metrics:
        return total_loss, {}

    with torch.no_grad():
        curr_l1 = l1(pred_actions_f32[:, 0], gt_actions[:, 0])
        next_l1 = l1(pred_actions_f32[:, 1:], gt_actions[:, 1:])

    if return_tensor_metrics:
        metrics = {
            "loss": total_loss.detach(),
            "traj_loss": traj_loss.detach(),
            "action_loss": action_loss.detach(),
            "curr_action_l1": curr_l1.detach(),
            "next_actions_l1": next_l1.detach(),
        }
        return total_loss, metrics

    metrics = {
        "loss": total_loss.item(),
        "traj_loss": traj_loss.item(),
        "action_loss": action_loss.item(),
        "curr_action_l1": curr_l1.item(),
        "next_actions_l1": next_l1.item(),
    }
    return total_loss, metrics


def save_checkpoint(
    cfg: TrainConfig,
    run_dir: Path,
    step: int,
    vlm: DDP,
    processor: AutoProcessor,
    proprio_projector: Optional[DDP],
    traj_predictor: nn.Module,
    action_decoder: nn.Module,
    dataset_statistics: dict,
    distributed_state: PartialState,
    base_state_dict: Optional[Dict[str, torch.Tensor]],
    optimizer: AdamW,
    shared: nn.Module,
    local: nn.Module,
) -> None:
    ckpt_dir = run_dir if cfg.save_latest_checkpoint_only else Path(f"{run_dir}--{step}_chkpt")
    suffix = "latest_checkpoint.pt" if cfg.save_latest_checkpoint_only else f"{step}_checkpoint.pt"
    adapter_dir = ckpt_dir / "lora_adapter"

    if distributed_state.is_main_process:
        (ckpt_dir / "training_state").mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        save_dataset_statistics(dataset_statistics, ckpt_dir)
        processor.save_pretrained(ckpt_dir)
        vlm.module.save_pretrained(adapter_dir)

        if proprio_projector is not None:
            torch.save(
                _state_dict_to_bf16_cpu(proprio_projector.state_dict()),
                ckpt_dir / f"proprio_projector--{suffix}",
            )

        torch.save(_state_dict_to_bf16_cpu(action_decoder.state_dict()), ckpt_dir / f"action_head--{suffix}")

        traj_sd = traj_predictor.state_dict()
        if cfg.freeze_depth_backbone and cfg.freeze_depth_head:
            traj_sd = {k: v for k, v in traj_sd.items() if "depth_encoder." not in k}
        torch.save(_state_dict_to_bf16_cpu(traj_sd), ckpt_dir / f"traj_predict_head--{suffix}")

        oasis_meta = {
            "num_instr_heads": int(cfg.num_instr_heads),
            "instr_pooler_scale": bool(cfg.instr_pooler_scale),
            "instr_prefix_tokens": int(getattr(traj_predictor, "instr_prefix_tokens", 0)),
            "align_vlm_text_mask": True,
            "traj_rotation_repr": str(cfg.traj_rotation_repr),
        }
        (ckpt_dir / "oasis_meta.json").write_text(json.dumps(oasis_meta, indent=2) + "\n")

        vlm_base = getattr(getattr(vlm.module, "base_model", vlm.module), "model", vlm.module)
        if hasattr(vlm_base, "action_queries"):
            aq_sd = {
                "action_queries.weight": vlm_base.action_queries.weight.detach().to(
                    dtype=torch.bfloat16, device="cpu"
                )
            }
            torch.save(aq_sd, ckpt_dir / f"action_queries--{suffix}")

    if cfg.merge_lora_during_training and distributed_state.is_main_process:
        from transformers import AutoConfig, AutoModelForVision2Seq

        assert base_state_dict is not None, "base_state_dict must be retained when merge_lora_during_training=True."
        config = AutoConfig.from_pretrained(str(Path(cfg.config_dir) / "config.json"))
        base_vlm = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16)
        merged_base_sd = dict(base_state_dict)
        vlm_base = getattr(getattr(vlm.module, "base_model", vlm.module), "model", vlm.module)
        merged_base_sd["action_queries.weight"] = vlm_base.action_queries.weight.detach().to(
            dtype=torch.bfloat16, device="cpu"
        )
        base_vlm.load_state_dict(merged_base_sd, strict=False)
        merged = PeftModel.from_pretrained(base_vlm, str(adapter_dir)).merge_and_unload().to(dtype=torch.bfloat16)
        merged.save_pretrained(ckpt_dir)
        print(f"[OASIS] Saved merged standalone model -> {ckpt_dir}")

    save_training_checkpoint(ckpt_dir, step, shared, local, optimizer)
    if distributed_state.is_main_process:
        print(f"[OASIS] Saved checkpoint at step {step} -> {ckpt_dir}")


@draccus.wrap()
def train(cfg: TrainConfig) -> None:
    assert cfg.lr_schedule in ("cosine", "constant"), f"Unsupported lr_schedule: {cfg.lr_schedule}"

    distributed_state = PartialState()
    device_id = distributed_state.local_process_index
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    if cfg.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume = read_training_checkpoint(Path(cfg.resume_dir), cfg.resume_step) if cfg.resume_dir else None
    weight_only_resume_dir = cfg.resume_dir if cfg.resume_dir and resume is None else None
    if weight_only_resume_dir and cfg.resume_step is None:
        raise ValueError("Supply --resume_step for a weight-only checkpoint.")
    start_step = resume[1] if resume else (cfg.resume_step or 0)
    if start_step >= cfg.max_steps:
        print(f"[OASIS] Checkpoint step {start_step} already reaches max_steps={cfg.max_steps}.")
        return

    run_id = _build_run_id(cfg)
    run_dir = cfg.run_root_dir / run_id
    if distributed_state.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[OASIS] Training on `{cfg.dataset_name}` | run_id={run_id}\n"
            f"        chunk={NUM_ACTIONS_CHUNK}, action_dim={ACTION_DIM}, proprio_dim={PROPRIO_DIM}, "
            f"norm={ACTION_PROPRIO_NORMALIZATION_TYPE}\n"
            f"        perf: fast_pipeline={cfg.fast_pipeline}, prefetch={cfg.prefetch_batches}, "
            f"flash_attn={cfg.use_flash_attn}, sdpa_heads={cfg.use_sdpa_heads}, "
            f"cudnn_benchmark={cfg.cudnn_benchmark}, tf32={cfg.allow_tf32}, "
            f"fused_adamw={cfg.fused_adamw}, exclude_unused_lora={cfg.exclude_unused_lora}, "
            f"compile_depth={cfg.compile_depth}, grad_ckpt={cfg.grad_checkpointing}"
        )
        if cfg.use_swanlab:
            import swanlab

            swanlab_kwargs = dict(
                workspace=cfg.swanlab_entity,
                project=cfg.swanlab_project,
                experiment_name=run_id,
                mode=cfg.swanlab_mode,
            )
            if os.environ.get("SWANLAB_LOG_DIR"):
                swanlab_kwargs["logdir"] = os.environ["SWANLAB_LOG_DIR"]
            try:
                swanlab.init(**swanlab_kwargs)
            except ImportError as exc:
                if cfg.swanlab_mode == "local" and "swanboard" in str(exc):
                    warnings.warn("swanboard not installed; falling back from SwanLab 'local' mode to 'offline' mode.")
                    swanlab_kwargs["mode"] = "offline"
                    swanlab.init(**swanlab_kwargs)
                else:
                    raise

    register_oasis_auto_classes()
    processor = AutoProcessor.from_pretrained(cfg.config_dir, trust_remote_code=False)

    attn_impl = None
    if cfg.use_flash_attn:
        from transformers.utils import is_flash_attn_2_available

        attn_impl = "sdpa"
        if is_flash_attn_2_available():
            try:
                from flash_attn import flash_attn_func

                _probe = torch.zeros((1, 2, 1, 16), device=device_id, dtype=torch.bfloat16)
                flash_attn_func(_probe, _probe, _probe, causal=True)
                del _probe
                attn_impl = "flash_attention_2"
            except Exception as exc:
                if distributed_state.is_main_process:
                    warnings.warn(
                        f"flash_attention_2 probe failed on current GPU ({exc}); falling back to PyTorch SDPA."
                    )
        if distributed_state.is_main_process:
            print(f"[OASIS] Using language_model attn_implementation={attn_impl}")

    # Load Prismatic Qwen2.5-0.5B VLM into OASISVLMForActionPrediction (strictly read-only)
    hf_token = cfg.hf_token or os.environ.get("HF_TOKEN")
    vlm, base_state_dict = load_base_prismatic_vlm_into_oasis(
        vlm_path=cfg.vlm_path,
        config_dir=cfg.config_dir,
        hf_token=hf_token,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    if not (cfg.merge_lora_during_training and distributed_state.is_main_process):
        base_state_dict = None

    vlm.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)
    vlm = vlm.to(device_id)

    target_modules = _get_active_lora_target_modules(vlm) if cfg.exclude_unused_lora else "all-linear"
    lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=2 * cfg.lora_rank,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    if weight_only_resume_dir:
        if distributed_state.is_main_process:
            warnings.warn("Weight-only checkpoint: initializing fresh AdamW state and using rank-zero heads on all ranks.")
        vlm = _load_weight_only_adapter(vlm, Path(weight_only_resume_dir), start_step)
    else:
        vlm = get_peft_model(vlm, lora_cfg)
    for name, param in vlm.named_parameters():
        if "action_queries" in name:
            param.requires_grad = True
            target_dtype = torch.float32
        else:
            target_dtype = torch.bfloat16
        if param.is_floating_point() and param.dtype != target_dtype:
            param.data = param.data.to(dtype=target_dtype)
    if distributed_state.is_main_process:
        vlm.print_trainable_parameters()

    if cfg.grad_checkpointing in ("vision", "full"):
        vlm_inner = vlm.base_model.model
        _enable_vision_grad_checkpointing(vlm_inner.vision_backbone)
        if cfg.grad_checkpointing == "full":
            vlm_inner.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(vlm_inner.language_model, "enable_input_require_grads"):
                vlm_inner.language_model.enable_input_require_grads()

    vlm_ddp = DDP(
        vlm,
        device_ids=[device_id],
        find_unused_parameters=not cfg.exclude_unused_lora,
        gradient_as_bucket_view=True,
        static_graph=cfg.exclude_unused_lora,
    )
    num_patches = (
        vlm_ddp.module.vision_backbone.get_num_patches() * vlm_ddp.module.vision_backbone.get_num_images_in_input()
    )
    llm_dim = vlm_ddp.module.llm_dim

    proprio_ddp = None
    if cfg.use_proprio:
        proprio_ddp = _init_ddp_head(
            ProprioProjector,
            "proprio_projector",
            {"llm_dim": llm_dim, "proprio_dim": PROPRIO_DIM},
            device_id,
            weight_only_resume_dir,
            cfg.resume_step,
        )

    instr_prefix_tokens = (
        compute_qwen_text_prefix_tokens(processor.tokenizer) if cfg.instr_pooler_strip_prefix else 0
    )
    if distributed_state.is_main_process:
        print(
            f"[OASIS] InstructionPooler config: num_heads={cfg.num_instr_heads}, "
            f"scale={cfg.instr_pooler_scale}, strip_prefix_tokens={instr_prefix_tokens}"
        )

    # Trajectory and action heads start synced from rank 0 and learn from each rank's own samples.
    # Avoid wrapping them in unused DDP buckets since forward/backward intentionally bypasses DDP sync.
    traj_predictor = _init_local_head(
        SE3TrajectoryPredictor,
        "traj_predict_head",
        {
            "input_dim": llm_dim,
            "hidden_dim": llm_dim,
            "action_dim": ACTION_DIM,
            "num_task_tokens": num_patches,
            "depth_encoder_name": cfg.depth_encoder_name,
            "depth_ckpt_path": cfg.depth_ckpt_path,
            "freeze_depth_backbone": cfg.freeze_depth_backbone,
            "freeze_depth_head": cfg.freeze_depth_head,
            "num_instr_heads": cfg.num_instr_heads,
            "instr_pooler_scale": cfg.instr_pooler_scale,
            "instr_prefix_tokens": instr_prefix_tokens,
            "num_blocks": cfg.traj_num_blocks,
            "use_sdpa": cfg.use_sdpa_heads,
        },
        device_id,
        weight_only_resume_dir,
        cfg.resume_step,
    )
    if cfg.compile_depth and cfg.freeze_depth_backbone and cfg.freeze_depth_head:
        traj_predictor.depth_encoder = torch.compile(traj_predictor.depth_encoder, mode="default")

    action_decoder = _init_local_head(
        ActionDecoder,
        "action_head",
        {
            "input_dim": llm_dim,
            "hidden_dim": llm_dim,
            "action_dim": ACTION_DIM,
            "num_blocks": cfg.action_num_blocks,
            "use_action_query_noise": cfg.use_action_query_noise,
            "learnable_action_query_noise": False,
            "use_sdpa": cfg.use_sdpa_heads,
            "freeze_internal_proprio_proj": cfg.exclude_unused_lora and cfg.use_proprio,
        },
        device_id,
        weight_only_resume_dir,
        cfg.resume_step,
    )

    shared_trainable_params = [p for p in vlm_ddp.parameters() if p.requires_grad]
    if proprio_ddp is not None:
        shared_trainable_params += [p for p in proprio_ddp.parameters() if p.requires_grad]
    local_trainable_params = [p for p in traj_predictor.parameters() if p.requires_grad]
    local_trainable_params += [p for p in action_decoder.parameters() if p.requires_grad]
    trainable_params = shared_trainable_params + local_trainable_params
    if distributed_state.is_main_process:
        fp32_cnt = sum(p.numel() for p in trainable_params if p.dtype == torch.float32)
        print(
            f"[OASIS] Total trainable params: {sum(p.numel() for p in trainable_params):,} "
            f"(FP32 pooler/queries: {fp32_cnt:,}, max_grad_norm={cfg.max_grad_norm})"
        )

    optimizer = _build_adamw(
        trainable_params,
        lr=cfg.learning_rate,
        beta2=cfg.adam_beta2,
        weight_decay=cfg.weight_decay,
        fused=cfg.fused_adamw,
    )

    # OpenVLA RLDS dataset & collator
    resize_resolution = tuple(vlm_ddp.module.config.image_sizes)
    use_gpu_image_norm = cfg.fast_pipeline and getattr(processor.image_processor, "image_resize_strategy", None) == "resize-naive"
    image_normalizer = (
        GPUImageNormalizer(processor.image_processor.tvf_normalize_params, device=torch.device(f"cuda:{device_id}"))
        if use_gpu_image_norm
        else None
    )

    action_tokenizer = ActionTokenizer(processor.tokenizer)
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=cfg.num_images_in_input > 1,
        use_proprio=cfg.use_proprio,
        use_qwen_prompt=True,
        defer_image_transform=use_gpu_image_norm,
        expected_image_size=resize_resolution if use_gpu_image_norm else None,
        include_wrist_raw_image=False,
    )

    rlds_perf_kwargs = {}
    if cfg.fast_pipeline:
        import tensorflow as tf

        rlds_perf_kwargs = {
            "traj_read_threads": cfg.traj_read_threads,
            "traj_transform_threads": cfg.traj_transform_threads,
            "prefetch_buffer_size": tf.data.AUTOTUNE,
        }

    train_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=resize_resolution,
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        **rlds_perf_kwargs,
    )
    if distributed_state.is_main_process:
        save_dataset_statistics(train_dataset.dataset_statistics, run_dir)

    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    # Keep DataLoader's iterator initialization independent of the model's saved RNG.
    dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        collate_fn=collator,
        num_workers=0,
        pin_memory=cfg.fast_pipeline,
        generator=torch.Generator(),
    )
    train_iter = (
        _BackgroundBatchPrefetcher(dataloader, maxsize=cfg.prefetch_batches)
        if (cfg.fast_pipeline and cfg.prefetch_batches > 0)
        else dataloader
    )

    val_dataloader = None
    if cfg.use_val_set:
        val_dataset = RLDSDataset(
            cfg.data_root_dir,
            cfg.dataset_name,
            batch_transform,
            resize_resolution=resize_resolution,
            shuffle_buffer_size=cfg.shuffle_buffer_size // 10,
            image_aug=cfg.image_aug,
            train=False,
            **rlds_perf_kwargs,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            collate_fn=collator,
            num_workers=0,
            pin_memory=cfg.fast_pipeline,
        )

    metric_keys = ("loss", "traj_loss", "action_loss", "curr_action_l1", "next_actions_l1")
    metric_buffers: Dict[str, deque] = {k: deque(maxlen=cfg.grad_accumulation_steps) for k in metric_keys}
    shared = nn.ModuleDict({"vlm": vlm_ddp.module})
    if proprio_ddp is not None:
        shared["proprio"] = proprio_ddp.module
    local = nn.ModuleDict({"trajectory": traj_predictor, "action": action_decoder})
    if resume:
        restore_training_checkpoint(resume[0], shared, local, optimizer)

    vlm_ddp.train()
    traj_predictor.train()
    action_decoder.train()
    if proprio_ddp is not None:
        proprio_ddp.train()
    optimizer.zero_grad()

    warmup_steps = min(10, max(1, (cfg.max_steps - start_step) // 5))
    steady_t0: Optional[float] = None
    steady_steps = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device_id)

    with tqdm.tqdm(total=cfg.max_steps, initial=start_step, leave=False, disable=not distributed_state.is_main_process) as pbar:
        for batch_idx, batch in enumerate(train_iter):
            is_sync_step = (batch_idx + 1) % cfg.grad_accumulation_steps == 0
            upcoming_global_step = start_step + (batch_idx // cfg.grad_accumulation_steps) + 1
            need_metrics = (
                distributed_state.is_main_process
                and cfg.use_swanlab
                and (upcoming_global_step % cfg.swanlab_log_freq == 0)
            )

            with contextlib.ExitStack() as sync_stack:
                if not is_sync_step:
                    sync_stack.enter_context(vlm_ddp.no_sync())
                    if proprio_ddp is not None:
                        sync_stack.enter_context(proprio_ddp.no_sync())

                # The two heads start in sync and learn from each rank's own samples.
                # VLM and proprio still go through DDP. Checkpoints use rank zero's heads.
                loss, metrics = run_oasis_step(
                    vlm=vlm_ddp,
                    traj_predictor=traj_predictor,
                    action_decoder=action_decoder,
                    proprio_projector=proprio_ddp,
                    batch=batch,
                    device_id=device_id,
                    num_patches=num_patches,
                    traj_lambda=cfg.traj_lambda,
                    image_normalizer=image_normalizer,
                    compute_metrics=need_metrics,
                    return_tensor_metrics=True,
                )
                (loss / cfg.grad_accumulation_steps).backward()

            if need_metrics:
                for key, val in metrics.items():
                    metric_buffers[key].append(val)

            if not is_sync_step:
                continue

            grad_step = (batch_idx + 1) // cfg.grad_accumulation_steps
            global_step = start_step + grad_step

            lr = _compute_lr(global_step - 1, cfg.learning_rate, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            shared_grad_norm = _clip_grad_norm(shared_trainable_params, cfg.max_grad_norm)
            local_grad_norm = _clip_grad_norm(local_trainable_params, cfg.max_grad_norm)

            optimizer.step()
            optimizer.zero_grad()
            pbar.update(1)
            if grad_step == warmup_steps:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device_id)
                steady_t0 = time.perf_counter()
                steady_steps = 0
            elif steady_t0 is not None:
                steady_steps += 1

            if distributed_state.is_main_process and cfg.use_swanlab and global_step % cfg.swanlab_log_freq == 0:
                avg_tensors = [
                    torch.stack(list(metric_buffers[k])).mean() for k in metric_keys if metric_buffers[k]
                ]
                active_keys = [k for k in metric_keys if metric_buffers[k]]
                avg_vals = torch.stack(avg_tensors).tolist() if avg_tensors else []
                log_payload = {f"OASIS Train/{k}": v for k, v in zip(active_keys, avg_vals)}
                log_payload["OASIS Train/lr"] = lr
                if shared_grad_norm is not None:
                    log_payload["OASIS Train/shared_grad_norm"] = float(shared_grad_norm.item())
                if local_grad_norm is not None:
                    log_payload["OASIS Train/local_grad_norm"] = float(local_grad_norm.item())
                swanlab.log(log_payload, step=global_step)

            if val_dataloader is not None and global_step > 0 and global_step % cfg.val_freq == 0:
                vlm_ddp.eval()
                traj_predictor.eval()
                action_decoder.eval()
                if proprio_ddp is not None:
                    proprio_ddp.eval()
                val_start = time.time()
                val_metrics = []
                with torch.no_grad():
                    for vbatch in val_dataloader:
                        _, m = run_oasis_step(
                            vlm=vlm_ddp.module,
                            traj_predictor=traj_predictor,
                            action_decoder=action_decoder,
                            proprio_projector=proprio_ddp.module if proprio_ddp is not None else None,
                            batch=vbatch,
                            device_id=device_id,
                            num_patches=num_patches,
                            traj_lambda=cfg.traj_lambda,
                            image_normalizer=image_normalizer,
                            compute_metrics=True,
                            return_tensor_metrics=False,
                        )
                        val_metrics.append(m)
                        if time.time() - val_start > cfg.val_time_limit:
                            break
                if distributed_state.is_main_process and cfg.use_swanlab and val_metrics:
                    avg_val = {
                        f"OASIS Val/{k}": sum(item[k] for item in val_metrics) / len(val_metrics)
                        for k in val_metrics[0]
                    }
                    swanlab.log(avg_val, step=global_step)
                vlm_ddp.train()
                traj_predictor.train()
                action_decoder.train()
                if proprio_ddp is not None:
                    proprio_ddp.train()

            if global_step % cfg.save_freq == 0 or global_step >= cfg.max_steps:
                save_checkpoint(
                    cfg=cfg, run_dir=run_dir, step=global_step, vlm=vlm_ddp, processor=processor,
                    proprio_projector=proprio_ddp, traj_predictor=traj_predictor, action_decoder=action_decoder,
                    dataset_statistics=train_dataset.dataset_statistics, distributed_state=distributed_state,
                    base_state_dict=base_state_dict, optimizer=optimizer, shared=shared, local=local,
                )

            if global_step >= cfg.max_steps:
                if distributed_state.is_main_process:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize(device_id)
                        peak_alloc = torch.cuda.max_memory_allocated(device_id) / (1024**3)
                        peak_res = torch.cuda.max_memory_reserved(device_id) / (1024**3)
                    else:
                        peak_alloc = peak_res = 0.0
                    speed_str = ""
                    if steady_t0 is not None and steady_steps > 0:
                        dt = time.perf_counter() - steady_t0
                        speed_str = f" | steady={dt / steady_steps:.3f} s/it ({steady_steps / dt:.2f} it/s, n={steady_steps})"
                    print(
                        f"[OASIS] Reached max_steps={cfg.max_steps}{speed_str}"
                        f" | peak_alloc={peak_alloc:.2f} GiB | peak_reserved={peak_res:.2f} GiB"
                        f" | last_loss={float(loss.detach().item()):.4f}"
                    )
                break


if __name__ == "__main__":
    train()
