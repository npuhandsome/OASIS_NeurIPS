"""
preprocessing.py

Image, prompt, proprioception, and action/trajectory (un)normalization utilities for OASIS,
aligned with OpenVLA's RLDS preprocessing pipeline.
"""

from typing import Any, Dict, List, Tuple, Union

import numpy as np
import tensorflow as tf
from PIL import Image

# Prevent TensorFlow (used only for CPU image resize/crop) from reserving GPU VRAM across parallel eval workers
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

from prismatic.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

OASIS_IMAGE_SIZE = 224


QWEN_PROMPT_PREFIX_NO_SPACE = (
    "<|im_start|>system\n"
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nWhat action should the robot take to"
)


def build_qwen_prompt(instruction: str) -> str:
    """Format a manipulation instruction into the Qwen2.5-0.5B chat template used during training."""
    return (
        f"{QWEN_PROMPT_PREFIX_NO_SPACE} {instruction.lower()}?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def compute_qwen_text_prefix_tokens(tokenizer: Any) -> int:
    """Return number of fixed boilerplate prefix tokens in `text_hidden_states` (excluding index-0 BOS)."""
    prefix_ids = tokenizer(QWEN_PROMPT_PREFIX_NO_SPACE, add_special_tokens=True).input_ids
    return max(0, len(prefix_ids) - 1)


def validate_rgb_array(image: Any) -> None:
    assert isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8, (
        "Expected RGB numpy array with shape (H, W, 3) and dtype uint8."
    )


def resize_image_for_policy(img: np.ndarray, resize_size: Union[int, Tuple[int, int]] = OASIS_IMAGE_SIZE) -> np.ndarray:
    """Resize RGB image via JPEG round-trip + Lanczos3 to match OpenVLA RLDS training preprocessing."""
    size = (resize_size, resize_size) if isinstance(resize_size, int) else resize_size
    encoded = tf.image.encode_jpeg(img)
    decoded = tf.io.decode_image(encoded, expand_animations=False, dtype=tf.uint8)
    resized = tf.image.resize(decoded, size, method="lanczos3", antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8).numpy()


def center_crop_image(image: Union[np.ndarray, Image.Image], crop_scale: float = 0.9) -> Image.Image:
    """Apply 90% area center crop and resize back to 224x224 (matches `image_aug=True` training)."""
    tensor = tf.convert_to_tensor(np.array(image))
    orig_dtype = tensor.dtype
    tensor = tf.image.convert_image_dtype(tensor, tf.float32)
    tensor = tf.expand_dims(tensor, axis=0)

    side = tf.clip_by_value(tf.sqrt(crop_scale), 0.0, 1.0)
    offset = (1.0 - side) / 2.0
    boxes = tf.reshape(tf.stack([offset, offset, offset + side, offset + side]), (1, 4))

    cropped = tf.image.crop_and_resize(tensor, boxes, [0], (OASIS_IMAGE_SIZE, OASIS_IMAGE_SIZE))[0]
    cropped = tf.image.convert_image_dtype(tf.clip_by_value(cropped, 0.0, 1.0), orig_dtype, saturate=True)
    return Image.fromarray(cropped.numpy()).convert("RGB")


def prepare_images_for_policy(images: List[np.ndarray], center_crop: bool = True) -> List[Image.Image]:
    """Validate, resize to 224x224, and optionally center-crop a list of RGB numpy arrays."""
    processed: List[Image.Image] = []
    for img in images:
        validate_rgb_array(img)
        if img.shape != (OASIS_IMAGE_SIZE, OASIS_IMAGE_SIZE, 3):
            img = resize_image_for_policy(img, OASIS_IMAGE_SIZE)
        pil_img = Image.fromarray(img).convert("RGB")
        if center_crop:
            pil_img = center_crop_image(pil_img)
        processed.append(pil_img)
    return processed


def normalize_proprio(proprio: np.ndarray, norm_stats: Dict[str, Any]) -> np.ndarray:
    """Normalize robot proprioceptive state to [-1, 1] using dataset statistics."""
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = np.asarray(norm_stats.get("mask", np.ones_like(norm_stats["min"], dtype=bool)), dtype=bool)
        high, low = np.asarray(norm_stats["max"]), np.asarray(norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = np.asarray(norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool)), dtype=bool)
        high, low = np.asarray(norm_stats["q99"]), np.asarray(norm_stats["q01"])
    else:
        raise ValueError(f"Unsupported normalization type: {ACTION_PROPRIO_NORMALIZATION_TYPE}")

    normalized = np.where(mask, np.clip(2.0 * (proprio - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0), proprio)
    if "min" in norm_stats and "max" in norm_stats:
        zeros_mask = np.asarray(norm_stats["min"]) == np.asarray(norm_stats["max"])
        normalized = np.where(zeros_mask, 0.0, normalized)
    return normalized


def unnormalize_from_stats(normalized: np.ndarray, stats: Dict[str, Any]) -> np.ndarray:
    """Invert [-1, 1] normalization for actions or camera-frame SE(3) trajectories."""
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = stats.get("mask", np.ones_like(stats["min"], dtype=bool))
        high, low = np.array(stats["max"]), np.array(stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
        high, low = np.array(stats["q99"]), np.array(stats["q01"])
    else:
        raise ValueError(f"Unsupported normalization type: {ACTION_PROPRIO_NORMALIZATION_TYPE}")

    return np.where(mask, 0.5 * (normalized + 1.0) * (high - low + 1e-8) + low, normalized)
