"""
data_utils.py

General utilities and classes for facilitating data loading and collation.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as transforms
from PIL import Image

from prismatic.vla.constants import ACTION_TOKEN_BEGIN_IDX, NUM_TOKENS

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100


def tree_map(fn: Callable, tree: dict) -> dict:
    """Maps a function over a nested dictionary."""
    return {k: tree_map(fn, v) if isinstance(v, dict) else fn(v) for k, v in tree.items()}


def tree_map_with_key(fn: Callable, tree: dict, keys: Sequence = ()) -> dict:
    """Maps a function over a nested dictionary."""
    return {
        k: tree_map_with_key(fn, v, (*keys, k)) if isinstance(v, dict) else fn((*keys, k), v) for k, v in tree.items()
    }


@dataclass
class PaddedCollatorForLanguageModeling:
    model_max_length: int
    pad_token_id: int
    default_image_resolution: Tuple[int, int, int]
    padding_side: str = "right"
    pixel_values_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        self.dummy_pixel_values = torch.zeros(self.default_image_resolution, dtype=self.pixel_values_dtype)

    def __call__(self, instances: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        pixel_values = [instance["pixel_values"] for instance in instances]

        # For now, we only support Tokenizers with `padding_side = "right"` during Training (but plan to extend!)
        #   => Handle padding via RNN Utils => `pad_sequence`
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        # Truncate (if necessary)
        input_ids, labels = input_ids[:, : self.model_max_length], labels[:, : self.model_max_length]

        # Get `attention_mask` by checking for `pad_token_id`
        attention_mask = input_ids.ne(self.pad_token_id)

        # === Handle "unimodal" (language-only) vs. "multimodal" ===

        # Some examples are "language-only" --> build a Tensor of `multimodal_indices` that we can slice into easily
        multimodal_indices = torch.tensor(
            [idx for idx in range(len(pixel_values)) if pixel_values[idx] is not None], dtype=torch.long
        )

        # Stack all `pixel_values` --> depending on type (torch.Tensor, or Dict[str, torch.Tensor]) & presence of None
        if len(multimodal_indices) == 0:
            pixel_values = torch.stack([self.dummy_pixel_values for _ in range(len(input_ids))])
        elif isinstance(pv_example := pixel_values[multimodal_indices[0]], torch.Tensor):
            pixel_values = torch.stack(
                [
                    pixel_values[idx] if idx in multimodal_indices else self.dummy_pixel_values
                    for idx in range(len(input_ids))
                ]
            )
        elif isinstance(pv_example, dict):
            pixel_values = {
                k: torch.stack(
                    [
                        pixel_values[idx][k] if idx in multimodal_indices else self.dummy_pixel_values
                        for idx in range(len(input_ids))
                    ]
                )
                for k in pv_example
            }
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        return dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            multimodal_indices=multimodal_indices,
        )


@dataclass
class PaddedCollatorForActionPrediction:
    model_max_length: int
    pad_token_id: int
    padding_side: str = "right"
    pixel_values_dtype: torch.dtype = torch.float32

    def __call__(self, instances: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))

        if "dataset_name" in instances[0]:
            dataset_names = [instance["dataset_name"] for instance in instances]
        else:
            dataset_names = None

        # For now, we only support Tokenizers with `padding_side = "right"` during training
        assert self.padding_side == "right", f"Invalid Tokenizer `{self.padding_side = }`"
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        # Truncate (if necessary)
        input_ids, labels = input_ids[:, : self.model_max_length], labels[:, : self.model_max_length]

        # Get `attention_mask` by checking for `pad_token_id`
        attention_mask = input_ids.ne(self.pad_token_id)

        # Precompute fixed-shape [B, NUM_TOKENS] action query indices on CPU to avoid
        # per-step GPU cumsum / nonzero / assert synchronization stalls.
        action_mask_full = (labels != IGNORE_INDEX) & (labels > ACTION_TOKEN_BEGIN_IDX)
        counts = action_mask_full.sum(dim=1)
        if bool((counts == NUM_TOKENS).all()) and bool((~action_mask_full[:, 0]).all()):
            action_indices = action_mask_full.nonzero(as_tuple=False)[:, 1].view(len(instances), NUM_TOKENS)
        else:
            action_indices = None

        # Deferred uint8 image path (vectorized normalization on GPU) vs legacy CPU-transformed path
        raw_primary_uint8 = None
        raw_wrist_uint8 = None
        pixel_values = None
        images = None
        wrist_images = None

        if "raw_primary_uint8" in instances[0]:
            raw_primary_uint8 = torch.from_numpy(np.stack([inst["raw_primary_uint8"] for inst in instances]))
            if "raw_wrist_uint8" in instances[0]:
                # Shape: [B, N_wrist, H, W, 3]
                raw_wrist_uint8 = torch.from_numpy(
                    np.stack([np.stack(inst["raw_wrist_uint8"], axis=0) for inst in instances], axis=0)
                )
        else:
            pixel_values_list = [instance["pixel_values"] for instance in instances]
            images_list = [instance["images"] for instance in instances]
            images = torch.stack(
                [transforms.ToTensor()(img) if isinstance(img, Image.Image) else img for img in images_list]
            )

            if instances[0].get("wrist_images") is not None:
                wrist_list = [instance["wrist_images"] for instance in instances]
                wrist_images = torch.stack(
                    [transforms.ToTensor()(w) if isinstance(w, Image.Image) else w for w in wrist_list]
                )

            assert all([pv is not None for pv in pixel_values_list]), "Invalid VLA Example with `pixel_values = None`!"
            if isinstance(pixel_values_list[0], torch.Tensor):
                if "pixel_values_wrist" in instances[0]:
                    pixel_values_wrist = [instance["pixel_values_wrist"] for instance in instances]
                    pixel_values = torch.cat((torch.stack(pixel_values_list), torch.stack(pixel_values_wrist)), dim=1)
                else:
                    pixel_values = torch.stack(pixel_values_list)
            else:
                raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values_list)}")

        # Stack actions and trajectories in a single contiguous allocation
        actions = torch.from_numpy(np.ascontiguousarray(np.stack([instance["actions"] for instance in instances])))
        camera_ee_pose = torch.from_numpy(
            np.ascontiguousarray(np.stack([instance["camera_ee_pose"] for instance in instances]))
        )

        # Stack proprio
        if "proprio" in instances[0]:
            proprio_arr = np.stack([instance["proprio"] for instance in instances])
            if proprio_arr.ndim == 3 and proprio_arr.shape[1] == 1:
                proprio_arr = np.squeeze(proprio_arr, axis=1)
            proprio = torch.from_numpy(np.ascontiguousarray(proprio_arr, dtype=np.float32))
        else:
            proprio = None

        output = dict(
            pixel_values=pixel_values,
            proprio=proprio,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            actions=actions,
            camera_ee_pose=camera_ee_pose,
            images=images,
            wrist_images=wrist_images,
            action_indices=action_indices,
            raw_primary_uint8=raw_primary_uint8,
            raw_wrist_uint8=raw_wrist_uint8,
        )
        if dataset_names is not None:
            output["dataset_names"] = dataset_names
        return output
