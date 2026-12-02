"""
merge_lora.py

Merge a trained OASIS LoRA adapter (and saved `action_queries`) into the base
Prismatic Qwen2.5-0.5B VLM to produce a standalone checkpoint directory for evaluation.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/merge_lora.py \
        --checkpoint_dir runs/<run_id>--50000_chkpt
"""

import glob
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import draccus
import torch
from peft import PeftModel

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.models.oasis_vlm import load_base_prismatic_vlm_into_oasis


@dataclass
class MergeConfig:
    checkpoint_dir: Union[str, Path] = ""
    vlm_path: Union[str, Path] = "pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"
    config_dir: Union[str, Path] = "pretrained_models/configs"
    hf_token: Optional[str] = None


def _checkpoint_sort_key(path: str):
    name = os.path.basename(path)
    match = re.search(r"--(\d+)_checkpoint\.pt$", name)
    if match:
        return (1, int(match.group(1)), name)
    if name.endswith("--latest_checkpoint.pt"):
        return (2, 0, name)
    return (0, 0, name)


@draccus.wrap()
def main(cfg: MergeConfig) -> None:
    assert cfg.checkpoint_dir, "Specify --checkpoint_dir pointing to the LoRA checkpoint directory."
    ckpt_dir = Path(cfg.checkpoint_dir)
    adapter_dir = ckpt_dir / "lora_adapter"
    assert adapter_dir.is_dir(), f"LoRA adapter directory not found: {adapter_dir}"

    aq_files = sorted(glob.glob(str(ckpt_dir / "action_queries--*checkpoint.pt")), key=_checkpoint_sort_key)
    merged_model_files = ("model.safetensors", "model.safetensors.index.json")
    if not aq_files and any((ckpt_dir / name).is_file() for name in merged_model_files):
        print(f"[OASIS] Using the existing merged model and its action queries in {ckpt_dir}")
        return

    hf_token = cfg.hf_token or os.environ.get("HF_TOKEN")
    vlm, _ = load_base_prismatic_vlm_into_oasis(
        vlm_path=cfg.vlm_path,
        config_dir=cfg.config_dir,
        hf_token=hf_token,
        torch_dtype=torch.bfloat16,
    )

    if aq_files:
        aq_state = torch.load(aq_files[-1], map_location="cpu", weights_only=True)
        vlm.load_state_dict(aq_state, strict=False)
        print(f"[OASIS] Restored trained action_queries from {aq_files[-1]}")
    else:
        print(
            "[OASIS] WARNING: No `action_queries--*_checkpoint.pt` found in checkpoint_dir; "
            "merged model will use the base model initialization for action_queries."
        )

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    merged = PeftModel.from_pretrained(vlm, str(adapter_dir)).to(device).merge_and_unload().to(dtype=torch.bfloat16)
    merged.save_pretrained(ckpt_dir)
    print(f"[OASIS] Merged standalone model saved to {ckpt_dir} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
