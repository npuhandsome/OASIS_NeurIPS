"""Save and restore optimizer-step checkpoints for OASIS distributed training."""

import json
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


def _training_weights(model: nn.Module) -> dict:
    # Frozen parameters are recreated from the pretrained backbones. Include persistent buffers.
    buffers = dict(model.named_buffers())
    return {k: v.detach() for k, v in model.state_dict(keep_vars=True).items() if v.requires_grad or k in buffers}


def _restore_weights(model: nn.Module, weights: dict) -> None:
    if _training_weights(model).keys() != weights.keys():
        raise ValueError("Checkpoint parameters differ from the current model. Use the original training configuration.")
    model.load_state_dict(weights, strict=False)


def read_training_checkpoint(directory: Path, requested_step: int | None):
    if not directory.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {directory}")
    root = directory / "training_state"
    if not root.exists():
        return None  # Weight-only checkpoint.
    marker = root / "latest.json"
    if not marker.is_file():
        raise ValueError(f"No completed training checkpoint in {root}")
    manifest = json.loads(marker.read_text())
    if manifest["world_size"] != dist.get_world_size():
        raise ValueError(f"Resuming rank-local heads requires {manifest['world_size']} training processes.")
    step = manifest["step"]
    generation = manifest["generation"]
    if Path(generation).name != generation or not generation.startswith(f"step-{step}-"):
        raise ValueError(f"Invalid training checkpoint generation in {marker}")
    if requested_step is not None and requested_step != step:
        raise ValueError(f"Requested step {requested_step}, but {directory} contains step {step}.")
    return root / generation, step


def save_training_checkpoint(directory: Path, step: int, shared: nn.Module, local: nn.Module, optimizer) -> None:
    rank = dist.get_rank()
    root = directory / "training_state"
    generation = [None]
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        generation[0] = Path(tempfile.mkdtemp(prefix=f"step-{step}-", dir=root)).name
    dist.broadcast_object_list(generation, src=0)
    target = root / generation[0]

    if rank == 0:
        torch.save(_training_weights(shared), target / "shared.pt")
    numpy_state = np.random.get_state()
    device = next(local.parameters()).device
    torch.save(
        {
            "weights": _training_weights(local),
            "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        },
        target / f"rank-{rank}.pt",
    )

    # Publish only after every rank has finished writing. A failed save leaves the previous marker intact.
    dist.barrier()
    if rank == 0:
        marker = root / "latest.json"
        previous = json.loads(marker.read_text())["generation"] if marker.exists() else None
        next_marker = target / "manifest.json"
        manifest = {"step": step, "world_size": dist.get_world_size(), "generation": target.name}
        next_marker.write_text(json.dumps(manifest))
        next_marker.replace(marker)
        if previous and Path(previous).name == previous and previous.startswith("step-") and previous != target.name:
            shutil.rmtree(root / previous)
    dist.barrier()


def restore_training_checkpoint(source: Path, shared: nn.Module, local: nn.Module, optimizer) -> None:
    # Restore local heads *after* DDP initialization, which broadcasts rank zero's weights.
    _restore_weights(shared, torch.load(source / "shared.pt", map_location="cpu", weights_only=True))
    state = torch.load(source / f"rank-{dist.get_rank()}.pt", map_location="cpu", weights_only=True)
    _restore_weights(local, state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    device = next(local.parameters()).device
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
