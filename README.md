# OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation

<p align="center">
  <strong>NeurIPS 2026 (Spotlight)</strong><br/>
  Xinzhe Chen<sup>*</sup>, Sihua Ren<sup>*</sup>, Liqi Huang, Haowen Sun, Mingyang Li, Zeyang Liu, Xingyu Chen<sup>†</sup>, Xuguang Lan<sup>†</sup><br/>
  <em>National Key Laboratory of Human-Machine Hybrid Augmented Intelligence,</em><br/>
  <em>Institute of Artificial Intelligence and Robotics, Xi'an Jiaotong University</em>
</p>

<p align="center">
  <a href="https://oasis-neurips.github.io"><img src="https://img.shields.io/badge/Project%20Page-GitHub-181717?logo=github&logoColor=white" alt="Project Page"/></a>
  <a href="https://arxiv.org/abs/2605.25829"><img src="https://img.shields.io/badge/Paper-arXiv:2605.25829-b31b1b?logo=arxiv&logoColor=white" alt="Paper"/></a>
  <a href="https://huggingface.co/datasets/chenxinzhe0723/OASIS-Datasets"><img src="https://img.shields.io/badge/Datasets-Hugging%20Face-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Datasets"/></a>
  <a href="https://huggingface.co/chenxinzhe0723/OASIS-Checkpoint"><img src="https://img.shields.io/badge/Checkpoints-Hugging%20Face-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Checkpoints"/></a>
</p>

OASIS aligns visuomotor representations with action-space rigid-body geometry by predicting an 8-step camera-frame $SE(3)$ end-effector trajectory whose pose-supervised hidden states condition the action decoder.

<p align="center">
  <table>
    <tr>
      <td align="center"><img src="assets/demo_libero_spatial.gif" width="240" alt="LIBERO-Spatial"/><br/><b>LIBERO-Spatial</b></td>
      <td align="center"><img src="assets/demo_libero_long.gif" width="240" alt="LIBERO-Long"/><br/><b>LIBERO-Long</b></td>
      <td align="center"><img src="assets/demo_calvin.gif" width="240" alt="CALVIN ABC→D"/><br/><b>CALVIN ABC→D</b></td>
    </tr>
  </table>
</p>
<p align="center"><em>Synchronous rollout visualizations with OASIS's predicted 8-step camera-frame SE(3) end-effector trajectory.</em></p>

---

## Overview

### Motivation

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="OASIS Motivation"/>
</p>
<p align="center"><em>Comparison of intermediate representations across VLA and World Action Model (WAM) paradigms: OASIS bridges the observation-action gap by predicting a camera-frame SE(3) end-effector trajectory aligned with 6-DoF actions.</em></p>

### Method Framework

<p align="center">
  <img src="assets/method_framework.png" width="100%" alt="OASIS Method Framework"/>
</p>
<p align="center"><em>Overall architecture of OASIS: (1) 3D-aware Feature Encoder fusing Qwen2.5-0.5B VLM features with frozen Depth Anything 3 metric depth, (2) 4-block SE(3) Trajectory Predictor, and (3) 2-block Action Decoder conditioned on pose-supervised trajectory hidden states and robot proprioception.</em></p>

---

## Codebase Organization

```text
oasis/
├── models/
│   ├── oasis_vlm.py                # Stage 1: Prismatic Qwen2.5-0.5B + DinoSigLIP VLM backbone
│   ├── se3_trajectory_predictor.py # Stage 1b & 2: Frozen DA3 depth fusion & 4-block SE(3) Trajectory Predictor
│   ├── action_decoder.py           # Stage 3: 2-block Action Decoder conditioned on [h_traj, h_state]
│   ├── pipeline.py                 # Shared training & inference 3-stage execution path
│   └── policy.py                   # `OASISPolicy` checkpoint loader & inference API
├── data/
│   ├── preprocessing.py            # Image resize, center crop, prompt & (un)normalization
│   └── se3_trajectory.py           # SO(3)/SE(3) world-to-camera trajectory projection
├── eval/
│   ├── trajectory_vis.py           # 2D waypoint & 3D SE(3) orientation triad visualizer
│   ├── seeding.py                  # Rollout RNG utilities
│   ├── libero_utils.py             # LIBERO environment helpers
│   └── calvin_utils.py             # CALVIN environment & policy adapter
└── training_checkpoint.py          # Checkpoint save/resume utilities
scripts/
├── data/
│   ├── extract_trajectory.py       # Batch LIBERO, CALVIN & custom HDF5 camera-frame SE(3) trajectory extractor
│   ├── verify_trajectory.py        # Offline trajectory projection overlay verifier
│   └── rlds_builders/              # TFDS/RLDS builders for LIBERO (4 suites), CALVIN, and custom HDF5 (`custom_w_traj`)
├── train.py                        # End-to-end DDP + LoRA training
├── merge_lora.py                   # Offline LoRA adapter merger
├── eval_libero.py                  # LIBERO evaluation (Spatial / Object / Goal / Long)
└── eval_calvin.py                  # CALVIN ABC -> D evaluation
realworld_deployment/
├── serve_policy.py                 # WebSocket + msgpack policy server (GPU inference)
├── websocket_policy.py             # Lightweight WebSocket server/client & msgpack NumPy codec
└── example_client.py               # Minimal real-robot client example & connectivity test
```

## Main Results

| Benchmark | Metric | OASIS (Ours) |
|---|---|---|
| **LIBERO** (Spatial / Object / Goal / Long) | Success Rate (%) | **99.0 / 98.8 / 97.4 / 95.2** (Avg. **97.6%**) |
| **CALVIN ABC→D** (1 / 2 / 3 / 4 / 5 tasks) | Avg. Seq. Length | 98.1 / 94.9 / 91.7 / 88.9 / 83.3 (Avg. **4.57**) |

---

## Installation

```bash
conda create -n oasis python=3.10.16 -y
conda activate oasis

pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip check
```

Tested with Python 3.10.16, PyTorch 2.9.0, and CUDA 12.8. Launching training via `train_oasis.sh` writes logs to the console and `logs/`. To enable optional SwanLab logging, install `pip install -e '.[swanlab]'` and set `USE_SWANLAB=True`. For gated Hugging Face downloads, export `HF_TOKEN`.

### Benchmark Environments

Install the simulator for the benchmark(s) you plan to evaluate. LIBERO evaluation is tested with LIBERO 0.1.0, robosuite 1.4.1, and MuJoCo 3.3.0. For CALVIN ABC→D, follow the official [CALVIN](https://github.com/mees/calvin) setup instructions.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO
git -C /path/to/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
pip install robosuite==1.4.1 mujoco==3.3.0 gym==0.26.2 bddl==1.0.1 easydict future opencv-python==4.11.0.86
pip install -e /path/to/LIBERO --config-settings editable_mode=compat
```

If you already have an environment with PyTorch, Transformers, `dlimp`, and the simulators installed, run `pip install -e . --no-deps`. If you install both LIBERO and CALVIN in the same environment, `pyrender` may downgrade `PyOpenGL` and break MuJoCo EGL; restore compatibility with `pip install PyOpenGL==3.1.10 --no-deps`.

## Pretrained Backbones

Place (or symlink) the following pretrained backbones under `pretrained_models/` alongside the tracked `pretrained_models/configs/` directory:

| Backbone | Hugging Face Repo | Local Path |
|---|---|---|
| Prismatic VLM (`Qwen2.5-0.5B` + DinoSigLIP) | `Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b` | `pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b` |
| Qwen2.5-0.5B LLM | `Qwen/Qwen2.5-0.5B` | `pretrained_models/Qwen2.5-0.5B` |
| Depth Anything 3 (`DA3METRIC-LARGE`) | `depth-anything/DA3METRIC-LARGE` | `pretrained_models/DA3METRIC-LARGE` |
| DINOv2 ViT-L/14 (local offline load) | `timm/vit_large_patch14_reg4_dinov2.lvd142m` | `pretrained_models/vit_large_patch14_reg4_dinov2.lvd142m` |
| SigLIP ViT-SO400M/14 (local offline load) | `timm/ViT-SO400M-14-SigLIP` | `pretrained_models/ViT-SO400M-14-SigLIP` |

```bash
huggingface-cli download Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b --local-dir pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b
huggingface-cli download Qwen/Qwen2.5-0.5B --local-dir pretrained_models/Qwen2.5-0.5B
huggingface-cli download depth-anything/DA3METRIC-LARGE --local-dir pretrained_models/DA3METRIC-LARGE
huggingface-cli download timm/vit_large_patch14_reg4_dinov2.lvd142m --local-dir pretrained_models/vit_large_patch14_reg4_dinov2.lvd142m
huggingface-cli download timm/ViT-SO400M-14-SigLIP --local-dir pretrained_models/ViT-SO400M-14-SigLIP
```

---

## Data Preparation (LIBERO & CALVIN)

Pre-built RLDS training datasets with camera-frame $SE(3)$ trajectories are available on Hugging Face at [`chenxinzhe0723/OASIS-Datasets`](https://huggingface.co/datasets/chenxinzhe0723/OASIS-Datasets):

```bash
huggingface-cli download --repo-type dataset chenxinzhe0723/OASIS-Datasets --local-dir datasets/rlds
```

To build the RLDS datasets from scratch instead: the LIBERO builder stores RGB images from the agentview and wrist cameras. Each 7D end-effector trajectory point (`camera_ee_pose`) contains `[u_norm, v_norm, depth, ax, ay, az, gripper]`. The extractor computes the point's `depth` from the robot pose and camera calibration. The orientation `(ax, ay, az)` is the **camera-frame 3D axis-angle rotation vector** in radians.

```bash
# 1. Extract camera-frame axis-angle trajectories (.npy)
python scripts/data/extract_trajectory.py libero \
    --hdf5_dir /path/to/libero_spatial_hdf5 \
    --out_dir /path/to/libero_traj_npy/libero_spatial

python scripts/data/extract_trajectory.py calvin \
    --calvin_dir /path/to/Calvin_dataset_lerobot \
    --out_dir /path/to/calvin_traj_npy

# 2. (Optional) Visually verify trajectory projection overlays (from HDF5/MP4 or built RLDS)
python scripts/data/verify_trajectory.py libero \
    --hdf5 /path/to/libero_spatial_hdf5/<task>_demo.hdf5 \
    --traj_npy /path/to/libero_traj_npy/libero_spatial/<task>_demo/0.npy \
    --out verify_libero.mp4

python scripts/data/verify_trajectory.py rlds \
    --rlds_dir /path/to/rlds_root/libero_spatial_w_traj \
    --episode_idx 0 --out verify_rlds.mp4

# 3. Build RLDS datasets via TFDS (see scripts/data/rlds_builders/README.md for all suites)
cd scripts/data/rlds_builders/libero_spatial_w_traj && \
    LIBERO_HDF5_DIR=/path/to/libero_spatial_hdf5 \
    LIBERO_TRAJ_DIR=/path/to/libero_traj_npy/libero_spatial \
    tfds build --data_dir /path/to/rlds_root
```

Full commands for all four LIBERO suites, CALVIN, and **custom real-robot HDF5 datasets (`custom_w_traj`)** are documented in [scripts/data/rlds_builders/README.md](scripts/data/rlds_builders/README.md).

---

## Training

All LIBERO and CALVIN runs use a global batch size of 64 (e.g., 4 GPUs × 16 with `GRAD_ACCUM=1`, or 1 GPU × 16 with `GRAD_ACCUM=4`) and save checkpoints every `SAVE_FREQ` updates (default `10,000`).

| Dataset | Default `max_steps` | Learning Rate Schedule | AdamW (β₂ / wd) |
|---|---|---|---|
| LIBERO-Spatial, Object, Goal | `50,000` | 1k linear warmup → `2e-4`, cosine → `1e-5` | `0.999 / 0.01` |
| LIBERO-Long (`libero_10`), CALVIN | `100,000` | 1k linear warmup → `2e-4`, cosine → `1e-5` | `0.999 / 0.01` |

```bash
# LIBERO-Spatial (4 GPUs, global batch size 64)
GPUS=0,1,2,3 DATASET=libero_spatial_w_traj DATA_ROOT=/path/to/rlds_root bash train_oasis.sh

# LIBERO-Goal on a single GPU (batch_size=16 x grad_accum=4 = global batch size 64)
GPUS=0 BATCH_SIZE=16 GRAD_ACCUM=4 DATASET=libero_goal_w_traj DATA_ROOT=/path/to/rlds_root bash train_oasis.sh

# LIBERO-Long (libero_10_w_traj, 100k steps)
GPUS=0,1,2,3 DATASET=libero_10_w_traj DATA_ROOT=/path/to/rlds_root bash train_oasis.sh

# CALVIN ABC->D (100k steps)
GPUS=0,1,2,3 DATASET=calvin_w_traj DATA_ROOT=/path/to/rlds_root bash train_oasis.sh
```

Optional flags such as `USE_FLASH_ATTN=True`, `GRAD_CHECKPOINTING=vision|full`, and `BACKGROUND=1` can be passed as environment variables to `train_oasis.sh`. Each checkpoint stores `oasis_meta.json` so evaluation automatically restores the matching model configuration and trajectory rotation representation.

### Resume Training & Merge LoRA

To resume from a saved checkpoint (with the same number of GPUs), pass `--resume_dir`:

```bash
GPUS=0,1,2,3 DATASET=libero_spatial_w_traj DATA_ROOT=/path/to/rlds_root \
    MAX_STEPS=60000 bash train_oasis.sh --resume_dir /path/to/saved_checkpoint
```

After training, merge the LoRA adapter into a standalone checkpoint directory before evaluation (runs on GPU or CPU via `CUDA_VISIBLE_DEVICES=""`):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/merge_lora.py --checkpoint_dir /path/to/selected_checkpoint
```

---

## Evaluation

Pretrained merged OASIS checkpoints are available on Hugging Face at [`chenxinzhe0723/OASIS-Checkpoint`](https://huggingface.co/chenxinzhe0723/OASIS-Checkpoint):

```bash
huggingface-cli download chenxinzhe0723/OASIS-Checkpoint --local-dir ckpt
```

Released checkpoints are already merged and ready for evaluation. For checkpoints from your own training runs, merge the LoRA adapter first with `scripts/merge_lora.py`.

### LIBERO

Evaluates 50 official initial states per task across each 10-task suite (500 episodes total; `--seed 7` by default).

```bash
export MUJOCO_GL=egl

# Default: single-GPU centralized dynamic batching (BF16, 16 workers, max_batch_size=8, fits 24GB GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --task_suite_name libero_spatial \
    --num_trials_per_task 50 \
    --save_rollout_video True \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE

# High-VRAM GPU (80GB+): scale up workers and batch size for faster evaluation
CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --task_suite_name libero_10 \
    --num_trials_per_task 50 \
    --num_workers 24 \
    --max_batch_size 16 \
    --save_rollout_video False \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE

# Multi-GPU independent workers (or --num_workers 1 for single-process serial)
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/eval_libero.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --task_suite_name libero_spatial \
    --num_trials_per_task 50 \
    --centralized_batch_inference False \
    --num_workers 8 \
    --save_rollout_video False \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE
```

By default, `libero_10` (LIBERO-Long) uses 3-step temporal ensembling while Spatial / Object / Goal use 8-step open-loop execution (`--use_temporal_ensemble` overrides this). Useful flags include `--save_rollout_video True` (saves MP4s with 8-step SE(3) trajectory overlays), `--inference_dtype bfloat16|float32|float16`, `--task_ids`, `--episode_ids`, and `--seed`.

### CALVIN ABC→D

Evaluates the standard 1,000 five-task instruction chains (`--seed 123` by default; main results average over seeds 7, 42, and 123).

```bash
# Default: single-GPU centralized dynamic batching (BF16, 16 workers, max_batch_size=8, fits 24GB GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/eval_calvin.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --calvin_path /path/to/calvin_eval \
    --calvin_root /path/to/calvin \
    --num_sequences 1000 \
    --seed 123 \
    --save_rollout_video False \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE

# High-VRAM GPU (80GB+): scale up workers and batch size
CUDA_VISIBLE_DEVICES=0 python scripts/eval_calvin.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --calvin_path /path/to/calvin_eval \
    --calvin_root /path/to/calvin \
    --num_workers 40 \
    --max_batch_size 16 \
    --save_rollout_video False \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE

# Multi-GPU independent workers (or accelerate launch with --centralized_batch_inference False --num_workers 1)
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/eval_calvin.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --calvin_path /path/to/calvin_eval \
    --calvin_root /path/to/calvin \
    --centralized_batch_inference False \
    --num_workers 8 \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE
```

By default, `scripts/eval_calvin.py` uses 10-step 3-chunk temporal ensembling (`--use_temporal_ensemble True`; pass `--use_temporal_ensemble False` for 8-step open-loop execution) and supports `--save_rollout_video True` for 8-step SE(3) trajectory overlays.

### Real-Robot Deployment (WebSocket)

Start the WebSocket + `msgpack` policy server on the GPU machine:

```bash
CUDA_VISIBLE_DEVICES=0 python realworld_deployment/serve_policy.py \
    --pretrained_checkpoint /path/to/merged_checkpoint \
    --unnorm_key <dataset_key> \
    --depth_ckpt_path pretrained_models/DA3METRIC-LARGE \
    --inference_dtype bfloat16 \
    --port 8000
```

Run a quick connectivity test from the robot control machine (requires only `numpy`, `msgpack`, and `websockets`):

```bash
python realworld_deployment/example_client.py --host <server_ip> --port 8000 --instruction "pick up the cube"
```

Or query directly inside a robot control loop using `WebsocketClientPolicy`:

```python
from realworld_deployment import WebsocketClientPolicy

client = WebsocketClientPolicy(host="<server_ip>", port=8000)
resp = client.infer({
    "full_image": rgb_third_person,     # HxWx3 uint8 RGB (also accepts "left_image")
    "wrist_image": rgb_wrist,           # optional HxWx3 uint8 RGB
    "state": proprio_vec,               # optional 1D float32 proprio (or "gripper_state" + "gripper_width")
    "instruction": "pick up the cube",  # also accepts "task_description"
})
actions = resp["actions"]                 # (8, 7) float32
predicted_trajs = resp["predicted_trajs"] # (8, 7) float32
```

The server exposes an HTTP `GET /healthz` health check, sends model metadata (`action_chunk_size`, `action_dim`, `proprio_dim`, `unnorm_key`, `inference_dtype`, `traj_rotation_repr`) on connect, runs a startup warmup pass (`--warmup True`), and returns `server_timing` (`infer_ms`, `prev_total_ms`) with every response.

---

## Citation

```bibtex
@article{chen2026oasis,
  title={OASIS: Observation-Action Space Alignment via SE (3) Trajectory Prediction for Robotic Manipulation},
  author={Chen, Xinzhe and Ren, Sihua and Huang, Liqi and Sun, Haowen and Li, Mingyang and Liu, Zeyang and Chen, Xingyu and Lan, Xuguang},
  journal={arXiv preprint arXiv:2605.25829},
  year={2026}
}
```

## Acknowledgements

This codebase builds upon [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), [OpenVLA](https://github.com/openvla/openvla) / [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter), and [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3).

## License

This repository combines original OASIS code with components derived from upstream open-source projects. Verbatim copies of all upstream licenses are provided under [`LICENSES/`](LICENSES/) and included in built source/wheel distributions:

| Scope / Path | License | License File |
|---|---|---|
| `oasis/`, `scripts/`, `realworld_deployment/`, `train_oasis.sh`, and OASIS modifications | MIT License | [`LICENSE`](LICENSE) |
| `prismatic/` (excluding Depth Anything 3 files below) | MIT License (derived from [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), [OpenVLA](https://github.com/openvla/openvla), [OpenVLA-OFT](https://github.com/moojink/openvla-oft), and [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter)) | [`LICENSES/LICENSE-prismatic-vlms`](LICENSES/LICENSE-prismatic-vlms), [`LICENSES/LICENSE-openvla`](LICENSES/LICENSE-openvla), [`LICENSES/LICENSE-openvla-oft`](LICENSES/LICENSE-openvla-oft), [`LICENSES/LICENSE-vla-adapter`](LICENSES/LICENSE-vla-adapter) |
| `prismatic/models/depth_anything_3/` (excluding `utils/read_write_model.py`) and `prismatic/models/depth_anything_v3_encoder.py` | Apache License 2.0 (from [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)) | [`LICENSES/LICENSE-depth-anything-3`](LICENSES/LICENSE-depth-anything-3) |
| `prismatic/models/depth_anything_3/utils/read_write_model.py` | BSD-3-Clause License (from COLMAP, via [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)) | [`LICENSES/LICENSE-colmap-bsd3`](LICENSES/LICENSE-colmap-bsd3) |

In accordance with Section 4 of the Apache License 2.0, modified Depth Anything 3 source files carry prominent modification notices in their file headers.
