# OASIS RLDS Dataset Builders (LIBERO, CALVIN & Custom Real-Robot HDF5)

Builds TFDS/RLDS datasets containing 7D camera-frame $SE(3)$ end-effector trajectories (`camera_ee_pose`):

```text
camera_ee_pose = [u_norm, v_norm, depth, ax, ay, az, gripper]
```

where `(ax, ay, az)` is the **camera-frame 3D axis-angle rotation vector** (radians, $\|\omega\| \in [0, \pi]$).

---

## 1. LIBERO (`libero_{spatial,object,goal,10}_w_traj`)

Version `3.1.0` stores agentview and wrist RGB images, joint and end-effector states, actions, and camera-frame trajectories. Episode metadata identifies the source HDF5 file relative to `LIBERO_HDF5_DIR` and the trajectory file relative to `LIBERO_TRAJ_DIR`. The `depth` coordinate of each trajectory point is computed from the end-effector position and camera calibration.

### Step 1: Extract camera-frame axis-angle trajectories

Requires LIBERO HDF5 files containing `intrinsic_matrix` and `extrinsic_matrix` per demo:

```bash
SUITE=libero_spatial  # libero_spatial | libero_object | libero_goal | libero_10
python scripts/data/extract_trajectory.py libero \
    --hdf5_dir /path/to/${SUITE}_hdf5 \
    --out_dir /path/to/libero_traj_npy/${SUITE}
```

(Optional) Visually verify an extracted trajectory overlay:

```bash
python scripts/data/verify_trajectory.py libero \
    --hdf5 /path/to/${SUITE}_hdf5/<task>_demo.hdf5 \
    --traj_npy /path/to/libero_traj_npy/${SUITE}/<task>_demo/0.npy \
    --out verify_libero.mp4
```

### Step 2: Build the RLDS dataset

```bash
cd scripts/data/rlds_builders/${SUITE}_w_traj
LIBERO_HDF5_DIR=/path/to/${SUITE}_hdf5 \
LIBERO_TRAJ_DIR=/path/to/libero_traj_npy/${SUITE} \
LIBERO_IMAGE_SIZE=256 \
tfds build --data_dir /path/to/rlds_root
```

Set `LIBERO_IMAGE_SIZE=224` if your source HDF5 stores `224x224` RGB frames.

---

## 2. CALVIN ABC→D (`calvin_w_traj`)

### Step 1: Extract camera-frame axis-angle trajectories

```bash
python scripts/data/extract_trajectory.py calvin \
    --calvin_dir /path/to/Calvin_dataset_lerobot \
    --out_dir /path/to/calvin_traj_npy
```

(Optional) Visually verify an extracted trajectory overlay:

```bash
python scripts/data/verify_trajectory.py calvin \
    --video /path/to/Calvin_dataset_lerobot/videos/chunk-000/video.image_base/episode_000000.mp4 \
    --traj_npy /path/to/calvin_traj_npy/chunk_000/episode_000000.npy \
    --out verify_calvin.mp4
```

### Step 2: Build the RLDS dataset

```bash
cd scripts/data/rlds_builders/calvin_w_traj
CALVIN_LEROBOT_DIR=/path/to/Calvin_dataset_lerobot \
CALVIN_TRAJ_DIR=/path/to/calvin_traj_npy \
tfds build --data_dir /path/to/rlds_root
```

The produced schema (`observation/{image, wrist_image, joint_state, state}`, `action`, `camera_ee_pose`) matches `calvin_w_traj` in `prismatic/vla/datasets/rlds/oxe/configs.py` and `calvin_dataset_transform` in `transforms.py`.

---

## 3. Custom / Real-Robot HDF5 (`custom_w_traj`)

Generic builder for 6-DoF single-arm real-robot (or custom simulation) datasets stored as HDF5 files with calibrated third-person camera intrinsics and extrinsics.

### Expected HDF5 Layout

Either **one `.hdf5` / `.h5` file per episode** (recommended) or **multi-demo HDF5** (`data/demo_0`, `data/demo_1`, ...):

```text
episode_000000.hdf5
├── attrs["language_instruction"]     # str (or `language_instruction` dataset; fallback: filename)
├── observations/                     # (or `obs/`)
│   ├── image          (T, H, W, 3)   uint8 RGB   # upright OpenCV third-person camera (any resolution)
│   ├── wrist_image    (T, Hw, Ww, 3) uint8 RGB   # wrist camera RGB (required; dual-view setup)
│   ├── ee_pos         (T, 3)         float32     # robot base-frame EE position [x, y, z] (meters)
│   ├── ee_ori         (T, 3) or (T,4) float32    # base-frame EE orientation (axis_angle / euler_sxyz / quat_xyzw / quat_wxyz)
│   ├── gripper_state  (T, 1) or (T,2) float32    # optional gripper state (padded to 2D for PROPRIO_DIM=8)
│   └── joint_state    (T, 7)         float32     # optional joint positions
├── action             (T, 7)         float32     # [dx, dy, dz, drx, dry, drz, gripper]
├── intrinsic_matrix   (3, 3)         float64     # optional per-episode OpenCV intrinsics K (or pass CUSTOM_INTRINSIC_NPY)
├── extrinsic_matrix   (4, 4)         float64     # optional per-episode extrinsics (or pass CUSTOM_EXTRINSIC_NPY)
└── camera_ee_pose     (T, 7)         float32     # optional precomputed trajectory (skips extraction if present)
```

> **Camera conventions**:
> - `intrinsic_matrix` is the standard `3x3` OpenCV pinhole matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` matching the pixel resolution of `observations/image`.
> - `extrinsic_matrix` defaults to `world_to_cam_cv` ($T_{cw}^{\text{CV}}$, i.e., $p_c = R p_w + t$, matching `cv2.solvePnP`). Set `CUSTOM_EXTRINSIC_TYPE=cam_to_world_cv` for camera pose in robot base ($T_{wc}^{\text{CV}}$), or `cam_to_world_gl` for OpenGL camera poses.

### Step 1 (Recommended): Extract & visually verify trajectories

```bash
python scripts/data/extract_trajectory.py custom \
    --hdf5_dir /path/to/real_hdf5 \
    --out_dir /path/to/real_traj_npy \
    --intrinsic_npy /path/to/intrinsic_3x3.npy \
    --extrinsic_npy /path/to/extrinsic_4x4.npy \
    --extrinsic_type world_to_cam_cv \
    --ee_ori_repr axis_angle

# Visually verify that the 2D trajectory and 3D orientation triad track the real gripper
python scripts/data/verify_trajectory.py custom \
    --hdf5 /path/to/real_hdf5/episode_000000.hdf5 \
    --traj_npy /path/to/real_traj_npy/episode_000000.npy \
    --out verify_custom.mp4
```

### Step 2: Build the RLDS dataset

```bash
cd scripts/data/rlds_builders/custom_w_traj
CUSTOM_HDF5_DIR=/path/to/real_hdf5 \
CUSTOM_TRAJ_DIR=/path/to/real_traj_npy \
CUSTOM_INTRINSIC_NPY=/path/to/intrinsic_3x3.npy \
CUSTOM_EXTRINSIC_NPY=/path/to/extrinsic_4x4.npy \
CUSTOM_EXTRINSIC_TYPE=world_to_cam_cv \
CUSTOM_EE_ORI_REPR=axis_angle \
tfds build --data_dir /path/to/rlds_root
```

> You may also omit `CUSTOM_TRAJ_DIR` to compute `camera_ee_pose` on the fly during `tfds build` from `ee_pos`/`ee_ori` and the camera calibration matrices (or directly use an existing `camera_ee_pose` dataset inside each HDF5 file).

### Step 3: Train & deploy

`custom_w_traj` is pre-registered in `prismatic/vla/datasets/rlds/oxe/{configs,transforms,mixtures}.py` (dual-view input by default, preserving raw action signs without benchmark-specific gripper flipping):

```bash
GPUS=0 BATCH_SIZE=16 GRAD_ACCUM=4 DATASET=custom_w_traj DATA_ROOT=/path/to/rlds_root bash train_oasis.sh
```

After merging LoRA (`scripts/merge_lora.py`), serve the policy with `--unnorm_key custom_w_traj` via `realworld_deployment/serve_policy.py`.
