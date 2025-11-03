# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**N2M (Navigation-to-Manipulation)** is a machine learning system that bridges navigation and manipulation by learning pose preferences from rollout data. It predicts optimal initial poses for robotic manipulation tasks using 3D point cloud scenes and a PointBERT-based transformer architecture.

## Development Commands

### Environment Setup
```bash
# Create conda environment
mamba create -n n2m python==3.11
mamba activate n2m

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Compile C++ rendering components
cd scripts/render
mkdir build && cd build
cmake ..
make
```

### Training
```bash
# Train model with configuration
python scripts/train.py --config configs/training/config.json

# Training logs saved to: training/{dataset_name}/
```

### Data Processing
```bash
# Process dataset with viewpoint augmentation
sh scripts/process_dataset.sh "path/to/dataset"

# Sample camera poses for visualization
python scripts/sample_camera_poses.py --dataset_path $1 --num_poses 300 --vis
```

### Inference
```python
from n2m.module import N2Mmodule
import json

# Load module with inference config
config = json.load(open("configs/inference/config.json"))
n2m = N2Mmodule(config)

# Predict pose from point cloud
initial_pose, is_valid = n2m.predict(point_cloud_numpy)
```

### Visualization
```bash
# Visualize attention maps
python scripts/visualize_attention.py

# Render point clouds (after compilation)
scripts/render/build/fpv_render --dataset_path $1
```

## Architecture Overview

### Core Components
- **`n2m/model/N2Mnet.py`** - Main neural network (PointBERT encoder + MLP decoder)
- **`n2m/module/N2Mmodule.py`** - High-level inference wrapper with collision checking
- **`n2m/data/dataset.py`** - Data loading and preprocessing pipeline
- **`n2m/model/pointbert/`** - PointBERT transformer implementation for point clouds

### Architecture Pattern
1. **Encoder**: PointBERT transformer extracts features from 3D point clouds (8192 points)
2. **Decoder**: MLP head predicts Gaussian Mixture Model parameters for pose distribution
3. **Inference**: Samples multiple poses from GMM, validates with collision checking
4. **Output**: Optimal initial pose (SE(2) or SE(2)+z) with validity flag

### Data Pipeline
- Input: 3D point clouds (PCD files) + pose labels
- Preprocessing: Downsample to 8192 points, apply data augmentation
- Training: Learn GMM parameters using maximum likelihood estimation
- Inference: Predict pose distribution, sample and validate poses

## Configuration System

### Training Config (`configs/training/config.json`)
- Dataset paths and augmentation parameters
- Model architecture (PointBERT settings, MLP dimensions)
- Training hyperparameters (batch size, learning rate, epochs)
- Loss function weights and GMM components

### Inference Config (`configs/inference/config.json`)
- Model checkpoint paths
- Preprocessing/postprocessing parameters
- Collision checking settings
- Sampling parameters for pose generation

## Data Structure

### Dataset Format
```
datasets/{dataset_name}/
├── pcl/              # Original point clouds
├── pcl_aug/          # Augmented point clouds (after processing)
├── meta.json         # Original metadata
├── meta_aug.json     # Augmented metadata (after processing)
├── camera_poses/     # Generated camera poses
└── camera_poses_vis/ # Visualizations
```

### Metadata Schema
- `T_base_to_cam`: 4x4 transformation matrix (base to camera)
- `camera_intrinsic`: Camera intrinsic parameters
- `pose`: Preferred initial pose [x, y, theta] or [x, y, theta, z]
- `object_position`: Target object position (optional)

## Key Dependencies

- **PyTorch 2.2.1**: Deep learning framework
- **Open3D ≥0.19.0**: 3D point cloud processing
- **timm ≥1.0.17**: Transformer model utilities
- **wandb ≥0.21.0**: Experiment tracking
- **numpy ==1.23.5**: Numerical operations
- **easydict ≥1.13**: Configuration management

## Development Notes

### Model Training
- Uses Gaussian Mixture Model loss for multi-modal pose prediction
- Supports SE(2) and SE(2)+z pose representations
- Includes rotation and translation data augmentation
- WandB integration for experiment tracking

### Inference Pipeline
- PointBERT encoder processes 8192-point clouds
- MLP predicts GMM parameters (means, covariances, weights)
- Samples multiple poses, applies collision checking
- Returns best valid pose or failure flag

### C++ Components
- Rendering system in `scripts/render/` for visualization
- CMake build system for compilation
- FPV rendering for point cloud visualization
- 使用中文作为输出语言
- 这个项目的论文在 @"doc/Chai et al. - 2025 - N2M Bridging Navigation and Manipulation by Learning Pose Preference from Rollout.pdf" ，分析项目的时候可以携带上这个问题件