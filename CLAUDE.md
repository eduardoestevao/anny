# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Anny is a differentiable human body mesh model in PyTorch, based on MakeHuman (MPFB2). It models human body shapes from infants to elders using a common topology and parameter space. Published by NAVER Corporation (arXiv:2511.03589).

## Development Commands

```bash
# Install (development, from source root)
PYTHONPATH=src  # already set in .env

# Run all tests
pytest test/

# Run a single test file
pytest test/test_skinning.py

# Run a specific test
pytest test/test_skinning.py::TestSkinning::test_lbs

# Interactive demo (requires gradio)
python -m anny.examples.interactive_demo

# Mesh fitting example
python -m anny.examples.fit_to_mesh
```

No explicit linting/formatting configuration exists in the project.

## Architecture

### Model Hierarchy

The core inheritance chain:

```
RiggedModelWithLinearBlendShapes (models/rigged_model.py)
  └── RiggedModelWithPhenotypeParameters (models/phenotype.py)
        └── Created via factory functions in models/full_model.py
```

Factory functions in `src/anny/__init__.py`:
- `create_fullbody_model()` — full body with customizable rigging/topology
- `create_hand_model(side)` — single hand
- `create_head_model()` — head with facial expressions

### Key Modules

- **models/full_model.py** — Model construction: loads blend shape targets from MPFB2 data, assembles skeleton, creates phenotype parameters, handles alternative topologies
- **models/rigged_model.py** — Base `nn.Module` that holds skeleton, skinning weights, blend shapes; forward pass computes posed vertices
- **models/phenotype.py** — Wraps rigged model with phenotype parameters (gender, age, muscle, weight, height, proportions); maps phenotype values to blend shape interpolation
- **skinning/** — Three skinning methods: Linear Blend Skinning (LBS), Dual Quaternion Skinning (DQS), NVIDIA Warp LBS (GPU kernel)
- **utils/kinematics.py** — Forward kinematics with kinematic propagation fronts; multiple pose parameterizations (world frame, root-relative, local frame)
- **parameters_regressor.py** — Fits model to target meshes via iterative pose & phenotype optimization using finite-difference Jacobian
- **anthropometry.py** — Body measurements (height, waist, volume, BMI, mass)
- **paths.py** — Cache directory management; default `~/.cache/anny/`, configurable via `ANNY_CACHE_DIR` env var

### Data Flow

1. Phenotype parameters (gender, age, etc.) → interpolated blend shape weights
2. Blend shape weights → vertex offsets applied to base mesh
3. Pose parameters → joint rotations via forward kinematics
4. Skinning (LBS/DQS/Warp) → final posed vertex positions

### Topology Support

- **Default (MakeHuman)** — 14,672 vertices
- **SMPL-X compatible** — for interop (non-commercial, auto-downloaded)
- **Custom topologies** — via `models/retopology.py`, automatic skinning weight interpolation

### Blend Shape Data

All blend shape targets live under `src/anny/data/mpfb2/targets/` as `.target` files organized by body part. These are procedural MakeHuman targets loaded at model creation time.

## License Notes

- Code: Apache 2.0
- MakeHuman assets (`data/mpfb2/`): CC0 1.0
- SMPL-X topology: non-commercial only (downloaded separately to cache)
