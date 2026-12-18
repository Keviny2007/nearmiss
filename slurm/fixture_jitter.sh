#!/bin/bash
#SBATCH --job-name=nm-jitter
#SBATCH --output=logs/jitter_%j.out
#SBATCH --error=logs/jitter_%j.err
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-debug
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
.venv/bin/python scripts/analyze/fixture_jitter.py
echo "JITTER_EXIT exit=$?"
