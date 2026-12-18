#!/bin/bash
#SBATCH --job-name=nm-percept
#SBATCH --output=logs/percept_%j.out
#SBATCH --error=logs/percept_%j.err
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-debug
# Pixel-level size of near-misses. The GPU is only for building LIBERO's env (EGL)
# to read each task's camera matrix; the rest reads saved frames.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
.venv/bin/python scripts/analyze/perceptibility.py ${EXTRA:-}
echo "PERCEPT_DONE exit=$?"
