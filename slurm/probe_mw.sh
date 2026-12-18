#!/bin/bash
#SBATCH --job-name=nm-probemw
#SBATCH --output=logs/probemw_%j.out
#SBATCH --error=logs/probemw_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
.venv-mw/bin/python scripts/generate/probe_metaworld.py
echo "PROBEMW_DONE exit=$?"
