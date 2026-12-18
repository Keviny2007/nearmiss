#!/bin/bash
#SBATCH --job-name=nm-diagint
#SBATCH --output=logs/diagint_%j.out
#SBATCH --error=logs/diagint_%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
.venv/bin/python scripts/generate/diagnose_intervention.py --task-id "${TASK_ID:-0}" --n-demos "${N_DEMOS:-3}"
echo "DIAGINT_DONE exit=$?"
