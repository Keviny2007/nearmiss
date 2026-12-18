#!/bin/bash
#SBATCH --job-name=nm-ovframes
#SBATCH --output=logs/ovframes_%j.out
#SBATCH --error=logs/ovframes_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
# Final frames of a few instances at chosen boundary multiples, for the overview
# figure. GPU only for MUJOCO_GL=egl.  TASK_IDS (required), N_DEMOS (default 3)
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

.venv/bin/python scripts/generate/render_overview_frames.py \
    --suite "${SUITE:-libero_spatial}" --datasets "data/libero_hdf5/${SUITE:-libero_spatial}" \
    --task-ids ${TASK_IDS:?set TASK_IDS} --n-demos "${N_DEMOS:-3}"
echo "OVFRAMES_DONE exit=$?"
