#!/bin/bash
#SBATCH --job-name=nm-noise
#SBATCH --output=logs/noise_%j.out
#SBATCH --error=logs/noise_%j.err
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-debug
# Repeat replays at the dense sweep's own magnitudes. Predicate only; EGL still needs a GPU.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
SUITE="${SUITE:?set SUITE}"
TASK_IDS="${TASK_IDS:?set TASK_IDS}"
.venv/bin/python scripts/generate/replay_noise.py --suite "${SUITE}" \
    --datasets "data/libero_hdf5/${SUITE}" --task-ids ${TASK_IDS} \
    --out "results/replay_noise/${SUITE}_$(echo ${TASK_IDS} | tr ' ' '-').jsonl"
echo "NOISE_DONE exit=$?"
