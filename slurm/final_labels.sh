#!/bin/bash
#SBATCH --job-name=nm-final
#SBATCH --output=logs/final_%j.out
#SBATCH --error=logs/final_%j.err
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-debug
# Replays each rollout of a pool to record whether it ended in success. Predicate only; EGL still needs a GPU.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
SUITE="${SUITE:?set SUITE}"
POOL="${POOL:?set POOL}"
TASK_IDS="${TASK_IDS:?set TASK_IDS}"
.venv/bin/python scripts/generate/final_state_labels.py --suite "${SUITE}" --pool "${POOL}" \
    --datasets "data/libero_hdf5/${SUITE}" --task-ids ${TASK_IDS} \
    --out "results/final_labels/${POOL}_$(echo ${TASK_IDS} | tr ' ' '-').jsonl" \
    --max-minutes "${MAX_MINUTES:-54}" ${EXTRA:-}
rc=$?
echo "FINAL_DONE exit=${rc}"
exit "${rc}"
