#!/bin/bash
#SBATCH --job-name=nm-sweep
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
# Predicate-only replays: rendering is off, so any GPU will do (EGL still needs one).
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

SUITE="${SUITE:?set SUITE}"
TASK_IDS="${TASK_IDS:?set TASK_IDS}"
OUT="${OUT:-results/dense_sweep/${SUITE}_$(echo ${TASK_IDS} | tr ' ' '-').jsonl}"
echo "suite=${SUITE} tasks=${TASK_IDS} demos=${N_DEMOS:-5} out=${OUT}"
.venv/bin/python scripts/generate/dense_sweep.py \
    --suite "${SUITE}" --datasets "data/libero_hdf5/${SUITE}" \
    --task-ids ${TASK_IDS} --n-demos "${N_DEMOS:-5}" --out "${OUT}" ${EXTRA:-}
rc=$?
echo "SWEEP_DONE exit=${rc}"
exit "${rc}"
