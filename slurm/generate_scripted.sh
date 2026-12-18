#!/bin/bash
#SBATCH --job-name=nm-gen
#SBATCH --output=logs/gen_%j.out
#SBATCH --error=logs/gen_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

# Suite is a variable, not a hardcoded default. Every argument used to be fixed
# in this file and "$@" was not forwarded, so `sbatch slurm/generate_scripted.sh
# --suite libero_object` silently regenerated libero_spatial into the existing
# output directory instead — the extra flags went nowhere and the job looked
# like it was doing what was asked.
SUITE="${SUITE:-libero_spatial}"
DATASETS="${DATASETS:-data/libero_hdf5/${SUITE}}"
OUT="${OUT:-data/scripted/${SUITE}}"
# Failure family. Silently defaulting this is the same defect SUITE had:
# the job runs, produces a full dataset, and it is the wrong one.
PERT="${PERT:-terminal_offset}"

echo "suite=${SUITE} datasets=${DATASETS} out=${OUT} perturbation=${PERT} tasks=${TASK_IDS:-0 2 4} demos=${N_DEMOS:-20}"
if [ ! -d "${DATASETS}" ]; then
    echo "FATAL: datasets dir ${DATASETS} does not exist"; exit 1
fi
if [ -e "${OUT}/index.json" ]; then
    echo "FATAL: ${OUT}/index.json already exists — refusing to overwrite an"
    echo "existing pool. Move it aside or set OUT to a new directory."
    exit 1
fi

.venv/bin/python scripts/generate/generate_scripted.py \
    --suite "${SUITE}" --datasets "${DATASETS}" --out "${OUT}" \
    --perturbation "${PERT}" \
    --task-ids ${TASK_IDS:-0 2 4} --n-demos "${N_DEMOS:-20}" \
    ${DEMO_OFFSET:+--demo-offset "${DEMO_OFFSET}"} \
    ${GEN_ARGS:-}  # e.g. GEN_ARGS="--camera robot0_eye_in_hand" or "--direction 0 1 0"
echo "GEN_DONE exit=$?"
