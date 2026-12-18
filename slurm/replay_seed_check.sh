#!/bin/bash
#SBATCH --job-name=nm-seedcheck
#SBATCH --output=logs/seedcheck_%j.out
#SBATCH --error=logs/seedcheck_%j.err
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-debug
# What makes a replay vary? Predicate only; EGL still needs a GPU.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
SUITE="${SUITE:?set SUITE}"
CONDITIONS="${CONDITIONS:-seed}"
.venv/bin/python scripts/generate/replay_seed_check.py --suite "${SUITE}" --conditions "${CONDITIONS}" \
    --datasets "data/libero_hdf5/${SUITE}" ${EXTRA:-} \
    --out "results/replay_seed_check/${SUITE}_${CONDITIONS}.jsonl"
echo "SEEDCHECK_DONE exit=$?"
