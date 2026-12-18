#!/bin/bash
#SBATCH --job-name=nm-genmw
#SBATCH --output=logs/genmw_%j.out
#SBATCH --error=logs/genmw_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

OUT="${OUT:-data/scripted/metaworld}"
if [ -e "${OUT}/index.json" ]; then
    echo "FATAL: ${OUT}/index.json already exists — refusing to overwrite a pool."
    exit 1
fi
.venv-mw/bin/python scripts/generate/generate_metaworld.py --out "${OUT}" --n-seeds "${N_SEEDS:-12}"
echo "GENMW_DONE exit=$?"
