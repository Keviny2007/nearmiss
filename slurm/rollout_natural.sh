#!/bin/bash
#SBATCH --job-name=nm-natural
#SBATCH --output=logs/natural_%j.out
#SBATCH --error=logs/natural_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# Amendment 4: 10 tasks x 12 demos = 120 attempts. The budget is attempts, so
# these defaults ARE the preregistration; override only for the --probe /
# --limit instrument checks, never to top up a seen yield.
OUT="${OUT:-data/natural/libero_10}"
EXTRA="${EXTRA:-}"

echo "out=${OUT} extra=${EXTRA:-<none>}"

.venv-policy/bin/python -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('PREFLIGHT FAILED: no GPU')
print('preflight ok:', torch.cuda.get_device_name(0))
import transformers; print('transformers', transformers.__version__)
" || { echo "PREFLIGHT FAILED"; exit 1; }

if [ -z "${EXTRA}" ] && [ -e "${OUT}/index.json" ]; then
    echo "FATAL: ${OUT}/index.json already exists — the harvest is one job, run"
    echo "once (Amendment 4 \$3). Move it aside rather than appending to it."
    exit 1
fi

.venv-policy/bin/python scripts/generate/rollout_natural.py --out "${OUT}" ${EXTRA}
echo "NATURAL_DONE exit=$?"
