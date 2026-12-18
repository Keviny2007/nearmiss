#!/bin/bash
#SBATCH --job-name=nm-h1one
#SBATCH --output=logs/h1one_%j.out
#SBATCH --error=logs/h1one_%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
# ---------------------------------------------------------------------------
# Re-run a single H1 variant. Set VARIANT (and optionally PROMPT, N_EPISODES).
#   VARIANT=qwen25vl_7b_zs sbatch slurm/h1_one.sh
# ---------------------------------------------------------------------------
set -uo pipefail

module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"

export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

VARIANT="${VARIANT:-qwen25vl_7b_zs}"
PROMPT="${PROMPT:-}"
N="${N_EPISODES:-40}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

.venv/bin/python -c "
import sys, torch
print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit('PREFLIGHT FAILED: torch cannot see a GPU')
print('preflight ok:', torch.cuda.get_device_name(0))
" || { echo "PREFLIGHT FAILED"; exit 1; }

# The preflight process must fully release its CUDA context before the scorer
# starts, or the next process can hit a transient "CUDA driver initialization
# failed". The scorer retries too, but not paying for a retry is cheaper.
sleep 10

echo "RUN variant=${VARIANT} prompt=${PROMPT:-default}"
if [ -n "$PROMPT" ]; then
    .venv/bin/python scripts/pilot/h1_experiment.py --data data/libero_spatial_image \
        --episodes "$N" --variant "$VARIANT" --prompt "$PROMPT" --out results/h1
else
    .venv/bin/python scripts/pilot/h1_experiment.py --data data/libero_spatial_image \
        --episodes "$N" --variant "$VARIANT" --out results/h1
fi
echo "DONE exit=$?"
