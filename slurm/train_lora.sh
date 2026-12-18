#!/bin/bash
#SBATCH --job-name=nm-train
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

COND="${COND:?set COND=binary or COND=calibrated}"
.venv/bin/python -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('PREFLIGHT FAILED: no GPU')
import peft; print('preflight ok:', torch.cuda.get_device_name(0), 'peft', peft.__version__)
" || { echo "PREFLIGHT FAILED"; exit 1; }

.venv/bin/python scripts/score/train_judge_lora.py --condition "${COND}" \
    --seed "${SEED:-0}" --split "${SPLIT:-submission}"
echo "TRAIN_DONE exit=$?"
