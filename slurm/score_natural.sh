#!/bin/bash
#SBATCH --job-name=nm-scorenat
#SBATCH --output=logs/scorenat_%j.out
#SBATCH --error=logs/scorenat_%j.err
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

DATA="${DATA:-data/natural/libero_10}"
SCRIPTED="${SCRIPTED:-data/scripted/libero_10_r2}"
OUT="${OUT:-results/natural_10}"
echo "data=${DATA} scripted=${SCRIPTED} out=${OUT} only=${ONLY:-<r2 default>}"

.venv/bin/python -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('PREFLIGHT FAILED: no GPU')
print('preflight ok:', torch.cuda.get_device_name(0))
" || { echo "PREFLIGHT FAILED"; exit 1; }

.venv/bin/python scripts/score/score_natural.py \
    --data "${DATA}" --scripted "${SCRIPTED}" --out "${OUT}" ${ONLY:+--only ${ONLY}}
echo "SCORENAT_DONE exit=$?"
