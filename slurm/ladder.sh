#!/bin/bash
#SBATCH --job-name=nm-ladder
#SBATCH --output=logs/ladder_%j.out
#SBATCH --error=logs/ladder_%j.err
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

# Parameterised the same way generate_scripted.sh had to be: this file used to
# hardcode the data and output paths, so a second suite could not be scored
# without editing it.
SUITE="${SUITE:-libero_spatial}"
DATA="${DATA:-data/scripted/${SUITE}}"
OUT="${OUT:-results/ladder}"
echo "suite=${SUITE} data=${DATA} out=${OUT} only=${ONLY:-<all>}"

.venv/bin/python -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('PREFLIGHT FAILED: no GPU')
print('preflight ok:', torch.cuda.get_device_name(0))
" || { echo "PREFLIGHT FAILED — resubmit with --exclude=$(hostname -s)"; exit 1; }
sleep 10
.venv/bin/python scripts/score/score_ladder_scripted.py \
    --data "${DATA}" --out "${OUT}" ${ONLY:+--only ${ONLY}}
echo "LADDER_DONE exit=$?"
