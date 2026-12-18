#!/bin/bash
#SBATCH --job-name=nm-api
#SBATCH --output=logs/api_%j.out
#SBATCH --error=logs/api_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=batch
# Hosted judges (GPT-5.5, Claude): CPU only. Keys come from the repo-root .env
# and are never printed or written to results.
set -uo pipefail
module load python/3.11.11-5e66
cd "${SLURM_SUBMIT_DIR}"
MODEL="${MODEL:?set MODEL, e.g. gpt-5.5 or claude-opus-5-5}"
DATA="${DATA:?set DATA to space-separated pool directories}"
echo "model=${MODEL} data=${DATA} out=${OUT:-results/api_anchors_v2} limit=${LIMIT:-all}"
.venv/bin/python scripts/score/score_api.py --model "${MODEL}" --data ${DATA} \
    --out "${OUT:-results/api_anchors_v2}" --workers "${WORKERS:-8}" ${LIMIT:+--limit ${LIMIT}}
echo "API_DONE exit=$?"
