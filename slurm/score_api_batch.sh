#!/bin/bash
#SBATCH --job-name=nm-apib
#SBATCH --output=logs/apib_%j.out
#SBATCH --error=logs/apib_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=batch
# Claude (Message Batches API) or Gemini (Batch API; MODEL=gemini-...): submits,
# waits (most batches end within hours; Claude's limit is 24 h, Gemini's 48 h),
# then writes score files. Resume a killed job with EXTRA="--resume" and the
# same TAG.
set -uo pipefail
module load python/3.11.11-5e66
cd "${SLURM_SUBMIT_DIR}"
echo "model=${MODEL:-claude-opus-5-5} prompt=${PROMPT:?} tag=${TAG:?} out=${OUT:?} data=${DATA:?}"
.venv/bin/python scripts/score/score_api_batch.py --model "${MODEL:-claude-opus-5-5}" \
    --prompt "${PROMPT}" --data ${DATA} --out "${OUT}" --tag "${TAG}" ${EXTRA:-}
echo "APIB_DONE exit=$?"
