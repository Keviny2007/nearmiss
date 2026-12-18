#!/bin/bash
#SBATCH --job-name=nm-day0
#SBATCH --output=logs/day0_%j.out
#SBATCH --error=logs/day0_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
# ---------------------------------------------------------------------------
# The day-zero pilot (§4.0). Two hours, no simulator — LIBERO demo files already
# carry rendered frames, and truncation near-misses need nothing else.
#
# Run this before building anything. The output plot is the single best artifact
# for a first email to a PhD student.
# ---------------------------------------------------------------------------
set -euo pipefail

module load python/3.11.11-5e66 cuda/12.9.0-cinr
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"

python scripts/pilot/day_zero_pilot.py \
    --demos "${LIBERO_DATASETS:-$HOME/scratch/nearmiss/data/libero/libero_spatial}" \
    --n 20 \
    --variant qwen25vl_7b_zs \
    --out results/day_zero
