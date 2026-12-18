#!/bin/bash
#SBATCH --job-name=nm-probe
#SBATCH --output=logs/probe_%j.out
#SBATCH --error=logs/probe_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/score/probe_model.py --model "${MODEL}" --prompt "${PROMPT:-binary}" ${DESCRIBE:+--describe} ${NFRAMES:+--n-frames $NFRAMES}
echo "PROBE_DONE exit=$?"
