#!/bin/bash
#SBATCH --job-name=nm-probe
#SBATCH --output=logs/repairprobe_%j.out
#SBATCH --error=logs/repairprobe_%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/score/repair_baselines.py probe
echo "PROBE_DONE exit=$?"
