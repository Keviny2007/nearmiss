#!/bin/bash
#SBATCH --job-name=nm-diag
#SBATCH --output=logs/diag_%j.out
#SBATCH --error=logs/diag_%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name --format=csv,noheader
sleep 5
.venv/bin/python scripts/score/diagnose_readout.py "${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}" data/libero_spatial_image "${N_EP:-8}"
echo "DIAG_DONE exit=$?"
