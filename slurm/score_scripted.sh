#!/bin/bash
#SBATCH --job-name=nm-scorescr
#SBATCH --output=logs/scorescr_%j.out
#SBATCH --error=logs/scorescr_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for spec in "qwen25vl_7b_zs:" "qwen25vl_7b_zs:binary"; do
    v="${spec%%:*}"; pr="${spec##*:}"
    echo "=== RUN ${v} ${pr:-default} ==="
    if [ -n "$pr" ]; then
        .venv/bin/python scripts/score/score_scripted.py --variant "$v" --prompt "$pr"
    else
        .venv/bin/python scripts/score/score_scripted.py --variant "$v"
    fi
done
echo "SCORE_DONE"
