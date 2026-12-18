#!/bin/bash
#SBATCH --job-name=nm-h2
#SBATCH --output=logs/h2_%j.out
#SBATCH --error=logs/h2_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
# ---------------------------------------------------------------------------
# Score the boundary-crossing sweep, then run the H2 tests on it (§4.4).
# ---------------------------------------------------------------------------
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

.venv/bin/python -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('PREFLIGHT FAILED: no GPU')
print('preflight ok:', torch.cuda.get_device_name(0))
" || { echo "PREFLIGHT FAILED — resubmit with --exclude=$(hostname -s)"; exit 1; }
sleep 10

for spec in "qwen25vl_7b_zs:" "qwen25vl_7b_zs:binary"; do
    v="${spec%%:*}"; pr="${spec##*:}"
    echo "=== SCORING ${v} ${pr:-default} ==="
    if [ -n "$pr" ]; then
        .venv/bin/python scripts/score/score_scripted.py --variant "$v" --prompt "$pr"
    else
        .venv/bin/python scripts/score/score_scripted.py --variant "$v"
    fi
done

for f in results/scripted/scores_*.json; do
    echo "=== H2 on $(basename "$f") ==="
    .venv/bin/python scripts/analyze/h2_experiment.py --scores "$f"
done
echo "H2_DONE"
