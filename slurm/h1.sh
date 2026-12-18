#!/bin/bash
#SBATCH --job-name=nm-h1
#SBATCH --output=logs/h1_%j.out
#SBATCH --error=logs/h1_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=gpu
# ---------------------------------------------------------------------------
# H1: the discrimination asymmetry, on real LIBERO frames with a real VLM.
#
# Four runs in one job so the queue wait is paid once:
#   1. 7B zero-shot  — the primary result
#   2. 7B rubric     — does naming the geometric predicate close the gap? If it
#                      does and zero-shot does not, the failure is one of
#                      prompting rather than perception: a different, smaller
#                      paper, and worth knowing immediately (§4.3)
#   3. 7B shuffled   — degraded control. Destroying temporal order should hurt.
#                      If it does not, the model was never using the trajectory
#   4. 3B zero-shot  — is the asymmetry scale-dependent?
# ---------------------------------------------------------------------------
set -uo pipefail

module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"

export HF_HOME="${HOME}/scratch/nearmiss/data/cache/hf"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

DATA=data/libero_spatial_image
N=${N_EPISODES:-40}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Preflight. Without this the job cheerfully runs all four variants against a
# broken CUDA build and burns the whole allocation producing four identical
# stack traces — which is exactly what happened on the first attempt, where a
# torch wheel built for a newer CUDA than the node's driver failed at model
# load. Fail once, immediately, with the version numbers needed to fix it.
.venv/bin/python -c "
import sys, torch
print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit('PREFLIGHT FAILED: torch cannot see a GPU')
torch.zeros(8, device='cuda') @ torch.zeros(8, 8, device='cuda')
print('preflight ok:', torch.cuda.get_device_name(0))
" || {
    echo "PREFLIGHT FAILED — not running the sweep."
    echo "Almost always a bad node rather than a bad environment: the GPU nodes are"
    echo "shared, and one whose GPU is wedged fails CUDA init for everything."
    echo "Resubmit excluding it:  sbatch --exclude=$(hostname -s) slurm/h1.sh"
    exit 1
}

# Let the preflight's CUDA context tear down before the first scorer starts.
# Without this the first variant can die with a transient "CUDA driver
# initialization failed" while every later variant runs fine — which is exactly
# what happened on job 4367396, costing the primary result a rerun.
sleep 10

for spec in "qwen25vl_7b_zs:" "qwen25vl_7b_zs:binary" "qwen25vl_7b_zs:rubric" "qwen25vl_7b_f1:" "qwen25vl_7b_shuf:" "qwen25vl_3b_zs:"; do
    variant="${spec%%:*}"
    prompt="${spec##*:}"
    echo "=============================================================="
    echo "RUN variant=${variant} prompt=${prompt:-default}"
    echo "=============================================================="
    if [ -n "$prompt" ]; then
        .venv/bin/python scripts/pilot/h1_experiment.py --data "$DATA" --episodes "$N" \
            --variant "$variant" --prompt "$prompt" --out results/h1
    else
        .venv/bin/python scripts/pilot/h1_experiment.py --data "$DATA" --episodes "$N" \
            --variant "$variant" --out results/h1
    fi
    echo "exit=$?"
done

echo "ALL RUNS COMPLETE"
