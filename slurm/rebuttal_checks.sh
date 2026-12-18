#!/bin/bash
#SBATCH --job-name=nm-checks
#SBATCH --output=logs/checks_%j.out
#SBATCH --error=logs/checks_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=batch
# The reviewer analyses, from saved score files only. Safe to rerun; each section
# overwrites its own entry in the output file.
set -uo pipefail
module load python/3.11.11-5e66
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python scripts/analyze/rebuttal_checks.py --n-boot 2000 --n-splits 500 ${EXTRA:-}
echo "CHECKS_DONE exit=$?"
