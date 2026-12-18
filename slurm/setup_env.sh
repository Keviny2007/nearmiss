#!/bin/bash
#SBATCH --job-name=nm-setup
#SBATCH --output=logs/setup_%j.out
#SBATCH --error=logs/setup_%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=batch
# ---------------------------------------------------------------------------
# Fresh-copy bootstrap on a compute node rather than the login node: the main
# venv (torch from cu128 first, see README), the sim stack pinned to the
# versions .venv-policy records, the LIBERO checkout, and demo HDF5s.
#   SUITE (default libero_spatial), NTASKS (default 1)
# ---------------------------------------------------------------------------
set -euo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
cd "${SLURM_SUBMIT_DIR}"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.8.0' 'torchvision==0.23.0'
.venv/bin/pip install -q -e '.[dev,plot]'
.venv/bin/pip install -q 'robosuite==1.4.1' 'mujoco==3.2.3' 'bddl==3.6.0' 'easydict==1.13' \
    'gym==0.26.2' 'h5py' 'pyyaml' 'pillow'

[ -d LIBERO ] || git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git LIBERO

bash scripts/generate/fetch_libero_hdf5.sh "${SUITE:-libero_spatial}" "${NTASKS:-1}"
.venv/bin/python scripts/generate/list_tasks.py LIBERO "${SUITE:-libero_spatial}"
echo "SETUP_DONE"
