#!/bin/bash
#SBATCH --job-name=nm-video
#SBATCH --output=logs/video_%j.out
#SBATCH --error=logs/video_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
# Replays and renders whole episodes for part 2 of the human labelling study.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr ffmpeg/7.1-7dmq
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
SUITE="${SUITE:?set SUITE}"
.venv/bin/python scripts/generate/render_label_videos.py --suite "${SUITE}" \
    --datasets "data/libero_hdf5/${SUITE}" --report "results/human_labels/video_report_${SUITE}.jsonl" ${EXTRA:-}
rc=$?
echo "VIDEO_DONE exit=${rc}"
exit "${rc}"
