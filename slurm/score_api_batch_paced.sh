#!/bin/bash
#SBATCH --job-name=nm-apib-paced
#SBATCH --output=logs/apib_paced_%j.out
#SBATCH --error=logs/apib_paced_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=batch
# Batch scoring paced under a spend-rate limit. A Gemini API project on usage
# tier 1 may spend $10 per rolling 10 minutes; requests past that fail (inside a
# batch with FAILED_PRECONDITION, at submission with 429 RESOURCE_EXHAUSTED).
#
# CHUNKS is a directory of score_api_batch.py --ids files named
# <prompt>__<k>.json. Each chunk is submitted only after the previous one has
# finished and WAIT seconds have passed, so keep a chunk's cost well under the
# limit. A chunk whose submission is refused is retried after WAIT seconds, and
# one that died after its batch was created is resumed from its state file.
# Every chunk writes its own score files under OUT/<chunk name>; merge them into
# the main run afterwards.
set -uo pipefail
module load python/3.11.11-5e66
cd "${SLURM_SUBMIT_DIR}"
WAIT=${WAIT:-660}
echo "model=${MODEL:?} chunks=${CHUNKS:?} out=${OUT:?} wait=${WAIT} data=${DATA:?}"
sleep "${FIRST_WAIT:-0}"
for f in "${CHUNKS}"/*.json; do
  name=$(basename "$f" .json)
  prompt=${name%%__*}
  ok=0
  for attempt in 1 2 3 4; do
    resume=""
    [ -f "${OUT}/${name}/batch_state_${name}.json" ] && resume="--resume"
    echo "$(date '+%F %T') chunk ${name} (prompt ${prompt}) attempt ${attempt} ${resume}"
    if .venv/bin/python scripts/score/score_api_batch.py --model "${MODEL}" --prompt "${prompt}" \
        --data ${DATA} --out "${OUT}/${name}" --tag "${name}" --ids "$f" --poll 30 ${resume}; then
      ok=1; break
    fi
    echo "$(date '+%F %T') chunk ${name}: attempt ${attempt} failed; waiting ${WAIT}s"
    sleep "${WAIT}"
  done
  [ "$ok" = 1 ] || echo "CHUNK_FAILED ${name}"
  sleep "${WAIT}"
done
echo "PACED_DONE"
