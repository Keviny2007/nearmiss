#!/bin/bash
# Fetch a LeRobot LIBERO dataset by direct HTTP (no huggingface_hub dependency).
# Usage: fetch_libero.sh [dataset] [n_chunks]
set -euo pipefail

DATASET="${1:-lerobot/libero_spatial_image}"
NCHUNKS="${2:-3}"
BASE="https://huggingface.co/datasets/${DATASET}/resolve/main"
DEST="${HOME}/scratch/nearmiss/data/$(basename "$DATASET")"

mkdir -p "${DEST}/meta" "${DEST}/data/chunk-000"
cd "${DEST}"

echo "fetching meta ..."
for f in info.json stats.json tasks.parquet; do
    curl -sL --fail -o "meta/${f}" "${BASE}/meta/${f}" && echo "  meta/${f}" || echo "  meta/${f} MISSING"
done

# episodes metadata lives in a subdirectory whose layout varies by version
curl -s "https://huggingface.co/api/datasets/${DATASET}/tree/main/meta/episodes" \
    | tr ',' '\n' | grep '"path"' | sed 's/.*"path":"//;s/".*//' > /tmp/nm_eplist.txt || true
while read -r p; do
    [ -z "$p" ] && continue
    mkdir -p "$(dirname "$p")"
    curl -sL --fail -o "$p" "${BASE}/${p}" && echo "  $p" || true
done < /tmp/nm_eplist.txt

echo "fetching ${NCHUNKS} data chunks (~100MB each) ..."
i=0
while [ "$i" -lt "$NCHUNKS" ]; do
    n=$(printf "%03d" "$i")
    if [ -s "data/chunk-000/file-${n}.parquet" ]; then
        echo "  file-${n}.parquet already present"
    else
        curl -sL --fail -o "data/chunk-000/file-${n}.parquet" \
            "${BASE}/data/chunk-000/file-${n}.parquet" && echo "  file-${n}.parquet" || echo "  file-${n} FAILED"
    fi
    i=$((i + 1))
done

echo "--- done ---"
du -sh "${DEST}"
find "${DEST}" -type f | head -20
