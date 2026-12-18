#!/bin/bash
# Fetch original LIBERO demo HDF5s. Unlike the LeRobot parquet conversions these
# carry full MuJoCo sim states, which is what makes exact replay — and therefore
# the scripted arm (§4.1a) — possible at all.
#
# ~500-750MB per task. Usage: fetch_libero_hdf5.sh <suite> <n_tasks>
set -euo pipefail

SUITE="${1:-libero_spatial}"
NTASKS="${2:-3}"
REPO="yifengzhu-hf/LIBERO-datasets"
DEST="${HOME}/scratch/nearmiss/data/libero_hdf5/${SUITE}"
mkdir -p "$DEST"

curl -s "https://huggingface.co/api/datasets/${REPO}/tree/main/${SUITE}" \
    | tr ',' '\n' | grep '"path"' | sed 's/.*"path":"//;s/".*//' > /tmp/nm_h5list.txt

total=$(wc -l < /tmp/nm_h5list.txt)
echo "${SUITE}: ${total} tasks available, fetching ${NTASKS}"

i=0
while read -r p; do
    [ -z "$p" ] && continue
    [ "$i" -ge "$NTASKS" ] && break
    name=$(basename "$p")
    if [ -s "${DEST}/${name}" ]; then
        echo "  have ${name}"
    else
        echo "  fetching ${name}"
        curl -sL --fail -o "${DEST}/${name}" \
            "https://huggingface.co/datasets/${REPO}/resolve/main/${p}" \
            || { echo "    FAILED"; rm -f "${DEST}/${name}"; }
    fi
    i=$((i + 1))
done < /tmp/nm_h5list.txt

echo "--- done ---"
du -sh "$DEST"
ls -la "$DEST"
