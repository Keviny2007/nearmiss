#!/usr/bin/env python3
"""Which benchmark task ids have demo files on disk?

The HDF5 filenames follow the BDDL stems, which are alphabetical, while the
benchmark's task ids are a separate ordering. Downloading "the first three
files" therefore does not give you task ids 0, 1, 2 — which is how a generation
run died on task 1 with a missing file.
"""

import os
import sys
from pathlib import Path


from nearmiss.envs.libero import ensure_libero_config

ensure_libero_config(sys.argv[1] if len(sys.argv) > 1 else "LIBERO")

from libero.libero import benchmark  # noqa: E402

suite_name = sys.argv[2] if len(sys.argv) > 2 else "libero_spatial"
data_dir = Path(sys.argv[3] if len(sys.argv) > 3 else f"data/libero_hdf5/{suite_name}")

suite = benchmark.get_benchmark_dict()[suite_name]()
have = set(os.listdir(data_dir)) if data_dir.exists() else set()

present = []
for i in range(suite.n_tasks):
    stem = os.path.splitext(suite.get_task(i).bddl_file)[0]
    fname = stem + "_demo.hdf5"
    ok = fname in have
    if ok:
        present.append(i)
    print(f"{i:>3} {'HAVE' if ok else ' -- '}  {stem[:72]}")

print()
print("task ids with demos:", " ".join(map(str, present)) or "(none)")
