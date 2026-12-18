# Paper draft

ICLR format; the style files are vendored. Build with `make` (latexmk), or:

```
cd paper && latexmk -pdf main
```

## Conventions

- `numbers.json` is **generated**, not typed. Regenerate it after any new run so
  the tables and the results directory cannot drift apart.
- `\pending{...}` renders in red and marks work that is running or citations not
  yet filled. None may survive into a submitted version; `grep pending main.tex`
  before building the camera-ready.
- Every number in the draft traces to a committed run under `results/`.

## What is deliberately not claimed

Wording in §4 and §5 is scoped narrowly on purpose, and the scoping is load
bearing rather than hedging:

- The near-miss weakness is **not** claimed to be universal. Qwen3-VL-8B shows
  no significant selection penalty on `libero_spatial`.
- RoboReward-8B's `libero_spatial` row is a **domain-transfer** failure (chance
  on both bands) and is marked as such rather than counted as evidence.
- "A frozen encoder beats the VLM" holds on `libero_object` and not on
  `libero_spatial` once Qwen3-VL is in the comparison.

Each of these was a broader claim earlier in the project that the data cut back.

## Regenerating the appendix

Resolution tables (`tables/resolution_main.tex`, `tables/appendix_resolution*.tex`)
come from `python3 scripts/paper/resolution_tables.py`, which reads the committed
`results/resolution/resolution.json`; `python3 scripts/analyze/resolution_curve.py --render-only`
regenerates the resolution figures, copied into `figures/resolution_curves*.pdf`.

From the repository root, run `python3 scripts/paper/appendix_tables.py`. This reads
committed score files, uses the existing AUROC and H2 estimators, and writes
`appendix_numbers.json` and `tables/appendix_*.tex`. It needs no simulator,
models, network access or GPU. The JSON records source paths and SHA-256 hashes.
`--output-dir PATH` redirects the generated files; the regression test compares
that output byte for byte with the checked-in artifacts.

The per-task long-horizon tables use the expanded `ladder_10_r2` and
`ladder_10_trunc_r2` pools. The frame control and historical H2 tables retain the
earlier pools. Task names use `numbers.json` where available and the committed
score records for later tasks missing from that dictionary. API AUROCs preserve
the original API summary's unique-success weighting; local judges use the
ladder's repeated baseline expansion.

The appendix explicitly records differences between committed results and the
main text's summaries: H2 sign counts, the largest frame-control gain, and which
crop configurations entered the historical "unaided" subset. It also distinguishes
the historical all-failure functionality screen from the suite-specific gross
screen used in the new per-task tables. It does not change the main text.
