"""Render the committed evidence without inference and guard artifact contracts."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_committed_results_render_deterministically(tmp_path):
    pytest.importorskip("matplotlib")
    output = tmp_path / "figures"
    env = {**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}
    command = [sys.executable, str(ROOT / "scripts/paper/paper_figures.py"), "--out", str(output)]
    subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True)
    names = {"bon_retention", "bon_retention_spatial_ladder",
             "bon_retention_object_ladder", "repair_transfer", "construction",
             "task_variance", "task_scatter"}
    assert {p.stem for p in output.glob("*.pdf")} == names
    assert {p.stem for p in output.glob("*.png")} == names
    for name in names:
        data = (output / f"{name}.pdf").read_bytes()
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", data)
        assert box, name
        assert float(box[1]) == 5.5 * 72, name
        assert b"/FontFile2" in data, "TrueType fonts must be embedded"
        assert b"/Subtype /Image" not in data, "PDF marks must remain vector"
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    captions = (output / "CAPTIONS.md").read_text()
    assert captions.count(r"\caption{") == len(names)
    assert "results/repair_analysis.json: binary.held_out.delta_near_ci" in captions
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    assert before == after, "Repeated renders must be byte-identical, including PDFs"
