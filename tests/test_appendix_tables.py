"""The appendix must regenerate from the checked-in CPU-only analysis inputs."""
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_appendix_regenerates_committed_tables(tmp_path):
    subprocess.run([sys.executable, str(ROOT / 'scripts/paper/appendix_tables.py'),
                    '--output-dir', str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    # The resolution tables share the appendix_ prefix but come from the
    # resolution generator; regenerate them into the same directory.
    subprocess.run([sys.executable, str(ROOT / 'scripts/paper/resolution_tables.py'),
                    '--output-dir', str(tmp_path / 'tables')], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    generated = sorted((tmp_path / 'tables').glob('*.tex'))
    committed = sorted(p for p in (ROOT / 'paper/tables').glob('*.tex')
                       if p.name.startswith(('appendix_', 'resolution_')))
    assert [p.name for p in generated] == [p.name for p in committed]
    for a, b in zip(generated, committed):
        assert a.read_bytes() == b.read_bytes(), a.name
    assert (tmp_path / 'appendix_numbers.json').read_bytes() == (ROOT / 'paper/appendix_numbers.json').read_bytes()
    data = json.loads((tmp_path / 'appendix_numbers.json').read_text())
    appendix = (ROOT / 'paper/main.tex').read_text().split('\\appendix\n', 1)[1]
    for name in re.findall(r'\\input\{tables/([^}]+)\}', appendix):
        assert (tmp_path / 'tables' / (name + '.tex')).is_file()
    assert '\\pending{' not in appendix
    assert len(data['ladder']) == 33
    assert len({r['suite'] for r in data['per_task']}) == 5
    for suite in ['libero_10', 'libero_10_trunc']:
        assert {r['task_id'] for r in data['per_task'] if r['suite'] == suite} == set(range(10))
    assert len(data['h2_controls']['cells']) == 35
    assert len(data['frame_budget']) == 8
    assert all((ROOT / source).is_file() for source in data['source_sha256'])
