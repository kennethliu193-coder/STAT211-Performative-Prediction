"""Check archived bytes and saved outcomes; does not run experiments."""
from pathlib import Path
import csv
import hashlib
import json
import tokenize
import zipfile

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'archive_manifest.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    path = ROOT / item['path']
    payload = path.read_bytes()
    assert len(payload) == item['bytes'], f"Size mismatch: {item['path']}"
    assert hashlib.sha256(payload).hexdigest() == item['sha256'], f"Hash mismatch: {item['path']}"

scripts = list(ROOT.rglob('*.py'))
for path in scripts:
    with tokenize.open(path) as handle:
        compile(handle.read(), str(path), 'exec')

def rows(path):
    with (ROOT / path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))

phase2 = rows('outputs/heterogeneity-pilot/phase2/outcome_counts.csv')
uniform = next(r for r in phase2 if float(r['p']) == 1 and float(r['epsilon']) == 30)
sparse = next(r for r in phase2 if float(r['p']) == .25 and float(r['epsilon']) == 30)
assert int(uniform['fixed']) == 12 and int(uniform['two_cycle']) == 0
assert int(sparse['fixed']) == 3 and int(sparse['two_cycle']) == 9

matched = rows('outputs/heterogeneity-pilot/extension/label_matched/summary.csv')
assert len(matched) == 98
mean5 = [r for r in matched if float(r['mu']) == 5]
assert len(mean5) == 14
assert len({r['histogram_sha256'] for r in mean5}) == 1
assert len({r['joint_counts'] for r in mean5}) == 1
assert next(r for r in mean5 if r['assignment'] == 'low_risk_within_label')['outcome'] == 'two_cycle'
assert next(r for r in mean5 if r['assignment'] == 'high_risk_within_label')['outcome'] == 'fixed'
assert sum(r['outcome'] == 'fixed' for r in mean5) == 13

followup = rows('work/mechanism_check/followup/summary.csv')
partial = next(r for r in followup if r['name'] == 'partial_deployment_0.2')
assert partial['outcome'] == 'fixed' and int(partial['updates']) == 51
assert float(partial['final_cold_raw_G_residual']) < 1e-6
plan = ROOT / 'work/mechanism_check/analysis_plan.json'
assert hashlib.sha256(plan.read_bytes()).hexdigest() == 'e6cd025f4015f55e08b93150d7f467c0df0ffacaecc1e4183f94c6ce447758f5'

arrays = list(ROOT.rglob('*.npz'))
for path in arrays:
    with zipfile.ZipFile(path) as saved:
        assert saved.testzip() is None, f'Corrupt NPZ: {path}'
raw = ROOT / 'work/heterogeneity/cs-training.csv'
if raw.exists():
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == '1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac'

print(json.dumps({'status': 'passed', 'files_verified': len(manifest['files']),
                  'python_files_compiled': len(scripts), 'npz_containers_checked': len(arrays),
                  'saved_main_results': 'passed', 'raw_data_present': raw.exists(),
                  'training_rerun': False}, indent=2))
