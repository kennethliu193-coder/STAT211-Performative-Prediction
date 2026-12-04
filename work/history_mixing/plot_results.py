"""Plot completed history-data vs parameter-mixing results, without fitting.

Run from the preserved workspace tree only after all 16 conditions complete:
    python work/history_mixing/plot_results.py
"""
from pathlib import Path
import os
import sys
import csv
import json
import hashlib
from collections import Counter

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/history-mixing-experiment'
FIGURES = OUT / 'figures'
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SUMMARY_PATH = OUT / 'summary.json'
if not SUMMARY_PATH.exists():
    raise SystemExit('Experiment incomplete: summary.json does not yet exist.')
SUMMARY = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
PLAN = json.loads((OUT / 'analysis_plan.json').read_text(encoding='utf-8'))
with (OUT / 'summary.csv').open(newline='', encoding='utf-8') as handle:
    ROWS = list(csv.DictReader(handle))
with (OUT / 'trajectories.csv').open(newline='', encoding='utf-8') as handle:
    TRACES = list(csv.DictReader(handle))
EXPECTED = {r['name'] for r in PLAN['conditions']}
INDEX = {r['case']: r for r in ROWS}
JSON_INDEX = {r['case']: r for r in SUMMARY['results']}
assert len(ROWS) == SUMMARY['conditions'] == len(EXPECTED) == 16
assert set(INDEX) == EXPECTED == set(JSON_INDEX)
assert len(INDEX) == len(ROWS)
for name, row in INDEX.items():
    assert row['outcome'] == JSON_INDEX[name]['outcome']
    assert int(row['updates']) == JSON_INDEX[name]['updates']
    assert abs(float(row['final_raw_G_residual']) - JSON_INDEX[name]['final_raw_G_residual']) < 1e-12

FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 15,
    'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'legend.fontsize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'svg.fonttype': 'none',
})
INK, MUTED = '#173642', '#536575'
COLORS = {'rrm': '#697988', 'param': '#16796a', 'm2': '#c56c21',
          'm4': '#9a4f9e', 'm5': '#386da8', 'm8': '#bf8b1e'}
OUTCOME_COLORS = {'fixed': '#16796a', 'periodic': '#c56c21', 'budget': '#7c7d9d'}
OUTCOME_MARKERS = {'fixed': 'o', 'periodic': 's', 'budget': 'D'}
SOURCE_FILES = [SUMMARY_PATH, OUT / 'summary.csv', OUT / 'trajectories.csv', OUT / 'analysis_plan.json']
OUTPUTS = []


def save(figure, stem):
    for suffix in ('png', 'svg'):
        path = FIGURES / f'{stem}.{suffix}'
        figure.savefig(path, dpi=190, bbox_inches='tight')
        OUTPUTS.append(path)
    plt.close(figure)


def trajectory(name):
    records = sorted((r for r in TRACES if r['case'] == name), key=lambda r: int(r['update']))
    result = INDEX[name]
    updates = int(result['updates'])
    assert len(records) == updates
    assert [int(r['update']) for r in records] == list(range(1, updates + 1))
    # Each trace residual belongs to theta before that update. Add evaluated theta_T.
    x = [int(r['update']) - 1 for r in records] + [updates]
    y = [float(r['raw_G_residual_before']) for r in records] + [float(result['final_raw_G_residual'])]
    assert min(y) > 0 and len(x) == len(y)
    return np.asarray(x), np.asarray(y)


def curve(ax, name, label, color, style='-'):
    x, y = trajectory(name)
    ax.semilogy(x, y, label=label, color=color, linestyle=style, linewidth=1.7, alpha=.93)
    ax.scatter(x[-1], y[-1], s=26, color=color, zorder=4)


fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.2), sharey=True)
fig.subplots_adjust(left=.085, right=.99, bottom=.25, top=.75, wspace=.16)
fig.text(.085, .94, 'Mixing old data and mixing parameters can behave differently',
         fontsize=23, weight='bold', color=INK)
fig.text(.085, .875, 'Same people, response strengths, initial model, refit map and regularization; instantaneous response.',
         fontsize=12.5, color=MUTED)
axes[0].set_title('A  Two or four data snapshots versus a 20% parameter update', loc='left', color=INK, pad=15)
curve(axes[0], 'data_uniform_1', 'Standard RRM (one snapshot)', COLORS['rrm'], '--')
curve(axes[0], 'parameter_eta_0.2', 'Parameter update: adopt 20%', COLORS['param'])
curve(axes[0], 'data_uniform_2', 'Data mixture: last 2 snapshots', COLORS['m2'])
curve(axes[0], 'data_uniform_4', 'Data mixture: last 4 snapshots', COLORS['m4'])
axes[1].set_title('B  Longer data windows: evaluate their actual PS residual', loc='left', color=INK, pad=15)
curve(axes[1], 'parameter_eta_0.2', 'Parameter update: adopt 20%', COLORS['param'])
curve(axes[1], 'data_uniform_5', 'Data mixture: last 5 snapshots', COLORS['m5'])
curve(axes[1], 'data_uniform_8', 'Data mixture: last 8 snapshots', COLORS['m8'])
for panel_index, ax in enumerate(axes):
    ax.axhline(PLAN['fixed_tolerance'], color='#87919a', linestyle='--', linewidth=1.3, zorder=0)
    ax.grid(axis='y', which='major', color='#d8dde3', linewidth=.7, alpha=.6)
    ax.set_xlabel('Bank updates completed')
    ax.set_ylim(3e-9, 1.1)
    ax.legend(loc='lower right' if panel_index == 0 else 'upper right',
              frameon=True, facecolor='white', edgecolor='white', framealpha=.93)
    ax.set_xlim(left=0)
axes[0].set_ylabel(r'Unscaled PS residual $\|G(\theta_t)-\theta_t\|_2$')
fig.text(.085, .14, 'Dashed horizontal line: 1e-6. Dots mark the actual final evaluated parameters; stopped curves are not extended.',
         fontsize=11, color=MUTED)
fig.text(.085, .095, 'The stopping rule also checks recent residuals and historical-state consistency. A small deployment step alone is insufficient.',
         fontsize=11, color=MUTED)
fig.text(.085, .047, 'ARM-style snapshot-loss aggregation: Khorsandi et al., NeurIPS 2025, Eq. 14; transferred to this different feature-shift simulator.',
         fontsize=10.3, color=MUTED)
save(fig, 'residual_comparison')


uniform_names = [f'data_uniform_{m}' for m in (1, 2, 4, 5, 8)]
windows = np.asarray([1, 2, 4, 5, 8])
radii = np.asarray([float(INDEX[name]['local_radius']) for name in uniform_names])
converged = [r for r in ROWS if r['outcome'] == 'fixed']
converged.sort(key=lambda r: float(r['training_row_passes_divided_by_n']))
assert converged


def case_label(row):
    if row['family'] == 'parameter':
        eta = float(row['eta'])
        eta_text = f'{100*eta:.1f}%' if abs(100*eta - round(100*eta)) > 1e-8 else f'{100*eta:.0f}%'
        return f"Parameter {eta_text}  ({row['updates']} updates)"
    if row['case'].startswith('data_uniform_'):
        return f"Data window {row['window']}  ({row['updates']} updates)"
    return f"{row['case']}  ({row['updates']} updates)"


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 8.2), gridspec_kw={'width_ratios': [1, 1.5]})
fig.subplots_adjust(left=.075, right=.98, bottom=.27, top=.76, wspace=.65)
fig.text(.075, .945, 'A larger data window can alter stability, at a processing cost',
         fontsize=23, weight='bold', color=INK)
fig.text(.075, .883, 'Local linear predictions and complete baseline trajectories are shown separately from the training-workload comparison.',
         fontsize=12, color=MUTED)
ax1.set_title('A  Uniform-window local stability and observed outcomes', loc='left', color=INK, pad=16)
ax1.plot(windows, radii, color='#adb5bf', linewidth=1.6, zorder=1)
for x, rho, name in zip(windows, radii, uniform_names):
    row = INDEX[name]
    ax1.scatter(x, rho, s=82, color=OUTCOME_COLORS[row['outcome']],
                marker=OUTCOME_MARKERS[row['outcome']], zorder=4, edgecolors='white', linewidths=.7)
    offset = (0, -24) if int(x) == 5 else (0, 12)
    ax1.annotate(f'{rho:.3f}', (x, rho), xytext=offset, textcoords='offset points',
                 ha='center', fontsize=10.5, color=INK)
ax1.axhline(1, color='#6d7781', linestyle='--', linewidth=1.4)
ax1.set_yscale('log')
ax1.set_ylim(.76, 5.7)
ax1.set_xticks(windows)
ax1.set_xlim(.5, 8.5)
ax1.set_xlabel('Data snapshots retained (uniform weights)')
ax1.set_ylabel('Local spectral radius at the saved PS point')
ax1.grid(axis='y', color='#d8dde3', linewidth=.7, alpha=.6)
handles = [Line2D([0], [0], linestyle='', marker=OUTCOME_MARKERS[k], color=OUTCOME_COLORS[k], markersize=7,
                  label=label) for k, label in [('fixed', 'PS criterion reached'), ('periodic', 'Numerical periodic orbit'),
                                               ('budget', 'Unresolved at 1,500 updates')]]
ax1.legend(handles=handles, loc='upper right', frameon=False, fontsize=9.3)

costs = np.asarray([float(r['training_row_passes_divided_by_n']) for r in converged])
bar_colors = [COLORS['param'] if r['family'] == 'parameter' else '#bd7e2c' for r in converged]
positions = np.arange(len(converged))
ax2.barh(positions, costs, color=bar_colors, height=.68)
ax2.set_yticks(positions, labels=[case_label(r) for r in converged], fontsize=10.4)
ax2.invert_yaxis()
ax2.set_xscale('log')
ax2.set_xlim(max(1., min(costs)*.55), max(costs)*2.25)
for y, value in zip(positions, costs):
    ax2.text(value*1.04, y, f'{value:,.0f}', va='center', fontsize=10.5, color=INK)
ax2.grid(axis='x', which='major', color='#d8dde3', linewidth=.7, alpha=.6)
ax2.set_axisbelow(True)
ax2.set_title('B  Training work until the PS criterion is reached', loc='left', color=INK, pad=16)
ax2.set_xlabel('Training snapshot-row evaluations / n  (log scale)')
ax2.legend(handles=[Patch(color=COLORS['param'], label='Parameter mixing'), Patch(color='#bd7e2c', label='Data mixing')],
           loc='upper right', frameon=False, fontsize=9.6)
fig.text(.075, .175, 'A: Spectral radius below 1 predicts local stability only; marker categories report the actual baseline-initialized runs.',
         fontsize=11, color=MUTED)
fig.text(.075, .13, 'B: Only methods that reached PS are shown. Count = training objective + gradient + Hessian snapshot-row evaluations, divided by n.',
         fontsize=10.6, color=MUTED)
fig.text(.075, .085, 'Diagnostic full-G fits and independent auditing are excluded. This is a workload proxy, not FLOPs or a universal wall-time speedup.',
         fontsize=10.6, color=MUTED)
fig.text(.075, .04, 'Fixed population and response list; all methods use lambda = 1000/n, regardless of the number of historical snapshots.',
         fontsize=10.6, color=MUTED)
save(fig, 'stability_and_cost')

manifest = {
    'inputs_sha256': {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCE_FILES},
    'completed_conditions': 16, 'observed_outcomes': dict(Counter(r['outcome'] for r in ROWS)),
    'curve_x_coordinate': 'trace update-1 for pre-update residual, plus truly evaluated terminal theta at updates=T',
    'stopped_curves_extended': False,
    'cost_includes_only_fixed_outcomes': True,
    'cost_metric': 'training_row_passes_divided_by_n; diagnostic fits excluded; not FLOPs',
    'files': [{'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in OUTPUTS],
}
(FIGURES / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': 'figures_saved', 'files': [str(p) for p in OUTPUTS],
                  'converged_methods_in_cost_panel': len(converged)}, indent=2))
