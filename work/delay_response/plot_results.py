"""Plot completed, observed delay experiment results alongside local predictions.

Run only after summary.json records all 24 conditions. No fitting or trajectory
data modification occurs. Figures use the unscaled original refit-map residual.
"""
from pathlib import Path
import os
import sys
import csv
import json
import hashlib

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/delay-response-experiment'
FIGURES = OUT / 'figures'
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

SUMMARY_PATH = OUT / 'summary.json'
if not SUMMARY_PATH.exists():
    raise SystemExit('The experiment is incomplete: summary.json is not present.')
SUMMARY = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
PLAN = json.loads((OUT / 'analysis_plan.json').read_text(encoding='utf-8'))
with (OUT / 'summary.csv').open(newline='', encoding='utf-8') as handle:
    ROWS = list(csv.DictReader(handle))
with (OUT / 'trajectories.csv').open(newline='', encoding='utf-8') as handle:
    TRACES = list(csv.DictReader(handle))
THEORY_PATH = Path(__file__).with_name('theory_audit.json')
THEORY = json.loads(THEORY_PATH.read_text(encoding='utf-8'))
DELAYS = [0, 1, 2, 4]
ETAS = [.05, .1, .2, .3, .4, 1.]
EXPECTED = {(delay, eta) for delay in DELAYS for eta in ETAS}
INDEX = {(int(row['delay']), float(row['eta'])): row for row in ROWS}
assert len(ROWS) == SUMMARY['main_conditions'] == 24
assert set(INDEX) == EXPECTED and len(INDEX) == len(ROWS)
assert len(SUMMARY['main_results']) == 24
assert {(r['delay'], r['eta']) for r in SUMMARY['main_results']} == EXPECTED
assert PLAN['max_updates'] == 1500
assert PLAN['fixed_point_tolerance'] == 1e-6
THEORY_BOUNDARIES = {r['delay']: r['first_eta_boundary'] for r in THEORY['boundaries']}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})
FIGURES.mkdir(exist_ok=True)
SAVED = []


def save(figure, stem):
    for suffix in ('png', 'svg'):
        path = FIGURES / f'{stem}.{suffix}'
        figure.savefig(path, dpi=240, bbox_inches='tight', pad_inches=.17)
        SAVED.append(path)
    plt.close(figure)


def classify(row):
    if row['outcome'] == 'fixed':
        return 0, f"Fixed\n{int(row['updates'])} updates"
    if row['outcome'] in {'periodic', 'two_cycle'}:
        period = int(float(row['period']))
        return 1, f'Periodic\nperiod {period}'
    if row['outcome'] == 'budget':
        return 2, f"Unresolved\nby {int(row['updates']):,}"
    raise ValueError(f"Unrecognized observed outcome: {row['outcome']}")


# Figure 1: observations are the cell colors; theory is a separate side note.
fig, ax = plt.subplots(figsize=(11.8, 5.35))
fig.subplots_adjust(left=.105, right=.79, bottom=.24, top=.76)
grid = np.zeros((len(DELAYS), len(ETAS)))
labels = {}
for i, delay in enumerate(DELAYS):
    for j, eta in enumerate(ETAS):
        grid[i, j], labels[i, j] = classify(INDEX[delay, eta])
colors = ['#D6ECE7', '#F7E1C9', '#E7E9EE']
ax.imshow(grid, cmap=ListedColormap(colors), vmin=-.5, vmax=2.5, aspect='auto')
for (i, j), label in labels.items():
    ax.text(j, i, label, ha='center', va='center', fontsize=10, color='#18323B', linespacing=1.35)
ax.set_xticks(np.arange(len(ETAS)), [f'{eta:.0%}' for eta in ETAS])
ax.set_yticks(np.arange(len(DELAYS)), [str(delay) for delay in DELAYS])
ax.set_xlabel('Share of newly fitted parameters adopted each round', labelpad=11)
ax.set_ylabel('Response delay (rounds)', labelpad=12)
ax.set_xticks(np.arange(-.5, len(ETAS), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(DELAYS), 1), minor=True)
ax.grid(which='minor', color='white', linewidth=3)
ax.tick_params(which='both', length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.text(1.04, -.75, 'Local theoretical boundary\nat the saved PS point',
        transform=ax.get_yaxis_transform(), ha='left', va='center',
        fontsize=10, color='#53616C', linespacing=1.4, clip_on=False)
for i, delay in enumerate(DELAYS):
    ax.text(1.04, i, rf'$\eta_{{crit}}\approx$ {THEORY_BOUNDARIES[delay]:.1%}',
            transform=ax.get_yaxis_transform(), ha='left', va='center',
            fontsize=11, color='#53616C', clip_on=False)
fig.suptitle('Observed retraining outcomes under delayed response', x=.105,
             y=.965, ha='left', fontsize=17, weight='bold', color='#18323B')
fig.text(.105, .86, 'One fixed population and responder list; same response strengths, baseline, and refit map.',
         fontsize=10.5, color='#53616C')
fig.legend(handles=[Patch(facecolor=colors[0], label='Fixed'),
                    Patch(facecolor=colors[1], label='Periodic'),
                    Patch(facecolor=colors[2], label='Unresolved within budget')],
          loc='lower left', bbox_to_anchor=(.105, .095), ncol=3,
          frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.8)
fig.text(.105, .025,
         'Fixed: unscaled G residual and delayed-history consistency pass 1e-6 criteria. '
         'Unresolved does not establish divergence.\n'
         'Theory concerns local behavior near one saved PS point; cells report trajectories starting from the original baseline.',
         fontsize=8.5, color='#53616C', linespacing=1.5)
save(fig, 'stability_grid')


def trajectory(delay, eta):
    row = INDEX[delay, eta]
    records = [r for r in TRACES if r['case'] == row['case']]
    assert len(records) == int(row['updates'])
    records.sort(key=lambda r: int(r['update']))
    x = [int(r['update']) - 1 for r in records]
    residual = [float(r['raw_G_residual_before']) for r in records]
    x.append(int(row['updates']))
    residual.append(float(row['final_raw_G_residual']))
    assert all(np.isfinite(residual)) and min(residual) > 0
    return np.asarray(x), np.asarray(residual)


# Figure 2: three simple comparisons; six unique raw-residual trajectories.
fig, axes = plt.subplots(1, 3, figsize=(14, 4.65), sharey=True)
fig.subplots_adjust(left=.075, right=.985, top=.75, bottom=.22, wspace=.11)
PANELS = [
    ('A  Keeping the 20% update', [(0, .2), (1, .2), (2, .2)]),
    ('B  Two-round delay: reduce the update', [(2, .2), (2, .1)]),
    ('C  Four-round delay: reduce it further', [(4, .1), (4, .05)]),
]
STYLES = {
    (0, .2): ('#1F77B4', '-'), (1, .2): ('#227C78', '-'),
    (2, .2): ('#C56A21', '-'), (2, .1): ('#26734D', '-'),
    (4, .1): ('#9252A3', '-'), (4, .05): ('#2A6F97', '-'),
}
for ax, (title, pairs) in zip(axes, PANELS):
    for delay, eta in pairs:
        x, residual = trajectory(delay, eta)
        color, linestyle = STYLES[delay, eta]
        ax.semilogy(x, residual, color=color, linestyle=linestyle, linewidth=1.65,
                    label=f'Delay {delay}; adopt {eta:.0%}')
        ax.plot(x[-1], residual[-1], marker='o', color=color, markersize=3.5)
    ax.axhline(1e-6, color='#737D85', linewidth=1.1, linestyle='--', zorder=0)
    ax.set_title(title, loc='left', fontsize=11.3, pad=12, color='#18323B')
    ax.set_xlabel('Bank updates completed')
    ax.set_xlim(left=0)
    ax.set_ylim(2e-8, 2)
    ax.grid(axis='y', which='major', alpha=.16)
    ax.legend(loc='center right', bbox_to_anchor=(.99, .43), frameon=True, facecolor='white', framealpha=.92,
              edgecolor='none', fontsize=8.7)
axes[0].set_ylabel(r'Unscaled residual $\|G(\theta_t)-\theta_t\|_2$')
fig.suptitle('Delay can defeat a previously stable update share', x=.075,
             y=.975, ha='left', fontsize=17, weight='bold', color='#18323B')
fig.text(.075, .86, 'Reducing the update share is evaluated using the original refit map G, not the smaller deployment step.',
         fontsize=10.5, color='#53616C')
fig.text(.075, .025,
         'Dashed line: 1e-6 residual threshold. Curves end when their recorded run stops; dots mark the final evaluated parameters.\n'
         'A small residual alone is not the full stopping rule: the experiment also checks recent residuals and delayed-history consistency.',
         fontsize=8.5, color='#53616C', linespacing=1.5)
save(fig, 'key_trajectories')

MANIFEST = {
    'scope': 'Static figures of the 24 completed observed trajectories, with separately labeled local theory.',
    'input_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [SUMMARY_PATH, OUT / 'summary.csv', OUT / 'trajectories.csv', THEORY_PATH]},
    'figures': [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size,
                 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in SAVED],
}
(FIGURES / 'figure_manifest.json').write_text(json.dumps(MANIFEST, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': 'figures_written', 'files': [p.relative_to(ROOT).as_posix() for p in SAVED]}, indent=2))
