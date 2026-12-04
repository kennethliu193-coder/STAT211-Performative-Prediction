"""Report-sized figures from saved audited results; no model fitting.

All files are 5.5-inch-wide vector PDFs plus 300-dpi PNGs. No saved experiment
data are modified. Stopped trajectories are never extended. Rendering floors
are declared separately from numerical residuals and response coefficients.
"""
from pathlib import Path
import os
import sys
import csv
import json
import hashlib

sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/stat211-final-report/figures'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.2,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})
GREEN, ORANGE, BLUE, PURPLE, GOLD = '#147d6f', '#c66d25', '#3675b5', '#8a56a4', '#b98b20'
GRAY, INK = '#e5e8ed', '#243846'

sources = [
    'outputs/heterogeneity-pilot/phase2/outcome_counts.csv',
    'outputs/heterogeneity-pilot/extension/label_matched/summary.csv',
    'outputs/heterogeneity-pilot/extension/label_matched/trajectories.csv',
    'outputs/delay-response-experiment/summary.json',
    'outputs/history-mixing-experiment/summary.json',
    'outputs/history-mixing-experiment/trajectories.csv',
]

def csv_rows(relative):
    with (ROOT / relative).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))

def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'))
    fig.savefig(OUT / (name + '.png'), dpi=300)
    plt.close(fig)

# Fig.1: explicit count control, then the exact random-trajectory quantity.
concentration = csv_rows(sources[0])
uniform = next(r for r in concentration if float(r['p']) == 1 and float(r['epsilon']) == 30)
sparse = next(r for r in concentration if float(r['p']) == .25 and float(r['epsilon']) == 30)
assert (int(uniform['fixed']), int(uniform['two_cycle']), int(sparse['fixed']), int(sparse['two_cycle'])) == (12, 0, 3, 9)
matched_summary = csv_rows(sources[1])
mu5 = [r for r in matched_summary if float(r['mu']) == 5]
assert len(mu5) == 14 and len({r['histogram_sha256'] for r in mu5}) == 1
matched = csv_rows(sources[2])
matched = [r for r in matched if float(r['mu']) == 5]
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), gridspec_kw={'width_ratios': [.88, 1.5]})
fig.subplots_adjust(left=.10, right=.985, bottom=.32, top=.76, wspace=.55)
ax = axes[0]
x = np.arange(2)
fixed = [int(uniform['fixed']), int(sparse['fixed'])]
cycle = [int(uniform['two_cycle']), int(sparse['two_cycle'])]
ax.bar(x, fixed, color=GREEN, width=.58)
ax.bar(x, cycle, bottom=fixed, color=ORANGE, width=.58)
ax.text(0, 6, '12 fixed', ha='center', va='center', color='white', fontsize=8)
ax.text(1, 1.5, '3 fixed', ha='center', va='center', color='white', fontsize=8)
ax.text(1, 7.5, '9 near\n2-cycles', ha='center', va='center', color='white', fontsize=8)
ax.set_xticks(x, ['All\nrespond', '25%\nrespond'])
ax.set_yticks([0, 6, 12])
ax.set_ylim(0, 12.6)
ax.set_ylabel('Trajectories (of 12)')
ax.set_title('(a) Mean strength = 30', pad=19)
ax.legend(handles=[Patch(color=GREEN, label='PS'), Patch(color=ORANGE, label='Near 2-cycle')],
          loc='lower left', bbox_to_anchor=(-.03, 1.0), ncol=2, frameon=False,
          handlelength=.7, handletextpad=.3, columnspacing=.7, borderpad=0)

ax = axes[1]
group = {}
for row in matched:
    group.setdefault(row['assignment'], []).append(row)
for key in group:
    group[key].sort(key=lambda r: int(r['round']))
random_keys = sorted(k for k in group if k.startswith('stratified_random_'))
assert len(random_keys) == 12
assert {len(group[k]) for k in random_keys} == {26}
assert len(group['high_risk_within_label']) == 49 and len(group['low_risk_within_label']) == 57
random_values = np.asarray([[float(r['gap']) for r in group[k]] for k in random_keys])
median = np.median(random_values, axis=0)
lower, upper = random_values.min(axis=0), random_values.max(axis=0)
assert abs(median[0] - .010434760085974402) < 1e-16
assert np.all(median[19:] == 0) and np.all(random_values[:, -1] == 0)
floor = 1e-16
for key, color, label in [('high_risk_within_label', GREEN, 'High'), ('low_risk_within_label', ORANGE, 'Low')]:
    values = group[key]
    ax.plot([int(r['round']) for r in values], np.maximum([float(r['gap']) for r in values], floor), color=color, label=label)
tx = np.arange(len(median))
ax.fill_between(tx, np.maximum(lower, floor), np.maximum(upper, floor), color=PURPLE, alpha=.20, linewidth=0)
ax.plot(tx, np.maximum(median, floor), color=PURPLE, label='Random')
ax.plot(tx[-1], max(median[-1], floor), 'o', color=PURPLE, markersize=2.8)
ax.axhline(floor, color='#8b9299', linestyle=':', linewidth=.7)
ax.annotate('Random median = 0\nfrom $t=19$', xy=(19, floor), xytext=(56, 5e-12),
            fontsize=8, ha='right', va='center', arrowprops={'arrowstyle': '->', 'color': '#707a83', 'lw': .65})
ax.set_yscale('log')
ax.set_ylim(3e-18, 2)
ax.set_xlim(0, 58)
ax.set_yticks([1, 1e-6, 1e-12, 1e-16])
ax.set_xticks([0, 25, 50])
ax.set_ylabel(r'$\|\theta_{t+1}-\theta_t\|_2$', labelpad=1)
ax.set_xlabel('RRM update index $t$', labelpad=1)
ax.set_title('(b) Same strength list; mean = 5', pad=19)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
          handlelength=.85, handletextpad=.25, columnspacing=.7, borderpad=0)
fig.text(.985, .015, r'Random: 12 fixed lists, median [min,max]; display floor $10^{-16}$.',
         fontsize=8, ha='right', color=INK)
save(fig, 'fig1_assignments')

# Fig.2: three preselected update shares, four pure-delay settings.
delay_summary = json.loads((ROOT / sources[3]).read_text(encoding='utf-8'))
assert delay_summary['main_conditions'] == 24
delay_index = {(r['delay'], r['eta']): r for r in delay_summary['main_results']}
delays, shares = [0, 1, 2, 4], [.05, .1, .2]
fig, ax = plt.subplots(figsize=(5.5, 1.62))
fig.subplots_adjust(left=.13, right=.985, bottom=.27, top=.83)
grid = np.asarray([[1 if delay_index[d, s]['outcome'] == 'fixed' else 0 for s in shares] for d in delays])
ax.imshow(grid, cmap=ListedColormap([GRAY, '#d4eae4']), vmin=0, vmax=1, aspect='auto')
for i, d in enumerate(delays):
    for j, s in enumerate(shares):
        r = delay_index[d, s]
        message = f'PS: {r["updates"]} updates' if r['outcome'] == 'fixed' else 'No PS by 1,500'
        ax.text(j, i, message, ha='center', va='center', fontsize=8.5, color=INK)
ax.set_xticks(range(3), ['5%', '10%', '20%'])
ax.set_yticks(range(4), [str(d) for d in delays])
ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
ax.grid(which='minor', color='white', linewidth=1.6)
ax.tick_params(which='both', length=0)
ax.set_xlabel(r'New-parameter share adopted per update, $\eta$', labelpad=1)
ax.set_ylabel('Response lag $d$\n(bank updates)', labelpad=4)
ax.set_title('Same response list and strength (mean = 5); only lag and update share vary', fontsize=8.2, pad=5)
for spine in ax.spines.values():
    spine.set_visible(False)
save(fig, 'fig2_delay_grid')

# Fig.3: actual original-G residuals of the two update operators.
history_summary = json.loads((ROOT / sources[4]).read_text(encoding='utf-8'))
assert history_summary['conditions'] == 16
history_rows = {r['case']: r for r in history_summary['results']}
traces = csv_rows(sources[5])
traces_by_case = {}
for row in traces:
    traces_by_case.setdefault(row['case'], []).append(row)
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.7), sharey=True)
fig.subplots_adjust(left=.10, right=.985, bottom=.32, top=.83, wspace=.18)
panels = [
    [('parameter_eta_0.2', GREEN, 'Parameters: 20%'), ('data_uniform_2', ORANGE, 'Data: 2 snapshots'), ('data_uniform_4', PURPLE, 'Data: 4 snapshots')],
    [('parameter_eta_0.2', GREEN, 'Parameters: 20%'), ('data_uniform_5', BLUE, 'Data: 5 snapshots'), ('data_uniform_8', GOLD, 'Data: 8 snapshots')],
]
for panel, (ax, definitions) in enumerate(zip(axes, panels)):
    for name, color, label in definitions:
        recorded = sorted(traces_by_case[name], key=lambda r: int(r['update']))
        final = history_rows[name]
        xx = [int(r['update']) - 1 for r in recorded] + [final['updates']]
        yy = [float(r['raw_G_residual_before']) for r in recorded] + [final['final_raw_G_residual']]
        assert len(xx) == final['updates'] + 1
        ax.plot(xx, yy, color=color, label=label, linewidth=1.0)
        ax.plot(xx[-1], yy[-1], 'o', color=color, markersize=2.8)
    ax.axhline(1e-6, color='#7f8991', linestyle='--', linewidth=.7)
    ax.set_yscale('log')
    ax.set_ylim(3e-9, 1)
    ax.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8])
    ax.set_xlabel('Bank updates completed', labelpad=1)
    ax.grid(axis='y', alpha=.17, linewidth=.5)
    ax.legend(loc='lower right' if panel == 0 else 'upper right',
              frameon=True, framealpha=.96, edgecolor='none', borderpad=.2,
              handlelength=1.2, handletextpad=.4, labelspacing=.2)
axes[0].set_xlim(0, 1220)
axes[0].set_xticks([0, 600, 1200])
axes[1].set_xlim(0, 820)
axes[1].set_xticks([0, 400, 800])
axes[0].set_ylabel('Unscaled PS residual', labelpad=2)
axes[0].set_title('(a) Short history: periodic outcomes', pad=4)
axes[1].set_title('(b) Longer history: PS reached', pad=4)
fig.text(.985, .015, r'Residual $=\|G(\theta_t)-\theta_t\|_2$; dashed line $10^{-6}$; instantaneous response.',
         ha='right', fontsize=8, color=INK)
save(fig, 'fig3_history_residuals')

files = []
for path in sorted(OUT.glob('fig[123]_*.?*')):
    if path.suffix not in {'.pdf', '.png'}:
        continue
    files.append({'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
manifest = {
    'purpose': 'Compact scientific figures for 5-page NeurIPS course report; no model fitting.',
    'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
    'figure_dimensions_inches': {'fig1_assignments': [5.5,1.9], 'fig2_delay_grid':[5.5,1.62], 'fig3_history_residuals':[5.5,1.7]},
    'figure1a_conditions': {'mean_strength':30, 'p':[1,.25], 'assignment_seeds':list(range(2026,2038)),
        'uniform_has_no_response_list_randomness':True, 'fixed_counts':[12,3], 'two_cycle_counts':[0,9]},
    'figure1b_conditions': {'mean_strength':5, 'eta':1, 'rules':['high_risk_within_label','low_risk_within_label']+random_keys,
        'random_curve':'median across 12 fixed, label-matched responder lists; shaded min--max',
        'random_update_indices':list(range(26)), 'high_points':49,'low_points':57,
        'random_median_initial':float(median[0]), 'random_median_first_exact_zero_index':19,
        'all_12_random_final_gap_exact_zero':True, 'display_floor':floor,
        'display_rule':'Every value below1e-16, including exact0, displayed at1e-16; not a response-strength value.'},
    'figure2_conditions': {'delays':delays,'eta':shares,'mean_strength':5,'classification':'Original24-condition experiment; selected12 cells, no new runs.'},
    'figure3_conditions': {'scenario_ids':[[d[0] for d in panel] for panel in panels], 'mean_strength':5,
        'response_delay':0,'residual':'Original unscaled ||G(theta_t)-theta_t||, not eta-scaled steps',
        'stopped_curves_extended':False,'terminal_G_residual_appended':True},
    'files':files,
}
(OUT / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
print(json.dumps({'figures':len(files),'output':str(OUT),'random_first_exact_zero_index':19}, indent=2))
