"""Local derivative diagnostics at existing saved roots/cycle points only.

No RRM trajectory is run, and no modified-environment fixed point is solved.
Column suppression holds the original H, B evaluation point and cycle fixed.
"""
from pathlib import Path
import os
import sys
import json
import hashlib
import ast

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / 'outputs/heterogeneity-pilot/extension'
WORK = ROOT / 'work/heterogeneity'
sys.path.insert(0, str(EXT))
import alignment_core as core
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.linalg import eig

S = np.array([0, 5, 7], dtype=int)
assert np.array_equal(core.S, S)
X, y = core.load_population()
n, d = X.shape
lam = 1000 / n
mu = 5.0
P = np.diag(np.isin(np.arange(d), S).astype(float))
columns = list(pd.read_csv(WORK / 'cs-training.csv', index_col=0, nrows=0).drop(columns='SeriousDlqin2yrs').columns)
columns.append('intercept')
assert len(columns) == d
base, base_gradient = core.fit(X, y, lam, np.zeros(d))  # One baseline fit, no RRM loop.
baseline_saved = np.load(EXT / 'label_matched/endpoint_high_risk_within_label_0.npz')['theta']
assert np.linalg.norm(base - baseline_saved) < 1e-8
margin = X @ base
count = round(n * .25)
k1 = round(count * y.mean())
k0 = count - k1
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
summary = pd.read_csv(EXT / 'label_matched/summary.csv')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def number(z):
    z = complex(z)
    return {'real': float(z.real), 'imag': float(z.imag)}

def radius(matrix):
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))

def spectrum(matrix):
    values, left, right = eig(matrix, left=True, right=True)
    order = np.argsort(np.abs(values))[::-1]
    index = order[0]
    value, lvec, rvec = values[index], left[:, index], right[:, index]
    denominator = np.vdot(lvec, rvec)
    assert abs(denominator) > 1e-10
    separation = min((abs(value - values[j]) for j in range(len(values)) if j != index), default=float('inf'))
    def sensitivity(delta_matrix):
        dlambda = np.vdot(lvec, delta_matrix @ rvec) / denominator
        drho = float(np.real(np.conjugate(value) * dlambda / abs(value))) if abs(value) else None
        return {'eigenvalue_derivative': number(dlambda), 'spectral_radius_derivative': drho}
    return {
        'eigenvalues': [number(values[j]) for j in order],
        'spectral_radius': float(abs(value)),
        'dominant_eigenvalue': number(value),
        'dominant_separation': float(separation),
        'left_right_inner_product_magnitude': float(abs(denominator)),
    }, sensitivity

def gradient(u, v, e):
    Z = X - np.outer(e, P @ u)
    return Z.T @ (expit(Z @ v) - y) / n + lam * v

def derivative(u, v, e):
    Z = X - np.outer(e, P @ u)
    probability = expit(Z @ v)
    residual = probability - y
    weight = probability * (1 - probability)
    H = (Z.T * weight) @ Z / n + lam * np.eye(d)
    B = -np.mean(e * residual) * P - np.outer(Z.T @ (e * weight) / n, P @ v)
    J = -np.linalg.solve(H, B)
    # Independent central differences of the inner stationarity equation.
    # Candidate v stays fixed when differentiating in input u; no fitting occurs.
    delta = 1e-6
    B_fd = np.zeros_like(B)
    H_fd = np.zeros_like(H)
    for j in range(d):
        direction = np.zeros(d)
        direction[j] = delta
        B_fd[:, j] = (gradient(u + direction, v, e) - gradient(u - direction, v, e)) / (2 * delta)
        H_fd[:, j] = (gradient(u, v + direction, e) - gradient(u, v - direction, e)) / (2 * delta)
    b_error = float(np.max(np.abs(B_fd - B)))
    h_error = float(np.max(np.abs(H_fd - H)))
    assert b_error < 1e-6 and h_error < 1e-6, (b_error, h_error)
    assert np.max(np.abs(B[:, np.setdiff1d(np.arange(d), S)])) == 0
    return H, B, J, {
        'input': u.tolist(), 'output': v.tolist(),
        'output_stationarity_maxabs': float(np.max(np.abs(gradient(u, v, e)))),
        'H_condition_number': float(np.linalg.cond(H)),
        'B_central_difference_maxabs_error': b_error,
        'H_central_difference_maxabs_error': h_error,
    }

def column_diagnostics(H, B, J):
    result, sensitivity = spectrum(J)
    channel_results = []
    eigenvalue_derivative_sum = 0j
    for j in S:
        Bj = B.copy()
        Bj[:, j] = 0
        Jj = -np.linalg.solve(H, Bj)
        single_column = np.zeros_like(J)
        single_column[:, j] = J[:, j]
        change = sensitivity(single_column)
        eigenvalue_derivative_sum += complex(change['eigenvalue_derivative']['real'], change['eigenvalue_derivative']['imag'])
        channel_results.append({
            'index': int(j), 'feature': columns[j],
            'B_column_norm': float(np.linalg.norm(B[:, j])),
            'J_column_norm': float(np.linalg.norm(J[:, j])),
            'rho_after_zeroing_B_column_at_original_point': radius(Jj),
            'first_order_sensitivity_to_column_scale': change,
        })
    dominant = result['dominant_eigenvalue']
    result.update({
        'columns': channel_results,
        'column_scaling_derivative_sum_error': float(abs(eigenvalue_derivative_sum - complex(dominant['real'], dominant['imag']))),
        'H': H.tolist(), 'B': B.tolist(), 'J': J.tolist(),
        'scope': 'Zero one B column while holding H and original evaluation point fixed. Not a re-solved modified model.',
    })
    return result

REPORT = {
    'purpose': 'Finite local exploration at previously saved mu=5 roots and low-risk two-cycle; no new RRM trajectories.',
    'population_n': n, 'parameter_dimension': d, 'lambda': lam, 'mean_response': mu,
    'penalty': 'Full L2 penalty, including intercept',
    'response_coordinates': [{'index': int(j), 'feature': columns[j]} for j in S],
    'baseline_gradient_maxabs': float(base_gradient),
    'baseline_distance_to_saved_mu0_endpoint': float(np.linalg.norm(base - baseline_saved)),
    'feature_names': columns,
    'source_sha256': {
        'alignment_core.py': sha(EXT / 'alignment_core.py'),
        'run_label_matched.py': sha(EXT / 'run_label_matched.py'),
        'cs-training.csv': sha(WORK / 'cs-training.csv'),
        'summary.csv': sha(EXT / 'label_matched/summary.csv'),
    },
    'assignments': {},
    'limitations': [
        'The high-risk saved root is the attracted fixed point; the low-risk root was found from the cycle midpoint and is diagnostic only.',
        'No claim that the low-risk root is unique, that the cycle arose by a particular bifurcation, or that a named coordinate causes the global cycle.',
        'Column suppression is a derivative-only calculation at original points, not a frozen-feature simulation or a new fixed point/cycle.',
        'Cycle derivatives use saved approximate cycle pairs and report their output stationarity residuals.',
    ],
}
for name, descending in [('high_risk_within_label', True), ('low_risk_within_label', False)]:
    selected = []
    for indices, k in ((pos, k1), (neg, k0)):
        ordered = indices[np.argsort(margin[indices], kind='stable')]
        if descending:
            ordered = ordered[::-1]
        selected.extend(ordered[:k])
    mask = np.zeros(n, dtype=bool)
    mask[selected] = True
    e = mask * mu / (count / n)
    hist_hash = hashlib.sha256(np.sort(e).tobytes()).hexdigest()
    joint = (int(np.sum(mask & (y == 1))), int(np.sum(mask & (y == 0))),
             int(np.sum(~mask & (y == 1))), int(np.sum(~mask & (y == 0))))
    row = summary[(summary.assignment == name) & (summary.mu == mu)].iloc[0]
    assert mask.sum() == count and y[mask].sum() == k1
    assert hist_hash == row.histogram_sha256
    assert joint == ast.literal_eval(row.joint_counts)
    covariance = float(np.mean((e - mu) * (margin - margin.mean())))
    assert abs(covariance - row.coefficient_margin_covariance) < 1e-10
    ep_path = EXT / 'label_matched' / f'endpoint_{name}_5.npz'
    saved = np.load(ep_path)
    theta = saved['theta']
    previous = saved['theta_prev']
    fp = saved['fixed_point']
    assert np.isfinite(fp).all()
    H, B, J, diagnostics = derivative(fp, fp, e)
    F_core, H_core, B_core = core.stationarity(fp, X, y, e, lam)
    assert np.max(np.abs(H - H_core)) < 1e-12
    assert np.max(np.abs(B - B_core)) < 1e-12
    assert np.max(np.abs(F_core)) < 1e-9
    root = column_diagnostics(H, B, J)
    root.update(diagnostics)
    root['distance_to_saved_final'] = float(np.linalg.norm(fp - theta))
    root['role'] = str(row.root_role)
    assert abs(root['spectral_radius'] - row.root_rho) < 1e-9
    entry = {
        'saved_outcome': str(row.outcome),
        'reconstruction': {
            'responder_count': int(mask.sum()), 'positive_responder_count': int(y[mask].sum()),
            'joint_counts': list(joint), 'histogram_sha256': hist_hash,
            'margin_covariance': covariance,
            'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
            'endpoint_sha256': sha(ep_path),
            'verified_against_primary_summary': True,
        },
        'saved_root': root,
    }
    if name == 'low_risk_within_label':
        # Saved theta is the latest point t; previous is the preceding point.
        # The two-cycle gives G(t) ~ previous and G(previous) ~ t.
        Ht, Bt, Jt, dt = derivative(theta, previous, e)
        Hp, Bp, Jp, dp = derivative(previous, theta, e)
        phase_t = column_diagnostics(Ht, Bt, Jt)
        phase_t.update(dt)
        phase_previous = column_diagnostics(Hp, Bp, Jp)
        phase_previous.update(dp)
        M = Jp @ Jt  # D(G o G)(t)
        M_other = Jt @ Jp
        cycle_spectrum, cycle_sensitivity = spectrum(M)
        contributions = []
        eigenvalue_derivative_sum = 0j
        for j in S:
            Et = np.zeros_like(Jt)
            Ep = np.zeros_like(Jp)
            Et[:, j] = Jt[:, j]
            Ep[:, j] = Jp[:, j]
            Mt = Jp @ (Jt - Et)
            Mp = (Jp - Ep) @ Jt
            Mb = (Jp - Ep) @ (Jt - Et)
            first_order = cycle_sensitivity(Ep @ Jt + Jp @ Et)
            eigenvalue_derivative_sum += complex(first_order['eigenvalue_derivative']['real'], first_order['eigenvalue_derivative']['imag'])
            contributions.append({
                'index': int(j), 'feature': columns[j],
                'rho_zero_column_at_input_t_only': radius(Mt),
                'rho_zero_column_at_input_previous_only': radius(Mp),
                'rho_zero_column_in_both_original_phase_derivatives': radius(Mb),
                'first_order_sensitivity_to_same_column_scale_in_both_phases': first_order,
            })
        lead = cycle_spectrum['dominant_eigenvalue']
        assert max(dt['output_stationarity_maxabs'], dp['output_stationarity_maxabs']) < 1e-7
        cycle_spectrum.update({
            'matrix_order': 'DG(previous) @ DG(theta), derivative of G squared at theta',
            'matrix': M.tolist(),
            'other_phase_product_spectral_radius': radius(M_other),
            'phase_theta': phase_t, 'phase_previous': phase_previous,
            'cycle_point_distance': float(np.linalg.norm(theta - previous)),
            'columns': contributions,
            'column_scaling_derivative_sum_error_against_2lambda': float(abs(eigenvalue_derivative_sum - 2 * complex(lead['real'], lead['imag']))),
            'scope': 'Both derivatives are evaluated on the original saved near-cycle. Modified-cycle locations are not recomputed.',
        })
        entry['saved_two_cycle'] = cycle_spectrum
    REPORT['assignments'][name] = entry

assert np.array_equal(core.S, S)
assert REPORT['source_sha256']['alignment_core.py'] == sha(EXT / 'alignment_core.py')
destination = Path(__file__).with_suffix('.json')
destination.write_text(json.dumps(REPORT, indent=2), encoding='utf-8')
compact = {
    'file': str(destination), 'features': REPORT['response_coordinates'],
    'roots': {name: {'role': result['saved_root']['role'], 'rho': result['saved_root']['spectral_radius'],
                     'dominant': result['saved_root']['dominant_eigenvalue'],
                     'columns': [{k: col[k] for k in ['index', 'feature', 'rho_after_zeroing_B_column_at_original_point', 'first_order_sensitivity_to_column_scale']} for col in result['saved_root']['columns']]}
              for name, result in REPORT['assignments'].items()},
}
cycle = REPORT['assignments']['low_risk_within_label']['saved_two_cycle']
compact['low_risk_cycle'] = {k: cycle[k] for k in ['spectral_radius', 'dominant_eigenvalue', 'columns']}
print(json.dumps(compact, indent=2))
