"""Run exactly the four conditions fixed in analysis_plan.json.

Response-feature removal retains all fitted classifier columns. The deployment
map is T(theta) = theta + eta * (G(theta) - theta). Fixed-point stopping uses
the undamped G residual, not a small deployment step. No parameter search.
"""
from pathlib import Path
import os
import sys
import json
import hashlib
import ast
import time

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXT = ROOT / 'outputs/heterogeneity-pilot/extension'
WORK = ROOT / 'work/heterogeneity'
OUT = HERE / 'followup'
OUT.mkdir(exist_ok=True)
PLAN_PATH = HERE / 'analysis_plan.json'
PLAN_BYTES = PLAN_PATH.read_bytes()
PLAN_SHA = hashlib.sha256(PLAN_BYTES).hexdigest()
assert PLAN_SHA == 'e6cd025f4015f55e08b93150d7f467c0df0ffacaecc1e4183f94c6ce447758f5'
PLAN = json.loads(PLAN_BYTES)
assert PLAN['max_updates'] == 300
EXPECTED = [
    ('freeze_utilization', [5, 7], 1.0),
    ('freeze_open_credit_lines', [0, 7], 1.0),
    ('freeze_real_estate_lines', [0, 5], 1.0),
    ('partial_deployment_0.2', [0, 5, 7], .2),
]
assert [(p['name'], p['response_features'], float(p['deployment_step'])) for p in PLAN['conditions']] == EXPECTED
sys.path.insert(0, str(EXT))
import alignment_core as core
import numpy as np
import pandas as pd
from scipy.special import expit

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

sources = [EXT / 'alignment_core.py', EXT / 'run_label_matched.py',
           EXT / 'label_matched/summary.csv', EXT / 'label_matched/endpoint_low_risk_within_label_5.npz',
           EXT / 'label_matched/endpoint_high_risk_within_label_0.npz', WORK / 'cs-training.csv']
SOURCE_HASHES = {str(path.relative_to(ROOT)): sha(path) for path in sources}
S_original = core.S.copy()
assert np.array_equal(S_original, [0, 5, 7])
X, y = core.load_population()
n, d = X.shape
lam = 1000 / n
assert n == PLAN['fixed']['population_n'] == 18357 and d == 11
base, baseline_gradient = core.fit(X, y, lam, np.zeros(d))
margin = X @ base
k = round(n * .25)
k1 = round(k * y.mean())
k0 = k - k1
assert (k, k1) == (PLAN['fixed']['responders'], PLAN['fixed']['positive_responders'])
mask = np.zeros(n, dtype=bool)
for ids, count in [(np.flatnonzero(y == 1), k1), (np.flatnonzero(y == 0), k0)]:
    order = ids[np.argsort(margin[ids], kind='stable')]
    mask[order[:count]] = True
e = mask * 5.0 / (k / n)
joint = (int(np.sum(mask & (y == 1))), int(np.sum(mask & (y == 0))),
         int(np.sum(~mask & (y == 1))), int(np.sum(~mask & (y == 0))))
histogram_sha = hashlib.sha256(np.sort(e).tobytes()).hexdigest()
original_summary = pd.read_csv(EXT / 'label_matched/summary.csv')
reference = original_summary[(original_summary.assignment == 'low_risk_within_label') & (original_summary.mu == 5)].iloc[0]
assert histogram_sha == reference.histogram_sha256
assert joint == ast.literal_eval(reference.joint_counts)
assert abs(np.mean((e - e.mean()) * (margin - margin.mean())) - reference.coefficient_margin_covariance) < 1e-10
assert np.linalg.norm(base - np.load(EXT / 'label_matched/endpoint_high_risk_within_label_0.npz')['theta']) < 1e-8
saved_original = np.load(EXT / 'label_matched/endpoint_low_risk_within_label_5.npz')
full_fixed_root = saved_original['fixed_point'].copy()

def shifted(theta, active):
    response_vector = np.zeros(d)
    response_vector[active] = theta[active]
    return X - np.outer(e, response_vector)

def independent_shift(theta, active):
    # Construct columns separately, avoiding the primary shift implementation.
    Z = X.copy()
    for j in active:
        Z[:, j] -= e * theta[j]
    return Z

independent_calls = 0
independent_max_gradient = 0.0
def independent_newton(Z):
    """Cold-start damped Newton, independent of core.fit's hybrid root solver."""
    global independent_calls, independent_max_gradient
    theta = np.zeros(d)
    for iteration in range(100):
        score = Z @ theta
        probability = expit(score)
        gradient = Z.T @ (probability - y) / n + lam * theta
        error = float(np.max(np.abs(gradient)))
        if error < 1e-12:
            break
        H = (Z.T * (probability * (1 - probability))) @ Z / n + lam * np.eye(d)
        direction = -np.linalg.solve(H, gradient)
        # Near the optimum, objective roundoff can hide a valid Newton update.
        if error < 1e-7:
            candidate = theta + direction
            cg = Z.T @ (expit(Z @ candidate) - y) / n + lam * candidate
            if np.max(np.abs(cg)) < error:
                theta = candidate
                continue
        value = float(np.mean(np.logaddexp(0, score) - y * score) + lam / 2 * (theta @ theta))
        slope = float(gradient @ direction)
        step = 1.0
        for _ in range(45):
            candidate = theta + step * direction
            cs = Z @ candidate
            cv = float(np.mean(np.logaddexp(0, cs) - y * cs) + lam / 2 * (candidate @ candidate))
            if cv <= value + 1e-4 * step * slope:
                theta = candidate
                break
            step *= .5
        else:
            raise RuntimeError(('independent Newton line search failed', error))
    final_gradient = Z.T @ (expit(Z @ theta) - y) / n + lam * theta
    error = float(np.max(np.abs(final_gradient)))
    if error > 1e-9:
        raise RuntimeError(('independent Newton inaccurate', error, iteration))
    independent_calls += 1
    independent_max_gradient = max(independent_max_gradient, error)
    return theta, error, iteration + 1

base_cold, base_cold_gradient, _ = independent_newton(X)
assert np.linalg.norm(base - base_cold) < 1e-8

def spectrum(theta, active, eta=1.0):
    Z = shifted(theta, active)
    probability = expit(Z @ theta)
    residual = probability - y
    weight = probability * (1 - probability)
    P = np.diag(np.isin(np.arange(d), active).astype(float))
    H = (Z.T * weight) @ Z / n + lam * np.eye(d)
    B = -np.mean(e * residual) * P - np.outer(Z.T @ (e * weight) / n, P @ theta)
    J = -np.linalg.solve(H, B)
    ev = np.linalg.eigvals(J)
    deployed = (1 - eta) * np.eye(d) + eta * J
    dev = np.linalg.eigvals(deployed)
    def values(v):
        return [{'real': float(z.real), 'imag': float(z.imag)} for z in sorted(v, key=abs, reverse=True)]
    return {'raw_map_rho': float(np.max(np.abs(ev))), 'raw_map_eigenvalues': values(ev),
            'deployment_map_rho': float(np.max(np.abs(dev))), 'deployment_map_eigenvalues': values(dev),
            'stationarity_maxabs': float(np.max(np.abs(Z.T @ residual / n + lam * theta)))}

full_root_spectrum = spectrum(full_fixed_root, [0, 5, 7], eta=.2)
assert abs(full_root_spectrum['raw_map_rho'] - reference.root_rho) < 1e-9

def cold_map(theta, active, eta):
    Z = independent_shift(theta, active)
    assert np.max(np.abs(Z - shifted(theta, active))) < 1e-14
    cold, gradient, iterations = independent_newton(Z)
    primary, primary_gradient = core.fit(shifted(theta, active), y, lam, np.zeros(d))
    distance = float(np.linalg.norm(cold - primary))
    assert distance < 1e-7
    def loss(t):
        score = Z @ t
        return float(np.mean(np.logaddexp(0, score) - y * score) + lam / 2 * (t @ t))
    objective_difference = abs(loss(cold) - loss(primary))
    assert objective_difference < 1e-9
    return cold, theta + eta * (cold - theta), {
        'independent_gradient_maxabs': gradient, 'independent_iterations': iterations,
        'primary_gradient_maxabs': float(primary_gradient),
        'primary_independent_parameter_distance': distance,
        'primary_independent_objective_difference': objective_difference,
    }

summary_rows = []
traces = []
start_time = time.time()
report = {
    'analysis_plan_sha256': PLAN_SHA,
    'analysis_plan_unchanged': True,
    'source_sha256': SOURCE_HASHES,
    'scope': 'Exactly four pre-specified conditions; no step-size, feature-combination or seed search.',
    'population_n': n, 'parameter_dimension': d, 'all_classifier_columns_retained': True,
    'lambda': lam, 'mean_coefficient': float(e.mean()), 'second_moment_coefficient': float(np.mean(e ** 2)),
    'coefficient_histogram_sha256': histogram_sha, 'joint_coefficient_label_counts': list(joint),
    'baseline_gradient_maxabs': float(baseline_gradient),
    'independent_baseline_gradient_maxabs': base_cold_gradient,
    'independent_baseline_parameter_distance': float(np.linalg.norm(base - base_cold)),
    'original_full_response': {
        'saved_outcome': str(reference.outcome), 'saved_tail_step_gap': float(reference.tail_gap),
        'fixed_root_role': str(reference.root_role),
        'saved_fixed_root_spectrum': full_root_spectrum,
    },
    'conditions': [],
    'interpretation_limits': [
        'Feature removal changes the response mechanism, although the scalar coefficient histogram and label counts stay fixed.',
        'The scoring model still fits all original features and the intercept.',
        'Partial deployment is a standard fixed-point-preserving technique, not a new algorithm.',
        'Local stability at the saved root does not establish its uniqueness or a global basin theorem.',
        'All results use one fixed historical population, one response list and one initial model.',
    ],
}

def save_progress():
    report['elapsed_seconds'] = time.time() - start_time
    report['independent_cold_start_solves'] = independent_calls
    report['independent_max_gradient'] = independent_max_gradient
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(OUT / 'summary.csv', index=False)
    if traces:
        pd.DataFrame(traces).to_csv(OUT / 'trajectories.csv', index=False)

for condition in PLAN['conditions']:
    name = condition['name']
    active = list(condition['response_features'])
    eta = float(condition['deployment_step'])
    print(json.dumps({'event': 'condition_start', 'condition': name, 'response_features': active, 'eta': eta}), flush=True)
    theta = base.copy()
    history = [theta.copy()]
    raw_gaps, steps, twosteps = [], [], []
    status = 'unresolved'
    max_gradient = 0.0
    for update in range(300):
        raw_target, gradient = core.fit(shifted(theta, active), y, lam, theta)
        assert gradient <= 1e-9
        max_gradient = max(max_gradient, float(gradient))
        raw_gap = float(np.linalg.norm(raw_target - theta))
        new = theta + eta * (raw_target - theta)
        step_gap = float(np.linalg.norm(new - theta))
        two_gap = float(np.linalg.norm(new - history[-2])) if len(history) > 1 else np.nan
        raw_gaps.append(raw_gap)
        steps.append(step_gap)
        twosteps.append(two_gap)
        traces.append({'condition': name, 'update': update + 1, 'raw_G_gap': raw_gap,
                       'deployment_step_gap': step_gap, 'deployment_two_step_gap': two_gap,
                       'inner_gradient_maxabs': float(gradient), 'deployment_eta': eta})
        history.append(new.copy())
        theta = new
        if update >= 25 and max(raw_gaps[-10:]) < 1e-6:
            status = 'fixed'
            break
        if update >= 40 and min(steps[-10:]) > 1e-4 and max(twosteps[-10:]) < 1e-7:
            status = 'two_cycle'
            break
        if (update + 1) % 50 == 0:
            print(json.dumps({'event': 'progress', 'condition': name, 'updates': update + 1,
                              'raw_gap': raw_gap, 'deployment_gap': step_gap, 'two_gap': two_gap}), flush=True)
    previous = history[-2]
    cold_final, deployed_final, final_check = cold_map(theta, active, eta)
    cold_previous, deployed_previous, previous_check = cold_map(previous, active, eta)
    raw_final_residual = float(np.linalg.norm(cold_final - theta))
    closure_from_final = float(np.linalg.norm(deployed_final - previous))
    closure_from_previous = float(np.linalg.norm(deployed_previous - theta))
    if status == 'fixed':
        assert raw_final_residual < 1e-6
    if status == 'two_cycle':
        assert max(closure_from_final, closure_from_previous) < 1e-7
        assert np.linalg.norm(theta - previous) > 1e-4
    endpoint_path = OUT / f'endpoint_{name}.npz'
    np.savez_compressed(endpoint_path, theta=theta, theta_prev=previous, initial_theta=base,
                        theta_history=np.stack(history), independent_G_theta=cold_final,
                        independent_G_previous=cold_previous, active_response_features=np.array(active),
                        deployment_eta=eta, mask=mask, coefficients=e)
    result = {
        'name': name, 'response_features': active, 'deployment_eta': eta,
        'outcome': status, 'updates': update + 1,
        'tail_max_raw_G_gap': max(raw_gaps[-10:]),
        'tail_min_deployment_gap': min(steps[-10:]),
        'tail_max_deployment_gap': max(steps[-10:]),
        'tail_max_deployment_two_step_gap': max(twosteps[-10:]),
        'final_cold_raw_G_residual': raw_final_residual,
        'final_cycle_closure_from_theta': closure_from_final,
        'final_cycle_closure_from_previous': closure_from_previous,
        'max_inner_gradient': max_gradient,
        'endpoint_file': str(endpoint_path.relative_to(ROOT)),
        'cold_checks': {'final': final_check, 'previous': previous_check},
        'distance_to_original_full_response_fixed_root': float(np.linalg.norm(theta - full_fixed_root)),
        'endpoint_fixed_point_derivative_approx': spectrum(theta, active, eta) if status == 'fixed' else None,
        'coefficient_histogram_sha256': histogram_sha,
        'joint_coefficient_label_counts': list(joint),
    }
    if eta == .2:
        assert active == [0, 5, 7]
        result['original_full_G_fixed_residual'] = raw_final_residual
        result['original_full_response_fixed_root_spectrum'] = full_root_spectrum
        result['partial_deployment_fixed_points_preserved'] = True
    report['conditions'].append(result)
    summary_rows.append({key: value for key, value in result.items() if isinstance(value, (str, float, int, bool))})
    save_progress()
    print(json.dumps({'event': 'condition_complete', **summary_rows[-1]}), flush=True)

assert len(report['conditions']) == 4
assert PLAN_PATH.read_bytes() == PLAN_BYTES
assert np.array_equal(core.S, S_original)
assert SOURCE_HASHES == {str(path.relative_to(ROOT)): sha(path) for path in sources}
report['source_files_unchanged'] = True
report['all_four_planned_conditions_reported'] = True
save_progress()
print(json.dumps({'event': 'all_complete', 'conditions': len(report['conditions']),
                  'outcomes': {row['name']: row['outcome'] for row in report['conditions']},
                  'independent_cold_start_solves': independent_calls,
                  'independent_max_gradient': independent_max_gradient,
                  'elapsed_seconds': time.time() - start_time}), flush=True)
