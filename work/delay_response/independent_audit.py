"""Independent audit of saved pure-delay trajectories; never changes main results.

Uses separate raw-data preprocessing, column-wise response construction and a
cold-start Newton optimizer. Does not import alignment_core or run_experiment.
"""
from pathlib import Path
import os
import sys
import json
import hashlib
import time

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/delay-response-experiment'
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sigmoid(scores):
    return np.exp(-np.logaddexp(0., -scores))


def cold_newton(Z, y, lam):
    """Cold start and Armijo Newton, independent from primary hybr root fit."""
    n, dim = Z.shape
    theta = np.zeros(dim)
    for iteration in range(120):
        scores = Z @ theta
        prob = sigmoid(scores)
        gradient = Z.T @ (prob - y) / n + lam * theta
        error = float(np.max(np.abs(gradient)))
        if error < 1e-12:
            break
        Hessian = (Z.T * (prob * (1 - prob))) @ Z / n + lam * np.eye(dim)
        direction = np.linalg.solve(Hessian, -gradient)
        if error < 1e-7:
            candidate = theta + direction
            candidate_gradient = Z.T @ (sigmoid(Z @ candidate) - y) / n + lam * candidate
            if max(abs(candidate_gradient)) < error:
                theta = candidate
                continue
        value = float(np.mean(np.logaddexp(0., scores) - y * scores) + lam / 2 * (theta @ theta))
        slope = float(gradient @ direction)
        step = 1.
        for _ in range(50):
            candidate = theta + step * direction
            candidate_scores = Z @ candidate
            candidate_value = float(np.mean(np.logaddexp(0., candidate_scores) - y * candidate_scores)
                                    + lam / 2 * (candidate @ candidate))
            if candidate_value <= value + 1e-4 * step * slope:
                theta = candidate
                break
            step *= .5
        else:
            raise AssertionError(('independent line search failed', error))
    gradient = Z.T @ (sigmoid(Z @ theta) - y) / n + lam * theta
    error = float(max(abs(gradient)))
    assert np.isfinite(theta).all() and error < 1e-9, ('independent fit inaccurate', error)
    return theta, error, iteration + 1


def column_response(X, coefficient, theta, coordinates):
    shifted = X.copy()
    for column in coordinates:
        shifted[:, column] -= coefficient * theta[column]
    return shifted


def state_history(theta, delay):
    # Independently express stored delayed state, newest block first.
    return np.stack([np.concatenate([theta[max(0, t - lag)] for lag in range(delay + 1)])
                     for t in range(len(theta))])


def independent_jacobian(X, y, e, lam, root, coordinates):
    """Implicit derivative by direct coordinate construction of dF/dtheta."""
    Z = column_response(X, e, root, coordinates)
    p = sigmoid(Z @ root)
    r = p - y
    w = p * (1 - p)
    n, dim = Z.shape
    H = (Z.T * w) @ Z / n + lam * np.eye(dim)
    B = np.zeros((dim, dim))
    for column in coordinates:
        B[column, column] -= np.mean(e * r)
        B[:, column] -= (Z.T @ (e * w)) / n * root[column]
    F = Z.T @ r / n + lam * root
    return -np.linalg.solve(H, B), float(max(abs(F)))


def main():
    start = time.time()
    summary_path = OUT / 'summary.json'
    if not summary_path.exists():
        raise SystemExit('Main experiment is not complete; no independent fits were run.')
    original_summary_hash = digest(summary_path)
    report = json.loads(summary_path.read_text(encoding='utf-8'))
    preflight = json.loads((OUT / 'preflight.json').read_text(encoding='utf-8'))
    plan = json.loads((OUT / 'analysis_plan.json').read_text(encoding='utf-8'))
    assert digest(OUT / 'analysis_plan.json') == report['analysis_plan_sha256']
    assert (OUT / 'analysis_plan.json').read_bytes() == (ROOT / 'work/delay_response/analysis_plan.json').read_bytes()
    for path, expected in report['source_sha256'].items():
        assert digest(ROOT / path) == expected, ('source changed', path)
    assert report['source_sha256'] == preflight['source_sha256']
    context = np.load(OUT / 'prepared_context.npz', allow_pickle=False)

    # Rebuild the original population without calling the original loader.
    raw_path = ROOT / 'work/heterogeneity/cs-training.csv'
    assert digest(raw_path) == plan['fixed_population']['raw_sha256']
    raw = pd.read_csv(raw_path, index_col=0)
    assert raw.shape == (150000, 11)
    complete = raw.loc[~raw.isna().any(axis=1)]
    assert len(complete) == 120269
    y_all = complete['SeriousDlqin2yrs'].to_numpy(dtype=float)
    a = complete.drop(columns=['SeriousDlqin2yrs']).to_numpy(dtype=float)
    standardized = (a - np.mean(a, axis=0)) / np.std(a, axis=0, ddof=0)
    selected = np.concatenate([np.where(y_all == 1)[0], np.where(y_all == 0)[0][:10000]])
    selected = selected[np.random.RandomState(0).permutation(len(selected))]
    X = np.column_stack([standardized[selected], np.ones(len(selected))])
    y = y_all[selected]
    n, dim = X.shape
    assert (n, dim) == (18357, 11) and int(sum(y)) == 8357
    lam = 1000 / n
    coordinates = np.array([0, 5, 7])
    assert np.array_equal(context['response_features'], coordinates)
    assert abs(float(context['lambda_value']) - lam) < 1e-15
    baseline, baseline_gradient, _ = cold_newton(X, y, lam)
    baseline_distance = float(np.linalg.norm(baseline - context['baseline']))
    assert baseline_distance < 1e-8
    score = X @ baseline
    mask = np.zeros(n, dtype=bool)
    total = round(n / 4)
    positives = round(total * np.mean(y))
    for outcome, count in [(1, positives), (0, total - positives)]:
        indices = np.flatnonzero(y == outcome)
        low = indices[np.argsort(score[indices], kind='stable')[:count]]
        mask[low] = True
    e = np.where(mask, 5.0 / (total / n), 0.0)
    assert np.array_equal(mask, context['mask'])
    assert np.array_equal(e, context['coefficients'])
    assert (int(mask.sum()), int(y[mask].sum())) == (4589, 2089)
    assert digest(raw_path) == plan['fixed_population']['raw_sha256']
    root = context['fixed_root']
    J, root_stationarity = independent_jacobian(X, y, e, lam, root, coordinates)
    J_distance = float(np.max(np.abs(J - context['raw_J'])))
    assert J_distance < 1e-10 and root_stationarity < 1e-9
    root_fit, root_gradient, _ = cold_newton(column_response(X, e, root, coordinates), y, lam)
    root_residual = float(np.linalg.norm(root_fit - root))
    assert root_residual < 1e-8

    rows = report['main_results']
    expected_pairs = {(d, float(eta)) for d in plan['delays'] for eta in plan['update_shares']}
    assert {(r['delay'], float(r['eta'])) for r in rows} == expected_pairs
    assert len(rows) == len(expected_pairs) == 24
    checks = []
    max_cold_gradient = max(baseline_gradient, root_gradient)
    max_cold_parameter_distance = 0.
    max_sampled_saved_gradient = 0.
    cold_solves = 2
    finite_difference_checks = []
    for h in [1e-5, 5e-6]:
        finite_J = np.zeros_like(J)
        for column in range(dim):
            perturb = np.zeros(dim)
            perturb[column] = h
            plus, gp, _ = cold_newton(column_response(X, e, root + perturb, coordinates), y, lam)
            minus, gm, _ = cold_newton(column_response(X, e, root - perturb, coordinates), y, lam)
            finite_J[:, column] = (plus - minus) / (2 * h)
            max_cold_gradient = max(max_cold_gradient, gp, gm)
            cold_solves += 2
        maximum_error = float(np.max(np.abs(finite_J - J)))
        relative_error = float(np.linalg.norm(finite_J - J) / np.linalg.norm(J))
        assert maximum_error < 1e-5 and relative_error < 1e-5
        finite_difference_checks.append({'h': h, 'max_entry_error': maximum_error,
                                         'relative_frobenius_error': relative_error,
                                         'cold_start_fits': 2 * dim})
    norm_bound = np.sqrt(2 * np.log(2) / lam)
    traces = pd.read_csv(OUT / 'trajectories.csv')
    for row in rows:
        case = row['case']
        saved = np.load(ROOT / row['endpoint_file'], allow_pickle=False)
        theta = saved['theta_history']
        G = saved['G_history']
        lag = saved['lag_indices']
        delay, eta, updates = int(row['delay']), float(row['eta']), int(row['updates'])
        assert theta.shape == G.shape == (updates + 1, dim)
        assert int(saved['delay']) == delay and abs(float(saved['eta']) - eta) < 1e-15
        assert np.linalg.norm(theta[0] - baseline) < 1e-8
        assert np.array_equal(saved['mask'], mask) and np.array_equal(saved['coefficients'], e)
        expected_lag = np.maximum(0, np.arange(updates) - delay)
        assert np.array_equal(lag, expected_lag)
        recurrence = theta[:-1] + eta * (G[expected_lag] - theta[:-1])
        recurrence_error = float(max(np.linalg.norm(theta[1:] - recurrence, axis=1)))
        assert recurrence_error < 1e-12
        states = state_history(theta, delay)
        state_distance = float(np.max(np.abs(states - saved['augmented_history'])))
        assert state_distance < 1e-14
        assert max(np.linalg.norm(theta, axis=1)) <= norm_bound + 1e-8
        assert max(np.linalg.norm(G, axis=1)) <= norm_bound + 1e-8
        all_raw = np.linalg.norm(G - theta, axis=1)
        assert abs(all_raw[-1] - row['final_raw_G_residual']) < 1e-12
        tail = max(all_raw[:-1][-plan['fixed_tail_length']:])
        spread = max(np.linalg.norm(theta[-1] - theta[max(0, updates - j)]) for j in range(delay + 1))
        assert abs(tail - row['tail_max_raw_G_residual']) < 1e-12
        assert abs(spread - row['history_spread']) < 1e-12
        trace = traces[traces['case'] == case].sort_values('update')
        assert len(trace) == updates
        assert np.array_equal(trace.lag_index.to_numpy(), expected_lag)
        assert max(abs(trace.raw_G_residual_before.to_numpy() - all_raw[:-1])) < 1e-12
        assert max(abs(trace.deployment_step.to_numpy() - np.linalg.norm(np.diff(theta, axis=0), axis=1))) < 1e-12

        # Every endpoint plus prescribed internal states; periodic endpoints also
        # refit every phase required to close the last full cycle.
        sample_indices = {0, min(delay, updates), min(delay + 1, updates), updates // 2, updates}
        period = int(row['period']) if row['period'] is not None else None
        if row['outcome'] == 'periodic':
            sample_indices.update(max(0, updates - phase - delay) for phase in range(period))
        fits = {}
        local_max_distance = 0.
        for t in sorted(sample_indices):
            Z = column_response(X, e, theta[t], coordinates)
            saved_gradient = Z.T @ (sigmoid(Z @ G[t]) - y) / n + lam * G[t]
            saved_error = float(max(abs(saved_gradient)))
            assert saved_error <= plan['inner_gradient_tolerance']
            fitted, gradient, _ = cold_newton(Z, y, lam)
            parameter_distance = float(np.linalg.norm(fitted - G[t]))
            assert parameter_distance < 1e-7
            fits[t] = fitted
            local_max_distance = max(local_max_distance, parameter_distance)
            max_cold_gradient = max(max_cold_gradient, gradient)
            max_sampled_saved_gradient = max(max_sampled_saved_gradient, saved_error)
            cold_solves += 1
        max_cold_parameter_distance = max(max_cold_parameter_distance, local_max_distance)
        cold_final_residual = float(np.linalg.norm(fits[updates] - theta[-1]))
        classification_check = {'declared_outcome': row['outcome']}
        if row['outcome'] == 'fixed':
            assert updates >= plan['minimum_updates']
            assert tail < plan['fixed_point_tolerance'] and spread < plan['fixed_point_tolerance']
            assert cold_final_residual < plan['fixed_point_tolerance']
            classification_check['fixed_point_checks_passed'] = True
        elif row['outcome'] == 'periodic':
            window = max(30, 5 * period)
            assert len(states) >= window + period
            errors = np.linalg.norm(states[-window:] - states[-window-period:-period], axis=1)
            adjacent = np.linalg.norm(np.diff(states[-window-1:], axis=0), axis=1)
            assert max(errors) < plan['period_tolerance']
            assert min(adjacent) > plan['minimum_periodic_adjacent_state_gap']
            closures = []
            for phase in range(period):
                t = updates - phase
                lag_t = max(0, t - delay)
                next_independent = (1 - eta) * theta[t] + eta * fits[lag_t]
                closures.append(float(np.linalg.norm(next_independent - theta[t + 1 - period])))
            # Last-window numerical periodicity plus independent fitted-map closure.
            assert max(closures) < 2 * plan['period_tolerance']
            classification_check.update({'period': period, 'max_periodic_state_error': float(max(errors)),
                                         'minimum_adjacent_state_gap': float(min(adjacent)),
                                         'max_independent_cycle_closure': max(closures)})
        else:
            assert row['outcome'] == 'budget' and updates == plan['max_updates']
            classification_check['budget_not_called_divergence'] = True

        # Independently build augmented state transition for the local prediction.
        A = np.zeros((dim * (delay + 1), dim * (delay + 1)))
        for j in range(dim):
            A[j, j] += 1 - eta
        A[:dim, delay * dim:(delay + 1) * dim] += eta * J
        for block in range(1, delay + 1):
            A[block * dim:(block + 1) * dim, (block - 1) * dim:block * dim] = np.eye(dim)
        radius = float(max(abs(np.linalg.eigvals(A))))
        assert abs(radius - row['local_radius']) < 1e-9
        old_distance = None
        if delay == 0 and eta == .2:
            old = np.load(ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz', allow_pickle=False)['theta_history']
            assert theta.shape == old.shape
            old_distance = float(max(np.linalg.norm(theta - old, axis=1)))
            assert old_distance < 1e-8
        checks.append({'case': case, 'updates': updates, 'recurrence_error': recurrence_error,
                       'augmented_state_error': state_distance, 'independent_refit_states': sorted(sample_indices),
                       'max_independent_refit_parameter_distance': local_max_distance,
                       'independent_final_raw_G_residual': cold_final_residual,
                       'local_spectral_radius': radius, 'classification': classification_check,
                       'original_eta_point2_trajectory_distance': old_distance})
        print(json.dumps({'event': 'independent_audit_case_complete', 'case': case,
                          'outcome': row['outcome'], 'cold_refits': len(sample_indices)}), flush=True)

    assert digest(summary_path) == original_summary_hash
    for path, expected in report['source_sha256'].items():
        assert digest(ROOT / path) == expected
    result = {'status': 'passed', 'method': 'Independent raw-data preparation, per-column feedback and cold-start Armijo Newton; no primary numerical core import.',
              'main_summary_sha256': original_summary_hash,
              'all_24_conditions_checked': len(checks) == 24,
              'sources_unchanged': True, 'raw_data_hash_verified': True,
              'population_and_response_list_independently_reconstructed': True,
              'baseline_parameter_distance': baseline_distance,
              'root_jacobian_max_entry_difference': J_distance,
              'root_stationarity_maxabs': root_stationarity, 'independent_root_G_residual': root_residual,
              'independent_central_difference_J_checks': finite_difference_checks,
              'independent_cold_start_solves': cold_solves,
              'max_independent_inner_gradient': max_cold_gradient,
              'max_sampled_primary_fit_gradient_recomputed': max_sampled_saved_gradient,
              'max_independent_refit_parameter_distance': max_cold_parameter_distance,
              'cases': checks, 'elapsed_seconds': time.time() - start,
              'limits': ['Audits all saved deployment steps algebraically; independently refits selected states and every final endpoint, not every intermediate G fit.',
                         'Does not establish a unique PS, global convergence theorem, or real-world delay estimates.',
                         'Main small-perturbation probes are not independently retrained in this audit.']}
    (OUT / 'independent_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
