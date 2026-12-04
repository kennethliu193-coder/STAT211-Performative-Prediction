"""Independent audit of historical-data and parameter-mixing experiments.

Does not import the primary optimizer or use its sufficient-statistic shortcuts.
Historical feature matrices are independently constructed column by column,
literally stacked, and assigned per-observation probability weights. All
reference fits start from zero using Armijo Newton.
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
OUT = ROOT / 'outputs/history-mixing-experiment'
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sigmoid(scores):
    return np.exp(-np.logaddexp(0., -scores))


def column_response(X, coefficient, theta, coordinates):
    shifted = X.copy()
    for column in coordinates:
        shifted[:, column] -= coefficient * theta[column]
    return shifted


def stack_snapshots(X, y, coefficient, history_parameters, mixture_weights, coordinates):
    weights = np.asarray(mixture_weights, dtype=float)
    assert len(history_parameters) == len(weights) and np.all(weights >= 0)
    assert abs(weights.sum() - 1) < 1e-13
    snapshots = [column_response(X, coefficient, theta, coordinates) for theta in history_parameters]
    Z = np.concatenate(snapshots, axis=0)
    labels = np.tile(y, len(weights))
    observation_weights = np.repeat(weights / len(y), len(y))
    assert abs(observation_weights.sum() - 1) < 1e-13
    return Z, labels, observation_weights


def weighted_objective_gradient(Z, labels, observation_weights, lam, theta):
    scores = Z @ theta
    probabilities = sigmoid(scores)
    value = float(observation_weights @ (np.logaddexp(0., scores) - labels * scores)
                  + lam / 2 * (theta @ theta))
    gradient = Z.T @ (observation_weights * (probabilities - labels)) + lam * theta
    return value, gradient, probabilities


def cold_newton(Z, labels, observation_weights, lam):
    """Fit the literal weighted rows, with the penalty added once."""
    theta = np.zeros(Z.shape[1])
    for iteration in range(150):
        value, gradient, probabilities = weighted_objective_gradient(Z, labels, observation_weights, lam, theta)
        error = float(max(abs(gradient)))
        if error < 1e-12:
            break
        Hessian = (Z.T * (observation_weights * probabilities * (1 - probabilities))) @ Z + lam * np.eye(Z.shape[1])
        direction = np.linalg.solve(Hessian, -gradient)
        if error < 1e-7:
            candidate = theta + direction
            _, candidate_gradient, _ = weighted_objective_gradient(Z, labels, observation_weights, lam, candidate)
            if max(abs(candidate_gradient)) < error:
                theta = candidate
                continue
        slope = float(gradient @ direction)
        step = 1.
        for _ in range(50):
            candidate = theta + step * direction
            candidate_value, _, _ = weighted_objective_gradient(Z, labels, observation_weights, lam, candidate)
            if candidate_value <= value + 1e-4 * step * slope:
                theta = candidate
                break
            step *= .5
        else:
            raise AssertionError(('independent Newton line search failed', error))
    value, gradient, _ = weighted_objective_gradient(Z, labels, observation_weights, lam, theta)
    error = float(max(abs(gradient)))
    assert np.isfinite(theta).all() and error < 1e-9, ('independent fit inaccurate', error)
    return theta, error, iteration + 1, value


def prepare_population():
    raw_path = ROOT / 'work/heterogeneity/cs-training.csv'
    assert digest(raw_path) == '1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac'
    raw = pd.read_csv(raw_path, index_col=0)
    assert raw.shape == (150000, 11)
    complete = raw.loc[~raw.isna().any(axis=1)]
    assert len(complete) == 120269
    y_all = complete['SeriousDlqin2yrs'].to_numpy(dtype=float)
    features = complete.drop(columns=['SeriousDlqin2yrs']).to_numpy(dtype=float)
    standardized = (features - features.mean(axis=0)) / features.std(axis=0, ddof=0)
    selected = np.concatenate([np.flatnonzero(y_all == 1), np.flatnonzero(y_all == 0)[:10000]])
    selected = selected[np.random.RandomState(0).permutation(len(selected))]
    X = np.column_stack([standardized[selected], np.ones(len(selected))])
    y = y_all[selected]
    assert X.shape == (18357, 11) and int(y.sum()) == 8357
    return X, y


def independent_response_list(X, y, baseline):
    score = X @ baseline
    total = round(len(y) / 4)
    positives = round(total * np.mean(y))
    mask = np.zeros(len(y), dtype=bool)
    for outcome, count in [(1, positives), (0, total - positives)]:
        indices = np.flatnonzero(y == outcome)
        ordered = indices[np.argsort(score[indices], kind='stable')]
        mask[ordered[:count]] = True
    coefficients = np.where(mask, 5. / (total / len(y)), 0.)
    assert (int(mask.sum()), int(y[mask].sum())) == (4589, 2089)
    return mask, coefficients


def expected_history_rows(t, nominal_weights):
    """Available-history startup: absent snapshots have index-1 and zero weight."""
    nominal = np.asarray(nominal_weights, dtype=float)
    used = min(len(nominal), t + 1)
    indices = np.full(len(nominal), -1, dtype=int)
    weights = np.zeros(len(nominal))
    indices[:used] = t - np.arange(used)
    weights[:used] = nominal[:used] / nominal[:used].sum()
    return indices, weights


def augmented_states(theta_history, memory):
    return np.stack([np.concatenate([theta_history[max(0, t - lag)]
                                    for lag in range(memory + 1)])
                     for t in range(len(theta_history))])


def independent_jacobian(X, y, e, lam, root, coordinates):
    Z = column_response(X, e, root, coordinates)
    p = sigmoid(Z @ root)
    r, w = p - y, p * (1 - p)
    H = (Z.T * w) @ Z / len(y) + lam * np.eye(X.shape[1])
    B = np.zeros((X.shape[1], X.shape[1]))
    for column in coordinates:
        B[column, column] -= np.mean(e * r)
        B[:, column] -= (Z.T @ (e * w)) / len(y) * root[column]
    F = Z.T @ r / len(y) + lam * root
    return -np.linalg.solve(H, B), float(max(abs(F)))


def main():
    start_time = time.time()
    summary_path = OUT / 'summary.json'
    if not summary_path.exists():
        raise SystemExit('Main experiment is incomplete; no numerical audit fits were run.')
    summary_hash = digest(summary_path)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    preflight = json.loads((OUT / 'preflight.json').read_text(encoding='utf-8'))
    plan = json.loads((OUT / 'analysis_plan.json').read_text(encoding='utf-8'))
    assert digest(OUT / 'analysis_plan.json') == summary['analysis_plan_sha256']
    assert (OUT / 'analysis_plan.json').read_bytes() == (ROOT / 'work/history_mixing/analysis_plan.json').read_bytes()
    assert summary['source_sha256'] == preflight['source_sha256']
    for path, expected in summary['source_sha256'].items():
        assert digest(ROOT / path) == expected, ('source changed', path)

    X, y = prepare_population()
    n, dim = X.shape
    lam = 1000 / n
    coordinates = np.array([0, 5, 7])
    observation_weights = np.full(n, 1 / n)
    baseline, baseline_gradient, _, baseline_objective = cold_newton(X, y, observation_weights, lam)
    mask, coefficients = independent_response_list(X, y, baseline)
    context = np.load(OUT / 'prepared_context.npz', allow_pickle=False)
    assert np.array_equal(context['response_features'], coordinates)
    assert abs(float(context['lambda_value']) - lam) < 1e-15
    assert np.array_equal(context['mask'], mask)
    assert np.array_equal(context['coefficients'], coefficients)
    baseline_distance = float(np.linalg.norm(baseline - context['baseline']))
    assert baseline_distance < 1e-8
    saved_root = context['fixed_root']
    J, root_stationarity = independent_jacobian(X, y, coefficients, lam, saved_root, coordinates)
    J_error = float(np.max(np.abs(J - context['raw_J'])))
    assert J_error < 1e-10 and root_stationarity < 1e-9
    root_rows, root_y, root_weights = stack_snapshots(X, y, coefficients, [saved_root], [1.], coordinates)
    root_fit, root_gradient, _, root_objective = cold_newton(root_rows, root_y, root_weights, lam)
    root_residual = float(np.linalg.norm(root_fit - saved_root))
    assert root_residual < 1e-8
    norm_bound = float(np.sqrt(2 * np.log(2) / lam))
    assert baseline_objective <= np.log(2) + 1e-10 and root_objective <= np.log(2) + 1e-10

    rows = summary['results']
    planned = {p['name']: p for p in plan['conditions']}
    assert len(rows) == len(planned) == summary['conditions'] == 16
    assert {r['case'] for r in rows} == set(planned)
    traces = pd.read_csv(OUT / 'trajectories.csv')
    checks, snapshots = [], {}
    cold_solves = 2
    max_cold_gradient = max(baseline_gradient, root_gradient)
    max_primary_gradient = 0.
    max_parameter_distance = 0.
    max_objective_difference = 0.
    first_targets = []
    for row in rows:
        case = row['case']
        condition = planned[case]
        family, eta = condition['family'], float(condition['eta'])
        nominal = np.asarray(condition['nominal_weights'], dtype=float)
        window, updates = len(nominal), int(row['updates'])
        assert family == row['family'] and abs(eta - row['eta']) < 1e-15
        assert window == row['window'] and np.array_equal(nominal, row['nominal_weights'])
        saved = np.load(ROOT / row['endpoint_file'], allow_pickle=False)
        theta, targets, G = saved['theta_history'], saved['training_target_history'], saved['diagnostic_G_history']
        indices, weights = saved['snapshot_history_indices'], saved['snapshot_weights']
        assert theta.shape == G.shape == (updates + 1, dim)
        assert targets.shape == (updates, dim)
        assert indices.shape == weights.shape == (updates, window)
        assert saved['train_gradient_history'].shape == (updates,)
        assert str(saved['family']) == family and abs(float(saved['eta']) - eta) < 1e-15
        assert np.array_equal(saved['nominal_weights'], nominal)
        assert np.array_equal(saved['mask'], mask) and np.array_equal(saved['coefficients'], coefficients)
        assert np.linalg.norm(theta[0] - baseline) < 1e-8
        assert np.array_equal(saved['fixed_root'], saved_root)
        assert max(np.linalg.norm(theta, axis=1)) <= norm_bound + 1e-8
        assert max(np.linalg.norm(targets, axis=1)) <= norm_bound + 1e-8
        assert max(np.linalg.norm(G, axis=1)) <= norm_bound + 1e-8
        assert max(saved['train_gradient_history']) <= plan['inner_gradient_tolerance']
        assert np.all(weights >= 0) and np.max(abs(weights.sum(axis=1) - 1)) < 1e-13
        for t in range(updates):
            exp_indices, exp_weights = expected_history_rows(t, nominal)
            assert np.array_equal(indices[t], exp_indices)
            assert max(abs(weights[t] - exp_weights)) < 1e-14
        recurrence = theta[:-1] + eta * (targets - theta[:-1])
        recurrence_error = float(max(np.linalg.norm(theta[1:] - recurrence, axis=1)))
        assert recurrence_error < 1e-12
        aug = augmented_states(theta, window - 1)
        augmented_error = float(np.max(abs(aug - saved['augmented_history'])))
        assert augmented_error < 1e-14
        residuals = np.linalg.norm(G - theta, axis=1)
        assert abs(residuals[-1] - row['final_raw_G_residual']) < 1e-12
        assert abs(np.linalg.norm(theta[-1] - saved_root) - row['distance_to_saved_root']) < 1e-12
        case_trace = traces[traces['case'] == case].sort_values('update')
        assert len(case_trace) == updates
        assert np.array_equal(case_trace['update'].to_numpy(), np.arange(1, updates + 1))
        assert max(abs(case_trace['raw_G_residual_before'].to_numpy() - residuals[:-1])) < 1e-12
        assert max(abs(case_trace['inner_gradient'].to_numpy() - saved['train_gradient_history'])) < 1e-14
        assert max(case_trace['diagnostic_gradient']) <= plan['inner_gradient_tolerance']
        available = np.minimum(window, np.arange(1, updates + 1))
        assert np.array_equal(case_trace['available_snapshots'].to_numpy(), available)
        work_keys = [str(k) for k in saved['work_keys']]
        work = saved['work_history']
        assert work.shape == (updates, len(work_keys))
        for kind in ['gradient', 'hessian', 'objective']:
            call_column = work_keys.index(kind + '_calls')
            row_column = work_keys.index(kind + '_sample_rows')
            assert np.array_equal(work[:, row_column], work[:, call_column] * n * available)
        for k, key in enumerate(work_keys):
            assert np.array_equal(case_trace[key].to_numpy(), work[:, k])
            assert float(work[:, k].sum()) == float(row[key])
        expected_row_passes = sum(row[k] for k in ('gradient_sample_rows', 'hessian_sample_rows', 'objective_sample_rows')) / n
        assert abs(row['training_row_passes_divided_by_n'] - expected_row_passes) < 1e-9
        assert row['max_stored_snapshot_rows'] == n * min(window, updates)

        sample_times = {0, min(window - 1, updates - 1), min(window, updates - 1),
                        updates // 2, updates - 1}
        if row['outcome'] == 'periodic':
            period = int(row['period'])
            sample_times.update(range(max(0, updates - period), updates))
        fit_records = []
        for t in sorted(sample_times):
            active = indices[t] >= 0
            population_history = [theta[int(idx)] for idx in indices[t, active]]
            Z, repeated_y, observation_w = stack_snapshots(X, y, coefficients, population_history,
                                                          weights[t, active], coordinates)
            fitted, gradient, iterations, objective = cold_newton(Z, repeated_y, observation_w, lam)
            saved_value, saved_gradient, _ = weighted_objective_gradient(Z, repeated_y, observation_w, lam, targets[t])
            distance = float(np.linalg.norm(fitted - targets[t]))
            gradient_error = float(max(abs(saved_gradient)))
            objective_difference = abs(saved_value - objective)
            assert distance < 1e-7 and gradient_error < 1e-9
            assert objective <= np.log(2) + 1e-10 and objective_difference < 1e-9
            max_parameter_distance = max(max_parameter_distance, distance)
            max_cold_gradient = max(max_cold_gradient, gradient)
            max_primary_gradient = max(max_primary_gradient, gradient_error)
            max_objective_difference = max(max_objective_difference, objective_difference)
            cold_solves += 1
            fit_records.append({'t': t, 'active_snapshots': int(active.sum()),
                                'parameter_distance': distance, 'primary_gradient_recomputed': gradient_error,
                                'independent_gradient': gradient, 'objective_difference': objective_difference,
                                'cold_start_iterations': iterations})
        # Unscaled latest-population G at the final parameter, independent from the mixed target.
        final_Z, final_y, final_weights = stack_snapshots(X, y, coefficients, [theta[-1]], [1.], coordinates)
        final_G, final_gradient, _, _ = cold_newton(final_Z, final_y, final_weights, lam)
        cold_solves += 1
        final_fit_distance = float(np.linalg.norm(final_G - G[-1]))
        final_residual = float(np.linalg.norm(final_G - theta[-1]))
        assert final_fit_distance < 1e-7
        max_parameter_distance = max(max_parameter_distance, final_fit_distance)
        max_cold_gradient = max(max_cold_gradient, final_gradient)
        if row['outcome'] == 'fixed':
            assert updates >= plan['minimum_updates']
            assert max(residuals[:-1][-plan['fixed_tail']:]) < plan['fixed_tolerance']
            assert final_residual < plan['fixed_tolerance']
            spread = max(np.linalg.norm(theta[-1] - theta[max(0, updates - lag)]) for lag in range(window))
            assert spread < plan['fixed_tolerance']
            classification = {'declared_outcome': 'fixed', 'independent_final_G_residual': final_residual,
                              'full_history_spread': float(spread), 'checks_passed': True}
        elif row['outcome'] == 'periodic':
            period = int(row['period'])
            period_window = max(50, 5 * period)
            assert int(row['period_window']) == period_window
            errors = np.linalg.norm(aug[-period_window:] - aug[-period_window - period:-period], axis=1)
            adjacent = np.linalg.norm(np.diff(aug[-period_window - 1:], axis=0), axis=1)
            assert max(errors) < 1e-7 and min(adjacent) > 1e-4
            classification = {'declared_outcome': 'periodic', 'period': period,
                              'window_closure_max_error': float(max(errors)), 'checks_passed': True}
        else:
            assert row['outcome'] == 'budget' and updates == plan['max_updates']
            spread = max(np.linalg.norm(theta[-1] - theta[max(0, updates - lag)]) for lag in range(window))
            assert not (max(residuals[:-1][-plan['fixed_tail']:]) < plan['fixed_tolerance']
                        and spread < plan['fixed_tolerance'])
            for candidate in plan['period_candidates']:
                comparison_window = max(50, 5 * candidate)
                if len(aug) < comparison_window + candidate:
                    continue
                errors = np.linalg.norm(aug[-comparison_window:]
                                        - aug[-comparison_window - candidate:-candidate], axis=1)
                adjacent = np.linalg.norm(np.diff(aug[-comparison_window - 1:], axis=0), axis=1)
                assert not (max(errors) < 1e-7 and min(adjacent) > 1e-4)
            classification = {'declared_outcome': 'budget',
                              'final_fixed_and_tested_period_rules_not_met': True,
                              'status': 'Unresolved at planned budget, not a proof of divergence.'}
        final_score = final_Z @ theta[-1]
        final_loss = float(np.mean(np.logaddexp(0., final_score) - y * final_score))
        assert abs(final_loss - row['final_performative_log_loss']) < 1e-12
        first_targets.append(targets[0])
        snapshots[case] = theta.copy()
        checks.append({'case': case, 'family': family, 'window': window, 'updates': updates,
                       'recurrence_error': recurrence_error, 'augmented_state_error': augmented_error,
                       'history_indices_and_weights_passed': True, 'work_counters_passed': True,
                       'selected_mixture_cold_fits': fit_records, 'independent_final_G_residual': final_residual,
                       'final_G_parameter_distance': final_fit_distance, 'classification': classification})
        print(json.dumps({'event': 'case_audited', 'case': case, 'cold_fits': len(fit_records) + 1}), flush=True)

    first_distance = max(float(np.linalg.norm(t - first_targets[0])) for t in first_targets)
    assert first_distance < 1e-10
    RRM_parameter = snapshots['parameter_eta_1']
    RRM_data = snapshots['data_uniform_1']
    assert RRM_parameter.shape == RRM_data.shape
    RRM_distance = float(max(np.linalg.norm(RRM_parameter - RRM_data, axis=1)))
    assert RRM_distance < 1e-12
    with np.load(ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz') as old:
        current = snapshots['parameter_eta_0.2']
        assert current.shape == old['theta_history'].shape
        eta_distance = float(max(np.linalg.norm(current - old['theta_history'], axis=1)))
        assert eta_distance < 1e-8
    with np.load(ROOT / 'outputs/delay-response-experiment/endpoint_delay_0_eta_1.npz') as old:
        count = min(len(RRM_parameter), len(old['theta_history']))
        previous_RRM_distance = float(max(np.linalg.norm(RRM_parameter[:count] - old['theta_history'][:count], axis=1)))
        assert previous_RRM_distance < 1e-8
    assert digest(summary_path) == summary_hash
    for path, expected in summary['source_sha256'].items():
        assert digest(ROOT / path) == expected
    report = {'status': 'passed', 'method': 'Independent raw-data preprocessing, column-wise responses, literal weighted stacked rows, cold-start Armijo Newton; no primary numerical core import.',
              'main_summary_sha256': summary_hash, 'audit_script_sha256': digest(Path(__file__)),
              'all_16_conditions_checked': True, 'source_files_unchanged': True,
              'population_and_response_list_independently_reconstructed': True,
              'baseline_parameter_distance': baseline_distance,
              'independent_root_G_residual': root_residual, 'root_jacobian_max_entry_difference': J_error,
              'independent_cold_start_solves': cold_solves,
              'max_independent_inner_gradient': max_cold_gradient,
              'max_sampled_primary_fit_gradient_recomputed': max_primary_gradient,
              'max_independent_refit_parameter_distance': max_parameter_distance,
              'max_independent_objective_difference': max_objective_difference,
              'first_target_max_parameter_distance': first_distance,
              'RRM_control_full_trajectory_distance': RRM_distance,
              'previous_eta_0p2_full_trajectory_distance': eta_distance,
              'previous_RRM_common_prefix_distance': previous_RRM_distance,
              'cases': checks, 'elapsed_seconds': time.time() - start_time,
              'scope_limits': ['All saved algebraic updates, snapshot indices/weights and workload counters checked; independent optimization repeated only for prespecified selected mixture states, every endpoint latest-population G, and declared-period phases.',
                               'Did not independently rerun every intermediate optimization or primary wall-clock timing.',
                               'Budget classifications are finite-budget unresolved outcomes, not proof of divergence.']}
    (OUT / 'independent_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['status', 'independent_cold_start_solves',
                                           'max_independent_refit_parameter_distance', 'elapsed_seconds']}, indent=2))


if __name__ == '__main__':
    main()
