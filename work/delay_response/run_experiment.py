"""Pure response-delay experiment; preserves the previous source/results.

From the workspace/repository root:
    python work/delay_response/run_experiment.py
Uses the unchanged empirical G and caches G(theta_t) for delayed deployment.
"""
from pathlib import Path
import os
import sys
import json
import csv
import hashlib
import time
import ast

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXT = ROOT / 'outputs/heterogeneity-pilot/extension'
OUT = ROOT / 'outputs/delay-response-experiment'
sys.path.insert(0, str(EXT))
import alignment_core as core
import numpy as np
import pandas as pd
from scipy.special import expit

PLAN_BYTES = (HERE / 'analysis_plan.json').read_bytes()
PLAN = json.loads(PLAN_BYTES)
PLAN_SHA = hashlib.sha256(PLAN_BYTES).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def augmented(history, delay):
    return np.concatenate([history[max(0, len(history) - 1 - lag)] for lag in range(delay + 1)])


def augmented_jacobian(J, eta, delay):
    dim = J.shape[0]
    A = np.zeros((dim * (delay + 1), dim * (delay + 1)))
    A[:dim, :dim] += (1 - eta) * np.eye(dim)
    A[:dim, delay * dim:(delay + 1) * dim] += eta * J
    if delay:
        A[dim:, :-dim] = np.eye(dim * delay)
    return A


def polynomial_radius(J, eta, delay):
    radii = []
    max_residual = 0.0
    for value in np.linalg.eigvals(J):
        coefficients = np.zeros(delay + 2, dtype=complex)
        coefficients[0] = 1
        coefficients[1] -= 1 - eta
        coefficients[-1] -= eta * value
        roots = np.roots(coefficients)
        radii.extend(abs(roots))
        max_residual = max(max_residual, float(max(abs(np.polyval(coefficients, roots)))))
    return float(max(radii)), max_residual


def period_match(states, periods, tolerance, adjacent_min):
    values = np.asarray(states)
    for period in periods:
        window = max(30, 5 * period)
        if len(values) < window + period:
            continue
        errors = np.linalg.norm(values[-window:] - values[-window - period:-period], axis=1)
        if max(errors) < tolerance:
            adjacent = np.linalg.norm(np.diff(values[-window - 1:], axis=0), axis=1)
            if min(adjacent) > adjacent_min:
                return period, float(max(errors)), window
    return None, None, None


def main():
    if (OUT / 'summary.json').exists():
        raise SystemExit('Results already exist. Refusing to overwrite the saved experiment.')
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [HERE / 'analysis_plan.json', Path(__file__).resolve(), EXT / 'alignment_core.py',
               EXT / 'run_label_matched.py', EXT / 'label_matched/summary.csv',
               EXT / 'label_matched/endpoint_low_risk_within_label_5.npz',
               EXT / 'label_matched/endpoint_high_risk_within_label_0.npz',
               ROOT / 'work/heterogeneity/cs-training.csv',
               ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz']
    source_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    assert sha(ROOT / 'work/heterogeneity/cs-training.csv') == PLAN['fixed_population']['raw_sha256']
    X, y = core.load_population()
    n, dim = X.shape
    lam = 1000 / n
    assert (n, dim) == (18357, 11)
    assert np.array_equal(core.S, PLAN['fixed_population']['response_coordinates'])
    baseline, baseline_gradient = core.fit(X, y, lam, np.zeros(dim))
    with np.load(EXT / 'label_matched/endpoint_high_risk_within_label_0.npz', allow_pickle=False) as ref:
        assert np.linalg.norm(baseline - ref['theta']) < 1e-8
    margin = X @ baseline
    count = round(n * .25)
    k1 = round(count * y.mean())
    mask = np.zeros(n, dtype=bool)
    for ids, k in [(np.flatnonzero(y == 1), k1), (np.flatnonzero(y == 0), count - k1)]:
        mask[ids[np.argsort(margin[ids], kind='stable')[:k]]] = True
    e = mask * 5.0 / (count / n)
    histogram_sha = hashlib.sha256(np.sort(e).tobytes()).hexdigest()
    reference = pd.read_csv(EXT / 'label_matched/summary.csv')
    reference = reference[(reference.assignment == 'low_risk_within_label') & (reference.mu == 5)].iloc[0]
    assert histogram_sha == reference.histogram_sha256
    joint = (int(sum(mask & (y == 1))), int(sum(mask & (y == 0))),
             int(sum(~mask & (y == 1))), int(sum(~mask & (y == 0))))
    assert joint == ast.literal_eval(reference.joint_counts)
    with np.load(EXT / 'label_matched/endpoint_low_risk_within_label_5.npz', allow_pickle=False) as saved:
        fixed_root = saved['fixed_point'].copy()
    F, H, B = core.stationarity(fixed_root, X, y, e, lam)
    J = -np.linalg.solve(H, B)
    assert max(abs(F)) < 1e-9
    assert abs(max(abs(np.linalg.eigvals(J))) - 4.389102187577251) < 1e-8
    refit, _ = core.fit(core.response(X, fixed_root, e), y, lam, np.zeros(dim))
    assert np.linalg.norm(refit - fixed_root) < 1e-8
    norm_bound = float(np.sqrt(2 * np.log(2) / lam))
    np.savez_compressed(OUT / 'prepared_context.npz', baseline=baseline, fixed_root=fixed_root,
                        mask=mask, coefficients=e, raw_J=J, response_features=core.S,
                        lambda_value=lam, population_n=n)
    (OUT / 'analysis_plan.json').write_bytes(PLAN_BYTES)
    write_json(OUT / 'preflight.json', {'analysis_plan_sha256': PLAN_SHA, 'source_sha256': source_hashes,
               'n': n, 'dimension': dim, 'lambda': lam, 'baseline_gradient': float(baseline_gradient),
               'responders': int(sum(mask)), 'joint_counts': joint, 'histogram_sha256': histogram_sha,
               'full_G_fixed_root_residual': float(np.linalg.norm(refit - fixed_root)),
               'theta_and_refit_norm_upper_bound': norm_bound})
    cases = [(delay, eta) for delay in PLAN['delays'] for eta in PLAN['update_shares']]
    summary, traces, probes = [], [], []
    start_time = time.time()
    for delay, eta in cases:
        case = f'delay_{delay}_eta_{eta:g}'
        print(json.dumps({'event': 'case_start', 'case': case}), flush=True)
        A = augmented_jacobian(J, eta, delay)
        eigenvalues, vectors = np.linalg.eig(A)
        radius = float(max(abs(eigenvalues)))
        poly_radius, polynomial_residual = polynomial_radius(J, eta, delay)
        assert abs(radius - poly_radius) < 1e-9 and polynomial_residual < 1e-9
        history, g_history, inner_gradients = [baseline.copy()], [], []
        states = [augmented(history, delay)]
        residuals, lags, steps = [], [], []
        outcome, period, period_error, period_window = 'budget', None, None, None
        for t in range(PLAN['max_updates']):
            theta = history[-1]
            target, grad = core.fit(core.response(X, theta, e), y, lam, theta)
            assert grad <= PLAN['inner_gradient_tolerance']
            assert np.linalg.norm(target) <= norm_bound + 1e-8
            g_history.append(target.copy())
            inner_gradients.append(float(grad))
            residual = float(np.linalg.norm(target - theta))
            lag = max(0, t - delay)
            new = (1 - eta) * theta + eta * g_history[lag]
            assert np.linalg.norm(new) <= norm_bound + 1e-8
            step = float(np.linalg.norm(new - theta))
            residuals.append(residual)
            lags.append(lag)
            steps.append(step)
            history.append(new.copy())
            states.append(augmented(history, delay))
            spread = max(float(np.linalg.norm(new - history[max(0, len(history) - 1 - j)]))
                         for j in range(delay + 1))
            # Realized loss is evaluated against the population responding to theta[t-delay].
            real_score = core.response(X, history[lag], e) @ theta
            observed_loss = float(np.mean(np.logaddexp(0, real_score) - y * real_score))
            traces.append({'case': case, 'delay': delay, 'eta': eta, 'update': t + 1,
                           'lag_index': lag, 'raw_G_residual_before': residual,
                           'deployment_step': step, 'history_spread_after': spread,
                           'observed_log_loss_before': observed_loss, 'inner_gradient': float(grad),
                           'distance_to_saved_root_after': float(np.linalg.norm(new - fixed_root))})
            if t + 1 >= PLAN['minimum_updates'] and max(residuals[-PLAN['fixed_tail_length']:]) < PLAN['fixed_point_tolerance'] and spread < PLAN['fixed_point_tolerance']:
                outcome = 'fixed'
                break
            period, period_error, period_window = period_match(states, PLAN['period_candidates'],
                         PLAN['period_tolerance'], PLAN['minimum_periodic_adjacent_state_gap'])
            if period is not None:
                outcome = 'periodic'
                break
            if (t + 1) % 250 == 0:
                print(json.dumps({'event': 'progress', 'case': case, 'updates': t + 1,
                                  'raw_G_residual': residual}), flush=True)
        final = history[-1]
        final_G, final_grad = core.fit(core.response(X, final, e), y, lam, np.zeros(dim))
        g_history.append(final_G.copy())
        inner_gradients.append(float(final_grad))
        final_residual = float(np.linalg.norm(final_G - final))
        if outcome == 'fixed':
            assert final_residual < PLAN['fixed_point_tolerance']
        history_array, g_array = np.asarray(history), np.asarray(g_history)
        assert history_array.shape == g_array.shape
        expected = (1 - eta) * history_array[:-1] + eta * g_array[np.asarray(lags)]
        recurrence_error = float(np.max(np.linalg.norm(history_array[1:] - expected, axis=1)))
        assert recurrence_error < 1e-12
        endpoint = OUT / f'endpoint_{case}.npz'
        np.savez_compressed(endpoint, theta_history=history_array, G_history=g_array,
                            lag_indices=np.asarray(lags), inner_gradients=np.asarray(inner_gradients),
                            augmented_history=np.asarray(states), delay=delay, eta=eta,
                            coefficients=e, mask=mask, fixed_root=fixed_root)
        row = {'case': case, 'delay': delay, 'eta': eta, 'outcome': outcome, 'period': period,
               'updates': len(lags), 'final_raw_G_residual': final_residual,
               'distance_to_saved_root': float(np.linalg.norm(final - fixed_root)),
               'max_inner_gradient': float(max(inner_gradients)), 'recurrence_error': recurrence_error,
               'local_radius': radius, 'locally_stable_at_saved_root': radius < 1,
               'max_theta_norm': float(max(np.linalg.norm(history_array, axis=1))),
               'tail_max_raw_G_residual': max(residuals[-10:]), 'history_spread': spread,
               'period_window_max_error': period_error, 'period_window': period_window,
               'endpoint_file': endpoint.relative_to(ROOT).as_posix()}
        if delay == 0 and eta == .2:
            with np.load(ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz', allow_pickle=False) as previous:
                old_history = previous['theta_history']
                old_distance = float(max(np.linalg.norm(history_array[:len(old_history)] - old_history, axis=1)))
                assert len(history_array) == len(old_history) and old_distance < 1e-8
                row['original_trajectory_max_parameter_distance'] = old_distance
        summary.append(row)
        pd.DataFrame(summary).to_csv(OUT / 'summary.csv', index=False)
        pd.DataFrame(traces).to_csv(OUT / 'trajectories.csv', index=False)
        print(json.dumps({'event': 'case_complete', **row}), flush=True)

        # Separate local probe: excite the full delayed-state dominant eigenmode.
        idx = int(np.argmax(abs(eigenvalues)))
        vec = vectors[:, idx]
        direction = vec.real if np.linalg.norm(vec.real) >= np.linalg.norm(vec.imag) else vec.imag
        blocks = direction.reshape(delay + 1, dim)
        blocks *= 1e-5 / max(np.linalg.norm(blocks, axis=1))
        # Time indices -delay,...,0, in chronological order.
        nonlinear = [fixed_root + b.copy() for b in blocks[::-1]]
        linear = [b.copy() for b in blocks[::-1]]
        probe_rows = []
        for t in range(PLAN['local_probe']['max_updates']):
            current = len(nonlinear) - 1
            old = current - delay
            local_target, local_gradient = core.fit(core.response(X, nonlinear[old], e), y, lam, fixed_root)
            next_value = (1 - eta) * nonlinear[current] + eta * local_target
            next_linear = (1 - eta) * linear[current] + eta * (J @ linear[old])
            nonlinear.append(next_value)
            linear.append(next_linear)
            actual_blocks = np.asarray(nonlinear[-(delay + 1):]) - fixed_root
            linear_blocks = np.asarray(linear[-(delay + 1):])
            amplitude = float(max(np.linalg.norm(actual_blocks, axis=1)))
            error = float(np.linalg.norm(actual_blocks - linear_blocks))
            linear_norm = float(np.linalg.norm(linear_blocks))
            probe_rows.append({'case': case, 'update': t + 1, 'amplitude': amplitude,
                               'linear_state_norm': linear_norm, 'absolute_linearization_error': error,
                               'relative_linearization_error': error / max(linear_norm, 1e-30),
                               'inner_gradient': float(local_gradient)})
            if amplitude > PLAN['local_probe']['maximum_state_block_amplitude']:
                break
        pd.DataFrame(probe_rows).to_csv(OUT / f'local_probe_{case}.csv', index=False)
        eligible = [r for r in probe_rows if r['amplitude'] <= 1e-4 and r['linear_state_norm'] >= 1e-8]
        probe_row = {'case': case, 'delay': delay, 'eta': eta, 'local_radius': radius,
                     'probe_updates': len(probe_rows), 'eligible_linear_region_updates': len(eligible),
                     'max_relative_linearization_error': max((r['relative_linearization_error'] for r in eligible), default=None),
                     'initial_state_block_amplitude': 1e-5,
                     'final_state_block_amplitude': probe_rows[-1]['amplitude']}
        probes.append(probe_row)
        pd.DataFrame(probes).to_csv(OUT / 'local_probe_summary.csv', index=False)

    assert len(summary) == len(cases) == 24
    assert (HERE / 'analysis_plan.json').read_bytes() == PLAN_BYTES
    assert source_hashes == {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    report = {'scope': PLAN['question'], 'analysis_plan_sha256': PLAN_SHA,
              'main_conditions': len(summary), 'local_probe_conditions': len(probes),
              'population_n': n, 'source_files_unchanged': True, 'source_sha256': source_hashes,
              'elapsed_seconds': time.time() - start_time, 'main_results': summary, 'local_probes': probes,
              'interpretation_limits': ['One fixed simulated population, original responder list, mean strength5.',
                                       'Pure fixed-lag response model; no empirical estimate of real delays.',
                                       'Fixed-point and periodic outcomes are numerical classifications.',
                                       'Local stability does not imply a global basin or unique PS point.',
                                       'Budget outcomes do not prove divergence.']}
    write_json(OUT / 'summary.json', report)
    print(json.dumps({'event': 'all_complete', 'conditions': len(summary),
                      'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
