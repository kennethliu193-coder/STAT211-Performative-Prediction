"""Compare parameter averaging with historical-data loss averaging.

Instantaneous feedback throughout; no extra population response delay.
The full-G diagnostics are not charged to the training-cost comparison.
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
OUT = ROOT / 'outputs/history-mixing-experiment'
sys.path.insert(0, str(EXT))
import alignment_core as core
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root, minimize

PLAN_BYTES = (HERE / 'analysis_plan.json').read_bytes()
PLAN = json.loads(PLAN_BYTES)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def fit_mixture(blocks, weights, y, lam, start):
    """Average full snapshot LOSSES; add fixed lambda ONCE.

    Numerical path mirrors the audited core (hybr, fallback, Newton polish).
    Work counters count sample rows processed by objective/gradient/Hessian;
    they do not count diagnostic fitting or assert exact floating-point FLOPs.
    """
    n, dim = blocks[0].shape
    weights = np.asarray(weights, dtype=float)
    assert len(blocks) == len(weights) and min(weights) > 0
    assert abs(weights.sum() - 1) < 1e-12
    counts = {'gradient_calls': 0, 'hessian_calls': 0, 'objective_calls': 0}
    def gradient(v):
        counts['gradient_calls'] += 1
        total = lam * v
        for w, Z in zip(weights, blocks):
            total = total + w * (Z.T @ (expit(Z @ v) - y) / n)
        return total
    def hessian(v):
        counts['hessian_calls'] += 1
        total = lam * np.eye(dim)
        for w, Z in zip(weights, blocks):
            pr = expit(Z @ v)
            total = total + w * ((Z.T * (pr * (1 - pr))) @ Z / n)
        return total
    def objective(v):
        counts['objective_calls'] += 1
        value = lam / 2 * (v @ v)
        for w, Z in zip(weights, blocks):
            score = Z @ v
            value += w * np.mean(np.logaddexp(0, score) - y * score)
        return float(value)
    begin = time.perf_counter()
    sol = root(gradient, start, jac=hessian, method='hybr', options={'xtol': 1e-10})
    v = sol.x
    error = float(max(abs(gradient(v))))
    if not np.isfinite(v).all() or error > 1e-7:
        opt = minimize(objective, start, jac=gradient, method='L-BFGS-B',
                       options={'gtol': 1e-11, 'ftol': 1e-14, 'maxiter': 3000})
        v = opt.x
        error = float(max(abs(gradient(v))))
    for _ in range(8):
        if error < 1e-12:
            break
        candidate = v - np.linalg.solve(hessian(v), gradient(v))
        new_error = float(max(abs(gradient(candidate))))
        if new_error >= error:
            break
        v, error = candidate, new_error
    elapsed = time.perf_counter() - begin
    if not np.isfinite(v).all() or error > PLAN['inner_gradient_tolerance']:
        raise RuntimeError(('inaccurate mixture fit', error))
    for kind in ('gradient', 'hessian', 'objective'):
        counts[kind + '_sample_rows'] = counts[kind + '_calls'] * n * len(blocks)
    counts['snapshot_blocks'] = len(blocks)
    counts['fit_seconds'] = elapsed
    return v, error, counts


def state(history, memory):
    return np.concatenate([history[max(0, len(history) - 1 - j)] for j in range(memory)])


def periodic(states):
    values = np.asarray(states)
    for p in PLAN['period_candidates']:
        window = max(50, 5 * p)
        if len(values) < window + p:
            continue
        gap = np.linalg.norm(values[-window:] - values[-window-p:-p], axis=1)
        if max(gap) < 1e-7:
            adjacent = np.linalg.norm(np.diff(values[-window-1:], axis=0), axis=1)
            if min(adjacent) > 1e-4:
                return p, float(max(gap)), window
    return None, None, None


def local_matrix(J, family, eta, weights):
    dim = len(J)
    if family == 'parameter':
        return (1 - eta) * np.eye(dim) + eta * J
    m = len(weights)
    A = np.zeros((m * dim, m * dim))
    for j, w in enumerate(weights):
        A[:dim, j*dim:(j+1)*dim] = w * J
    if m > 1:
        A[dim:, :-dim] = np.eye((m-1)*dim)
    return A


def main():
    if (OUT / 'summary.json').exists() or (OUT / 'summary.csv').exists():
        raise SystemExit('Comparison results already exist; refusing to overwrite a saved run.')
    OUT.mkdir(parents=True, exist_ok=True)
    source_files = [Path(__file__).resolve(), HERE / 'analysis_plan.json', EXT / 'alignment_core.py',
        EXT / 'label_matched/summary.csv', EXT / 'label_matched/endpoint_low_risk_within_label_5.npz',
        ROOT / 'work/heterogeneity/cs-training.csv',
        ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz',
        ROOT / 'outputs/delay-response-experiment/endpoint_delay_0_eta_1.npz']
    source_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_files}
    assert sha(ROOT / 'work/heterogeneity/cs-training.csv') == '1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac'
    X, y = core.load_population()
    n, dim = X.shape
    lam = 1000 / n
    assert (n, dim) == (18357, 11) and np.array_equal(core.S, [0, 5, 7])
    baseline, baseline_grad = core.fit(X, y, lam, np.zeros(dim))
    margin = X @ baseline
    k = round(n * .25)
    k1 = round(k * y.mean())
    mask = np.zeros(n, dtype=bool)
    for ids, count in [(np.flatnonzero(y == 1), k1), (np.flatnonzero(y == 0), k-k1)]:
        mask[ids[np.argsort(margin[ids], kind='stable')[:count]]] = True
    coefficients = mask * 5 / (k / n)
    histogram_sha = hashlib.sha256(np.sort(coefficients).tobytes()).hexdigest()
    reference = pd.read_csv(EXT / 'label_matched/summary.csv')
    reference = reference[(reference.assignment == 'low_risk_within_label') & (reference.mu == 5)].iloc[0]
    joint = (int(sum(mask & (y == 1))), int(sum(mask & (y == 0))),
             int(sum(~mask & (y == 1))), int(sum(~mask & (y == 0))))
    assert joint == ast.literal_eval(reference.joint_counts) and histogram_sha == reference.histogram_sha256
    with np.load(EXT / 'label_matched/endpoint_low_risk_within_label_5.npz', allow_pickle=False) as old:
        saved_root = old['fixed_point'].copy()
    F, H, B = core.stationarity(saved_root, X, y, coefficients, lam)
    J = -np.linalg.solve(H, B)
    assert max(abs(F)) < 1e-9
    norm_bound = float(np.sqrt(2 * np.log(2) / lam))
    # At a common fixed history, any positive normalized mixture fits the SAME G.
    Zroot = core.response(X, saved_root, coefficients)
    root_target, _, _ = fit_mixture([Zroot], [1.0], y, lam, np.zeros(dim))
    assert np.linalg.norm(root_target - saved_root) < 1e-8
    preflight = {'analysis_plan_sha256': hashlib.sha256(PLAN_BYTES).hexdigest(),
                 'source_sha256': source_hashes, 'n': n, 'dimension': dim, 'lambda': lam,
                 'baseline_gradient': float(baseline_grad), 'coefficient_histogram_sha256': histogram_sha,
                 'joint_counts': joint, 'norm_bound': norm_bound,
                 'saved_root_G_residual': float(np.linalg.norm(root_target - saved_root)),
                 'startup': PLAN['startup']}
    write_json(OUT / 'preflight.json', preflight)
    (OUT / 'analysis_plan.json').write_bytes(PLAN_BYTES)
    np.savez_compressed(OUT / 'prepared_context.npz', baseline=baseline, fixed_root=saved_root,
                        coefficients=coefficients, mask=mask, raw_J=J, lambda_value=lam,
                        response_features=core.S)
    summaries, traces, first_targets = [], [], {}
    start_time = time.time()
    for condition in PLAN['conditions']:
        name = condition['name']
        family, eta = condition['family'], float(condition['eta'])
        nominal_weights = np.asarray(condition['nominal_weights'])
        m = len(nominal_weights)
        assert min(nominal_weights) > 0 and abs(sum(nominal_weights) - 1) < 1e-12
        print(json.dumps({'event': 'case_start', 'case': name}), flush=True)
        history, targets, diagnostic_G = [baseline.copy()], [], []
        states, residuals, gradients = [state(history, m)], [], []
        all_indices, all_weights, work_history = [], [], []
        recent_snapshots = []
        train_seconds = diagnostic_seconds = 0.0
        work_totals = {kind: 0 for kind in ['gradient_calls', 'hessian_calls', 'objective_calls',
                     'gradient_sample_rows', 'hessian_sample_rows', 'objective_sample_rows']}
        outcome, period, period_error, period_window = 'budget', None, None, None
        local_radius = float(max(abs(np.linalg.eigvals(local_matrix(J, family, eta, nominal_weights)))))
        for t in range(PLAN['max_updates']):
            theta = history[-1]
            Z = core.response(X, theta, coefficients)
            recent_snapshots.insert(0, Z)
            recent_snapshots = recent_snapshots[:m]
            available = min(m, t + 1)
            weights = nominal_weights[:available] / nominal_weights[:available].sum()
            target, grad, counts = fit_mixture(recent_snapshots, weights, y, lam, theta)
            assert np.linalg.norm(target) < norm_bound + 1e-8
            train_seconds += counts['fit_seconds']
            for kind in work_totals:
                work_totals[kind] += counts[kind]
            if m == 1:
                Gtheta, diagnostic_grad = target.copy(), grad
            else:
                timer = time.perf_counter()
                Gtheta, diagnostic_grad = core.fit(Z, y, lam, theta)
                diagnostic_seconds += time.perf_counter() - timer
            assert diagnostic_grad <= PLAN['inner_gradient_tolerance']
            raw_residual = float(np.linalg.norm(Gtheta - theta))
            new = (1 - eta) * theta + eta * target
            assert np.linalg.norm(new) < norm_bound + 1e-8
            row_indices = np.full(m, -1, dtype=int)
            row_indices[:available] = t - np.arange(available)
            row_weights = np.zeros(m)
            row_weights[:available] = weights
            all_indices.append(row_indices)
            all_weights.append(row_weights)
            targets.append(target.copy())
            diagnostic_G.append(Gtheta.copy())
            gradients.append(float(grad))
            work_history.append([counts[k] for k in work_totals])
            residuals.append(raw_residual)
            history.append(new.copy())
            states.append(state(history, m))
            spread = max(float(np.linalg.norm(new - history[max(0, len(history)-1-j)])) for j in range(m))
            score = Z @ theta
            traces.append({'case': name, 'family': family, 'eta': eta, 'window': m, 'update': t+1,
                           'available_snapshots': available, 'raw_G_residual_before': raw_residual,
                           'deployment_step': float(np.linalg.norm(new - theta)),
                           'history_spread_after': spread, 'inner_gradient': float(grad),
                           'diagnostic_gradient': float(diagnostic_grad),
                           'performative_log_loss_before': float(np.mean(np.logaddexp(0, score)-y*score)),
                           'distance_to_saved_root_after': float(np.linalg.norm(new-saved_root)),
                           **{k: counts[k] for k in work_totals}})
            if t + 1 >= PLAN['minimum_updates'] and max(residuals[-PLAN['fixed_tail']:]) < PLAN['fixed_tolerance'] and spread < PLAN['fixed_tolerance']:
                outcome = 'fixed'
                break
            period, period_error, period_window = periodic(states)
            if period is not None:
                outcome = 'periodic'
                break
            if (t+1) % 250 == 0:
                print(json.dumps({'event': 'progress', 'case': name, 'updates': t+1,
                                  'raw_G_residual': raw_residual}), flush=True)
        final = history[-1]
        timer = time.perf_counter()
        final_G, final_gradient = core.fit(core.response(X, final, coefficients), y, lam, np.zeros(dim))
        diagnostic_seconds += time.perf_counter() - timer
        diagnostic_G.append(final_G)
        final_residual = float(np.linalg.norm(final_G-final))
        if outcome == 'fixed':
            assert final_residual < PLAN['fixed_tolerance']
        history_array, target_array = np.asarray(history), np.asarray(targets)
        update_error = float(max(np.linalg.norm(history_array[1:] - ((1-eta)*history_array[:-1]+eta*target_array), axis=1)))
        assert update_error < 1e-12
        first_targets[name] = target_array[0]
        endpoint = OUT / f'endpoint_{name}.npz'
        np.savez_compressed(endpoint, theta_history=history_array, training_target_history=target_array,
            diagnostic_G_history=np.asarray(diagnostic_G), snapshot_history_indices=np.asarray(all_indices),
            snapshot_weights=np.asarray(all_weights), train_gradient_history=np.asarray(gradients),
            augmented_history=np.asarray(states), nominal_weights=nominal_weights,
            coefficients=coefficients, mask=mask, eta=eta, family=np.asarray(family),
            work_history=np.asarray(work_history), work_keys=np.asarray(list(work_totals)), fixed_root=saved_root)
        final_score = core.response(X, final, coefficients) @ final
        row = {'case': name, 'family': family, 'eta': eta, 'window': m,
               'nominal_weights': list(nominal_weights), 'outcome': outcome, 'period': period,
               'updates': len(targets), 'final_raw_G_residual': final_residual,
               'distance_to_saved_root': float(np.linalg.norm(final-saved_root)),
               'final_performative_log_loss': float(np.mean(np.logaddexp(0, final_score)-y*final_score)),
               'max_training_gradient': float(max(gradients)), 'final_diagnostic_gradient': float(final_gradient),
               'update_identity_max_error': update_error, 'local_radius': local_radius,
               'locally_stable_at_saved_root': local_radius < 1, 'history_spread': spread,
               'period_window_max_error': period_error, 'period_window': period_window,
               'update_fit_seconds': train_seconds, 'diagnostic_fit_seconds': diagnostic_seconds,
               'max_stored_snapshot_rows': n * min(m, len(targets)),
               'training_row_passes_divided_by_n': sum(work_totals[k] for k in ('gradient_sample_rows','hessian_sample_rows','objective_sample_rows')) / n,
               **work_totals, 'endpoint_file': endpoint.relative_to(ROOT).as_posix()}
        if family == 'parameter' and eta == .2:
            with np.load(ROOT / 'work/mechanism_check/followup/endpoint_partial_deployment_0.2.npz') as old:
                assert history_array.shape == old['theta_history'].shape
                distance = float(max(np.linalg.norm(history_array-old['theta_history'], axis=1)))
                assert distance < 1e-8
                row['previous_eta_0p2_trajectory_distance'] = distance
        if name in {'parameter_eta_1', 'data_uniform_1'}:
            with np.load(ROOT / 'outputs/delay-response-experiment/endpoint_delay_0_eta_1.npz') as old:
                prefix = min(len(history_array), len(old['theta_history']))
                distance = float(max(np.linalg.norm(history_array[:prefix]-old['theta_history'][:prefix], axis=1)))
                assert distance < 1e-8
                row['previous_RRM_prefix_distance'] = distance
        summaries.append(row)
        pd.DataFrame(summaries).to_csv(OUT / 'summary.csv', index=False)
        pd.DataFrame(traces).to_csv(OUT / 'trajectories.csv', index=False)
        print(json.dumps({'event': 'case_complete', **row}), flush=True)

    with np.load(OUT / 'endpoint_parameter_eta_1.npz') as p, np.load(OUT / 'endpoint_data_uniform_1.npz') as d:
        assert p['theta_history'].shape == d['theta_history'].shape
        control_distance = float(max(np.linalg.norm(p['theta_history']-d['theta_history'], axis=1)))
        assert control_distance < 1e-12
    first_target_max_distance = max(float(np.linalg.norm(v-first_targets['data_uniform_1'])) for v in first_targets.values())
    assert first_target_max_distance < 1e-10
    assert len(summaries) == len(PLAN['conditions']) == 16
    assert source_hashes == {p.relative_to(ROOT).as_posix(): sha(p) for p in source_files}
    assert (HERE / 'analysis_plan.json').read_bytes() == PLAN_BYTES
    write_json(OUT / 'summary.json', {'question': PLAN['question'], 'conditions': len(summaries),
        'source_sha256': source_hashes, 'sources_unchanged': True,
        'analysis_plan_sha256': hashlib.sha256(PLAN_BYTES).hexdigest(),
        'RRM_control_trajectory_distance': control_distance, 'first_target_max_distance': first_target_max_distance,
        'elapsed_seconds': time.time()-start_time, 'results': summaries,
        'cost_scope': PLAN['cost'], 'startup': PLAN['startup'],
        'interpretation_limits': ['One fixed empirical population and response list.',
            'Shared base people across snapshots do not supply m independent datasets.',
            'Fixed/periodic are numerical classifications; budget is unresolved.',
            'Same-mean-age pairs do not make closed-loop methods equivalent.',
            'Mature local spectra do not prove a global basin or uniqueness.',
            'Transferred ARM-style positive data mixing, not a replication/refutation of the NeurIPS2025 RIR benchmark.']})
    print(json.dumps({'event': 'all_complete', 'conditions': len(summaries),
                      'elapsed_seconds': time.time()-start_time}), flush=True)


if __name__ == '__main__':
    main()
