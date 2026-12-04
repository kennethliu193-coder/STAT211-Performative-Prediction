"""Independent local theory for loss-snapshot mixing versus parameter averaging.

No raw-data loading or nonlinear model fitting. The input Jacobian is the
previously audited empirical refit map at the original low-risk mean5 PS point.
"""
from pathlib import Path
import os
import sys
import json
import hashlib

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'work/heterogeneity/packages'))
import numpy as np

SOURCE = ROOT / 'work/mechanism_check/local_channels.json'
record = json.loads(SOURCE.read_text(encoding='utf-8'))
saved = record['assignments']['low_risk_within_label']['saved_root']
J = np.asarray(saved['J'], dtype=float)
dimension = J.shape[0]
assert J.shape == (11, 11)
assert abs(max(abs(np.linalg.eigvals(J))) - saved['spectral_radius']) < 1e-12


def history_matrix(weights):
    weights = np.asarray(weights, dtype=float)
    assert np.min(weights) >= 0 and abs(sum(weights) - 1) < 1e-12
    memory = len(weights)
    matrix = np.zeros((dimension * memory, dimension * memory))
    for lag, weight in enumerate(weights):
        matrix[:dimension, lag * dimension:(lag + 1) * dimension] = weight * J
    if memory > 1:
        matrix[dimension:, :-dimension] = np.eye(dimension * (memory - 1))
    return matrix


def polynomial_roots(weights):
    # z^m - lambda * sum_j w[j] z^(m-1-j) = 0 for every DG eigenvalue.
    roots = []
    for value in np.linalg.eigvals(J):
        coefficients = np.r_[1., -value * np.asarray(weights)]
        roots.extend(np.roots(coefficients))
    return np.asarray(roots)


def match_spectra(first, second):
    remaining = list(second)
    errors = []
    # Match nonzero/large roots before tiny multiple zero roots.
    for value in sorted(first, key=abs, reverse=True):
        index = int(np.argmin([abs(value - other) for other in remaining]))
        errors.append(abs(value - remaining.pop(index)))
    return float(max(errors))


conditions = []
for memory in (1, 2, 4, 5, 8):
    conditions.append((f'uniform_memory_{memory}', [1 / memory] * memory))
for alpha in (.2, .5, .8):
    # alpha=.5 aliases uniform_memory_2; retained explicitly in the theory table.
    conditions.append((f'two_snapshot_current_weight_{alpha:g}', [alpha, 1 - alpha]))

history_checks = []
rng = np.random.default_rng(20261203)
for name, weights in conditions:
    matrix = history_matrix(weights)
    values = np.linalg.eigvals(matrix)
    roots = polynomial_roots(weights)
    error = match_spectra(roots, values)
    assert error < 1e-6, (name, error)
    radius = float(max(abs(values)))
    assert abs(radius - max(abs(roots))) < 1e-9
    state = rng.normal(size=(len(weights), dimension))
    next_deviation = sum(weight * (J @ state[lag]) for lag, weight in enumerate(weights))
    expected = np.r_[next_deviation, state[:-1].reshape(-1)]
    recurrence_error = float(max(abs(matrix @ state.reshape(-1) - expected)))
    assert recurrence_error < 1e-12
    leading = values[int(np.argmax(abs(values)))]
    history_checks.append({
        'name': name, 'weights_current_to_oldest': weights,
        'memory': len(weights), 'spectral_radius': radius,
        'locally_stable_at_saved_root': radius < 1,
        'leading_eigenvalue_real': float(leading.real),
        'leading_eigenvalue_imaginary': float(leading.imag),
        'polynomial_block_eigenvalue_max_matching_error': error,
        'block_recurrence_error': recurrence_error,
    })

parameter_checks = []
for eta in (.05, .1, .2, 2 / 9, .3, 1 / 3, .4, 2 / 3, 1.):
    matrix = (1 - eta) * np.eye(dimension) + eta * J
    values = np.linalg.eigvals(matrix)
    expected = 1 - eta + eta * np.linalg.eigvals(J)
    error = match_spectra(expected, values)
    assert error < 1e-10
    parameter_checks.append({'eta': eta, 'spectral_radius': float(max(abs(values))),
                             'locally_stable_at_saved_root': bool(max(abs(values)) < 1),
                             'affine_eigenvalue_matching_error': error})

# Two-snapshot Jury conditions for real negative lambda=-a (a>0):
# z^2+a*alpha*z+a*(1-alpha)=0 is Schur-stable iff
# a*(1-alpha)<1 and a*(2*alpha-1)<1, together with 1+a>0.
# An alpha exists iff a<3, so alpha tuning cannot stabilize a=4.389... .
a = float(-min(np.linalg.eigvals(J).real))
lower = 1 - 1 / a
upper = (1 + 1 / a) / 2
two_snapshot_feasible = lower < upper
assert not two_snapshot_feasible and a > 3

report = {
    'scope': 'Independent mature/full-window local linearization at one saved PS root; no nonlinear training or sample resampling. The main baseline trajectories use available-history warmup, k=min(memory,t+1), with the available leading weights renormalized. This transient startup does not change the full-window equilibrium linearization audited here.',
    'source': SOURCE.relative_to(ROOT).as_posix(),
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'DG_spectral_radius': float(max(abs(np.linalg.eigvals(J)))),
    'DG_eigenvalues': [{'real': float(z.real), 'imag': float(z.imag)} for z in np.linalg.eigvals(J)],
    'history_mixing_definition': 'argmin_v sum_j w_j L(D(theta[t-j]),v)+lambda_regularizer/2*||v||^2; nonnegative weights sum to1.',
    'parameter_mixing_definition': 'theta[t+1]=(1-eta)*theta[t]+eta*G(theta[t]).',
    'history_linearization': 'delta[t+1]=sum_j w_j J delta[t-j]',
    'parameter_linearization': 'delta[t+1]=((1-eta)I+eta J)delta[t]',
    'history_state_order': '[delta[t],delta[t-1],...,delta[t-m+1]]',
    'characteristic_polynomial_per_DG_eigenvalue': 'z^m-lambda_DG*sum_j w[j]*z^(m-1-j)',
    'fixed_point_identity': 'For nonnegative history weights summing to1 and the same regularization, constant-history equilibria are exactly original PS points G(theta)=theta. For parameter averaging, the same holds for eta>0.',
    'history_conditions': history_checks,
    'parameter_conditions': parameter_checks,
    'two_snapshot_any_alpha_local_obstruction': {
        'dominant_negative_DG_eigenvalue_magnitude_a': a,
        'necessary_and_sufficient_conditions_for_this_real_negative_mode': ['alpha>1-1/a', 'alpha<(1+1/a)/2'],
        'required_alpha_lower_bound': lower,
        'required_alpha_upper_bound': upper,
        'feasible_alpha_in_0_1': bool(two_snapshot_feasible),
        'interpretation': 'No convex current/previous data-loss weighting can locally stabilize this saved root, because the required alpha intervals are disjoint. This is not a claim about other roots or other feedback maps.',
    },
    'uniform_memory_negative_mode_exact_boundary': {
        'mode': 'lambda_DG=-a, a>0',
        'characteristic_polynomial': 'p(z)=z^m+(a/m)*(z^(m-1)+...+z+1)',
        'strict_stability_iff': '0<a<m',
        'boundary': 'At a=m the roots are the nontrivial (m+1)th roots of unity.',
        'proof': [
            'Set c=a/m. (z-1)p(z)=z^m*(z-(1-c))-c.',
            'For0<c<1 and |z|>1, |z|^m*|z-(1-c)| >= |z|^m*(|z|-1+c)>c, impossible for a root.',
            'For0<c<1 and |z|=1, equality can occur only atz=1, butp(1)=1+a>0. Thus all roots lie strictly inside the unit disk.',
            'Forc=1,p(z)=(z^(m+1)-1)/(z-1), so all roots lie on the unit circle.',
            'Forc>1, the product of all root moduli equals constant coefficientc>1, so at least one root lies outside the unit disk.',
        ],
        'application': 'All nonzero DG eigenvalues at this saved root are real negative, so uniform memory m is locally stable iff m>4.389102187577251; m5/m8 satisfy this, m1/m2/m4 do not. The m5 trajectory is a theory-motivated boundary check planned before new training, not externally preregistered.',
    },
    'matched_mean_memory_controls': [
        {'uniform_memory': memory, 'history_mean_age': (memory - 1) / 2,
         'parameter_ema_eta': 2 / (memory + 1),
         'parameter_ema_mean_age': (1 - 2 / (memory + 1)) / (2 / (memory + 1)),
         'caution': 'This matches geometric parameter-EMA age and uniform data-snapshot age as an accounting control; it does not equate their nonlinear operators, feedback sensitivity or computation cost.'}
        for memory in (1, 2, 4, 5, 8)
    ],
    'fair_comparison_requirements': [
        'Keep lambda=1000/18357, not1000/(memory*18357).',
        'Average losses/gradients across snapshots, not input features and not separately fitted parameter vectors.',
        'Use the same baseline. Main trajectories use only available historical snapshots, renormalizing their leading weights during startup; report this policy explicitly. The local matrix describes the mature full window, not startup rounds.',
        'Old snapshots reuse the same underlying subjects and labels; memory does not create independent samples.',
        'Report both update count and actual repeated data-loss/gradient/Hessian processing cost; memory enlarges each fitting problem.',
        'Use original G residual and history consistency to judge PS, not a small optimizer/deployment step or a smooth curve.',
        'Positive-weight mixtures preserve strong convexity. Signed affine combinations require separate convexity/numerical checks and are outside this audit.',
        'Local instability of this root does not establish all-baseline nonconvergence, uniqueness, or superiority on every performative problem.',
    ],
}
TARGET = Path(__file__).with_suffix('.json')
TARGET.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'history_conditions': history_checks, 'parameter_conditions': parameter_checks,
                  'two_snapshot_any_alpha_local_obstruction': report['two_snapshot_any_alpha_local_obstruction']}, indent=2))
