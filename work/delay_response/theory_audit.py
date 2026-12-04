"""Independent local linear audit; no data loading, model fitting, or trajectories."""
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
eigenvalues = np.linalg.eigvals(J)
assert J.shape == (11, 11)
assert abs(max(abs(eigenvalues)) - saved['spectral_radius']) < 1e-12


def augmented(eta, delay):
    matrix = np.zeros((dimension * (delay + 1),) * 2)
    matrix[:dimension, :dimension] = (1 - eta) * np.eye(dimension)
    matrix[:dimension, delay * dimension:(delay + 1) * dimension] += eta * J
    if delay:
        matrix[dimension:, :-dimension] = np.eye(delay * dimension)
    return matrix


def polynomial_roots(eta, delay):
    roots = []
    for value in eigenvalues:
        coefficients = np.zeros(delay + 2, dtype=complex)
        coefficients[0] = 1
        coefficients[1] -= 1 - eta
        coefficients[-1] -= eta * value
        roots.extend(np.roots(coefficients))
    return np.asarray(roots)


def radius(eta, delay):
    return float(max(abs(polynomial_roots(eta, delay))))


checks = []
for delay in (0, 1, 2, 4):
    for eta in (.05, .1, .2, .3, .4, 1.):
        matrix = augmented(eta, delay)
        values = np.linalg.eigvals(matrix)
        roots = polynomial_roots(eta, delay)
        remainder = list(values)
        errors = []
        for root in roots:
            index = int(np.argmin([abs(root - item) for item in remainder]))
            errors.append(abs(root - remainder.pop(index)))
        error = float(max(errors))
        assert error < 1e-7, (eta, delay, error)
        rho = float(max(abs(values)))
        assert abs(rho - radius(eta, delay)) < 1e-10
        # A direct block update is checked with an arbitrary, nonconstant history.
        state = np.random.default_rng(123).normal(size=(delay + 1, dimension))
        expected = np.concatenate([
            (1 - eta) * state[0] + eta * (J @ state[-1]),
            state[:-1].reshape(-1)])
        assert np.max(np.abs(matrix @ state.reshape(-1) - expected)) < 1e-12
        checks.append({'delay': delay, 'eta': eta, 'spectral_radius': rho,
                       'polynomial_block_eigenvalue_max_matching_error': error,
                       'locally_stable': rho < 1})

boundaries = []
for delay in (0, 1, 2, 4):
    previous = 1e-6
    assert radius(previous, delay) < 1
    high = None
    for candidate in np.linspace(.001, 1., 1000):
        if radius(float(candidate), delay) >= 1:
            high = float(candidate)
            break
        previous = float(candidate)
    assert high is not None
    low = previous
    for _ in range(70):
        middle = (low + high) / 2
        if radius(middle, delay) < 1:
            low = middle
        else:
            high = middle
    critical = (low + high) / 2
    boundaries.append({'delay': delay, 'first_eta_boundary': critical,
                       'radius_at_boundary': radius(critical, delay),
                       'radius_at_0.99_boundary': radius(.99 * critical, delay),
                       'radius_at_1.01_boundary': radius(1.01 * critical, delay)})

report = {
    'scope': 'Independent local linear audit at the previously saved PS point. No nonlinear delayed training run or population resampling.',
    'source': SOURCE.relative_to(ROOT).as_posix(),
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'model': 'theta[t+1]=(1-eta)*theta[t]+eta*G(theta[t-delay])',
    'augmented_state_order': '[theta[t],theta[t-1],...,theta[t-delay]]',
    'characteristic_polynomial_per_DG_eigenvalue': 'z^(delay+1)-(1-eta)*z^delay-eta*lambda',
    'fixed_point_identity': 'For every eta>0 and integer delay>=0, equilibria of the augmented state are exactly constant histories of G(theta)=theta.',
    'DG_eigenvalues': [{'real': float(z.real), 'imag': float(z.imag)} for z in eigenvalues],
    'checks': checks,
    'boundaries': boundaries,
    'cautions': [
        'The boundary is local to this saved root; it does not assert uniqueness or convergence from the baseline.',
        'The delay changes the feedback timing assumption and is not measured from the credit dataset.',
        'Constant prehistory plus a DG eigenvector generally excites several delayed temporal modes; single-step contraction is not required for local asymptotic stability.',
        'Near-root nonlinear probes should be compared with the same-history linear recurrence and full augmented-state norm; small steps alone do not establish PS.',
        'This is classical delayed fixed-point linearization, not a new optimization algorithm.'
    ]
}
TARGET = Path(__file__).with_name('theory_audit.json')
TARGET.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'boundaries': boundaries, 'checked_conditions': len(checks),
                  'max_block_polynomial_matching_error': max(r['polynomial_block_eigenvalue_max_matching_error'] for r in checks),
                  'status': 'passed'}, indent=2))
