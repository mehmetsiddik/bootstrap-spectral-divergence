"""Shared functions: covariance estimation, relative eigenvalues, the four
divergence statistics, and Monte Carlo helpers."""
import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular, qr

STAT_NAMES = ["KL10", "KL01", "Jeffreys", "Bhattacharyya"]
# KL10 = D_KL(P1||P0), KL01 = D_KL(P0||P1)


def symmetrize(A):
    return 0.5 * (A + A.T)


def make_spd(A, eps=1e-8):
    A = symmetrize(A)
    m = np.min(eigvalsh(A))
    if m <= eps:
        A = A + (eps - m + eps) * np.eye(A.shape[0])
    return symmetrize(A)


def sample_covariance(X, ridge=0.0):
    X = np.asarray(X)
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    S = symmetrize((Xc.T @ Xc) / (n - 1))
    if ridge > 0:
        S = (1 - ridge) * S + ridge * (np.trace(S) / p) * np.eye(p)
    return make_spd(S)


def relative_eigenvalues(S0, S1):
    S0, S1 = make_spd(S0), make_spd(S1)
    p = S0.shape[0]
    L = cholesky(S0, lower=True)
    Linv = solve_triangular(L, np.eye(p), lower=True)
    R = symmetrize(Linv @ S1 @ Linv.T)
    return np.clip(eigvalsh(R), 1e-12, None)


def divergence_from_eigs(lam, stat):
    loglam = np.log(lam)
    if stat == "KL01":
        return 0.5 * np.sum(loglam + 1.0 / lam - 1.0)
    if stat == "KL10":
        return 0.5 * np.sum(lam - loglam - 1.0)
    if stat == "Jeffreys":
        return 0.5 * np.sum(lam + 1.0 / lam - 2.0)
    if stat == "Bhattacharyya":
        return 0.5 * np.sum(np.log((1.0 + lam) / (2.0 * np.sqrt(lam))))
    raise ValueError(stat)


def all_statistics(S0, S1, k):
    lam = relative_eigenvalues(S0, S1)
    return {s: k * divergence_from_eigs(lam, s) for s in STAT_NAMES}


def mvn_sample(n, Sigma, rng):
    p = Sigma.shape[0]
    return rng.multivariate_normal(mean=np.zeros(p), cov=make_spd(Sigma), size=n)


def random_orthogonal(p, rng):
    A = rng.normal(size=(p, p))
    Q, Rm = qr(A)
    s = np.sign(np.diag(Rm))
    s[s == 0] = 1
    return Q * s


def build_scenarios(p, rng):
    I = np.eye(p)
    Q = random_orthogonal(p, rng)
    eig_dense = np.linspace(1.75, 0.60, p)
    Sigma_dense = make_spd(Q @ np.diag(eig_dense) @ Q.T)
    return {
        "Null": I,
        "Global_1.25": 1.25 * I,
        "Global_1.50": 1.50 * I,
        "Global_2.00": 2.00 * I,
        "SingleSpike_2.00": np.diag([2.00] + [1.00] * (p - 1)),
        "TwoSpike_2.00": np.diag([2.00, 2.00] + [1.00] * (p - 2)),
        "Balanced_2.00": np.diag([2.00, 0.50] + [1.00] * (p - 2)),
        "DenseRotated": Sigma_dense,
    }, eig_dense, Q


def bootstrap_null_values(p, n0, k, B, ridge, rng):
    Sigma0 = np.eye(p)
    vals = {s: np.empty(B) for s in STAT_NAMES}
    for b in range(B):
        X0 = mvn_sample(n0, Sigma0, rng)
        Y0 = mvn_sample(k, Sigma0, rng)
        st = all_statistics(sample_covariance(X0, ridge), sample_covariance(Y0, ridge), k)
        for s in STAT_NAMES:
            vals[s][b] = st[s]
    return vals


def one_window_perf(p, n0, k, Sigma1, crit, R, ridge, rng):
    Sigma0 = np.eye(p)
    counts = {s: 0 for s in STAT_NAMES}
    for _ in range(R):
        X0 = mvn_sample(n0, Sigma0, rng)
        Y = mvn_sample(k, Sigma1, rng)
        st = all_statistics(sample_covariance(X0, ridge), sample_covariance(Y, ridge), k)
        for s in STAT_NAMES:
            if st[s] > crit[s]:
                counts[s] += 1
    return {s: counts[s] / R for s in STAT_NAMES}


def detection_delay(p, n0, k, Sigma1, crit, R, ridge, rng, max_windows):
    """Mean delay is averaged only over replications with an alarm."""
    Sigma0 = np.eye(p)
    delays = {s: [] for s in STAT_NAMES}
    count = {s: 0 for s in STAT_NAMES}
    for _ in range(R):
        X0 = mvn_sample(n0, Sigma0, rng)
        S0h = sample_covariance(X0, ridge)
        detected = {s: False for s in STAT_NAMES}
        for w in range(1, max_windows + 1):
            Y = mvn_sample(k, Sigma1, rng)
            st = all_statistics(S0h, sample_covariance(Y, ridge), k)
            for s in STAT_NAMES:
                if (not detected[s]) and st[s] > crit[s]:
                    detected[s] = True
                    delays[s].append(w * k)
                    count[s] += 1
    return {s: {"detection_probability": count[s] / R,
                "mean_delay": float(np.mean(delays[s])) if delays[s] else float("nan")}
            for s in STAT_NAMES}
