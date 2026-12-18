"""Hidden Markov model tools in log space: transition builders, Viterbi and forward-backward.

loglik is (n, K): log P(observation at position t | state k). A row of zeros means no information at
that position. logA is (n-1, K, K): log P(state at t+1 = k | state at t = j) in logA[t, j, k].
"""
import numpy as np
from numba import njit

F2_DOSAGE = np.array([0, 1, 1, 2], dtype=np.int8)   # f2_logA state (m1, m2) = 2*m1 + m2 -> dosage m1 + m2
# switches between f2_logA states: how many of the two meioses change (Hamming distance of (m1, m2))
F2_SWITCH_WEIGHT = np.array([[0, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]], dtype=np.float64)


def haldane_switch(d_bp: np.ndarray, r_per_bp: float) -> np.ndarray:
    """Chance of a switch (odd number of crossovers) over distances d_bp: 0.5 * (1 - exp(-2 r d))."""
    d = np.maximum(np.asarray(d_bp, dtype=np.float64), 0.0)
    return -0.5 * np.expm1(-2.0 * r_per_bp * d)


def _log(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        return np.log(p), np.log1p(-p)


def two_state_logA(p_switch: np.ndarray) -> np.ndarray:
    """(n-1, 2, 2) log transitions: switch with p_switch, stay with 1 - p_switch."""
    lp, lq = _log(p_switch)
    out = np.empty((lp.size, 2, 2))
    out[:, 0, 0] = out[:, 1, 1] = lq
    out[:, 0, 1] = out[:, 1, 0] = lp
    return out


def f2_logA(p_switch: np.ndarray) -> np.ndarray:
    """(n-1, 4, 4) log transitions for two independent meioses (states (m1, m2) = 2*m1 + m2), each
    switching with p_switch. The dosage of state s is F2_DOSAGE[s] = m1 + m2."""
    a = two_state_logA(p_switch)
    m1 = np.array([0, 0, 1, 1])
    m2 = np.array([0, 1, 0, 1])
    return a[:, m1[:, None], m1[None, :]] + a[:, m2[:, None], m2[None, :]]


@njit(cache=True)
def _lse(x):
    m = x.max()
    if m == -np.inf:
        return -np.inf
    return m + np.log(np.exp(x - m).sum())


@njit(cache=True)
def _viterbi(loglik, logA, logpi):
    n, K = loglik.shape
    path = np.zeros(n, dtype=np.int8)
    if n == 0:
        return path
    back = np.zeros((n, K), dtype=np.int64)
    v = logpi + loglik[0]
    for t in range(1, n):
        nv = np.empty(K)
        for k in range(K):
            best, arg = -np.inf, 0
            for j in range(K):
                s = v[j] + logA[t - 1, j, k]
                if s > best:
                    best, arg = s, j
            nv[k] = best + loglik[t, k]
            back[t, k] = arg
        v = nv
    path[n - 1] = np.argmax(v)
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


@njit(cache=True)
def _forward_backward(loglik, logA, logpi, wsw):
    n, K = loglik.shape
    fw = np.empty((n, K))
    bw = np.zeros((n, K))
    tmp = np.empty(K)
    fw[0] = logpi + loglik[0]
    for t in range(1, n):
        for k in range(K):
            for j in range(K):
                tmp[j] = fw[t - 1, j] + logA[t - 1, j, k]
            fw[t, k] = _lse(tmp) + loglik[t, k]
    for t in range(n - 2, -1, -1):
        for j in range(K):
            for k in range(K):
                tmp[k] = logA[t, j, k] + loglik[t + 1, k] + bw[t + 1, k]
            bw[t, j] = _lse(tmp)
    total = _lse(fw[n - 1])
    post = np.exp(fw + bw - total)
    switches = 0.0
    for t in range(n - 1):
        for j in range(K):
            for k in range(K):
                if wsw[j, k] != 0:
                    switches += wsw[j, k] * np.exp(fw[t, j] + logA[t, j, k] + loglik[t + 1, k] + bw[t + 1, k]
                                                   - total)
    return post, total, switches


def _check(loglik, logA, logpi):
    loglik = np.ascontiguousarray(loglik, dtype=np.float64)
    logA = np.ascontiguousarray(logA, dtype=np.float64)
    logpi = np.ascontiguousarray(logpi, dtype=np.float64)
    n, K = loglik.shape
    if logA.shape != (max(n - 1, 0), K, K) or logpi.shape != (K,):
        raise ValueError(f"hmm: shapes loglik {loglik.shape}, logA {logA.shape}, logpi {logpi.shape} do not fit")
    return loglik, logA, logpi


def viterbi(loglik: np.ndarray, logA: np.ndarray, logpi: np.ndarray) -> np.ndarray:
    """Most likely state path, (n,) int8."""
    return _viterbi(*_check(loglik, logA, logpi))


def forward_backward(loglik, logA, logpi, switch_weight: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """Posterior state probabilities (n, K), total log-likelihood, and the expected number of switches:
    the sum over neighbor pairs of switch_weight[j, k] * P(state j then state k). The default weight is
    1 for every change of state; use F2_SWITCH_WEIGHT with f2_logA to count switches per meiosis."""
    loglik, logA, logpi = _check(loglik, logA, logpi)
    K = loglik.shape[1]
    if switch_weight is None:
        wsw = 1.0 - np.eye(K)
    else:
        wsw = np.ascontiguousarray(switch_weight, dtype=np.float64)
        if wsw.shape != (K, K):
            raise ValueError(f"hmm: switch_weight has shape {wsw.shape}, expected {(K, K)}")
    if loglik.shape[0] == 0:
        return np.zeros((0, K)), 0.0, 0.0
    post, total, switches = _forward_backward(loglik, logA, logpi, wsw)
    return post, float(total), float(switches)
