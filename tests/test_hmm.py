import itertools

import numpy as np

from xocall import hmm


def _planted(seed, wrong, n=200, switch=100):
    """Two states, switch at `switch`; each observation has log-odds 1 for the state it points to and
    points to the wrong state with probability `wrong`."""
    rng = np.random.default_rng(seed)
    truth = (np.arange(n) >= switch).astype(int)
    says = np.where(rng.random(n) < wrong, 1 - truth, truth)
    loglik = np.zeros((n, 2))
    loglik[np.arange(n), 1 - says] = -1.0
    return loglik


def test_haldane_switch():
    p = hmm.haldane_switch(np.array([0, 1000, 1e12]), 1e-5)
    assert p[0] == 0 and np.isclose(p[1], 0.5 * (1 - np.exp(-0.02))) and np.isclose(p[2], 0.5)


def test_viterbi_recovers_planted_switch():
    p = hmm.haldane_switch(np.full(199, 1000.0), 1e-5)     # ~1% switch chance between neighbors
    logA = hmm.two_state_logA(p)
    logpi = np.log([0.5, 0.5])
    for seed, wrong in [(0, 0.0)] + [(s, 0.05) for s in range(5)]:
        path = hmm.viterbi(_planted(seed, wrong), logA, logpi)
        assert path.dtype == np.int8 and path.shape == (200,)
        sw = np.flatnonzero(np.diff(path))
        assert sw.size == 1 and abs(sw[0] + 1 - 100) <= 3, (seed, sw)


def test_two_state_and_f2_transitions_rows_sum_to_one():
    p = np.array([0.0, 1e-6, 0.01, 0.3, 0.5])
    A2 = np.exp(hmm.two_state_logA(p))
    assert A2.shape == (5, 2, 2) and np.allclose(A2.sum(-1), 1)
    assert np.allclose(A2[:, 0, 1], p)


def test_f2_transitions_rows_sum_to_one():
    p = np.array([0.0, 1e-6, 0.01, 0.3, 0.5])
    A = np.exp(hmm.f2_logA(p))
    assert A.shape == (5, 4, 4)
    assert np.allclose(A.sum(-1), 1)
    # states (m1, m2) = 2*m1 + m2: a double switch 00 -> 11 needs both meioses to switch
    assert np.allclose(A[:, 0, 3], p ** 2) and np.allclose(A[:, 1, 2], p ** 2)
    assert np.allclose(A[:, 0, 1], p * (1 - p))
    assert hmm.F2_DOSAGE.tolist() == [0, 1, 1, 2]


def _brute(loglik, logA, logpi, weight=None):
    n, K = loglik.shape
    weight = 1 - np.eye(K) if weight is None else weight
    paths, lps = [], []
    for path in itertools.product(range(K), repeat=n):
        lp = logpi[path[0]] + loglik[0, path[0]]
        for t in range(1, n):
            lp += logA[t - 1, path[t - 1], path[t]] + loglik[t, path[t]]
        paths.append(path)
        lps.append(lp)
    lps = np.array(lps)
    total = np.logaddexp.reduce(lps)
    w = np.exp(lps - total)
    post = np.zeros((n, K))
    for path, wi in zip(paths, w):
        post[np.arange(n), path] += wi
    switches = sum(wi * sum(weight[a, b] for a, b in zip(path[:-1], path[1:])) for path, wi in zip(paths, w))
    best = np.array(paths[int(np.argmax(lps))])
    return post, total, switches, best


def test_forward_backward_matches_bruteforce():
    rng = np.random.default_rng(11)
    n, K = 6, 2
    for _ in range(5):
        loglik = np.log(rng.random((n, K)))
        loglik[2] = 0.0                                     # no information at this position
        A = rng.random((n - 1, K, K)) + 0.1
        logA = np.log(A / A.sum(-1, keepdims=True))
        logpi = np.log(np.array([0.3, 0.7]))
        post, total, sw = hmm.forward_backward(loglik, logA, logpi)
        bpost, btotal, bsw, best = _brute(loglik, logA, logpi)
        assert post.shape == (n, K)
        assert np.allclose(post, bpost) and np.isclose(total, btotal) and np.isclose(sw, bsw)
        assert hmm.viterbi(loglik, logA, logpi).tolist() == best.tolist()


def test_forward_backward_f2_matches_bruteforce():
    rng = np.random.default_rng(5)
    n, K = 5, 4
    loglik = np.log(rng.random((n, K)))
    logA = hmm.f2_logA(rng.random(n - 1) * 0.4)
    logpi = np.log(np.array([0.25, 0.25, 0.25, 0.25]))
    post, total, sw = hmm.forward_backward(loglik, logA, logpi)
    bpost, btotal, bsw, _ = _brute(loglik, logA, logpi)
    assert np.allclose(post, bpost) and np.isclose(total, btotal) and np.isclose(sw, bsw)
    _, _, sw2 = hmm.forward_backward(loglik, logA, logpi, switch_weight=hmm.F2_SWITCH_WEIGHT)
    assert np.isclose(sw2, _brute(loglik, logA, logpi, hmm.F2_SWITCH_WEIGHT)[2]) and sw2 > sw


def test_f2_double_switch_counts_two():
    impossible = -1e9
    loglik = np.full((2, 4), impossible)
    loglik[0, 0] = loglik[1, 3] = 0.0                       # forced: state 00, then state 11
    logA = hmm.f2_logA(np.array([0.1]))
    logpi = np.log(np.full(4, 0.25))
    assert np.isclose(hmm.forward_backward(loglik, logA, logpi)[2], 1.0)
    assert np.isclose(hmm.forward_backward(loglik, logA, logpi, switch_weight=hmm.F2_SWITCH_WEIGHT)[2], 2.0)
    assert np.array_equal(hmm.F2_SWITCH_WEIGHT, hmm.F2_SWITCH_WEIGHT.T)
    assert np.all(np.diag(hmm.F2_SWITCH_WEIGHT) == 0)


def test_short_inputs():
    logpi = np.log([0.5, 0.5])
    one = np.array([[0.0, -2.0]])
    assert hmm.viterbi(one, np.zeros((0, 2, 2)), logpi).tolist() == [0]
    post, total, sw = hmm.forward_backward(one, np.zeros((0, 2, 2)), logpi)
    assert np.allclose(post.sum(1), 1) and sw == 0
    assert hmm.viterbi(np.zeros((0, 2)), np.zeros((0, 2, 2)), logpi).size == 0
