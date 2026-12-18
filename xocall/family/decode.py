"""Decoding the haplotype an offspring carries along a chromosome from per-locus likelihoods.

One meiosis is a two-state chain that switches with the Haldane chance of an odd number of crossovers
between neighboring loci. An F2 plant is two such chains at once; its observable state is the dosage
0/1/2 of parent-2 alleles.
"""
import numpy as np
from numba import njit

from .. import hmm


def _chain(loglik: np.ndarray, pos: np.ndarray, r: float, cross: str):
    loglik = np.asarray(loglik, dtype=np.float64)
    need = 3 if cross == "f2" else 2
    if loglik.ndim != 2 or loglik.shape[1] != need:
        raise ValueError(f"decode: cross '{cross}' needs loglik with {need} columns, got shape {loglik.shape}")
    pos = np.asarray(pos, dtype=np.int64)
    if pos.shape != (loglik.shape[0],):
        raise ValueError("decode: pos must have one value per row of loglik")
    p = hmm.haldane_switch(np.diff(pos), r)
    if cross == "f2":
        return loglik[:, hmm.F2_DOSAGE], hmm.f2_logA(p), np.full(4, np.log(0.25))
    return loglik, hmm.two_state_logA(p), np.full(2, np.log(0.5))


def decode_states(loglik: np.ndarray, pos: np.ndarray, r: float, cross: str) -> np.ndarray:
    """Most likely states of one meiosis track along a chromosome (Viterbi), (n_loci,) int8.

    loglik  (n_loci, K) log-likelihood of the observations at each locus under each state; a row of
            zeros is a locus without information. K = 2 (state 0 / 1) for every cross except 'f2',
            where K = 3: the columns are the dosages 0, 1, 2 and the hidden chain is the four-state
            chain of two meioses (hmm.f2_logA); the result is then the dosage 0/1/2.
    pos     0-based locus positions, increasing
    r       crossover rate per bp and meiosis
    """
    ll, log_a, log_pi = _chain(loglik, pos, r, cross)
    path = hmm.viterbi(ll, log_a, log_pi)
    return hmm.F2_DOSAGE[path] if cross == "f2" else path


def posterior_states(loglik: np.ndarray, pos: np.ndarray, r: float, cross: str) -> np.ndarray:
    """Posterior probability of each state at each locus (forward-backward), same arguments as
    decode_states. (n_loci, 2), or (n_loci, 3) dosage probabilities for 'f2'."""
    ll, log_a, log_pi = _chain(loglik, pos, r, cross)
    post, _, _ = hmm.forward_backward(ll, log_a, log_pi)
    if cross == "f2":
        return np.stack([post[:, 0], post[:, 1] + post[:, 2], post[:, 3]], axis=1)
    return post


@njit(cache=True)
def step(q, p, out):
    """One transition of a state distribution q (K,) over a gap with switch chance p, into out.
    K = 2: one meiosis. K = 3: dosage of two meioses (the four-state chain lumped; exact)."""
    if q.shape[0] == 2:
        out[0] = q[0] * (1 - p) + q[1] * p
        out[1] = q[1] * (1 - p) + q[0] * p
    else:
        s, d = (1 - p) * (1 - p), p * p
        o = p * (1 - p)
        out[0] = q[0] * s + q[1] * o + q[2] * d
        out[1] = q[0] * 2 * o + q[1] * (s + d) + q[2] * 2 * o
        out[2] = q[0] * d + q[1] * o + q[2] * s


@njit(cache=True)
def _posterior_batch(lik, p):
    n_loci, n, k = lik.shape
    post = np.empty((n_loci, n, k), dtype=np.float32)
    prior = np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])
    fwd = np.empty((n_loci, k))
    b, nb, tmp = np.empty(k), np.empty(k), np.empty(k)
    for i in range(n):
        for t in range(n_loci):
            if t == 0:
                tmp[:] = prior
            else:
                step(fwd[t - 1], p[t - 1], tmp)
            tot = 0.0
            for s in range(k):
                fwd[t, s] = tmp[s] * lik[t, i, s]
                tot += fwd[t, s]
            for s in range(k):
                fwd[t, s] /= tot
        b[:] = 1.0
        for t in range(n_loci - 1, -1, -1):
            tot = 0.0
            for s in range(k):
                tmp[s] = fwd[t, s] * b[s]
                tot += tmp[s]
            for s in range(k):
                post[t, i, s] = tmp[s] / tot
            if t > 0:
                for s in range(k):
                    nb[s] = b[s] * lik[t, i, s]
                if k == 2:
                    b[0] = nb[0] * (1 - p[t - 1]) + nb[1] * p[t - 1]
                    b[1] = nb[1] * (1 - p[t - 1]) + nb[0] * p[t - 1]
                else:
                    q = p[t - 1]
                    s2, d2, o = (1 - q) * (1 - q), q * q, q * (1 - q)
                    b[0] = nb[0] * s2 + nb[1] * 2 * o + nb[2] * d2
                    b[1] = nb[0] * o + nb[1] * (s2 + d2) + nb[2] * o
                    b[2] = nb[0] * d2 + nb[1] * 2 * o + nb[2] * s2
                tot = 0.0
                for s in range(k):
                    tot += b[s]
                for s in range(k):
                    b[s] /= tot
    return post


@njit(cache=True)
def _back(b, p, out):
    """One transition backward: out[s] = sum over s' of T[s, s'] b[s'] (T of step; K = 2 or 3)."""
    if b.shape[0] == 2:
        out[0] = b[0] * (1 - p) + b[1] * p
        out[1] = b[1] * (1 - p) + b[0] * p
    else:
        s2, d2, o = (1 - p) * (1 - p), p * p, p * (1 - p)
        out[0] = b[0] * s2 + b[1] * 2 * o + b[2] * d2
        out[1] = b[0] * o + b[1] * (s2 + d2) + b[2] * o
        out[2] = b[0] * d2 + b[1] * 2 * o + b[2] * s2


@njit(cache=True)
def _messages(lik, p):
    n_loci, n, k = lik.shape
    head = np.empty((n_loci, n, k), dtype=np.float32)
    tail = np.empty((n_loci, n, k), dtype=np.float32)
    q, tmp = np.empty(k), np.empty(k)
    prior = np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])
    for i in range(n):
        q[:] = prior
        for t in range(n_loci):
            if t > 0:
                step(q, p[t - 1], tmp)
                q[:] = tmp
            tot = 0.0
            for s in range(k):
                q[s] *= lik[t, i, s]
                tot += q[s]
            for s in range(k):
                q[s] /= tot
                head[t, i, s] = q[s]
        q[:] = 1.0
        for t in range(n_loci - 1, -1, -1):
            if t < n_loci - 1:
                _back(q, p[t], tmp)
                q[:] = tmp
            tot = 0.0
            for s in range(k):
                q[s] *= lik[t, i, s]
                tot += q[s]
            for s in range(k):
                q[s] /= tot
                tail[t, i, s] = q[s]
    return head, tail


def messages_batch(lik: np.ndarray, pos: np.ndarray, r: float):
    """For many tracks at once: head[t], the state distribution at locus t given the observations at loci
    0..t, and tail[t], the likelihood of the observations at loci t.. under each state at t (scaled to sum
    1). Both float32 (n_loci, n_tracks, K). The likelihood of joining the left part of one track to the
    right part of another between t and t + 1 is head[t] x transition x tail[t + 1]. lik as in
    posterior_batch, K = 2 or 3 (dosage, for an F2)."""
    lik = np.ascontiguousarray(lik, dtype=np.float64)
    if lik.ndim != 3 or lik.shape[2] not in (2, 3):
        raise ValueError(f"messages_batch: lik must be (n_loci, n_tracks, 2 or 3), got {lik.shape}")
    p = hmm.haldane_switch(np.diff(np.asarray(pos, dtype=np.int64)), r)
    return _messages(lik, np.ascontiguousarray(p, dtype=np.float64))


def posterior_batch(lik: np.ndarray, pos: np.ndarray, r: float) -> np.ndarray:
    """posterior_states for many tracks at once. lik is (n_loci, n_tracks, K) likelihoods (not logs;
    a row of ones is a locus without information), K = 2 or 3 (dosage, for an F2). Returns float32
    (n_loci, n_tracks, K). Same model as posterior_states; a zero likelihood for every state is not
    allowed."""
    lik = np.ascontiguousarray(lik, dtype=np.float64)
    if lik.ndim != 3 or lik.shape[2] not in (2, 3):
        raise ValueError(f"posterior_batch: lik must be (n_loci, n_tracks, 2 or 3), got {lik.shape}")
    if lik.shape[0] == 0:
        return np.zeros(lik.shape, dtype=np.float32)
    p = hmm.haldane_switch(np.diff(np.asarray(pos, dtype=np.int64)), r)
    return _posterior_batch(lik, np.ascontiguousarray(p, dtype=np.float64))
