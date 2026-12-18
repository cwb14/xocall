"""Per-read calls: which parental haplotype one molecule carries, and whether and where it switches.

A read's markers are collapsed into loci (markers closer than LOCUS_GAP_BP count once). Alleles: 0 = parent 1
(a1), 1 = parent 2 (a2), THIRD = a base of neither parent; positions are 0-based. Each locus shows the read's
haplotype with probability 1 - e, where e, the read's own miscall rate, is unknown: reads differ in quality. e follows
a beta distribution fitted to the sample (fit_error_prior), and every likelihood below is integrated over the read's e. For one
arrangement of haplotypes along a read with m of its n loci disagreeing, the integral is
B(a + m, b + n - m) / B(a, b), so the integration is exact; sums over arrangements are sums over m.

Three hypotheses per read (per phase set): P, one parental haplotype throughout; X, exactly one switch; C, two
or more. C is decided first: the most likely path of a two-state hidden Markov model (at the sample's mean
miscall rate), with blocks weaker than MIN_LOD merged into their neighbors, has three or more blocks.
A read of which a part fits neither parent (foreign.py) is set aside as well, whatever it looks like: its markers
stand on sequence of another place or copy. X against P is a Bayes factor: the likelihood under one switch, averaged
over its position with a prior uniform in bp, over the likelihood under no switch; both are summed over the starting
haplotype (1/2 each). Reads without a switch include those with one end that fits neither parent (foreign_end): a short
end may look like the other parent by chance.

The informative span runs from the first to the last locus. A switch closer than MIN_SIDE_BP to either end of it
cannot be told from a conversion tract at the read end, so X's switch lies in the window from MIN_SIDE_BP after
the first locus to MIN_SIDE_BP before the last; the window is the read's exposure. Under both hypotheses alike,
each end region may hold one terminal switch (a conversion tract, or a crossover too close to the end) with
probability end_rate, at a position uniform in bp; without this term a terminal tract almost as long as
MIN_SIDE_BP is explained better by a switch at the window edge than by no switch.

The prior odds of X against P are rho x window length (one against zero events of a Poisson process with rho
crossovers per bp). A read is a crossover read when the posterior odds of X against P are even or better at the fixed
rate CALL_RATE_CM, so the bar does not depend on how many crossovers the sample has; its interval is the shortest run
of neighboring inter-locus gaps holding CREDIBLE of the posterior of the switch position under X, and mid is the
posterior median. A read is parental when at that rate the posterior odds of P against X reach POSTERIOR_ODDS (or it
has no window) and its haplotype has LOD >= MIN_LOD. rho and end_rate are fitted from all reads of the sample, also
the undecided ones, by EM (fit_rates); the posterior of each read at the fitted rho is summed into a second estimate
of the rate (combine).
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import betaln, expit
from scipy.stats import chi2

from .. import hmm
from ..intervals import merge_iv
from . import _constants as K
from . import foreign

STATES = ("parent1", "parent2")
THIRD = 2                      # allele code of a base that neither parent has
N_TERMS = 6                    # per-segment log terms P0, P1, P2, X0, X1, X2; see evidence()
_EPS = 1e-9
_LN10 = math.log(10)
_LOG_HALF = math.log(0.5)
_RATE_GRID = 257               # rates at which rate_limit evaluates the likelihood (over some 20 standard errors)
_NU_MAX = 1e7                  # beta precision above which the fitted spread of miscall rates is nil


class ErrorPrior(NamedTuple):
    """Miscall rate per locus of the reads of a sample: Beta(a, b) over reads, mean `mean`; a = b = 0 means
    every read has rate `mean`. fit: how often the loci of a haplotype block contradict it, in reads of the parents
    and in stretches that fit neither parent (foreign.Fit; by default none can be told)."""
    mean: float
    a: float = 0.0
    b: float = 0.0
    fit: foreign.Fit = foreign.Fit()

    @property
    def sd(self) -> float:
        if self.a <= 0:
            return 0.0
        nu = self.a + self.b
        return math.sqrt(self.mean * (1 - self.mean) / (nu + 1))


def as_prior(err) -> ErrorPrior:
    """An ErrorPrior from a prior or from one miscall rate (clipped to [MIN_ERROR, 0.5))."""
    if isinstance(err, ErrorPrior):
        return err
    return ErrorPrior(float(min(max(err, K.MIN_ERROR), 0.5 - _EPS)))


def split_third(marker_pos, alleles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, alleles) of the markers where the read shows a parental allele (0 or 1), and the positions of
    the loci (neighbors closer than LOCUS_GAP_BP once) where it shows another base (allele code THIRD)."""
    pos, al = np.asarray(marker_pos, dtype=np.int64), np.asarray(alleles, dtype=np.int8)
    t = al == THIRD
    if not t.any():
        return pos, al, pos[:0]
    q = pos[t]
    return pos[~t], al[~t], q[np.r_[True, np.diff(q) >= K.LOCUS_GAP_BP]]


def collapse(marker_pos, alleles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loci from markers: neighbors closer than K.LOCUS_GAP_BP join one locus, whose allele is the
    majority of its markers; loci with a tie are dropped. Returns (first marker position, last marker
    position, allele) per locus."""
    pos = np.asarray(marker_pos, dtype=np.int64)
    al = np.asarray(alleles, dtype=np.int8)
    if pos.size == 0:
        return pos, pos.copy(), al
    if pos.size > 1 and np.any(np.diff(pos) < 0):
        o = np.argsort(pos, kind="stable")
        pos, al = pos[o], al[o]
    first = np.flatnonzero(np.r_[True, np.diff(pos) >= K.LOCUS_GAP_BP])
    last = np.r_[first[1:] - 1, pos.size - 1]
    n = last - first + 1
    ones = np.add.reduceat(al.astype(np.int64), first)
    keep = 2 * ones != n
    return pos[first][keep], pos[last][keep], (2 * ones > n)[keep].astype(np.int8)


def _filter_blocks(path: np.ndarray, al: np.ndarray, logbb: np.ndarray) -> np.ndarray:
    """Merge blocks with LOD < MIN_LOD into their neighbors, weakest first (two states: flip the block). A
    block's LOD is log10 of the likelihood of the path over that of the path with the block flipped, each
    integrated over the read's miscall rate: logbb[m] is the log integral for m mismatched loci, and
    flipping a block whose loci agree with it at j and disagree at i changes m by j - i."""
    path = path.copy()
    agree = np.where(al == path, 1, -1)
    m = int((al != path).sum())
    while True:
        b = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
        if b.size == 1:
            break
        d = np.add.reduceat(agree, b)
        lods = (logbb[m] - logbb[m + d]) / _LN10
        k = int(np.argmin(lods))
        if lods[k] >= K.MIN_LOD - _EPS:
            break
        end = b[k + 1] if k + 1 < b.size else path.size
        path[b[k]:end] ^= 1
        agree[b[k]:end] *= -1
        m += int(d[k])
    return path


def haplotype_path(al: np.ndarray, err) -> np.ndarray:
    """Most likely haplotype path of a read's locus alleles (0 = parent 1, 1 = parent 2), with blocks below
    MIN_LOD merged into their neighbors. err: an ErrorPrior or one miscall rate. The path is proposed at
    the mean rate; the blocks are weighed integrated over the read's own rate, as everywhere else."""
    al = np.asarray(al, dtype=np.int8)
    if al.size < 2:
        return al.copy()
    prior = as_prior(err)
    e = float(min(max(prior.mean, K.MIN_ERROR), 0.5 - _EPS))
    lo, hi = math.log(e), math.log1p(-e)
    loglik = np.column_stack([np.where(al == 0, hi, lo), np.where(al == 0, lo, hi)])
    logA = hmm.two_state_logA(np.full(al.size - 1, K.SWITCH_PRIOR))
    path = hmm.viterbi(loglik, logA, np.log([0.5, 0.5])).astype(np.int8)
    a, b = (prior.a, prior.b) if prior.a > 0 else (0.0, 0.0)
    return _filter_blocks(path, al, _logbb(int(al.size), e, a, b))


# ---------------------------------------------------------------- exact sums over arrangements (numba)

@njit(cache=True)
def _logbb(n, mean, a, b):
    """log of the integral of e^m (1 - e)^(n - m) over the miscall rate e, for m = 0..n."""
    out = np.empty(n + 1)
    if a <= 0:
        lo, hi = math.log(mean), math.log1p(-mean)
        for m in range(n + 1):
            out[m] = m * lo + (n - m) * hi
        return out
    base = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    tot = math.lgamma(a + b + n)
    for m in range(n + 1):
        out[m] = math.lgamma(a + m) + math.lgamma(b + n - m) - tot - base
    return out


@njit(cache=True)
def _lae(x, y):
    if x == -np.inf:
        return y
    if y == -np.inf:
        return x
    if x > y:
        return x + math.log1p(math.exp(y - x))
    return y + math.log1p(math.exp(x - y))


@njit(cache=True)
def _hist(delta, w, n):
    """Weights of gap positions by the change in mismatches (delta) they cause; index delta + n."""
    out = np.zeros(2 * n + 1)
    for g in range(delta.size):
        if w[g] > 0:
            out[delta[g] + n] += w[g]
    return out


@njit(cache=True)
def _conv(x, ox, y, oy):
    """Product of two weight polynomials (index - offset = change in mismatches); returns (poly, offset)."""
    x0, x1, y0, y1 = -1, -1, -1, -1
    for i in range(x.size):
        if x[i] > 0:
            if x0 < 0:
                x0 = i
            x1 = i
    for j in range(y.size):
        if y[j] > 0:
            if y0 < 0:
                y0 = j
            y1 = j
    if x0 < 0 or y0 < 0:
        return np.zeros(1), 0
    out = np.zeros((x1 - x0) + (y1 - y0) + 1)
    for i in range(x0, x1 + 1):
        if x[i] > 0:
            for j in range(y0, y1 + 1):
                out[i - x0 + j - y0] += x[i] * y[j]
    return out, ox + oy - x0 - y0


@njit(cache=True)
def _lsum(poly, off, mh, logbb):
    """log of sum over k of poly[k] x integral for mh + k - off mismatches."""
    n = logbb.size - 1
    mx = -np.inf
    for k in range(poly.size):
        if poly[k] > 0:
            m = mh + k - off
            if 0 <= m <= n:
                v = logbb[m] + math.log(poly[k])
                if v > mx:
                    mx = v
    if mx == -np.inf:
        return mx
    s = 0.0
    for k in range(poly.size):
        if poly[k] > 0:
            m = mh + k - off
            if 0 <= m <= n:
                s += math.exp(logbb[m] + math.log(poly[k]) - mx)
    return mx + math.log(s)


@njit(cache=True)
def _polys(c, n, wl, wc, wr):
    """Per haplotype h: weight polynomials of the left terminal switch (PL), X's switch (PC) and the right
    terminal switch away from h (PR), and the mismatches with all loci on h."""
    cn = c[n]
    n0 = (n + cn) // 2
    m = np.array([n - n0, n0])
    left = c[1:n]                       # loci 0..g on parent 1 minus on parent 2
    right = cn - c[1:n]                 # loci g+1..n-1
    PL = np.zeros((2, 2 * n + 1))
    PC = np.zeros((2, 2 * n + 1))
    PR = np.zeros((2, 2 * n + 1))
    for h in range(2):
        s = 1 if h == 0 else -1
        PL[h] = _hist(s * left, wl, n)
        PC[h] = _hist(s * right, wc, n)
        PR[h] = _hist(s * right, wr, n)
    return PL, PC, PR, m


@njit(cache=True)
def _terms(c, n, wl, wc, wr, logbb):
    """log P0, P1, P2, X0, X1, X2: likelihoods under P and X with no, one and two terminal switches
    (each integrated over e and averaged over switch positions; 1/2 for each starting haplotype)."""
    PL, PC, PR, m = _polys(c, n, wl, wc, wr)
    t = np.full(6, -np.inf)
    for h in range(2):
        mh = m[h]
        p0 = logbb[mh]
        p1 = _lae(_lsum(PL[h], n, mh, logbb), _lsum(PR[h], n, mh, logbb))
        lr, o = _conv(PL[h], n, PR[h], n)
        p2 = _lsum(lr, o, mh, logbb)
        x0 = _lsum(PC[h], n, mh, logbb)
        cl, o1 = _conv(PC[h], n, PL[h], n)
        cr, o2 = _conv(PC[h], n, PR[1 - h], n)
        x1 = _lae(_lsum(cl, o1, mh, logbb), _lsum(cr, o2, mh, logbb))
        lr2, o3 = _conv(PL[h], n, PR[1 - h], n)
        clr, o4 = _conv(PC[h], n, lr2, o3)
        x2 = _lsum(clr, o4, mh, logbb)
        v = (p0, p1, p2, x0, x1, x2)
        for i in range(6):
            t[i] = _lae(t[i], v[i] + _LOG_HALF)
    return t


@njit(cache=True)
def _gap_post(c, n, wl, wc, wr, logbb, q):
    """log posterior weight of X's switch in each gap, per starting haplotype (shape (n - 1, 2)), with
    terminal switches at rate q summed out."""
    PL, PC, PR, m = _polys(c, n, wl, wc, wr)
    right = c[n] - c[1:n]
    out = np.full((n - 1, 2), -np.inf)
    for h in range(2):
        s = 1 if h == 0 else -1
        size = 4 * n + 1                                 # end polynomial, index - 2n = change in mismatches
        E = np.zeros(size)
        E[2 * n] += (1 - q) * (1 - q)
        for k in range(2 * n + 1):
            E[k + n] += q * (1 - q) * (PL[h][k] + PR[1 - h][k])
        lr, o = _conv(PL[h], n, PR[1 - h], n)
        for k in range(lr.size):
            if lr[k] > 0:
                E[k - o + 2 * n] += q * q * lr[k]
        for g in range(n - 1):
            if wc[g] > 0:
                out[g, h] = math.log(wc[g]) + _lsum(E, 2 * n - s * right[g], m[h], logbb) + _LOG_HALF
    return out


# ---------------------------------------------------------------- per segment

def evidence(lstart: np.ndarray, lend: np.ndarray, al: np.ndarray, err, third=None, side: int = K.MIN_SIDE_BP) -> dict:
    """What the calls need from the loci of one read (one phase set). err: an ErrorPrior, or one miscall
    rate for every read. third: positions of the loci where the read shows a base of neither parent. side: the
    shortest side of a callable switch.

    Keys: n_loci; n_switches; complex, the reason a read is set aside (multiple_switches, the C rule; fits_neither,
    a part of it fits neither parent, foreign.fits_neither), else empty; hap_lod (log10 odds of parent 1 over parent 2,
    all loci, integrated over e); window ((start, end), 0-based half-open: the switch positions X may use, a
    switch position being the first base of the right-hand haplotype) or None, and span (its length, 0
    without a window); terms (N_TERMS natural-log values, or None without a window): P0, P1, P2 and X0, X1,
    X2 = likelihood under P and under X with no, one and two terminal switches; P0 includes reads with one end
    that fits neither parent, at their share in the sample (foreign.foreign_end). With terminal switches at
    rate q per end, L_P = (1-q)^2 P0 + q(1-q) P1 + q^2 P2, and L_X alike. For the interval: lo, hi (switch
    positions held by each window gap, clipped), gap (its index: between loci gap and gap + 1), and the
    arrays the gap posterior is computed from."""
    n = int(al.size)
    out = dict(n_loci=n, n_switches=0, complex="", hap_lod=0.0, window=None, span=0, terms=None)
    if n == 0:
        return out
    prior = as_prior(err)
    path = haplotype_path(al, prior)
    out["n_switches"] = int(np.count_nonzero(path[1:] != path[:-1]))
    logbb = _logbb(n, prior.mean, prior.a, prior.b)
    n1 = int(al.sum())
    out["hap_lod"] = float((logbb[n1] - logbb[n - n1]) / _LN10)
    if out["n_switches"] >= 2:
        out["complex"] = "multiple_switches"
        return out
    if foreign.fits_neither(lstart, al, path, lstart[:0] if third is None else third, prior.fit):
        out["complex"] = "fits_neither"
        return out
    u, v = int(lstart[0]) + side, int(lend[-1]) + 1 - side
    if v <= u:
        return out
    c = np.concatenate(([0], np.cumsum(np.where(al == 0, 1, -1)))).astype(np.int64)
    lo = lend[:-1] + 1                                   # gap g holds switch positions [lo, hi)
    hi = lstart[1:] + 1
    wc = np.clip(np.minimum(hi, v) - np.maximum(lo, u), 0, None).astype(np.float64)
    wl = np.clip(np.minimum(hi, u) - np.maximum(lo, lstart[0] + 1), 0, None).astype(np.float64)
    wr = np.clip(np.minimum(hi, lend[-1] + 1) - np.maximum(lo, v), 0, None).astype(np.float64)
    for w in (wc, wl, wr):
        if w.sum() > 0:
            w /= w.sum()
    gi = np.flatnonzero(wc > 0)
    out.update(window=(u, v), span=v - u, ends=(int(lstart[0]), int(lend[-1]) + 1), gap=gi,
               lo=np.maximum(lo[gi], u), hi=np.minimum(hi[gi], v), c=c, wl=wl, wc=wc, wr=wr, logbb=logbb, terms=_terms(c, n, wl, wc, wr, logbb))
    fit = prior.fit
    if fit.ends > 0 and out["terms"][3] > out["terms"][0]:
        # no switch, but one end from elsewhere: part of P0 (reads better explained without any switch need no such term)
        w = np.maximum(hi - lo, 0) / max(1, int((hi - lo).sum()))
        f = foreign.foreign_end(c, n, w, prior.a, prior.b, prior.mean, foreign.LOG_Y, foreign.LOG_1Y,
                                foreign.log_weights(fit.ea, fit.eb))
        out["terms"][0] = np.logaddexp(math.log1p(-fit.ends) + out["terms"][0], math.log(fit.ends) + f)
    return out


def _mix(terms: np.ndarray, end_rate: float):
    """log L_P, log L_X and the expected number of terminal switches under P and under X, per segment."""
    t = np.asarray(terms, dtype=np.float64)
    with np.errstate(divide="ignore"):
        lq, l1q = np.log(end_rate), np.log1p(-end_rate)
    w = (2 * l1q, lq + l1q, 2 * lq)
    P = [w[i] + t[..., i] for i in range(3)]
    X = [w[i] + t[..., 3 + i] for i in range(3)]
    lP = np.logaddexp(np.logaddexp(P[0], P[1]), P[2])
    lX = np.logaddexp(np.logaddexp(X[0], X[1]), X[2])
    with np.errstate(invalid="ignore"):
        eP = np.exp(P[1] - lP) + 2 * np.exp(P[2] - lP)
        eX = np.exp(X[1] - lX) + 2 * np.exp(X[2] - lX)
    return lP, lX, np.nan_to_num(eP), np.nan_to_num(eX)


def log_bayes(terms, end_rate: float) -> np.ndarray:
    """Natural-log Bayes factor of X against P per segment (terms: shape (..., N_TERMS))."""
    lP, lX, _, _ = _mix(terms, end_rate)
    return lX - lP


def posterior(terms, span, rho: float, end_rate: float) -> np.ndarray:
    """Posterior probability of X (against P) per segment: prior odds rho x span times the Bayes factor."""
    span = np.asarray(span, dtype=np.float64)
    with np.errstate(divide="ignore"):
        lpo = np.log(rho * span) + log_bayes(terms, end_rate)
    return expit(lpo)


def _close(a: float, b: float) -> bool:
    return a == b or abs(b - a) <= K.EM_TOLERANCE * max(abs(a), abs(b))


def fit_rates(terms, span=None) -> tuple[float, float, int]:
    """Maximum-likelihood rho (crossovers per bp of window) and end_rate (terminal switches per read end)
    of a sample, by EM over its segments. terms: an array (n, N_TERMS) with span (window lengths), or a
    function returning an iterable of (terms, span) blocks, read once per iteration (so the segments need
    not be held in memory). E step: the posterior of X and the expected number of terminal switches of
    every segment; M step: rho = sum of posteriors / sum of spans, end_rate = expected terminal switches /
    (2 x segments). Starts from one crossover and one terminal switch in the whole sample; stops when both
    change by less than EM_TOLERANCE (relative). A rate whose expected count in the whole sample falls
    below EM_ZERO is set to 0, its exact maximum (EM would only creep toward it). Returns (rho, end_rate,
    iterations); nan rates when no segment has a window."""
    if callable(terms):
        blocks = terms
    else:
        arr = np.asarray(terms, dtype=np.float64).reshape(-1, N_TERMS)
        sp = np.asarray(span, dtype=np.float64).ravel()
        blocks = lambda: [(arr, sp)]
    n = total = 0.0
    for t, s in blocks():
        s = np.asarray(s, dtype=np.float64)
        n += int((s > 0).sum())
        total += float(s[s > 0].sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    rho, q = 1.0 / total, 1.0 / (2 * n)
    for it in range(1, K.EM_MAX_ITER + 1):
        post_sum = ends = 0.0
        for t, s in blocks():
            s = np.asarray(s, dtype=np.float64)
            keep = s > 0
            t = np.asarray(t, dtype=np.float64)[keep]
            s = s[keep]
            lP, lX, eP, eX = _mix(t, q)
            with np.errstate(divide="ignore"):
                post = expit(np.log(rho * s) + lX - lP)
            post_sum += float(post.sum())
            ends += float(((1 - post) * eP + post * eX).sum())
        rho_new, q_new = post_sum / total, ends / (2 * n)
        if rho_new * total < K.EM_ZERO:
            rho_new = 0.0
        if q_new * 2 * n < K.EM_ZERO:
            q_new = 0.0
        done = _close(rho, rho_new) and _close(q, q_new)
        rho, q = rho_new, q_new
        if done:
            return rho, q, it
    return rho, q, K.EM_MAX_ITER


def rate_limits(samples: list, count: float) -> tuple[float, float]:
    """The interval of the crossover rate (per bp of window) fitted from all reads, at RECALL_CONFIDENCE. samples:
    (blocks, end_rate) per sample, blocks a function returning an iterable of (terms, span), as fit_rates
    takes it; count: the expected number of crossovers in them at the fitted rates.

    The likelihood of a rate rho, relative to no crossovers, is the one fit_rates maximizes: the product over
    segments of exp(-rho span) (1 + rho span B), B being the segment's Bayes factor of X against P. The upper
    limit is the rate below which this likelihood lies at its one-sided level (every rate equally likely beforehand).
    With k certain crossovers and no doubtful read it is the exact Poisson limit, 3.7 / summed span for k = 0; reads
    too weak to show a crossover make it larger. The lower limit is the smallest rate that a one-sided
    likelihood ratio test does not reject; it is 0 when the data agree with no crossover at all. nan when no
    segment has a window."""
    n, total = 0, 0.0
    for blocks, _ in samples:
        for _, s in blocks():
            n += int((s > 0).sum())
            total += float(s[s > 0].sum())
    if n == 0:
        return float("nan"), float("nan")

    def loglik(counts):
        out = -np.asarray(counts, dtype=np.float64)
        for blocks, q in samples:
            for t, s in blocks():
                s, t = s[s > 0], t[s > 0]
                sb = s * np.exp(np.minimum(log_bayes(t, q), 600.0))      # beyond e^600 only a constant changes
                for i, c in enumerate(counts):
                    out[i] += float(np.log1p(c / total * sb).sum())
        return out

    width = 10 * math.sqrt(count + 1)                  # ten standard errors of a count: all but nothing outside
    lo, hi = max(0.0, count - width), count + width + 10
    top = loglik([count])[0]
    while hi < n and loglik([hi])[0] > top - 15:       # weak reads: the likelihood reaches further up
        hi *= 2
    x = np.linspace(lo, hi, _RATE_GRID)
    ll = loglik(x)
    w = np.exp(ll - ll.max())
    cum = np.r_[0.0, np.cumsum((w[1:] + w[:-1]) / 2)]
    level = (1 + K.RECALL_CONFIDENCE) / 2                        # one-sided, of either end
    upper = float(np.interp(level * cum[-1], cum, x)) / total
    drop = chi2.isf(2 * (1 - level), 1) / 2          # log likelihood lost at the one-sided limit
    x = np.linspace(0.0, count, _RATE_GRID) if count > 0 else np.zeros(1)
    low = np.flatnonzero(loglik(x) >= top - drop)[0] if count > 0 else 0
    return float(x[low]) / total, upper


def _credible(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[int, int]:
    """Shortest run i..j (in bp, from lo[i] to hi[j]) of neighboring gaps holding >= CREDIBLE of p."""
    cum = np.r_[0.0, np.cumsum(p)]
    best, bw, j = (0, p.size - 1), None, 0
    for i in range(p.size):
        j = max(j, i)
        while j < p.size - 1 and cum[j + 1] - cum[i] < K.CREDIBLE - _EPS:
            j += 1
        if cum[j + 1] - cum[i] < K.CREDIBLE - _EPS:
            break
        if bw is None or hi[j] - lo[i] < bw:
            best, bw = (i, j), hi[j] - lo[i]
    return best


def _switch(ev: dict, end_rate: float) -> tuple[int, int, int, int, int, int]:
    """Where the one switch of a segment lies: (interval start, end, posterior median position, the parent on the left,
    first and last gap of the credible run)."""
    g = _gap_post(ev["c"], ev["n_loci"], ev["wl"], ev["wc"], ev["wr"], ev["logbb"], float(end_rate))[ev["gap"]]
    tot = np.logaddexp(g[:, 0], g[:, 1])
    h = int(np.argmax([np.logaddexp.reduce(g[:, 0]), np.logaddexp.reduce(g[:, 1])]))
    p = np.exp(tot - tot.max())
    p /= p.sum()
    i, j = _credible(p, ev["lo"], ev["hi"])
    cum = np.cumsum(p)
    m = min(int(np.searchsorted(cum, 0.5)), p.size - 1)
    before = cum[m] - p[m]
    lo, hi = int(ev["lo"][m]), int(ev["hi"][m])
    mid = lo + int((0.5 - before) / p[m] * (hi - lo)) if p[m] > 0 else lo
    start, end = int(ev["lo"][i]), int(ev["hi"][j]) - 1
    return start, end, min(max(mid, start), end), h, int(ev["gap"][i]), int(ev["gap"][j])


def decide(ev: dict, rho: float, end_rate: float) -> dict:
    """The call for one segment's evidence at terminal-switch rate end_rate, and its posterior at crossover rate rho
    (per bp), which the call does not depend on.

    Returns: kind ('parental' | 'crossover' | 'complex' | 'uninformative'), reason, state (parental),
    left_state, right_state, interval (crossovers: 0-based half-open [start, end) of the bases between the
    loci flanking the credible run of gaps; the switch position x lies in start <= x <= end), mid (posterior
    median of x), lod (log10 Bayes factor of X against P; None without a window), posterior (of X at
    rho; 0 without a window), hap_lod, support_left and support_right (loci left and right of the interval),
    informative_span (the window or None), span, n_loci, n_switches, short_side (crossovers: bp from mid to the
    nearer end of the read's markers), lean (reads not called although the evidence for a switch is POSTERIOR_ODDS to 1
    or more before the rarity of crossovers is weighed in: the interval of that switch, as `interval`)."""
    res = dict(kind="uninformative", reason="no_markers" if ev["n_loci"] == 0 else "low_support", state=None,
               left_state=None, right_state=None, interval=None, mid=None, lod=None, posterior=0.0,
               hap_lod=ev["hap_lod"], support_left=0, support_right=0, informative_span=ev["window"],
               span=ev["span"], n_loci=ev["n_loci"], n_switches=ev["n_switches"], short_side=None, lean=None)
    if ev["complex"]:
        res.update(kind="complex", reason=ev["complex"], informative_span=None, span=0)
        return res
    if ev["n_loci"] == 0:
        return res
    lpo = -math.inf                                # log posterior odds of X against P at the rate that calls are made at
    if ev["terms"] is not None:
        lbf = float(log_bayes(ev["terms"], end_rate))
        lpo = math.log(K.CALL_RATE_CM * 1e-8 * ev["span"]) + lbf
        with np.errstate(divide="ignore"):
            res.update(lod=lbf / _LN10, posterior=float(expit(np.log(rho * ev["span"]) + lbf)))
    if lpo >= -_EPS:
        start, end, mid, h, i, j = _switch(ev, end_rate)
        res.update(kind="crossover", reason="", left_state=STATES[h], right_state=STATES[1 - h], interval=(start, end),
                   mid=mid, support_left=i + 1, support_right=ev["n_loci"] - 1 - j)
        res["short_side"] = min(res["mid"] - ev["ends"][0], ev["ends"][1] - res["mid"])
        return res
    if ev["terms"] is not None and lbf >= math.log(K.POSTERIOR_ODDS):
        res["lean"] = _switch(ev, end_rate)[:2]
    if abs(ev["hap_lod"]) < K.MIN_LOD - _EPS:
        return res
    if -lpo < math.log(K.POSTERIOR_ODDS) - _EPS:
        res["reason"] = "undecided"
        return res
    s = STATES[0 if ev["hap_lod"] > 0 else 1]
    res.update(kind="parental", reason="", state=s, left_state=s, right_state=s, support_left=ev["n_loci"],
               support_right=ev["n_loci"])
    return res


def call_read(marker_pos: np.ndarray, alleles: np.ndarray, err, rho: float, end_rate: float) -> dict:
    """Call one read from its markers (0-based positions; alleles 0 = parent 1, 1 = parent 2, THIRD = neither), with
    miscall rates err (an ErrorPrior, or one rate for every read), crossover rate rho per bp and terminal-switch
    rate end_rate per read end. Returns decide()'s dict plus n_markers."""
    pos, al, third = split_third(marker_pos, alleles)
    res = decide(evidence(*collapse(pos, al), err, third), rho, end_rate)
    res["n_markers"] = int(np.size(marker_pos))
    return res


def segments(marker_pos, alleles, phase_sets, err, side: int = K.MIN_SIDE_BP) -> list[tuple]:
    """(phase set, evidence) per phase set of one read: markers of different phase sets are not comparable."""
    pos = np.asarray(marker_pos, dtype=np.int64)
    al = np.asarray(alleles, dtype=np.int8)
    ps = np.asarray(phase_sets)
    sets = np.unique(ps) if ps.size else np.zeros(1, dtype=np.int64)

    def one(p, a):
        p, a, third = split_third(p, a)
        return evidence(*collapse(p, a), err, third, side)

    if sets.size == 1:
        return [(sets[0].item(), one(pos, al))]
    return [(v.item(), one(pos[ps == v], al[ps == v])) for v in sets]


def combine(segs: list[tuple], rho: float, end_rate: float, n_markers: int = 0) -> dict:
    """One read's call from its segments: complex when any segment is complex or two are crossovers; a
    crossover when one is; parental when any is parental; else uninformative. Adds 'spans' (the windows of
    all segments, merged; empty for complex reads), 'posterior_sum' (summed posteriors of X over the
    segments, 0 for complex reads) and 'states' ({phase set: state} for the parental segments)."""
    parts = [(v, decide(ev, rho, end_rate)) for v, ev in segs]
    calls = [p for _, p in parts]
    kinds = [p["kind"] for p in calls]
    if len(calls) == 1:
        r = dict(calls[0])
    elif "complex" in kinds or kinds.count("crossover") >= 2:
        r = dict(next(p for p in calls if p["kind"] in ("complex", "crossover")))
        r.update(kind="complex", reason=r["reason"] or "multiple_switches", interval=None, mid=None,
                 informative_span=None)
    elif "crossover" in kinds:
        r = dict(next(p for p in calls if p["kind"] == "crossover"))
    elif "parental" in kinds:
        r = dict(max((p for p in calls if p["kind"] == "parental"), key=lambda p: abs(p["hap_lod"])))
    else:
        r = dict(max(calls, key=lambda p: p["n_loci"]))
    r["n_switches"] = sum(p["n_switches"] for p in calls)
    r["n_loci"] = sum(p["n_loci"] for p in calls)
    r["n_markers"] = int(n_markers)
    spans = [] if r["kind"] == "complex" else [p["informative_span"] for p in calls if p["informative_span"]]
    if len(spans) > 1:
        s, e = merge_iv([x[0] for x in spans], [x[1] for x in spans])
        spans = list(zip(s.tolist(), e.tolist()))
    r["spans"] = spans
    r["span"] = sum(e - s for s, e in spans)
    r["posterior_sum"] = 0.0 if r["kind"] == "complex" else float(sum(p["posterior"] for p in calls))
    r["lean"] = None if r["kind"] in ("complex", "crossover") else next((p["lean"] for p in calls if p["lean"]), None)
    r["states"] = {v: p["state"] for v, p in parts if p["kind"] == "parental"}
    return r


def call_read_sets(marker_pos, alleles, phase_sets, err, rho: float, end_rate: float,
                   side: int = K.MIN_SIDE_BP) -> dict:
    """call_read per phase set, combined (see combine)."""
    return combine(segments(marker_pos, alleles, phase_sets, err, side), rho, end_rate, np.size(marker_pos))


# ---------------------------------------------------------------- miscall rates

def _e_of_q(q: float) -> float:
    """Miscall rate e whose triplet-minority share e(1-e) / ((1-e)^2 + e^2) is q."""
    q = min(max(q, 0.0), 0.5)
    return (1 - math.sqrt(max(0.0, 1 - 4 * q / (2 * q + 1)))) / 2


def triplet_counts(alleles) -> tuple[int, int]:
    """(minority loci, triplets with agreeing flanks) over the non-overlapping triplets of one read's locus
    alleles (loci 0-1-2, 3-4-5, ...): a minority locus differs from both flanking loci while those two
    agree. Disjoint triplets are independent given the read's miscall rate, so the minority count among
    the agreeing triplets is binomial (qc.triplet_counts does the same for many reads at once)."""
    a = np.asarray(alleles, dtype=np.int8)
    m = a.size // 3
    if m == 0:
        return 0, 0
    t = a[:3 * m].reshape(m, 3)
    agree = t[:, 0] == t[:, 2]
    return int((agree & (t[:, 1] != t[:, 0])).sum()), int(agree.sum())


def fit_error(allele_iter) -> float:
    """Per-locus miscall rate from within-read minority alleles. allele_iter yields (name, positions or
    indices, alleles, has_supplementary) per read, as read_alleles does; only the order of the alleles
    along the read is used, so give locus alleles (collapse) to count clustered markers once. Reads with a
    supplementary alignment are skipped.

    A minority allele is a locus whose allele differs from both flanking loci while those two agree. With
    miscall rate e, its share among loci with agreeing flanks is q = e(1-e) / ((1-e)^2 + e^2), solved for e.
    Crossovers and chimera junctions never create such a triplet, so they do not inflate the estimate.
    Returns nan when no read has three loci; otherwise at least K.MIN_ERROR."""
    k = n = 0
    for item in allele_iter:
        if len(item) > 3 and item[3]:
            continue
        a, b = triplet_counts(item[2])
        k += a
        n += b
    if n == 0:
        return float("nan")
    return max(_e_of_q(k / n), K.MIN_ERROR)


def fit_error_prior(k, n, weight=None) -> ErrorPrior | None:
    """The distribution of the per-read miscall rate from per-read triplet counts (k minority loci among
    n triplets with agreeing flanks, see triplet_counts; weight = number of reads with these counts).
    Within a read k is binomial in the triplet-minority share q(e); over reads q is fitted as a beta by
    maximum likelihood (beta-binomial) and mapped to e by matching mean and variance. The spread is kept
    only when it improves the fit over one rate for all reads at ERROR_SPREAD_ALPHA (likelihood ratio, the
    spread tested on its boundary). Returns None without data; else an ErrorPrior, a point mass (a = b =
    0) when the reads do not vary beyond binomial noise. The mean is at least MIN_ERROR."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    w = np.ones_like(k) if weight is None else np.asarray(weight, dtype=np.float64)
    use = (n > 0) & (w > 0)
    k, n, w = k[use], n[use], w[use]
    if w.sum() == 0:
        return None
    qbar = float((w * k).sum() / (w * n).sum())
    point = ErrorPrior(max(_e_of_q(qbar), K.MIN_ERROR))
    if qbar <= 0 or qbar >= 0.5 or point.mean <= K.MIN_ERROR:
        return point

    def nll(theta):
        mu, nu = expit(theta[0]), math.exp(theta[1])
        return -float((w * (betaln(k + mu * nu, n - k + (1 - mu) * nu) - betaln(mu * nu, (1 - mu) * nu))).sum())

    nll0 = -float((w * (k * math.log(qbar) + (n - k) * math.log1p(-qbar))).sum())
    x0 = np.array([math.log(qbar / (1 - qbar)), math.log(100.0)])
    fit = minimize(nll, x0, method="L-BFGS-B", bounds=[(-12.0, 0.0), (math.log(1e-2), math.log(_NU_MAX))])
    if 2 * (nll0 - fit.fun) < chi2.isf(2 * K.ERROR_SPREAD_ALPHA, 1):
        return point
    mu_q, nu_q = float(expit(fit.x[0])), float(math.exp(fit.x[1]))
    mean = _e_of_q(mu_q)
    if mean < K.MIN_ERROR:
        return point
    h = 1e-6 * mu_q
    slope = (_e_of_q(mu_q + h) - _e_of_q(mu_q - h)) / (2 * h)
    var = slope ** 2 * mu_q * (1 - mu_q) / (nu_q + 1)
    nu = mean * (1 - mean) / var - 1
    if nu >= _NU_MAX:
        return ErrorPrior(mean)
    return ErrorPrior(mean, mean * nu, (1 - mean) * nu)
