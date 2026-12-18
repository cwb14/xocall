"""Sequence that fits neither parent: stretches of reads, and the markers that lie under them.

A marker is a claim about the two parents, and the pool can test it. At a true marker every read shows the allele
of one parental haplotype, the one its neighboring markers show too, except for read errors. Where the parents'
sequence is wrong or stands for several copies (a collapsed repeat, a stretch where the individual carries something
else than its assembly, a read end from another place of the genome), reads show a mixture: alleles of one parent
here, of the other there, and bases that neither parent has. Such a stretch at the end of a read looks like a switch
of haplotype.

Reads first. Each read is cut into blocks of one haplotype (call.haplotype_path), and the loci of a block that do not
show its haplotype are counted: k of n. Over the blocks of a sample k follows a mixture (fit_blocks): reads of the
parents, with a miscall rate that varies between reads (beta-binomial), and foreign stretches, whose share of
contradicting loci lies anywhere from FOREIGN_MIN_SHARE to 1/2 (a beta distribution over that range, fitted): far above
what read errors give, so that noisy reads of a parent stay reads of that parent. A block that is more likely foreign
than parental fits neither parent (misfit) and is not used. A foreign end of few loci may look clean by chance: foreign_end gives the
likelihood of a read with one, which call.evidence weighs against a crossover at the share of such reads in the sample.

Markers second. For every marker four kinds of evidence are weighed as log likelihood ratios of 'fails' against
'good' and added (marker_odds):
  neither  of the reads that cover it, those with more contradictions there than miscalls explain (poor,
           foreign_stretch), also short of misfit: at good markers the share that noisy reads make up (binomial, at the
           share fitted from the pool), any share at failing ones
  balance  of the fitting reads, those on parent 2: the neighborhood's share at good markers; at failing ones the
           reads of one haplotype show the other's allele at any share
  switch   fitting reads that contradict the rest of their own read there: rare at good markers, or, at a hotspot of
           any strength, alike in the reads of both haplotypes; at failing ones any share of one haplotype's reads
  depth    reads that cover it, against the ordinary depth around it and the spread of depth in this pool; failing
           markers may have two to DEPTH_COPIES times that depth
Where the parents are given as reads, their own depth and the share of their reads with another base are weighed the
same way. Half of the failing markers are taken to show each kind, whatever they show in the others (_half). The share
of failing markers, the prior odds, is fitted from the pool with the rest (EM), so in a pool with good markers nothing
is dropped. A marker is dropped when it is more likely failing than good. One read alone never condemns a marker.
"""
import functools
import math
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import betainc, betaln, expit, gammaln, logsumexp
from scipy.stats import binom, chi2

from . import _constants as K

_N_GRID = 64
# shares of contradicting loci of a foreign block, from FOREIGN_MIN_SHARE to 1/2
_GRID = K.FOREIGN_MIN_SHARE + (0.5 - K.FOREIGN_MIN_SHARE) * (np.arange(_N_GRID) + 0.5) / _N_GRID
_SHARES = (np.arange(20) + 0.5) / 20           # shares of one haplotype's reads that show the other's allele
_FOREIGN_MAX = 100.0           # largest beta parameter of the foreign blocks' shares (a spread of a few percent)
_EM_STOP = 1e-6                                # absolute change of the fitted shares at which the marker EM stops
_EM_MAX = 500
_NU = (1e-2, 1e7)                              # range of the beta precision searched
PARTS = ("neither", "balance", "switch", "depth", "parents")
REASONS = {"neither": "reads_fit_neither_parent", "balance": "one_allele_missing", "switch": "one_parent_switches",
           "depth": "too_deep", "parents": "parent_reads_mixed"}
BETWEEN = "between_failed_markers"


class Fit(NamedTuple):
    """How often the loci of a block contradict it: Beta(a, b) over the parental blocks of a sample. foreign: the
    share of blocks that fit neither parent (0: none can be told); the share of their loci that contradict the parent
    they are nearer to is Beta(fa, fb), stretched from 0..1 to FOREIGN_MIN_SHARE..1/2. ends: the share of
    reads with one such end on a parental rest, with Beta(ea, eb) for those ends."""
    a: float = 0.0
    b: float = 0.0
    foreign: float = 0.0
    fa: float = 1.0
    fb: float = 1.0
    ends: float = 0.0
    ea: float = 1.0
    eb: float = 1.0


@functools.lru_cache(maxsize=64)
def log_weights(fa: float, fb: float) -> np.ndarray:
    """log of the Beta(fa, fb) weight of each share of _GRID."""
    with np.errstate(divide="ignore"):
        return np.log(np.diff(betainc(fa, fb, np.linspace(0, 1, _N_GRID + 1))))


def _log_foreign(k, n, fa: float, fb: float) -> np.ndarray:
    """log likelihood (without the binomial coefficient) of k contradicting loci among n in a foreign block."""
    k, n = np.asarray(k, dtype=np.float64)[..., None], np.asarray(n, dtype=np.float64)[..., None]
    return logsumexp(k * np.log(_GRID) + (n - k) * np.log1p(-_GRID) + log_weights(float(fa), float(fb)), axis=-1)


def fit_blocks(pairs: np.ndarray) -> Fit:
    """Fit of a sample from its blocks, rows (k, n, number of blocks) as qc.count_pairs gives them, by maximum
    likelihood: a beta-binomial (parental) and a share of foreign blocks. The foreign component is kept only when it
    improves the fit at FOREIGN_ALPHA (likelihood ratio). fa and fb stay between 1 (any share of contradicting loci from
    FOREIGN_MIN_SHARE to 1/2 alike) and _FOREIGN_MAX."""
    if pairs.size == 0 or not (pairs[:, 0] > 0).any():
        return Fit()
    k, n, w = pairs.T.astype(np.float64)
    q = min(max(float((w * k).sum() / (w * n).sum()), 1e-6), 0.5)

    def main(t):
        mu, nu = expit(t[0]), math.exp(t[1])
        return betaln(k + mu * nu, n - k + (1 - mu) * nu) - betaln(mu * nu, (1 - mu) * nu)

    def both(t):
        f = _log_foreign(k, n, math.exp(t[3]), math.exp(t[4]))
        return -float((w * np.logaddexp(math.log1p(-expit(t[2])) + main(t), math.log(expit(t[2])) + f)).sum())

    box = [(-14.0, 0.0), (math.log(_NU[0]), math.log(_NU[1]))]
    start = [(math.log(q / d), math.log(v)) for d in (1, 4) for v in (10.0, 200.0)]
    plain = min((minimize(lambda t: -float((w * main(t)).sum()), np.array(s), method="L-BFGS-B", bounds=box)
                 for s in start), key=lambda f: f.fun)
    more = box + [(-25.0, 0.0)] + 2 * [(0.0, math.log(_FOREIGN_MAX))]
    mix = min((minimize(both, np.array([*s, -4.0, 0.1, 0.1]), method="L-BFGS-B", bounds=more)
               for s in [start[1], start[3], tuple(plain.x)]), key=lambda f: f.fun)
    if 2 * (plain.fun - mix.fun) < chi2.isf(K.FOREIGN_ALPHA, 3):
        mu, nu = float(expit(plain.x[0])), math.exp(plain.x[1])
        return Fit(mu * nu, (1 - mu) * nu)
    mu, nu = float(expit(mix.x[0])), math.exp(mix.x[1])
    return Fit(mu * nu, (1 - mu) * nu, float(expit(mix.x[2])), math.exp(mix.x[3]), math.exp(mix.x[4]))


def log_odds(k, n, fit: Fit) -> np.ndarray:
    """log posterior odds that a block with k of n loci contradicting it is foreign rather than parental."""
    k, n = np.asarray(k, dtype=np.float64), np.asarray(n, dtype=np.float64)
    if fit.foreign <= 0:
        return np.full(k.shape, -np.inf)
    parental = betaln(k + fit.a, n - k + fit.b) - betaln(fit.a, fit.b)
    return math.log(fit.foreign) - math.log1p(-fit.foreign) + _log_foreign(k, n, fit.fa, fit.fb) - parental


@functools.lru_cache(maxsize=200_000)
def misfit(k: int, n: int, fit: Fit) -> bool:
    """Whether a block with k of n loci contradicting it fits neither parent (more likely foreign than parental)."""
    return bool(log_odds(k, n, fit) > 0)


def poor(k, n, fit: Fit) -> np.ndarray:
    """Whether a block with k of n loci contradicting it has more of them than the sample's miscall rate explains (binomial
    tail below POOR_ALPHA)."""
    e = fit.a / (fit.a + fit.b) if fit.a > 0 else K.MIN_ERROR
    return binom.sf(np.asarray(k) - 1, np.asarray(n), max(e, K.MIN_ERROR)) < K.POOR_ALPHA


def _fewest(told) -> int:
    """The fewest loci at which a block that is half one parent and half the other is told (told(k, n)): smaller blocks
    say nothing."""
    n = np.arange(2, 400, 2)
    hit = np.flatnonzero(told(n // 2, n))
    return int(n[hit[0]]) if hit.size else 1 << 30


@functools.lru_cache(maxsize=None)
def judge_from(fit: Fit) -> int:
    """The fewest loci at which a block that is a mixture of both parents fits neither (misfit)."""
    return _fewest(lambda k, n: log_odds(k, n, fit) > 0)


@functools.lru_cache(maxsize=None)
def poor_from(fit: Fit) -> int:
    """The fewest loci at which a block that is a mixture of both parents is poor. In a sample without foreign stretches
    none: poor blocks are its noisy reads and say nothing about markers."""
    return _fewest(lambda k, n: poor(k, n, fit)) if fit.foreign > 0 else 1 << 30


def block_counts(lstart: np.ndarray, al: np.ndarray, path: np.ndarray, third: np.ndarray) -> tuple:
    """(first locus, contradicting loci k, loci n) of each block of a read's haplotype path. lstart, al: the loci and
    their alleles; third: positions where the read has a base of neither parent, which contradict the block they lie
    in."""
    b = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
    k = np.add.reduceat((al != path).astype(np.int64), b)
    n = np.diff(np.r_[b, path.size])
    if third.size:
        t = np.bincount(np.clip(np.searchsorted(lstart[b], third, side="right") - 1, 0, None), minlength=b.size)
        k, n = k + t, n + t
    return b, k, n


def foreign_stretch(wrong: np.ndarray, fit: Fit) -> tuple[int, int]:
    """Where in a poor block the contradictions lie: the run i..j-1 of its markers (wrong: those that contradict the block)
    that is best explained as foreign against parental, at the smallest share of contradictions of foreign sequence (at
    least twice the miscall rate) and at the miscall rate."""
    e = max(fit.a / (fit.a + fit.b), K.MIN_ERROR)
    y = min(0.5, max(K.FOREIGN_MIN_SHARE, 2 * e))
    c = np.r_[0.0, np.cumsum(np.where(wrong, math.log(y / e), math.log((1 - y) / (1 - e))))]
    low = np.minimum.accumulate(c)
    j = int(np.argmax(c - low))
    return int(np.argmin(c[:j + 1])), j


def best_split(al: np.ndarray, h: int) -> tuple[int, bool]:
    """Where a read whose loci lie on haplotype h is best cut in two haplotypes: (first locus of the right part,
    whether the left part is the one on the other haplotype); (0, False) when no cut explains more loci."""
    s = np.where(al == h, 1, -1)
    c = np.r_[0, np.cumsum(s)]
    i, j = int(np.argmin(c)), int(np.argmax(c))        # left part 0..i-1 on the other, or right part j.. on it
    left, right = -c[i], c[j] - c[-1]
    if max(left, right) <= 0:
        return 0, False
    return (i, True) if left > right else (j, False)


def parts(lstart: np.ndarray, al: np.ndarray, path: np.ndarray, third: np.ndarray) -> tuple:
    """(contradicting loci, loci) of the parts of a read whose fit is judged: its haplotype blocks or, in a read of
    one block, the two sides of the cut that explains it best (an end that contradicts the block, but not clearly
    enough to be a block of its own)."""
    _, k, n = block_counts(lstart, al, path, third)
    if k.size > 1 or k[0] == 0:
        return k, n
    i, left = best_split(al, int(path[0]))
    if i == 0 or i == al.size:
        return k, n
    cut = path.copy()
    cut[:i] ^= left
    cut[i:] ^= not left
    return block_counts(lstart, al, cut, third)[1:]


def fits_neither(lstart: np.ndarray, al: np.ndarray, path: np.ndarray, third: np.ndarray, fit: Fit) -> bool:
    """Whether a part of a read fits neither parent: the whole of a block, or one of the parts()."""
    if fit.foreign <= 0 or al.size == 0:
        return False
    _, k, n = block_counts(lstart, al, path, third)
    return any(misfit(int(x), int(y), fit) for x, y in (*zip(k, n), *zip(*parts(lstart, al, path, third))))


def fit_ends(two: np.ndarray, reads: int, fit: Fit) -> Fit:
    """fit with its numbers on foreign read ends: ends, their share among `reads` reads, and ea, eb, the beta of
    the share of contradicting loci in them (as fa and fb). From the reads of two parts, rows (k, k, n, n) of `two`: either both parts
    are parental (a switch, or no switch and a few miscalls at an end), or one is foreign; the share of the latter, ea
    and eb by maximum likelihood. Parts of fewer loci than judge_from would not tell the two. Fitted apart from the
    blocks in general, because whole reads that fit neither parent (noisy reads, reads from another copy) need not look
    like wrong read ends."""
    two = np.asarray(two, dtype=np.int64).reshape(-1, 4)
    two = two[two[:, 2:].min(axis=1) >= judge_from(fit)] if fit.foreign > 0 else two[:0]
    if len(two) == 0 or reads == 0:
        return fit
    rows, w = np.unique(two, axis=0, return_counts=True)
    k, n = rows[:, :2].astype(np.float64), rows[:, 2:].astype(np.float64)
    par = betaln(k + fit.a, n - k + fit.b) - betaln(fit.a, fit.b)
    whole = par.sum(axis=1)

    def one(a, b):
        f = _log_foreign(k, n, a, b)
        return np.logaddexp(f[:, 0] + par[:, 1], par[:, 0] + f[:, 1]) - math.log(2)

    def nll(t):
        p = expit(t[0])
        return -float((w * np.logaddexp(math.log1p(-p) + whole, math.log(p) + one(math.exp(t[1]), math.exp(t[2])))).sum())

    top = math.log(_FOREIGN_MAX)
    best = min((minimize(nll, np.array([p, x, y]), method="L-BFGS-B", bounds=[(-25.0, 10.0), (0.0, top), (0.0, top)])
                for p in (-3.0, 0.0) for x, y in ((0.1, 0.1), (1.0, 1.0))), key=lambda f: f.fun)
    if 2 * (-float((w * whole).sum()) - best.fun) < chi2.isf(K.FOREIGN_ALPHA, 3):
        return fit
    return fit._replace(ends=float(expit(best.x[0])) * len(two) / reads, ea=math.exp(best.x[1]), eb=math.exp(best.x[2]))


@njit(cache=True)
def foreign_end(c, n, w, logbb_a, logbb_b, mean, log_y, log_1y, log_w) -> float:
    """log likelihood that one end of a read is foreign and the rest lies on one parent (either end, either parent, 1/2
    each), averaged over the position of the junction: gap g, between loci g and g + 1, with weight w[g]. c: running
    sum of +1 (parent 1) and -1 (parent 2) over the loci, from 0. logbb_a, logbb_b, mean: the read's miscall prior."""
    size = log_y.size
    base = math.lgamma(logbb_a) + math.lgamma(logbb_b) - math.lgamma(logbb_a + logbb_b) if logbb_a > 0 else 0.0
    best = -np.inf
    out = np.empty((n - 1) * 4)
    j = 0
    for g in range(n - 1):
        if w[g] <= 0:
            continue
        for left in range(2):                            # the foreign part: loci g+1..n-1, or 0..g
            nf = g + 1 if left else n - 1 - g
            sf = c[g + 1] if left else c[n] - c[g + 1]
            kf = (nf - sf) // 2                          # its loci on parent 2
            nm, km = n - nf, (n - c[n]) // 2 - kf        # the rest: loci, and those on parent 2
            mx, s = -np.inf, 0.0
            for i in range(size):
                a = log_w[i] + kf * log_y[i] + (nf - kf) * log_1y[i]
                b = log_w[i] + (nf - kf) * log_y[i] + kf * log_1y[i]
                for v in (a, b):
                    if v > mx:
                        s = s * math.exp(mx - v) + 1.0 if mx > -np.inf else 1.0
                        mx = v
                    elif v > mx - 40:
                        s += math.exp(v - mx)
            lf = mx + math.log(s) - math.log(2.0)        # nearer to either parent alike
            for m in (km, nm - km):                      # contradicting loci when the rest lies on parent 1, 2
                if logbb_a > 0:
                    lm = math.lgamma(logbb_a + m) + math.lgamma(logbb_b + nm - m) - math.lgamma(logbb_a + logbb_b + nm) - base
                else:
                    lm = m * math.log(mean) + (nm - m) * math.log1p(-mean)
                out[j] = math.log(w[g]) + lf + lm - math.log(4.0)
                if out[j] > best:
                    best = out[j]
                j += 1
    if j == 0:
        return -np.inf
    s = 0.0
    for i in range(j):
        s += math.exp(out[i] - best)
    return best + math.log(s)


LOG_Y, LOG_1Y = np.log(_GRID), np.log1p(-_GRID)


# ---------------------------------------------------------------- markers

def _lbinom(k, n, p):
    """log of p^k (1 - p)^(n - k)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return k * np.log(p) + (n - k) * np.log1p(-p)


def _lany(k, n):
    """log of the mean of p^k (1 - p)^(n - k) over every share p from 0 to 1."""
    return betaln(k + 1, n - k + 1)


def _lnb(d, mu, r):
    """log negative binomial probability of depth d at mean mu and size r (variance mu + mu^2 / r)."""
    return gammaln(d + r) - gammaln(r) - gammaln(d + 1) + r * np.log(r / (r + mu)) + d * np.log(mu / (r + mu))


def ordinary_depth(chroms: list) -> tuple[np.ndarray, float]:
    """The ordinary depth around each marker (the median over the markers of its DEPTH_BIN_BP stretch; chroms: per
    chromosome (pos sorted, depth)), and the size r of the negative binomial with the spread of the depths around it
    (from the quartiles, which the failing markers hardly move)."""
    mu = []
    for pos, d in chroms:
        m = np.zeros(len(d))
        if len(d):
            b = np.asarray(pos) // K.DEPTH_BIN_BP
            cut = np.r_[np.flatnonzero(np.r_[True, b[1:] != b[:-1]]), b.size]
            for i, j in zip(cut[:-1], cut[1:]):
                m[i:j] = np.median(d[i:j])
        mu.append(np.maximum(m, 1.0))
    mu = np.concatenate(mu) if mu else np.zeros(0)
    if mu.size == 0:
        return mu, 1.0
    q1, q3 = np.quantile(np.concatenate([d for _, d in chroms]) / mu, [0.25, 0.75])
    extra = ((q3 - q1) / 1.349) ** 2 - float(np.mean(1 / mu))        # 1.349 sd between the quartiles of a normal
    return mu, 1 / max(extra, 1e-6)


def _half(log_ratio: np.ndarray) -> np.ndarray:
    """log likelihood ratio when only half of the failing markers show this kind of evidence, and the others look like
    good ones in it: a marker that fails in one way is not cleared by being ordinary in the others."""
    return np.logaddexp(0.0, log_ratio) - math.log(2)


def _depth_part(d: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    """Evidence of too much depth: failing markers at 2, 3 ... DEPTH_COPIES times the ordinary depth, evenly."""
    good = _lnb(d, mu, r)
    deep = logsumexp([_lnb(d, c * mu, r) for c in range(2, K.DEPTH_COPIES + 1)], axis=0)
    return _half(deep - math.log(K.DEPTH_COPIES - 1) - good)


def _balance_part(n2: np.ndarray, n: np.ndarray, sides: list, tolerance: float) -> np.ndarray:
    """Evidence that the reads of one haplotype show the other's allele: n2 of n reads on parent 2, against the share
    s of the markers on either side (sides: per side (reads on parent 2, reads)), whichever explains more, so that a
    region of segregation distortion passes up to its edge. A good marker may lie `tolerance` off that share."""
    out = np.full(n.size, np.inf)
    for k, m in sides:
        s = np.where(m > 0, k / np.maximum(m, 1), np.nan)
        good = _lbinom(n2, n, np.clip(n2 / np.maximum(n, 1), s - tolerance, s + tolerance))
        x = _SHARES[:, None]
        p = np.concatenate([s + (1 - s) * x, s * (1 - x)])
        fails = logsumexp(_lbinom(n2, n, p), axis=0) - math.log(len(p))
        out = np.fmin(out, fails - good)
    return np.where(np.isfinite(out), _half(np.where(np.isfinite(out), out, 0.0)), 0.0)


class Odds(NamedTuple):
    """marker_odds' result: log odds of failing per marker, their parts (PARTS), and the fitted numbers."""
    odds: np.ndarray
    parts: dict
    prior: float                # share of failing markers
    neither: float              # share of reads that are poor at good markers
    switch: float               # share of fitting reads that contradict themselves at good markers
    ordinary: np.ndarray        # ordinary depth around each marker
    size: float                 # size of the negative binomial of depth


def marker_odds(c: dict, chroms: list, sides: list, tolerance: float, parents: list = ()) -> Odds:
    """log posterior odds that each marker fails, from the counts c of the reads that cover it (arrays per marker):
    reads, neither (judged reads, and of them those that are poor there); n1, n2 (fitting reads whose rest lies
    on parent 1 and 2), x1, x2 (of them, reads that show the other parent there); on2 (fitting reads on parent 2
    there); depth. chroms: per chromosome (positions, slice into the arrays). sides: per side of a marker, (on2, n1 +
    n2) summed over its neighborhood. parents: per parent given as reads, (depth, reads with another base)."""
    n = c["n1"] + c["n2"]
    both, fits = c["x1"] + c["x2"], n
    mu, r = ordinary_depth([(pos, c["depth"][s]) for pos, s in chroms])
    fixed = {"balance": _balance_part(c["on2"], n, sides, tolerance), "depth": _depth_part(c["depth"], mu, r)}
    pa = np.zeros(n.size)
    for depth, other in parents:
        m_, r_ = ordinary_depth([(pos, depth[s]) for pos, s in chroms])
        e = max(K.MIN_ERROR, float(other.sum() / max(1, depth.sum())))
        mixed = _lany(other, depth) - _lbinom(other, depth, e)
        pa += _depth_part(depth, m_, r_) + _half(np.where(other >= 2, mixed, np.minimum(mixed, 0.0)))
    fixed["parents"] = pa
    neither_any, hot = _lany(c["neither"], c["reads"]), _lany(both, fits)
    one1, one2 = _lany(c["x1"], c["n1"]), _lany(c["x2"], c["n2"])
    floor = 1 / max(1.0, float(n.sum()))
    prior, tau, sw = 0.01, 0.01, 1e-3
    for _ in range(_EM_MAX):
        ne = neither_any - _lbinom(c["neither"], c["reads"], tau)
        ne = _half(np.where(c["neither"] >= 2, ne, np.minimum(ne, 0.0)))
        fails = np.logaddexp(one1 + _lbinom(c["x2"], c["n2"], sw), one2 + _lbinom(c["x1"], c["n1"], sw)) - math.log(2)
        s = fails - np.maximum(_lbinom(both, fits, sw), hot)
        s = _half(np.where(both >= 2, s, np.minimum(s, 0.0)))
        odds = math.log(prior) - math.log1p(-prior) + ne + s + sum(fixed.values())
        w = expit(odds)
        good = 1 - w
        new = (float(np.clip(w.mean(), 1e-9, 0.5)), max(floor, float(good @ c["neither"] / max(1e-9, good @ c["reads"]))),
               max(floor, float(good @ both / max(1e-9, good @ fits))))
        done = max(abs(a - b) for a, b in zip(new, (prior, tau, sw))) < _EM_STOP
        prior, tau, sw = new
        if done:
            break
    return Odds(odds, {"neither": ne, "switch": s, **fixed}, prior, tau, sw, mu, r)


def fill(pos: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Good markers of one chromosome in islands shorter than MIN_SIDE_BP between two failing markers: too short to
    carry a side of a crossover, so whatever rests on them rests on the failing stretch around them."""
    i = np.flatnonzero(bad)
    out = bad.copy()
    for a, b in zip(i[:-1], i[1:]):
        if b > a + 1 and pos[b - 1] - pos[a + 1] < K.MIN_SIDE_BP:
            out[a + 1:b] = True
    return out & ~bad
