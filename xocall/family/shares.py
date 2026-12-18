"""Which markers show their two alleles in the shares that the offspring's genotypes give.

At a site where the parents differ and that is there once in the genome, an offspring homozygous for one allele shows no
read of the other, and a heterozygous one shows each in about half of its reads. Where several copies of a sequence are
mapped to one place, or a parent was taken to carry an allele that it does not have, the shares are others (an allele in
one of four copies: 0, 1/8 and 1/4), and an offspring looks homozygous where it is not. Such sites stand together, so
the genotypes are read from the haplotypes on both sides, beyond the stretch that the marker stands in.

Every marker is compared under two models, its reads in each genotype class pooled over the family:
  sound  homozygous offspring show the other allele by read error only; the share in heterozygous ones is drawn from a
         beta distribution whose mean (reference bias) and spread are those of the sound markers
  odd    the share in each class is drawn from the distribution that the odd markers of the chromosome have there
A marker whose offspring show plain genotypes, but not those of the haplotypes around it, belongs elsewhere on the
chromosome or on another one: that is for the linkage tests to say (phase), and it is not called odd.
The chance that a marker is odd before its reads are looked at is the share of odd ones among its neighbors, so that a
stretch of them is recognized where the reads of one marker are too few.
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln

from . import _constants as fc
from . import decode
from .. import hmm

_GRID = np.r_[fc.ERROR_PRIOR, np.arange(0.05, 0.96, 0.05), 1.0 - fc.ERROR_PRIOR]     # shares that are compared
_FIT_MARKERS = 5_000               # markers that the numbers of the models are fitted on (evenly spaced)
_ROUNDS = 15                       # rounds of the fit (the shares of odd markers move by < 0.1% after about ten)


def beyond(lik, pos, r, away):
    """State distribution (loci, offspring, K) at every locus given only the loci more than `away` bp from it, on
    both sides. lik as in decode.posterior_batch."""
    head, tail = decode.messages_batch(lik, pos, r)
    pos = np.asarray(pos, dtype=np.int64)
    left = np.searchsorted(pos, pos - away, side="left") - 1
    right = np.searchsorted(pos, pos + away, side="right")
    return _bridge(head, tail, left, right, hmm.haldane_switch(pos - pos[np.maximum(left, 0)], r),
                   hmm.haldane_switch(pos[np.minimum(right, pos.size - 1)] - pos, r))


@njit(cache=True)
def _bridge(head, tail, left, right, p_left, p_right):
    n_loci, n, k = head.shape
    out = np.empty((n_loci, n, k), dtype=np.float32)
    prior = np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])
    q, a, b = np.empty(k), np.empty(k), np.empty(k)
    for t in range(n_loci):
        for i in range(n):
            a[:] = prior
            b[:] = 1.0
            if left[t] >= 0:
                for s in range(k):
                    q[s] = head[left[t], i, s]
                decode.step(q, p_left[t], a)
            if right[t] < n_loci:
                for s in range(k):
                    q[s] = tail[right[t], i, s]
                decode._back(q, p_right[t], b)
            tot = 0.0
            for s in range(k):
                a[s] *= b[s]
                tot += a[s]
            for s in range(k):
                out[t, i, s] = a[s] / tot
    return out


@njit(cache=True)
def _pooled(code, genotype, table):
    """Per marker and genotype class, the log-likelihood of its cells under each share (markers, 3, shares)."""
    out = np.zeros((code.shape[0], 3, table.shape[1]))
    for i in range(code.shape[0]):
        for j in range(code.shape[1]):
            if genotype[i, j] >= 0 and code[i, j] >= 0:
                out[i, genotype[i, j]] += table[code[i, j]]
    return out


def _cells(n, a):
    """The different pairs (reads, alternative reads) of the cells, and the number of the pair per cell, -1 without reads."""
    width = int(n.max(initial=0)) + 1
    code = np.where(n > 0, n * width + a, -1)
    kinds = np.unique(code[code >= 0])
    return kinds // width, kinds % width, np.where(code >= 0, np.searchsorted(kinds, code), -1).astype(np.int32)


def _cell_loglik(n, a, rho):
    """Log-likelihood of a of n reads showing the alternative allele under each share of _GRID, overdispersed by rho; a
    share OUTSIDE_SHARE of the cells have another genotype than the haplotypes on both sides say (any of the three)."""
    n, a = n[:, None].astype(np.float64), a[:, None].astype(np.float64)
    if rho > 0:
        s = 1.0 / rho - 1.0
        ll = betaln(a + _GRID * s, n - a + (1.0 - _GRID) * s) - betaln(_GRID * s, (1.0 - _GRID) * s)
    else:
        ll = a * np.log(_GRID) + (n - a) * np.log1p(-_GRID)
    lik = np.exp(ll)
    any_ = (lik[:, 0] + lik[:, np.argmin(np.abs(_GRID - 0.5))] + lik[:, -1]) / 3.0
    return np.log((1.0 - fc.OUTSIDE_SHARE) * lik + fc.OUTSIDE_SHARE * any_[:, None])


@njit(cache=True)
def _mean_lik(ll, weight):
    """Per marker, the log of the likelihood (exp ll, markers x shares) averaged over the shares with log weights."""
    out = np.empty(ll.shape[0])
    for i in range(ll.shape[0]):
        top = -np.inf
        for g in range(weight.size):
            top = max(top, ll[i, g] + weight[g])
        tot = 0.0
        for g in range(weight.size):
            x = ll[i, g] + weight[g] - top
            if x > -40.0:
                tot += np.exp(x)
        out[i] = top + np.log(tot)
    return out


@njit(cache=True)
def _shares_of(ll, weight, odd):
    """Sum over markers, each counting by its chance to be odd, of the chances of the shares given its reads."""
    out, one = np.zeros(weight.size), np.empty(weight.size)
    for i in range(ll.shape[0]):
        top = (ll[i] + weight).max()
        one[:] = np.exp(np.maximum(ll[i] + weight - top, -40.0))
        out += odd[i] * one / one.sum()
    return out


@njit(cache=True)
def _elsewhere(code, genotype, lik):
    """Per marker, the log-likelihood of its cells when every offspring has a genotype of its own there, the three as
    frequent as among the genotypes given. lik: likelihood (kinds of cells, 3) under each genotype."""
    out = np.zeros(code.shape[0])
    for i in range(code.shape[0]):
        often = np.zeros(3)
        for g in genotype[i]:
            if g >= 0:
                often[g] += 1.0
        often /= max(often.sum(), 1.0)
        for j in range(code.shape[1]):
            if genotype[i, j] >= 0 and code[i, j] >= 0:
                out[i] += np.log((lik[code[i, j]] * often).sum())
    return out


def _beta(mean, spread):
    """Log weights of the shares of _GRID under a beta distribution with this mean and intraclass correlation."""
    s = 1.0 / spread - 1.0
    w = (mean * s - 1.0) * np.log(_GRID) + ((1.0 - mean) * s - 1.0) * np.log1p(-_GRID)
    return w - np.logaddexp.reduce(w)


def _unit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _neighbors(odd, kind):
    """Chance per marker that it is odd as its neighbors have it: the share of odd ones among the NEIGHBOR_MARKERS
    nearest markers of its kind on each side, with the share in its whole kind counting as two more of them."""
    out = np.zeros(odd.size)
    for c in np.unique(kind):
        at = np.nonzero(kind == c)[0]
        whole = (odd[at].sum() + 1.0) / (at.size + 1.0 / fc.ERROR_PRIOR)
        total = np.r_[0.0, np.cumsum(odd[at])]
        lo = np.maximum(np.arange(at.size) - fc.NEIGHBOR_MARKERS, 0)
        hi = np.minimum(np.arange(at.size) + fc.NEIGHBOR_MARKERS + 1, at.size)
        out[at] = (total[hi] - total[lo] - odd[at] + 2.0 * whole) / (hi - lo + 1.0)
    return np.clip(out, 1e-9, 1.0 - 1e-9)


def odd_markers(n, a, genotype, kind, rho, free_het=False, given=None):
    """Chance per marker that its allele shares are not those of a sound marker (see the module docstring).
    n, a: reads and reads of the alternative allele (markers, offspring). genotype: copies of the alternative allele of
    each offspring there (0, 1, 2; -1 not known), from the haplotypes beyond the marker. kind: markers of one kind (the same
    said by the parents) have their odd ones in common. free_het: the share in heterozygotes says nothing (expression
    data, where one allele may be read more than the other in every offspring).
    given: (mean, spread) of the share in heterozygotes where they are known, for markers too few to tell them; rho is
    then kept too.
    Returns (chance per marker, {het_share, het_spread, het_dispersion}), the dispersion being that between offspring."""
    n = np.where(n > fc.HET_FIT_MAX_DEPTH, 0, n)
    a = np.where(n > 0, a, 0)
    n_u, a_u, code = _cells(n, a)
    size = len(n)
    some = np.linspace(0, size - 1, min(size, _FIT_MARKERS)).astype(np.int64)
    mean, spread = given or (0.5, 0.02)
    fixed = free_het or given is not None
    odd = np.full(size, fc.ERROR_PRIOR)
    shape = np.full((3, _GRID.size), -np.log(_GRID.size))
    for turn in range(1 if fixed else 2):
        ll = _pooled(code, genotype, _cell_loglik(n_u, a_u, rho))
        for step in range(_ROUNDS):
            sound = ll[:, 0, 0] + ll[:, 2, -1]
            other = _mean_lik(ll[:, 0], shape[0]) + _mean_lik(ll[:, 2], shape[2])
            if not free_het:
                sound = sound + _mean_lik(ll[:, 1], _beta(mean, spread))
                other = other + _mean_lik(ll[:, 1], shape[1])
            before = _neighbors(odd, kind)
            odd, last = _unit(np.log(before / (1.0 - before)) + other - sound), odd
            for c in range(3):
                w = _shares_of(ll[:, c], shape[c], odd) + 1.0
                shape[c] = np.log(w / w.sum())
            well = some[odd[some] < 0.5]
            if well.size and not fixed and step % 4 == 0:
                het = ll[well, 1]
                fit = minimize(lambda x: -_mean_lik(het, _beta(_unit(x[0]), _unit(x[1]))).sum(),
                               [np.log(mean / (1.0 - mean)), np.log(spread / (1.0 - spread))], method="Nelder-Mead",
                               options=dict(xatol=0.02, fatol=0.1))
                mean, spread = _unit(fit.x)
            if np.abs(odd - last).mean() < 1e-4:
                break
        if fixed or not well.size:
            break
        here, with_ = code[well], genotype[well]

        def misfit(x):
            return -_mean_lik(_pooled(here, with_, _cell_loglik(n_u, a_u, x))[:, 1], _beta(mean, spread)).sum()
        fit = minimize_scalar(misfit, bounds=(1e-3, fc.HET_DISPERSION_MAX), method="bounded", options=dict(xatol=0.005))
        if misfit(rho) - fit.fun >= fc.LOD_MIN * np.log(10.0):           # else the reads do not tell it
            rho = float(fit.x)
    if not free_het:
        cells = _cell_loglik(n_u, a_u, rho)
        plain = np.stack([cells[:, 0], _mean_lik(cells, _beta(mean, spread)), cells[:, -1]], axis=1)
        odd = np.where(_elsewhere(code, genotype, np.exp(plain)) - other >= fc.LOD_MIN * np.log(10.0), 0.0, odd)
    return odd, {"het_share": float(mean), "het_spread": float(spread), "het_dispersion": float(rho)}
