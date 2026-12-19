"""Markers of a family: which cross it is, which sites are informative for which meiosis, and the signed
evidence each offspring gives at each marker.

Genotype classes are never called hard. Every decision uses the likelihood of the read counts under each
genotype (reference-homozygous RR, heterozygous RA, alternative-homozygous AA), so that low depth and
missing data weaken a decision instead of biasing it.
"""
import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit
from scipy import sparse
from scipy.ndimage import median_filter
from scipy.optimize import minimize, minimize_scalar, nnls
from scipy.special import betaln, gammaln
from scipy.stats import binom, chi2, poisson

from . import _constants as fc
from .. import log as xlog
from .observe import Obs

CROSSES = ("f1", "f2", "bc", "ril", "dh", "gametes")
OFFSPRING_ROLES = ("offspring", "gametes")
PRESENCE_CROSSES = ("f1", "bc")       # evidence = presence or absence of one allele; others: allele dosage
_CELLS = 2_000_000                    # sample x site cells processed per batch
_EM_ROUNDS = 12                       # rounds of the class-frequency fit (converges in a few)
_INFER_SITES = 50_000                 # sites used to infer the cross (evenly spaced; shares to within 1%)
_FIT_CELLS = 500_000                  # heterozygous observations used to fit the allele balance
_POOL_CELLS = 1_000_000               # sample x site cells used for genome-wide class shares
_POOL_ROUNDS = 100_000                # most rounds of the genome-wide class-share fit, stopped when a round moves
_POOL_TOL = 1e-7                      # no share by more than this (a share then is right to about 1e-4 at 0.1x)
_PLANT_SITES = 2_000                  # sites planted per class to see what the cross inference can recognize
_COPY_CELLS = 20_000_000              # sample x site cells used to find samples of one individual (0.5 GB)
_LN10 = np.log(10.0)

# expected shares of (RR, RA, AA) among the offspring
_MODELS = {"tc_alt": (0.5, 0.5, 0.0), "tc_ref": (0.0, 0.5, 0.5), "f2": (0.25, 0.5, 0.25), "hh": (0.5, 0.0, 0.5),
           "RR": (1.0, 0.0, 0.0), "RA": (0.0, 1.0, 0.0), "AA": (0.0, 0.0, 1.0)}
_SINGLE = ("RR", "RA", "AA")


@dataclass
class Markers:
    """Markers of one chromosome that passed the filters, in position order.

    pos     0-based positions (m,)
    cls     class per marker: 'p1' / 'p2' (heterozygous in that parent only: informative for its meiosis),
            'u' (the same, parent unknown), 'ab' (the two inbred parents differ)
    x       signed evidence (m, n) float32 in [-1, 1] per offspring; 0 = no information.
            f1 and bc: +1 = carries the counted allele, -1 = does not. Other crosses: probability of
            being homozygous for the counted allele minus that of being homozygous for the other, given
            the reads and the class ratio of the design (f2 1:2:1; ril, dh, gametes 1:1).
    n, k    read depth and reads of the counted allele (m, n) int32
    allele  which allele k counts (m,) int8: 1 = ALT, 0 = REF. f1: the allele private to the heterozygous
            parent. bc: the allele of the donor parent. Other crosses: the allele of parent 2 when a
            parent is known, else ALT.
    locus   locus id (m,): markers closer than one read length to the first marker of a locus share it
    dropped {reason: number of sites}; phasing adds its own reasons
    samples offspring names, the columns of x, n and k
    src     row of each marker in the Obs it came from
    reason  per marker, '' or why phasing dropped it
    drop_pos, drop_reason   position and reason of every site dropped here
    fit     numbers fitted from the data: het_dispersion (beta-binomial overdispersion of the allele
            balance of heterozygotes), absent_depth (depth from which zero reads mean absence), error
            (per-read error assumed), gt_only (counts stand for genotype calls), phase_known (the
            polarity of every marker is given: by a parent in the inbred designs, by the rarer allele
            in a backcross), recurrent (bc with parents: the parent the F1 was crossed back to);
            genotype_error (share of wrong offspring genotypes allowed for when classes were judged),
            technology ('dna' or 'rna'); phasing adds phase_error and, for DNA, het_share and het_spread (mean and
            spread among markers of the share of ALT reads in heterozygotes) and the het_dispersion of sound markers
    called  None, or a mask (m, n): True where the counts stand for a genotype call without allele depths
            in a file that has depths elsewhere (pass it as `called` to geno_loglik)
    kind    None, or per marker a number for what the parents say: the same for markers where the same parents have
            reads and the same allele is counted
    vouched None, or per marker True where both parents' genotypes say that it segregates (f1: one parent
            heterozygous and the other homozygous; inbred designs: the parents homozygous for different
            alleles). Phasing keeps such a marker where its offspring cannot decide, unless the states
            decoded around its run contradict it (phase_chrom)
    """
    chrom: str
    pos: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    n: np.ndarray
    k: np.ndarray
    locus: np.ndarray
    dropped: dict
    samples: list = field(default_factory=list)
    allele: np.ndarray | None = None
    src: np.ndarray | None = None
    reason: np.ndarray | None = None
    drop_pos: np.ndarray | None = None
    drop_reason: np.ndarray | None = None
    fit: dict = field(default_factory=dict)
    called: np.ndarray | None = None
    vouched: np.ndarray | None = None
    kind: np.ndarray | None = None


# ---------------------------------------------------------------------------------------------------
# genotype likelihoods and class models

def geno_loglik(r, a, rho: float, haploid: bool = False, called=False):
    """Log-likelihood of ref/alt read counts under RR, RA and AA (binomial coefficient left out).
    Heterozygotes: beta-binomial around 0.5 with overdispersion rho (0 = binomial). haploid: RA is
    impossible. called: True, or a mask of the shape of r, where the counts stand for a genotype call
    (no allele depths in the input); the call is then right with probability 1 - ERROR_PRIOR and any
    other genotype shares the rest. (Read as two reads, calls in a 1:2:1 ratio would look exactly like
    one heterozygous genotype sampled twice.)"""
    r = np.asarray(r, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    le, l1 = np.log(fc.ERROR_PRIOR), np.log1p(-fc.ERROR_PRIOR)
    if np.any(called):
        g = np.where(a == 0, 0, np.where(r == 0, 2, 1))
        lw = np.log(fc.ERROR_PRIOR / 2)
        seen = (r + a) > 0
        calls = [np.where(seen, np.where(g == c, l1, lw), 0.0) for c in range(3)]
        if haploid:
            calls[1] = np.full(r.shape, -np.inf)
        if np.all(called):
            return calls[0], calls[1], calls[2]
        reads = geno_loglik(r, a, rho, haploid)
        return tuple(np.where(called, c, d) for c, d in zip(calls, reads))
    l_rr = a * le + r * l1
    l_aa = r * le + a * l1
    if haploid:
        l_ra = np.full(r.shape, -np.inf)
    elif rho > 0:
        s = (1.0 / rho - 1.0) / 2.0
        l_ra = betaln(a + s, r + s) - betaln(s, s)
    else:
        l_ra = (r + a) * np.log(0.5)
    return l_rr, l_ra, l_aa


def _smooth(pi, haploid: bool):
    """Class shares with the genotype error mixed in: a wrong genotype can be any class."""
    pi = np.asarray(pi, dtype=np.float64)
    if haploid:
        return (1 - fc.ERROR_PRIOR) * pi + fc.ERROR_PRIOR * np.array([0.5, 0.0, 0.5])
    return (1 - fc.ERROR_PRIOR) * pi + fc.ERROR_PRIOR / 3.0


def _model_fits(r, a, rho: float, haploid: bool, called=False) -> dict:
    """Per site: log-likelihood of the offspring counts under each class model of _MODELS, under freely
    fitted class shares ('free', with the shares in 'pi'), and under two homozygous classes with a
    freely fitted share of heterozygotes ('hh_free', share in 'h')."""
    m, n = r.shape
    out = {k: np.zeros(m) for k in list(_MODELS) + ["free", "hh_free", "h"]}
    out["pi"] = np.zeros((m, 3))
    step = max(1, _CELLS // max(n, 1))
    for lo in range(0, m, step):
        sl = slice(lo, min(m, lo + step))
        ll = np.stack(geno_loglik(r[sl], a[sl], rho, haploid, _rows(called, sl)), axis=-1)    # (rows, n, 3)
        lik = np.exp(ll - ll.max(axis=-1, keepdims=True))
        for name, pi in _MODELS.items():
            out[name][sl] = np.log(lik @ _smooth(pi, haploid)).sum(axis=1)
        pi = np.full((lik.shape[0], 3), 1 / 3)
        h = np.full(lik.shape[0], 0.1)
        for _ in range(_EM_ROUNDS):
            w = lik * pi[:, None, :]
            pi = (w / w.sum(axis=-1, keepdims=True)).mean(axis=1)
            ph = np.stack([(1 - h) / 2, h, (1 - h) / 2], axis=1)
            w = lik * ph[:, None, :]
            h = np.minimum((w[..., 1] / w.sum(axis=-1)).mean(axis=1), fc.HET_SHARE_MAX)
        out["pi"][sl] = pi
        out["h"][sl] = h
        out["free"][sl] = np.log((lik * pi[:, None, :]).sum(axis=-1)).sum(axis=1)
        ph = np.stack([(1 - h) / 2, h, (1 - h) / 2], axis=1)
        out["hh_free"][sl] = np.log((lik * ph[:, None, :]).sum(axis=-1)).sum(axis=1)
    # the fitted shares cannot do worse than any fixed model (guards the tests against EM not yet converged)
    out["free"] = np.maximum(out["free"], np.max([out[k] for k in _MODELS] + [out["hh_free"]], axis=0))
    out["hh_free"] = np.maximum(out["hh_free"], out["hh"])
    return out


def _rows(called, sl):
    """The rows sl of a per-cell mask; a plain True / False passes through."""
    return called[sl] if isinstance(called, np.ndarray) and called.ndim == 2 else called


def _kinds(r, a, rho: float, haploid: bool, called=False):
    """The different pairs of counts (and called or not) among the cells of r and a, which at low depth are few:
    (number of the pair per cell, likelihoods (pairs, 3) of the genotype classes, the largest of each pair 1)."""
    r, a = np.asarray(r, dtype=np.int64), np.asarray(a, dtype=np.int64)
    width = int(a.max(initial=0)) + 1
    code = 2 * (r * width + a) + np.broadcast_to(np.asarray(called, dtype=bool), r.shape)
    top = int(code.max(initial=0)) + 1
    if top <= 8 * max(code.size, 1):
        seen = np.zeros(top, dtype=bool)
        seen[code] = True
        kinds = np.nonzero(seen)[0]
        row = np.zeros(top, dtype=np.int32)
        row[kinds] = np.arange(kinds.size, dtype=np.int32)
        at = row[code]
    else:
        kinds, at = np.unique(code, return_inverse=True)
        at = at.reshape(code.shape).astype(np.int32)
    ll = np.stack(geno_loglik(kinds // 2 // width, kinds // 2 % width, rho, haploid, kinds % 2 == 1), axis=-1)
    return at, np.exp(ll - ll.max(axis=-1, keepdims=True))


@njit(cache=True)
def _fit_rows(at, lik, masks, err, e, rounds):
    """_class_fits for the cells at (sites, offspring), numbers of rows of lik (pairs, 3): shares (4, m, 3),
    ll (4, m) with the classes of each of masks, single (3, m) with one class only."""
    m, n = at.shape
    tiny = np.finfo(np.float64).tiny
    shares, ll, single = np.zeros((4, m, 3)), np.zeros((4, m)), np.zeros((3, m))
    slot = np.full(lik.shape[0], -1)
    kind, count = np.zeros(n, dtype=np.int64), np.zeros(n)
    pi, w, post = np.zeros(3), np.zeros(3), np.zeros(3)
    for i in range(m):
        u = 0
        for j in range(n):
            x = at[i, j]
            if slot[x] < 0:
                slot[x] = u
                kind[u], count[u] = x, 0.0
                u += 1
            count[slot[x]] += 1.0
        for s in range(4):
            tot = 0.0
            for c in range(3):
                pi[c] = masks[s, c] * (err[c] > 0)
                tot += pi[c]
            pi /= tot
            for _ in range(rounds):
                post[:] = 0.0
                for g in range(u):
                    x, whole = kind[g], 0.0
                    for c in range(3):
                        whole += lik[x, c] * ((1 - e) * pi[c] + e * err[c])
                    whole = max(whole, tiny)
                    for c in range(3):
                        post[c] += count[g] * lik[x, c] * (1 - e) * pi[c] / whole
                tot = max(post[0] + post[1] + post[2], tiny)
                for c in range(3):
                    pi[c] = post[c] / tot
            shares[s, i] = pi
            for g in range(u):
                whole = 0.0
                for c in range(3):
                    whole += lik[kind[g], c] * ((1 - e) * pi[c] + e * err[c])
                ll[s, i] += count[g] * np.log(max(whole, tiny))
        for t in range(3):
            for g in range(u):
                whole = 0.0
                for c in range(3):
                    whole += lik[kind[g], c] * ((1 - e) * (c == t) + e * err[c])
                single[t, i] += count[g] * np.log(max(whole, tiny))
        for g in range(u):
            slot[kind[g]] = -1
    return shares, ll, single


_LEFT_OUT = ((0, 1, 1), (1, 0, 1), (1, 1, 0))          # class sets with RR, RA or AA left out


def _class_fits(r, a, rho: float, haploid: bool, called=False, error: float = fc.ERROR_PRIOR) -> dict:
    """Per site, which genotype classes the offspring show beyond genotype error.

    Class shares are fitted freely (EM) with all three classes and with each class left out, a share
    `error` of the cells having a wrong genotype. A class is present when the fit with it beats the fit
    without it at p < 10**-LOD_MIN (likelihood-ratio chi-square, one share, one-sided), so the odd cells
    that the error rate explains do not make a class.
    Whether a site shows more than one class at all is a test of its own (all classes against the best
    single class, two shares, p < 10**-LOD_MIN): at low depth no class may be shown on its own while the
    reads together still need two.
    Returns pi (m, 3) fitted shares of (RR, RA, AA), present (m, 3) bool, several (m,) bool (more than
    one class), top (m,) the best single class, error (float), ll_without (3, m) log-likelihood with each
    class left out, ll (m,) with all classes, ll_single (3, m) with one class only."""
    m, n = r.shape
    step = max(1, _CELLS // max(n, 1))
    err = np.array([0.5, 0.0, 0.5]) if haploid else np.full(3, 1.0 / 3.0)
    shares, ll, single = np.zeros((4, m, 3)), np.zeros((4, m)), np.zeros((3, m))
    e = float(error)
    masks = np.array(((1, 1, 1),) + _LEFT_OUT, dtype=np.float64)
    for lo in range(0, m, step):
        sl = slice(lo, min(m, lo + step))
        at, lik = _kinds(r[sl], a[sl], rho, haploid, _rows(called, sl))
        shares[:, sl], ll[:, sl], single[:, sl] = _fit_rows(at, lik, masks, err, e, _EM_ROUNDS)
    ll[0] = np.maximum(ll[0], np.maximum(ll[1:].max(axis=0), single.max(axis=0)))
    level = 10.0 ** -fc.LOD_MIN
    return {"pi": shares[0], "present": 0.5 * chi2.sf(2.0 * np.maximum(ll[0][:, None] - ll[1:].T, 0.0), 1) < level,
            "several": chi2.sf(2.0 * np.maximum(ll[0] - single.max(axis=0), 0.0), 2) < level,
            "top": single.argmax(axis=0), "error": e, "ll_without": ll[1:], "ll": ll[0], "ll_single": single}


@njit(cache=True)
def _mix_rows(at, lik, w):
    """Log-likelihood per site of the cells at (_kinds) under class shares w (sites, 3)."""
    out = np.zeros(at.shape[0])
    for i in range(at.shape[0]):
        for x in at[i]:
            whole = lik[x, 0] * w[i, 0] + lik[x, 1] * w[i, 1] + lik[x, 2] * w[i, 2]
            out[i] += np.log(max(whole, np.finfo(np.float64).tiny))
    return out


def _site_ll(r, a, rho: float, haploid: bool, called, error: float, pi) -> np.ndarray:
    """Log-likelihood per site of the offspring counts under the class shares pi (m, 3), a share `error` of the cells
    having a wrong genotype (any class)."""
    m, n = r.shape
    out = np.zeros(m)
    w = (1 - error) * np.asarray(pi) + error * (np.array([0.5, 0.0, 0.5]) if haploid else 1.0 / 3.0)
    step = max(1, _CELLS // max(n, 1))
    for lo in range(0, m, step):
        sl = slice(lo, min(m, lo + step))
        at, lik = _kinds(r[sl], a[sl], rho, haploid, _rows(called, sl))
        out[sl] = _mix_rows(at, lik, w[sl])
    return out


_DESIGN_RATIOS = {"f1": ("tc_alt", "tc_ref"), "bc": ("tc_alt", "tc_ref"), "f2": ("f2",), "ril": ("hh",),
                  "dh": ("hh",), "gametes": ("hh",)}


def ratio_lod(r, a, rho: float, haploid: bool, called, error: float, cross: str, single=None) -> np.ndarray:
    """Per site, log10 of the likelihood of the offspring counts with the offspring in the Mendelian ratio of
    the design (f1, bc: 1:1 of the two classes of a testcross, either allele; f2: 1:2:1; ril, dh, gametes:
    1:1 of the two homozygotes) over that with every offspring in the best single genotype class, a share
    `error` of the genotypes being wrong in both. Positive: the reads show segregation; negative: they show
    one class for all (a collapsed duplicate, parents homozygous for different alleles, a monomorphic site).
    single: the per-class log-likelihoods (3, m) of _class_fits, when at hand."""
    m = r.shape[0]
    if single is None:
        eye = np.eye(3)
        single = np.stack([_site_ll(r, a, rho, haploid, called, error, np.tile(eye[c], (m, 1))) for c in range(3)])
    best = np.full(m, -np.inf)
    for name in _DESIGN_RATIOS[cross]:
        best = np.maximum(best, _site_ll(r, a, rho, haploid, called, error, np.tile(_MODELS[name], (m, 1))))
    return (best - single.max(axis=0)) / _LN10


def _local_ratio_p(r, a, rho, haploid, called, error, pi, allele, cls, presence: bool, polar: bool):
    """p value per marker of its class shares against the median shares of the neighboring markers of its
    class (NEIGHBOR_MARKERS on each side). Shares are turned to the marker's counted allele first. Where the polarity of the
    markers is not known (polar False) a marker and its neighbor may count opposite alleles of the same
    haplotype pair, so shares are folded before pooling (the larger of the two exchangeable classes
    first) and the marker is tested against the pooled shares both ways round.
    Class 'u' (f1, no parent decides): the neighbors are a mix of the two parents' markers, and each
    parent has its own ratio where one of them is distorted. The marker is then compared with the half
    of its neighbors nearest to it in ratio (with two parents the nearer half is at least as pure in its
    own parent's markers as the neighborhood is). A parent that contributes less than half of the
    markers of a neighborhood and is distorted there can still lose markers; parental genotypes avoid it."""
    m = pi.shape[0]
    p = np.ones(m)
    if m == 0:
        return p
    turn = (allele == 0)[:, None]
    own = np.where(turn, pi[:, ::-1], pi)                       # other homozygote, heterozygote, counted homozygote
    swap = [1, 0, 2] if presence else [2, 1, 0]
    hi, lo_ = (1, 0) if presence else (2, 0)
    folded = own if polar else np.where((own[:, hi] < own[:, lo_])[:, None], own[:, swap], own)
    ll_own = _site_ll(r, a, rho, haploid, called, error, pi)
    for c in np.unique(cls):
        at = np.nonzero(cls == c)[0]
        if at.size < 3:
            continue
        width = min(2 * fc.NEIGHBOR_MARKERS + 1, 2 * (at.size // 2) + 1)
        if c == "u" and presence and not polar:
            half = width // 2
            win = np.lib.stride_tricks.sliding_window_view(np.pad(folded[at], ((half, half), (0, 0)), mode="reflect"),
                                                           width, axis=0)            # (markers, 3, width)
            near = np.argsort(np.abs(win[:, hi, :] - folded[at][:, hi, None]), axis=1)[:, :half + 1]
            pooled = np.median(np.take_along_axis(win, near[:, None, :], axis=2), axis=2)
        else:
            pooled = median_filter(folded[at], size=(width, 1), mode="reflect")
        pooled = pooled / np.maximum(pooled.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
        best = np.full(at.size, -np.inf)
        for cand in ((pooled,) if polar else (pooled, pooled[:, swap])):
            back = np.where(turn[at], cand[:, ::-1], cand)
            best = np.maximum(best, _site_ll(r[at], a[at], rho, haploid, _rows(called, at), error, back))
        df = np.maximum((pooled > fc.ERROR_PRIOR).sum(axis=1) - 1, 1)
        p[at] = chi2.sf(2.0 * np.maximum(ll_own[at] - best, 0.0), df)
    return p


def het_call_depth(rho: float, called: bool = False) -> int:
    """Smallest depth at which a heterozygote is called as such (heterozygous LOD_MIN more likely than either
    homozygote, read error ERROR_PRIOR, allele balance overdispersed by rho) with chance >= ABSENT_POWER.
    Genotype calls: 1. A depth that never reaches it (a balance spread too wide): HET_FIT_MAX_DEPTH + 1."""
    if called:
        return 1
    for d in range(2, fc.HET_FIT_MAX_DEPTH + 1):
        k = np.arange(d + 1, dtype=np.float64)
        l_rr, l_ra, l_aa = geno_loglik(d - k, k, rho)
        het = (l_ra - np.maximum(l_rr, l_aa)) / _LN10 >= fc.LOD_MIN
        if rho > 0:
            s = (1.0 / rho - 1.0) / 2.0
            pk = np.exp(gammaln(d + 1) - gammaln(k + 1) - gammaln(d - k + 1) + betaln(k + s, d - k + s) - betaln(s, s))
        else:
            pk = binom.pmf(k, d, 0.5)
        if pk[het].sum() >= fc.ABSENT_POWER:
            return d
    return fc.HET_FIT_MAX_DEPTH + 1


def het_runs(r, a, group, rho: float, called: bool) -> tuple[float, float, float, int]:
    """Do heterozygous genotypes run along lines? Residual heterozygosity of a recombinant inbred line is a
    property of the line along a chromosome: linked stretches, different places in different lines. An
    artifact (a collapsed duplicate, a paralog) is a property of a site: the same sites in many lines. So
    heterozygosity is evidence for inbred lines only where it runs along lines beyond what the sites
    explain.
    r, a: reads (sites, lines) of the sites in two homozygous classes, in position order; group: chromosome
    of each site. A genotype is heterozygous when that is LOD_MIN more likely than either homozygote, and
    counts only at a depth where a heterozygote shows so with chance >= ABSENT_POWER (het_call_depth), so
    that deep lines do not show heterozygotes (or artifacts) more often than shallow ones.
    Test: for every pair of neighboring sites, among the lines typed at both, the number of lines
    heterozygous at both given how many are heterozygous at each is hypergeometric when the sites are
    unrelated within lines (whatever each site's own rate, so recurrence across lines is never evidence);
    pairs where every or no typed line is heterozygous at one site carry no information. The observed sum
    is compared with its expectation by the Chernoff bound for sums of independent hypergeometric counts
    (Hoeffding 1963), exp(-mu) (e mu / x)**x, an upper bound on the p value. The line that is heterozygous at
    both sites of the most pairs is left out of the test: inbred lines each carry their own stretches, while one
    line alone (a sample mixed with another's reads, heterozygous wherever the two differ) is no evidence.
    Returns (lines heterozygous at both sites of a pair, summed; the expected sum; the p-value bound; the
    number of line x pair cells typed at both sites), all without that line."""
    n = r + a
    if called:
        het = (r > 0) & (a > 0)
        typed = n > 0
    else:
        l_rr, l_ra, l_aa = geno_loglik(r, a, rho)
        het = (l_ra - np.maximum(l_rr, l_aa)) / _LN10 >= fc.LOD_MIN
        typed = n >= het_call_depth(rho)
    group = np.asarray(group)
    if r.shape[0] < 2:
        return 0.0, 0.0, 1.0, 0
    both = typed[:-1] & typed[1:] & (group[1:] == group[:-1])[:, None]
    pairs = (het[:-1] & het[1:] & both).sum(axis=0)
    if pairs.any():
        both[:, int(pairs.argmax())] = False
    h1, h2 = het[:-1] & both, het[1:] & both
    tot, k1, k2 = both.sum(axis=1), h1.sum(axis=1), h2.sum(axis=1)
    use = (k1 > 0) & (k2 > 0) & (k1 < tot) & (k2 < tot)
    x = float((h1 & h2)[use].sum())
    mu = float((k1[use] * k2[use] / tot[use]).sum())
    n_typed = int(tot.sum())
    if x <= mu or mu == 0.0:
        return x, mu, 1.0, n_typed
    return x, mu, float(min(1.0, np.exp(-mu + x * (1.0 + np.log(mu / x))))), n_typed


def _ask_lines(x: float, mu: float, p: float, depth: int, n_typed: int, rho: float = 0.0) -> SystemExit:
    if n_typed:
        how = (f"heterozygous genotypes do not run along the lines beyond what single sites explain ({x:.0f} pairs "
               f"of neighboring sites heterozygous in the same line, {mu:.1f} expected from how often each site looks "
               f"heterozygous, p <= {p:.2g})")
    elif depth > fc.HET_FIT_MAX_DEPTH:
        how = (f"the two alleles of heterozygous sites are read in proportions so spread (overdispersion {rho:.2f}) "
               "that no depth shows a heterozygous genotype clearly; a sample mixed with another's reads, or allele-"
               "specific expression, can do this")
    else:
        how = f"no line has the depth to show a heterozygous genotype at two neighboring sites ({depth} reads each)"
    return SystemExit(
        "xocall family: cannot tell recombinant inbred lines from doubled haploids: the offspring fall into two "
        f"homozygous classes and {how}. It matters: an inbred line went through several meioses, a doubled haploid "
        "through one, so crossovers per meiosis differ about 2-fold between the two. Set it with --cross "
        "(ril or dh). Small sets of inbred lines (about 16 or fewer) usually need this: too few of them are still "
        "heterozygous to tell.")


def _lines_design(r, a, group, rho: float, called: bool, lead: str) -> tuple[str, str]:
    """'ril' with its reason when heterozygous genotypes run along lines (het_runs, p < 10**-LOD_MIN), else
    the request for --cross."""
    x, mu, p, n_typed = het_runs(r, a, group, rho, called)
    if p < 10.0 ** -fc.LOD_MIN:
        return "ril", (f"{lead}; heterozygous genotypes run along lines ({x:.0f} pairs of neighboring sites "
                       f"heterozygous in the same line against {mu:.1f} expected, p <= {p:.1g}): "
                       "recombinant inbred lines")
    raise _ask_lines(x, mu, p, het_call_depth(rho, called), n_typed, rho)


def depth_deficit(depth: np.ndarray) -> tuple[float, float]:
    """Share of the covered sites whose depth (summed over samples) is below 1 / EXCESS_DEPTH of the
    median, and the share that Poisson sampling at the median gives."""
    d = np.asarray(depth, dtype=np.float64)
    d = d[d > 0]
    if d.size == 0:
        return 0.0, 0.0
    med = float(np.median(d))
    cut = med / fc.EXCESS_DEPTH
    return float((d < cut).mean()), float(poisson.cdf(np.ceil(cut) - 1, med) / max(1 - poisson.pmf(0, med), 1e-12))


def infer_technology(obs_list: list[Obs], roles: dict[str, str]) -> tuple[str, str]:
    """'dna' or 'rna' for a file without a stated technology, and the one-line reason for the log. In DNA
    the depth of a site varies about as sampling allows; in expression data it spans orders of magnitude.
    The data are called 'rna' when the share of covered sites below a third of the median depth exceeds
    the share Poisson sampling gives by more than DEPTH_DEFICIT_SHARE. Genotypes without depths: 'dna'."""
    obs_list = [o for o in obs_list if o.pos.size]
    if not obs_list or all(o.gt_only for o in obs_list):
        return "dna", "no read depths in the input: treated as DNA"
    depth = []
    for o in obs_list:
        off, _, _ = _columns(o, roles)
        cols = off or list(range(len(o.samples)))
        depth.append(np.asarray((o.ad_ref[:, cols] + o.ad_alt[:, cols]).sum(axis=1)).ravel())
    seen, expected = depth_deficit(np.concatenate(depth))
    tech = "rna" if seen - expected > fc.DEPTH_DEFICIT_SHARE else "dna"
    return tech, (f"{seen:.1%} of covered sites have less than a third of the median depth "
                  f"(sampling alone gives {expected:.1%}): depth varies as in "
                  f"{'expression data' if tech == 'rna' else 'DNA'}")


def fit_het_dispersion(r, a) -> float:
    """Overdispersion rho of the allele balance of heterozygotes (beta-binomial with mean 0.5), by
    maximum likelihood on the observations that show both alleles (each with >= PRESENT_MIN_READS reads
    and >= PRESENT_MIN_FRACTION of the reads), with the likelihood truncated to that range. 0 = binomial,
    also returned when such observations are no more frequent than the read error (no heterozygotes).
    At most HET_DISPERSION_MAX."""
    r = np.asarray(r).ravel()
    a = np.asarray(a).ravel()
    n = r + a
    lo = np.maximum(fc.PRESENT_MIN_READS, np.ceil(fc.PRESENT_MIN_FRACTION * n))
    ok = (r >= lo) & (a >= lo) & (n <= fc.HET_FIT_MAX_DEPTH)
    # observations with both alleles that are no more frequent than read errors are not heterozygotes
    if ok.sum() <= fc.ERROR_PRIOR * (n >= 2 * lo).sum():
        return 0.0
    r, a = r[ok], a[ok]
    if r.size > _FIT_CELLS:
        pick = np.linspace(0, r.size - 1, _FIT_CELLS).astype(np.int64)
        r, a = r[pick], a[pick]
    n = (r + a).astype(np.int64)
    pair, w = np.unique(np.stack([n, a.astype(np.int64)]), axis=1, return_counts=True)
    n_u, k_u = pair
    sizes = np.unique(n_u)
    n_w = np.bincount(np.searchsorted(sizes, n_u), weights=w)
    # every allowed count at each depth, flattened, for the truncation constant
    lows = np.maximum(fc.PRESENT_MIN_READS, np.ceil(fc.PRESENT_MIN_FRACTION * sizes)).astype(np.int64)
    widths = sizes - 2 * lows + 1
    kk = np.concatenate([np.arange(lo_, s - lo_ + 1) for s, lo_ in zip(sizes, lows)])
    nn = np.repeat(sizes, widths)
    bounds = np.r_[0, np.cumsum(widths)][:-1]
    choose = gammaln(nn + 1) - gammaln(kk + 1) - gammaln(nn - kk + 1)

    def nll(log_s):
        s = np.exp(log_s)
        z = np.log(np.add.reduceat(np.exp(choose + betaln(kk + s, nn - kk + s) - betaln(s, s)), bounds))
        return -(w * (betaln(k_u + s, n_u - k_u + s) - betaln(s, s))).sum() + (n_w * z).sum()

    hi = np.log(1e4)
    lo_s = np.log((1.0 / fc.HET_DISPERSION_MAX - 1.0) / 2.0)
    res = minimize_scalar(nll, bounds=(lo_s, hi), method="bounded")
    if nll(hi) <= res.fun + 1e-9:
        return 0.0
    rho = 1.0 / (2.0 * np.exp(res.x) + 1.0)
    return float(rho) if rho >= 1e-3 else 0.0


def absent_depth(rho: float) -> int:
    """Smallest depth at which a heterozygote shows no read of one allele with chance <= 1 - ABSENT_POWER."""
    n = np.arange(1, 100_001, dtype=np.float64)
    if rho > 0:
        s = (1.0 / rho - 1.0) / 2.0
        p0 = np.exp(betaln(s, n + s) - betaln(s, s))
    else:
        p0 = 0.5 ** n
    hit = np.nonzero(p0 <= 1 - fc.ABSENT_POWER)[0]
    return int(n[hit[0]]) if hit.size else int(n[-1])


def _genotype(r, a, rho: float, called=False):
    """Most likely genotype of a parent per site: 0 RR, 1 RA, 2 AA; -1 without reads."""
    g = np.stack(geno_loglik(r, a, rho, called=called), axis=-1).argmax(axis=-1).astype(np.int8)
    g[(np.asarray(r) + np.asarray(a)) == 0] = -1
    return g


# ---------------------------------------------------------------------------------------------------
# inputs

def _dense(mat, what: str):
    if sparse.issparse(mat):
        if 8 * mat.shape[0] * mat.shape[1] > fc.DENSE_COUNTS_BYTES:
            raise SystemExit(f"xocall family: {mat.shape[1]} cells x {mat.shape[0]} sites on {what} need more "
                             "memory than the caller uses; give fewer sites (e.g. thin the marker list) or "
                             "split the cells into batches")
        return mat.toarray()
    return np.asarray(mat)


def _columns(obs: Obs, roles: dict):
    off = [i for i, s in enumerate(obs.samples) if roles.get(s) in OFFSPRING_ROLES]
    par = {}
    for which in ("parent1", "parent2"):
        hit = [i for i, s in enumerate(obs.samples) if roles.get(s) == which]
        if len(hit) > 1:
            raise SystemExit(f"xocall family: more than one sample has the role {which}")
        par[which] = hit[0] if hit else None
    return off, par["parent1"], par["parent2"]


def _excess_depth(n: np.ndarray) -> np.ndarray:
    """Sites where at least half of the samples are deeper than EXCESS_DEPTH x their own median depth
    (median over covered sites, at least 1 read)."""
    if n.size == 0:
        return np.zeros(n.shape[0], dtype=bool)
    med = np.ones(n.shape[1])
    for j in range(n.shape[1]):
        col = n[:, j]
        col = col[col > 0]
        if col.size:
            med[j] = max(1.0, float(np.median(col)))
    return (n > fc.EXCESS_DEPTH * med[None, :]).sum(axis=1) >= np.ceil(n.shape[1] / 2)


def _loci(pos: np.ndarray, read_len: int) -> np.ndarray:
    locus = np.zeros(pos.size, dtype=np.int64)
    cur, start = -1, None
    for i, p in enumerate(pos.tolist()):
        if start is None or p - start >= read_len:
            cur, start = cur + 1, p
        locus[i] = cur
    return locus


# ---------------------------------------------------------------------------------------------------
# cross type

def _nearest_design(pi) -> str | None:
    """Design whose expected shares of (parent-1 homozygous, heterozygous, parent-2 homozygous) are
    nearest to pi, if pi lies closer to it than halfway to any other design; else None."""
    centers = [("f2", (0.25, 0.5, 0.25)), ("bc", (0.5, 0.5, 0.0)), ("bc", (0.0, 0.5, 0.5)), ("ril", (0.5, 0.0, 0.5))]
    dist = [float(np.abs(np.asarray(c) - pi).sum()) for _, c in centers]
    i = int(np.argmin(dist))
    name, center = centers[i]
    reach = min(float(np.abs(np.asarray(center) - np.asarray(c)).sum()) for k, c in centers if k != name) / 2
    return name if dist[i] < reach else None


def _pooled_shares(ll: np.ndarray) -> np.ndarray:
    """Class shares over all cells (rows of ll: log-likelihood of three classes), by EM run to convergence over the
    distinct kinds of cells. A cell with one read says only which allele it drew, so at low depth the share of
    heterozygotes rests on the few cells with more reads and the fit moves slowly: stopped early it would still
    lie near its starting point."""
    ll = ll[np.isfinite(ll).any(axis=1) & (np.ptp(ll, axis=1) > 0)]
    if ll.shape[0] == 0:
        return np.full(3, np.nan)
    if ll.shape[0] > _POOL_CELLS:
        ll = ll[np.linspace(0, ll.shape[0] - 1, _POOL_CELLS).astype(np.int64)]
    kinds, count = np.unique(ll, axis=0, return_counts=True)
    lik = np.exp(kinds - kinds.max(axis=1, keepdims=True))
    weight = count / count.sum()
    pi = np.full(3, 1 / 3)
    for _ in range(_POOL_ROUNDS):
        w = lik * pi
        new = weight @ (w / w.sum(axis=1, keepdims=True))
        done = np.abs(new - pi).max() < _POOL_TOL
        pi = new
        if done:
            break
    return pi


def _hard_calls(r, a, rho: float, called) -> np.ndarray:
    """Genotype per cell (0 RR, 1 RA, 2 AA) where it is LOD_MIN more likely than either other one; else -1."""
    ll = np.stack(geno_loglik(r, a, rho, called=called), axis=-1)
    srt = np.sort(ll, axis=-1)
    g = ll.argmax(axis=-1).astype(np.int8)
    g[(srt[..., 2] - srt[..., 1]) / _LN10 < fc.LOD_MIN] = -1
    return g


_PERMS = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])


def _independence_lod(rows: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Per genotype vector of rows (R, cells) against g (cells), over the cells called at both: log10 of the
    likelihood of g with its classes independent of the row's (shares fitted) over that with g a relabeling of
    the row (complete linkage, the best of the relabelings), a share ERROR_PRIOR of the calls being wrong.
    Positive: independence is favored."""
    both = (rows >= 0) & (g >= 0)[None, :]
    mapped = _PERMS[:, np.maximum(rows, 0)]                                  # (6, R, cells)
    match = ((mapped == g[None, None, :]) & both[None]).sum(axis=2)
    miss = both.sum(axis=1)[None, :] - match
    linked = (match * np.log10(1.0 - fc.ERROR_PRIOR) + miss * np.log10(fc.ERROR_PRIOR / 2.0)).max(axis=0)
    cnt = np.stack([(both & (g == c)[None, :]).sum(axis=1) for c in range(3)], axis=1).astype(np.float64)
    tot = cnt.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        indep = np.where(cnt > 0, cnt * np.log10(cnt / np.maximum(tot, 1.0)), 0.0).sum(axis=1)
    return indep - linked


def f1_units_lod(r, a, rho: float, called, group, kind, fits) -> tuple[float, int]:
    """Evidence for an F1 family of two outbred parents against an F2, counted by independent units.
    In an F2 every site segregates 1:2:1, but the plants sampled may happen to lack a homozygous class over a
    linkage block, and then every site of the block looks 1:1: sites of one block are one observation. So the
    sites that segregate surely (kind 0: nearest to 1:1, kind 1: nearest to 1:2:1; -1: not used) are chained,
    chromosome by chromosome and kind by kind in position order, into linked blocks: a site opens a block of
    its own only when, against each of the latest NEIGHBOR_MARKERS sites of every block, its genotype calls
    favor independence over complete linkage at LOD_MIN (_independence_lod); else it joins the block whose
    sites favor linkage most. A block thus ends only where linkage is shown absent, and too few calls never
    make a new one. In an F1 the 1:1 sites of the two parents make separate blocks (their meioses are
    independent). Per block, the mean over its sites of log10 L(1:1) / L(1:2:1) (fixed class models with the
    prior genotype error); under F1 a share w of the blocks is 1:1, under F2 none:
    LOD = max over w of sum over blocks log10(w 10**block + 1 - w). Returns (LOD, number of blocks)."""
    llr = (np.maximum(fits["tc_alt"], fits["tc_ref"]) - fits["f2"]) / _LN10
    g = _hard_calls(r, a, rho, called)
    unit = np.full(kind.size, -1)
    n_units = 0
    keep = fc.NEIGHBOR_MARKERS
    for c in np.unique(group):
        for k in (0, 1):
            blocks, recent = [], []                      # block ids, their latest sites' calls
            for i in np.nonzero((group == c) & (kind == k))[0]:
                home = -1
                if blocks:
                    rows = np.concatenate(recent)
                    owner = np.concatenate([np.full(len(x), j) for j, x in enumerate(recent)])
                    lod = _independence_lod(rows, g[i])
                    best = np.full(len(blocks), np.inf)
                    np.minimum.at(best, owner, lod)
                    if best.min() < fc.LOD_MIN:
                        home = int(best.argmin())
                if home < 0:
                    blocks.append(n_units)
                    recent.append(np.zeros((0, g.shape[1]), dtype=g.dtype))
                    home = len(blocks) - 1
                    n_units += 1
                recent[home] = np.vstack([recent[home], g[i][None, :]])[-keep:]
                unit[i] = blocks[home]
    if n_units == 0:
        return 0.0, 0
    used = unit >= 0
    per = np.bincount(unit[used], weights=llr[used], minlength=n_units) / np.bincount(unit[used], minlength=n_units)
    w = np.linspace(0.0, 1.0, 201)[1:-1, None]
    tot = (np.logaddexp(np.log(w) + per[None, :] * _LN10, np.log1p(-w)) / _LN10).sum(axis=1)
    return float(max(0.0, tot.max(), per.sum())), int(n_units)


def _misread_odds(depth, rho: float) -> np.ndarray:
    """Per depth: heterozygotes that _genotype takes for homozygous, per heterozygote it recognizes, when the reads
    of the two alleles are drawn at the overdispersion rho."""
    depth = np.asarray(depth, dtype=np.int64)
    out = np.zeros(depth.shape)
    for d in np.unique(depth):
        k = np.arange(d + 1, dtype=np.float64)
        log_c = -np.log(d + 1.0) - betaln(d - k + 1.0, k + 1.0)
        if rho > 0:
            s = (1.0 / rho - 1.0) / 2.0
            prob = np.exp(log_c + betaln(k + s, d - k + s) - betaln(s, s))
        else:
            prob = np.exp(log_c - d * np.log(2.0))
        seen = float(prob[_genotype(d - k, k, rho) == 1].sum())
        out[depth == d] = (1.0 - min(seen, 1.0)) / seen if seen > 0 else np.inf
    return out


def _site_classes(ro, ao, rho: float, called):
    """Per site: the class fits (_model_fits); the pattern whose expected class shares are nearest to its fitted
    shares (0: 1:1, 1: 1:2:1, 2: two homozygous classes); and whether it surely segregates (a Mendelian pattern
    LOD_MIN more likely than one genotype in all offspring)."""
    fits = _model_fits(ro, ao, rho, False, called)
    centers = np.array([_MODELS["tc_alt"], _MODELS["tc_ref"], _MODELS["f2"], _MODELS["hh"]])
    best = np.array([0, 0, 1, 2])[np.abs(fits["pi"][:, None, :] - centers[None]).sum(axis=-1).argmin(axis=1)]
    single = np.max([fits[k] for k in _SINGLE], axis=0)
    sure = np.max([fits[k] for k in ("tc_alt", "tc_ref", "f2", "hh_free")], axis=0) - single >= fc.LOD_MIN * _LN10
    return fits, best, sure


def planted_classes(ro, ao, rho: float, called, seed: int = 0) -> np.ndarray:
    """What the site rule (_site_classes) makes of sites of a known class at the depths of this family. For each
    class (rows: 1:1, 1:2:1, two homozygous classes) _PLANT_SITES sites are planted: every offspring draws a
    genotype at the class shares and its reads at the depth it has at a real site drawn at random (read error
    ERROR_PRIOR, heterozygotes at the fitted allele balance; a genotype call is wrong at ERROR_PRIOR). Returns
    (3, 3): the share of the planted sites of each class called surely segregating as each class (columns)."""
    rng = np.random.default_rng(seed)
    depth = np.asarray(ro) + np.asarray(ao)
    out = np.zeros((3, 3))
    if depth.shape[0] == 0:
        return out
    n = depth[rng.integers(0, depth.shape[0], _PLANT_SITES)].astype(np.int64)
    s_bal = (1.0 / rho - 1.0) / 2.0 if rho > 0 else None
    for k, shares in enumerate((_MODELS["tc_alt"], _MODELS["f2"], _MODELS["hh"])):
        g = rng.choice(3, size=n.shape, p=shares)
        if called is True:
            wrong = rng.random(n.shape) < fc.ERROR_PRIOR
            g = np.where(wrong, (g + rng.integers(1, 3, n.shape)) % 3, g)
            alt = np.where(n > 0, g, 0)
            ref = np.where(n > 0, 2 - g, 0)
        else:
            het = rng.beta(s_bal, s_bal, n.shape) if s_bal else np.full(n.shape, 0.5)
            p_alt = np.where(g == 0, fc.ERROR_PRIOR, np.where(g == 2, 1.0 - fc.ERROR_PRIOR, het))
            alt = rng.binomial(n, p_alt)
            ref = n - alt
        _, best, sure = _site_classes(ref, alt, rho, called is True)
        out[k] = [((best == c) & sure).mean() for c in range(3)]
    return out


def _ask(why: str, candidates: list[str]) -> SystemExit:
    return SystemExit(f"xocall family: cannot tell the cross type from the data: {why}. "
                      f"Set it with --cross ({' or '.join(candidates)}) and run the command again; the steps already done "
                      "are reused.")


@njit(cache=True)
def _alike(u, pi, seen, deep, z, least):
    """Pairs of samples that are one individual as far as their genotypes go (copies). u (sites, samples, 3): likelihood
    of each sample's reads under each genotype over that under the family's shares pi (sites, 3). At a site where two
    samples hold the same genotype their reads are sum(pi u_a u_b) times as likely as at one where each drew its own;
    with the same genotype at a share z of the sites, 1 + z (sum - 1) times. The pair is given up as soon as z = 1/2
    (sibs) is `least` better supported than z = identity. seen: per sample its sites with reads, deep their number."""
    n = u.shape[1]
    out = []
    for a in range(n):
        for b in range(a + 1, n):
            p, q = (a, b) if deep[a] <= deep[b] else (b, a)
            same = more = full = 0.0
            for i in range(deep[p]):
                s = seen[p, i]
                x = 0.0
                for g in range(3):
                    x += pi[s, g] * u[s, p, g] * u[s, q, g]
                if x == 1.0:
                    continue
                half = math.log1p(0.5 * (x - 1.0))
                same += math.log1p(z * (x - 1.0)) - half
                if same < -least:
                    break
            if same >= least:
                out.append((a, b))
    return out


def copies(obs_list: list, roles: dict[str, str], haploid: bool) -> list[tuple[str, str]]:
    """Pairs of offspring that can be one individual sequenced twice, from the read counts alone, so before any phase is
    known: (the one with fewer reads, the other). Linkage counts an individual once, however often it was sequenced. At
    every site the genotype shares of the family are fitted, and a pair is listed when the same genotype at
    DUPLICATE_IDENTITY of the sites is LOD_MIN better supported than at half of them, what sibs share (_alike). That
    lists every copy, and sibs that share nearly all of a genome of few crossovers with it: phase_chrom compares the
    crossovers of a pair before it counts the two as one. None beyond DUPLICATE_SCAN_MAX_UNITS offspring."""
    names = [s for s in obs_list[0].samples if roles.get(s) in ("offspring", "gametes")] if obs_list else []
    n = len(names)
    if n < 2 or n > fc.DUPLICATE_SCAN_MAX_UNITS:
        return []
    parts = []
    for o in obs_list:
        if not o.pos.size:
            continue
        col = {x: i for i, x in enumerate(o.samples)}
        at = [col[x] for x in names if x in col]
        if len(at) < n:                                  # cells of a barcoded BAM can be absent from a chromosome
            return []
        call = o.called[:, at] if getattr(o, "called", None) is not None else np.full((o.pos.size, n), bool(o.gt_only))
        parts.append((_dense(o.ad_ref, o.chrom)[:, at], _dense(o.ad_alt, o.chrom)[:, at], call))
    if not parts:
        return []
    r, a, called = (np.concatenate(x) for x in zip(*parts))
    pick = np.random.default_rng(0).permutation(r.shape[0])[:_COPY_CELLS // n]     # neighbors come far apart (_alike)
    r, a, called = r[pick], a[pick], called[pick]
    rho = 0.0 if haploid or called.all() else fit_het_dispersion(r[~called], a[~called])
    ll = np.stack(geno_loglik(r, a, rho, haploid, called), axis=-1)
    lik = np.exp(ll - ll.max(axis=-1, keepdims=True))
    pi = np.full((r.shape[0], 3), 1.0 / 3.0)
    for _ in range(_EM_ROUNDS):
        w = lik * pi[:, None, :]
        pi = (w / w.sum(axis=-1, keepdims=True)).mean(axis=1)
    u = (1.0 - fc.ERROR_PRIOR) * lik / (lik * pi[:, None, :]).sum(axis=-1, keepdims=True) + fc.ERROR_PRIOR
    reads = r + a
    u[reads == 0] = 1.0
    deep = (reads > 0).sum(axis=0)
    seen = np.argsort(reads.T == 0, axis=1, kind="stable").astype(np.int64)
    least = fc.LOD_MIN * _LN10
    total = reads.sum(axis=0)
    pairs = _alike(u, pi, seen, deep.astype(np.int64), fc.DUPLICATE_IDENTITY, least)
    return [(names[i], names[j]) if total[i] < total[j] else (names[j], names[i]) for i, j in pairs]


def subset(m: Markers, names: list[str]) -> Markers:
    """The same markers with the evidence of these offspring only. reason, dropped and fit are shared with m."""
    at = [m.samples.index(x) for x in names]
    return replace(m, x=m.x[:, at], n=m.n[:, at], k=m.k[:, at], samples=list(names),
                   called=m.called[:, at] if isinstance(m.called, np.ndarray) else m.called)


def infer_cross(obs_list: list[Obs], roles: dict[str, str], technology: str | None = None) -> tuple[str, str]:
    """Cross type and the one-line reason for the log. Conservative: when the data do not separate two
    designs, exits and asks for --cross.

    gametes   a sample has the role 'gametes', or every offspring genotype is haploid
    both parents given: the offspring decide, at the sites where the parents are homozygous for different
              alleles: an inbred design, named from the shares of the three genotype classes over all
              offspring and those sites (f2 1:2:1, bc 1:1:0, ril or dh 1:0:1), if the shares lie closer to
              one design than halfway to the next. When a parent looks heterozygous at more than
              1 - DESIGN_SHARE of the sites where the parents differ (collapsed repeats make an inbred
              parent look so), only sites where each parent is homozygous at a depth of absent_depth or
              more count, or by the calls of a parent never called heterozygous; and only when misread
              heterozygotes (_misread_odds) are at most 1 - DESIGN_SHARE of them. No design fits and a
              parent is heterozygous at half or more of the sites -> f1
    otherwise from the class ratios among the offspring site by site: 1:2:1 -> f2; two homozygous
              classes -> ril or dh; 1:1 sites together with 1:2:1 sites -> f1; only 1:1 sites -> f1 or
              bc cannot be told apart. The shares are taken among the sites that surely segregate, each
              class corrected for how often sites of it planted at the family's own depths are recognized or
              mistaken for another (planted_classes); when the sites so counted do not stand for
              DESIGN_SHARE of the sites that may segregate, the exit names every design
    f1 against f2 is decided by independent linkage blocks, not sites (f1_units_lod, LOD_MIN); below that
    the exit asks for --cross f1 or f2.
    Two homozygous classes are named 'ril' only when heterozygous genotypes run along lines beyond what
    site-wise artifacts explain (het_runs, p < 10**-LOD_MIN); heterozygosity that recurs at the same sites
    is never evidence. 'dh' is never named from the absence of heterozygotes: the exit then asks for
    --cross ril or dh.
    technology: 'dna', 'rna' or None (decided from the depths, infer_technology); the excess-depth rule
    applies to DNA only.
    """
    obs_list = [o for o in obs_list if o.pos.size]
    samples = obs_list[0].samples if obs_list else []
    off, p1, p2 = _columns(obs_list[0], roles) if obs_list else ([], None, None)
    if any(roles.get(s) == "gametes" for s in samples):
        return "gametes", "samples have the role gametes"
    if not off:
        raise SystemExit("xocall family: no offspring among the samples with data; give samples the role "
                         "offspring (or gametes)")
    if all(int(o.ploidy[i]) == 1 for o in obs_list for i in off):
        return "gametes", "all offspring genotypes are haploid"
    total = sum(o.pos.size for o in obs_list)
    every = max(1, int(np.ceil(total / _INFER_SITES)))
    r = np.concatenate([_dense(o.ad_ref, o.chrom)[::every] for o in obs_list])
    a = np.concatenate([_dense(o.ad_alt, o.chrom)[::every] for o in obs_list])
    group = np.concatenate([np.full(o.pos[::every].size, i) for i, o in enumerate(obs_list)])
    called = any(o.pos.size for o in obs_list) and all(o.gt_only for o in obs_list if o.pos.size)
    # cells that hold a genotype call instead of reads (an assembly, a VCF without depths)
    gt = np.concatenate([np.asarray(o.called)[::every].astype(bool) if getattr(o, "called", None) is not None
                         else np.full((o.pos[::every].size, len(samples)), bool(o.gt_only)) for o in obs_list])
    dna = (technology or infer_technology(obs_list, roles)[0]) == "dna"
    if dna and not called:
        keep = ~_excess_depth((r + a)[:, off])
        r, a, group, gt = r[keep], a[keep], group[keep], gt[keep]
    ro, ao = r[:, off], a[:, off]
    rho = 0.0 if called else fit_het_dispersion(ro, ao)
    n_off = len(off)

    if p1 is not None and p2 is not None:
        g1, g2 = _genotype(r[:, p1], a[:, p1], rho, called), _genotype(r[:, p2], a[:, p2], rho, called)
        seen = (g1 >= 0) & (g2 >= 0) & ~((g1 == g2) & (g1 != 1))
        inbred = seen & (g1 != 1) & (g2 != 1)
        if seen.sum() >= 1 / fc.ERROR_PRIOR:
            share = inbred.sum() / seen.sum()
            sites, where = inbred, f"parents homozygous and different at {share:.0%} of sites"
            if share < fc.DESIGN_SHARE:
                # A parent that looks heterozygous need not be: sequence that is collapsed in the reference shows
                # two alleles in an inbred line too. The offspring are asked instead, at the sites where each parent
                # is homozygous with enough reads. A call says nothing of its reads, so calls count only for a parent
                # that is never called heterozygous (an assembly).
                deep = absent_depth(rho)
                n_par = [r[:, c] + a[:, c] for c in (p1, p2)]
                plain = [((g == 1) & seen & gt[:, c]).sum() <= fc.ERROR_PRIOR * (seen & gt[:, c]).sum()
                         for g, c in ((g1, p1), (g2, p2))]
                sure = [np.where(gt[:, c], plain[i], n_par[i] >= deep) for i, c in enumerate((p1, p2))]
                sites = inbred & sure[0] & sure[1]
                # Two outbred parents have such sites too: heterozygotes whose reads missed an allele, and the offspring
                # then look like an F2 or a backcross. Their number follows from the heterozygotes that were seen at
                # the same depths; a misread one shows either allele, the one the other parent lacks half the time.
                both = seen & sure[0] & sure[1]
                odds = [np.where(gt[both, c], 0.0, _misread_odds(np.where(gt[both, c], 0, n_par[i][both]), rho))
                        for i, c in enumerate((p1, p2))]
                h1, h2 = g1[both] == 1, g2[both] == 1
                misread = 0.5 * (odds[0][h1 & ~h2].sum() + odds[1][h2 & ~h1].sum() + (odds[0] * odds[1])[h1 & h2].sum())
                if misread > (1 - fc.DESIGN_SHARE) * sites.sum():
                    sites = np.zeros_like(sites)
                where = (f"a parent looks heterozygous at {1 - share:.0%} of the sites where the parents differ; "
                         f"at the {int(sites.sum()):,} well-covered sites where both are homozygous and different")
            if sites.sum() >= 1 / fc.ERROR_PRIOR:
                # classes oriented by the parents: parent-1 homozygous, heterozygous, parent-2 homozygous
                l_rr, l_ra, l_aa = geno_loglik(ro[sites], ao[sites], rho, called=called)
                flip = (g2[sites] == 0)[:, None]
                ll = np.stack([np.where(flip, l_aa, l_rr), l_ra, np.where(flip, l_rr, l_aa)], axis=-1)
                pi = _pooled_shares(ll.reshape(-1, 3))
                text = "{:.0%}:{:.0%}:{:.0%}".format(*np.nan_to_num(pi))
                design = _nearest_design(pi) if np.isfinite(pi).all() else None
                if design == "ril":
                    lines = _model_fits(ro[sites], ao[sites], rho, False, called)
                    two = np.abs(lines["pi"][:, None, :] - np.array(
                        [_MODELS["tc_alt"], _MODELS["tc_ref"], _MODELS["f2"], _MODELS["hh"]])[None]).sum(-1).argmin(1) == 3
                    return _lines_design(ro[sites][two], ao[sites][two], group[sites][two], rho, called,
                                         f"{where}; offspring classes parent 1 : heterozygous : parent 2 = {text}")
                if design is not None:
                    return design, f"{where}; offspring classes parent 1 : heterozygous : parent 2 = {text}"
                if share >= fc.DESIGN_SHARE:
                    raise _ask(f"the parents look inbred, but the offspring genotype classes (parent 1 : "
                               f"heterozygous : parent 2 = {text}) fit no design clearly", ["f2", "bc", "ril", "dh"])
            if share <= 0.5:
                return "f1", (f"a parent is heterozygous at {1 - share:.0%} of the sites where the parents "
                              "differ: two outbred parents")
            raise _ask(f"the parents are homozygous for different alleles at {share:.0%} of the sites where "
                       "they differ, too many for outbred and too few for inbred parents, and the offspring do not "
                       "settle it", list(CROSSES[:5]))

    names = ["tc", "f2", "hh"]
    fits, best, sure = _site_classes(ro, ao, rho, called)
    n_sure = int(sure.sum())
    # What the family could show: sites of each class planted at its own depths. A class of which fewer than
    # 1 / ERROR_PRIOR sure sites were expected, had it made up DESIGN_SHARE of the sites, is hidden: its sites cannot
    # be counted. The other classes are counted among the sure sites, each weighted by how often its sites are
    # recognized, and for what each is mistaken for. A design is named or hinted only when the sites so counted stand
    # for DESIGN_SHARE of the sites at which the family may segregate (not one homozygous genotype in every offspring,
    # and not surely a heterozygous one, at LOD_MIN): then no hidden class can make up the genome. Otherwise the sure sites are an unrepresentative remainder (collapsed
    # repeats look like 1:1 sites), and the exit names every design.
    planted = planted_classes(ro, ao, rho, called)
    hidden = ro.shape[0] * fc.DESIGN_SHARE * np.diag(planted) < 1 / fc.ERROR_PRIOR
    counts = np.array([((best == i) & sure).sum() for i in range(3)], dtype=np.float64)
    weight = np.zeros(3)
    if not hidden.all():                                     # the numbers of sites that give these counts
        weight[~hidden] = nnls(planted[~hidden].T, counts)[0]
    mendel = np.max([fits[k] for k in ("tc_alt", "tc_ref", "f2", "hh_free")], axis=0)
    all_het = fits["RA"] - mendel >= fc.LOD_MIN * _LN10
    n_poly = int(((fits["free"] - np.maximum(fits["RR"], fits["AA"]) >= fc.LOD_MIN * _LN10) & ~all_het).sum())
    if n_poly < 1 / fc.ERROR_PRIOR or weight.sum() < fc.DESIGN_SHARE * n_poly:
        if n_poly < 1 / fc.ERROR_PRIOR:
            raise _ask(f"only {n_sure} sites clearly segregate among the {n_off} offspring", list(CROSSES[:5]))
        stands = f"{weight.sum() / n_poly:.0%}"
        if hidden.any():
            words = ("1:1", "1:2:1", "in two homozygous classes")
            what = " or ".join(words[i] for i in range(3) if hidden[i])
            raise _ask(f"with {n_off} offspring at about {float((ro + ao).mean()):.1g} reads per site, a site that "
                       f"segregates {what} would hardly ever be recognized, and the {n_sure:,} sites that clearly "
                       f"segregate stand for only {stands} of the {n_poly:,} sites at which the offspring differ",
                       list(CROSSES[:5]))
        raise _ask(f"the offspring differ at {n_poly:,} of the sites looked at, but only {n_sure:,} of them clearly "
                   f"segregate in a Mendelian ratio, which stands for {stands} of them even when each class is "
                   f"counted by how often it is recognized at these depths", list(CROSSES[:5]))
    if n_sure < 1 / fc.ERROR_PRIOR:
        raise _ask(f"only {n_sure} sites clearly segregate among the {n_off} offspring", list(CROSSES[:5]))
    if not weight.sum():
        raise _ask(f"the {n_sure:,} sites that clearly segregate fit no class", list(CROSSES[:5]))
    share = {k: float(weight[i] / weight.sum()) for i, k in enumerate(names)}
    text = f"1:1 at {share['tc']:.0%}, 1:2:1 at {share['f2']:.0%}, two homozygous classes at {share['hh']:.0%}"
    if share["hh"] >= fc.DESIGN_SHARE:
        hh = (best == names.index("hh")) & sure
        return _lines_design(ro[hh], ao[hh], group[hh], rho, called,
                             f"offspring in two homozygous classes at {share['hh']:.0%} of sites")
    if share["f2"] >= fc.DESIGN_SHARE:
        return "f2", f"offspring segregate 1:2:1 at {share['f2']:.0%} of sites"
    if share["tc"] + share["f2"] >= fc.DESIGN_SHARE:
        kind = np.where(best == names.index("tc"), 0, np.where(best == names.index("f2"), 1, -1))
        kind[~sure] = -1
        lod, n_units = f1_units_lod(ro, ao, rho, called, group, kind, fits)
        if lod < fc.LOD_MIN:
            raise _ask(f"the offspring segregate {text}, but counted by independent linkage blocks ({n_units}) the "
                       f"1:1 sites favor two heterozygous parents over an F2 by LOD {lod:.1f} only, below "
                       f"{fc.LOD_MIN:g}", ["f1", "f2"])
        if share["f2"] > fc.ERROR_PRIOR:
            return "f1", (f"offspring segregate {text}: two heterozygous parents (1:1 blocks against an F2: LOD "
                          f"{lod:.1f} over {n_units} linkage blocks)")
        tc = (best == names.index("tc")) & sure
        for col in (p1, p2):
            if col is None:
                continue
            g = _genotype(r[tc, col], a[tc, col], rho, called)
            if g.size and min((g == 1).mean(), ((g == 0) | (g == 2)).mean()) >= 1 - fc.DESIGN_SHARE:
                return "f1", (f"offspring segregate 1:1; the given parent is heterozygous at {(g == 1).mean():.0%} "
                              "of these sites, so the other parent segregates too")
        raise _ask("the offspring segregate 1:1 at nearly all sites, which fits a backcross and an F1 family "
                   "in which only one parent is heterozygous", ["bc", "f1"])
    raise _ask(f"the offspring segregate {text}", list(CROSSES[:5]))


# ---------------------------------------------------------------------------------------------------
# classification

def _presence_evidence(k, n, rho: float, depth_absent: int, called=False) -> np.ndarray:
    """Signed evidence that a sample carries an allele seen in k of n reads: probability of carrying it
    minus that of not carrying it (equal priors), set to +1 / -1 where presence or absence is plain."""
    k = k.astype(np.float64)
    nf = n.astype(np.float64)
    l_hom, l_het, _ = geno_loglik(nf - k, k, rho, called=called)
    x = np.tanh((l_het - l_hom) / 2.0)
    x[n == 0] = 0.0
    x = np.clip(x, -1 + 1e-6, 1 - 1e-6)
    reads = ~np.broadcast_to(np.asarray(called, dtype=bool), x.shape)
    x[reads & (k >= fc.PRESENT_MIN_READS) & (k >= fc.PRESENT_MIN_FRACTION * nf)] = 1.0
    x[reads & (k == 0) & (n >= depth_absent)] = -1.0
    return x.astype(np.float32)


def _class_evidence(k, n, rho: float, cross: str, haploid: bool, called) -> np.ndarray:
    """Signed evidence in the designs whose offspring are homozygous for either parental allele (and, in
    an F2, heterozygous): P(homozygous for the counted allele) - P(homozygous for the other) given the
    reads, with the class ratio of the design as prior. One read of a gamete or an inbred line is then
    nearly decisive, one read of an F2 plant is worth half as much."""
    l_other, l_het, l_counted = geno_loglik((n - k).astype(np.float64), k.astype(np.float64), rho, haploid, called)
    w_het = 0.5 if cross == "f2" else 0.0
    w_hom = (1.0 - w_het) / 2.0
    top = np.maximum(np.maximum(l_other, l_counted), l_het) if w_het else np.maximum(l_other, l_counted)
    a, b = w_hom * np.exp(l_other - top), w_hom * np.exp(l_counted - top)
    h = w_het * np.exp(l_het - top) if w_het else 0.0
    return np.clip((b - a) / (a + b + h), -1 + 1e-6, 1 - 1e-6).astype(np.float32)


def evidence(k, n, rho: float, cross: str, haploid: bool, called) -> np.ndarray:
    """Signed evidence x of the markers (see Markers) at the overdispersion rho of heterozygotes."""
    if cross in PRESENCE_CROSSES:
        return _presence_evidence(k, n, rho, absent_depth(rho), called)
    return _class_evidence(k, n, rho, cross, haploid, called)


def classify(obs: Obs, roles: dict[str, str], cross: str, read_len: int, technology: str | None = None,
             genotype_error: float | None = None) -> Markers:
    """Markers of one chromosome for the given cross.

    A site is judged by which genotype classes its offspring show beyond genotype error (_class_fits),
    never by a fixed Mendelian ratio, so regions of segregation distortion keep their markers.
    technology: 'dna', 'rna' or None (decided from this chromosome's depths; better decided once for
    the whole file with infer_technology and passed in). Recorded in Markers.fit['technology'].
    genotype_error: share of wrong offspring genotypes to allow for; None = ERROR_PRIOR. The rate can be
    measured only once haplotypes are known: phase_chrom fits it (fit['phase_error']), and a second
    classify may be given that value.
    Sites are dropped, with the count per reason in Markers.dropped:
      excess_depth         DNA only: deeper than EXCESS_DEPTH x the sample's median in at least half of the
                           offspring
      not_segregating      one homozygous class explains the offspring: the classes the design gives do not fit
                           better at p < 10**-LOD_MIN, any other cells being as few as the genotype
                           error explains; or (inbred designs) the parents carry the same allele. Where
                           both parents are given and say that the site segregates, low depth per
                           offspring must not empty the marker set: in f1 (one parent heterozygous, the
                           other homozygous) such a marker is dropped only when its own reads also fit one
                           class for all LOD_MIN better than the 1:1 ratio (that parent's haplotypes are
                           fixed in the sample there); in the inbred designs the offspring part is skipped
                           (a single plant with its parents is a valid family) and a fixed region keeps
                           its markers
      all_heterozygous     "everyone heterozygous" explains the offspring in the same sense (paralogs,
                           collapsed duplicates, parents homozygous for different alleles; in designs
                           without heterozygotes, when it fits better than two homozygous classes), and the
                           marker's own reads fit it LOD_MIN better than the design's Mendelian ratio
                           (ratio_lod), so they could have shown otherwise. At about one read per offspring
                           they cannot, and the marker goes on to phasing, where it must show segregation
                           with the decoded states (phase_chrom)
      intercross           f1: both parents heterozygous, or all three classes among the offspring
      impossible_classes   classes shown beyond doubt that the design cannot give (f1, bc: both homozygotes;
                           dh, gametes: heterozygotes)
      parent_heterozygous  inbred designs: a parent is heterozygous
      parent_missing       inbred designs with parents: no parental read at the site
      local_ratio          class shares differ from the median shares of the NEIGHBOR_MARKERS nearest markers
                           of the class on each side at p < LOCAL_RATIO_P (an artifact stands out from its
                           neighbors, a distorted region does not)
    Classes: f1 -> 'p1' / 'p2' from the parental genotypes (one sequenced parent names both: where it is
    homozygous at a depth that would show a second allele, the marker belongs to the other parent), 'u'
    where no parent decides. Other crosses -> 'ab'.
    """
    if cross not in CROSSES:
        raise SystemExit(f"xocall family: unknown cross '{cross}'; use one of {', '.join(CROSSES)}")
    off, p1, p2 = _columns(obs, roles)
    if not off:
        raise SystemExit(f"xocall family: no offspring among the samples of chromosome {obs.chrom}; give "
                         "samples the role offspring (or gametes)")
    names = [obs.samples[i] for i in off]
    r_all, a_all = _dense(obs.ad_ref, obs.chrom), _dense(obs.ad_alt, obs.chrom)
    r, a = r_all[:, off].astype(np.int32), a_all[:, off].astype(np.int32)
    m, n_off = r.shape
    haploid = cross == "gametes" or bool(np.all(np.asarray(obs.ploidy)[off] == 1))
    why = np.full(m, "", dtype=object)

    def drop(mask, reason):
        why[mask & (why == "")] = reason

    gt_only = bool(obs.gt_only)
    called = obs.called[:, off] if getattr(obs, "called", None) is not None else gt_only

    def parent_called(col):
        return obs.called[:, col] if getattr(obs, "called", None) is not None else gt_only

    if technology:
        tech, tech_reason = technology, "given"
    else:
        tech, tech_reason = infer_technology([obs], roles)
        logging.getLogger(xlog.NAME).info(f"{obs.chrom}: technology {tech} inferred ({tech_reason}); "
                                          "give it to override")
    if tech not in ("dna", "rna"):
        raise SystemExit(f"xocall family: unknown technology '{tech}'; use dna or rna")
    if tech == "dna" and not gt_only:
        drop(_excess_depth(r + a), "excess_depth")
    rho = 0.0 if (haploid or gt_only) else fit_het_dispersion(r[why == ""], a[why == ""])
    fits = _class_fits(r, a, rho, haploid, called,
                       fc.ERROR_PRIOR if genotype_error is None else min(max(float(genotype_error), 1e-6),
                                                                         fc.GENOTYPE_ERROR_MAX))
    present = fits["present"]
    pattern = present[:, 0] * 1 + present[:, 1] * 2 + present[:, 2] * 4          # RR 1, RA 2, AA 4
    g1 = _genotype(r_all[:, p1], a_all[:, p1], rho, parent_called(p1)) if p1 is not None \
        else np.full(m, -1, dtype=np.int8)
    g2 = _genotype(r_all[:, p2], a_all[:, p2], rho, parent_called(p2)) if p2 is not None \
        else np.full(m, -1, dtype=np.int8)
    have_parent = p1 is not None or p2 is not None
    both_parents = p1 is not None and p2 is not None
    cls = np.full(m, "ab", dtype=object)
    allele = np.ones(m, dtype=np.int8)
    info = {}
    alt_segregates = fits["ll_without"][2] >= fits["ll_without"][0]      # classes RR and RA fit better than RA and AA
    # Does the site segregate? The classes the design gives, against one class only (p < 10**-LOD_MIN).
    # Where the design has no heterozygotes, "everyone heterozygous" is an artifact, not a nested case:
    # it is taken when it simply fits better than two homozygous classes.
    single = fits["ll_single"]
    if cross in PRESENCE_CROSSES:
        seg, df = np.maximum(fits["ll_without"][0], fits["ll_without"][2]), 1
    elif cross == "f2":
        seg, df = fits["ll"], 2
    else:
        seg, df = fits["ll_without"][1], 1
    level = 10.0 ** -fc.LOD_MIN
    hom_only = chi2.sf(2.0 * np.maximum(seg - np.maximum(single[0], single[2]), 0.0), df) >= level
    if cross in PRESENCE_CROSSES or cross == "f2":
        het_only = chi2.sf(2.0 * np.maximum(seg - single[1], 0.0), df) >= level
    else:
        het_only = single[1] > seg
    lone_het = het_only & (fits["top"] == 1)
    lone_hom = hom_only & (fits["top"] != 1)
    # Non-segregation is a property the marker shows by itself, never by comparison with its neighbors:
    # its offspring fit one class for all LOD_MIN better than the design's Mendelian ratio (the reads could
    # have shown the other class), and no other class is shown either (lone_het, lone_hom), which keeps
    # markers of distorted regions whose minority class is seen. Short of that the marker goes on, and
    # phasing asks it to show segregation with the decoded states.
    no_seg = ratio_lod(r, a, rho, haploid, called, fits["error"], cross, single) <= -fc.LOD_MIN
    by_parents = np.zeros(m, dtype=bool)
    vouched = np.zeros(m, dtype=bool)
    depth_abs = absent_depth(rho)

    if cross == "f1":
        allele = alt_segregates.astype(np.int8)                 # classes RA and AA: the segregating allele is REF
        # one parent heterozygous, the other homozygous: the parents name the allele that segregates
        # (the one the homozygous parent lacks) and say that it does; the offspring need not show it
        # again one marker at a time, which at low depth per offspring they cannot
        by_parents = ((g1 == 1) & ((g2 == 0) | (g2 == 2))) | ((g2 == 1) & ((g1 == 0) | (g1 == 2)))
        vouched = by_parents
        allele = np.where(by_parents, (np.where(g1 == 1, g2, g1) == 0), allele).astype(np.int8)
        hom = np.where(allele == 1, 0, 2)                       # genotype of the homozygous parent
        cls[:] = "u"
        for me, other, tag in ((g1, g2, "p1"), (g2, g1, "p2")):
            cls[(me == 1) & ((other == hom) | (other == -1))] = tag
        # one parent decides alone only when it is clearly homozygous: the marker is the other parent's
        for col, me, other, tag in ((p1, g1, g2, "p2"), (p2, g2, g1, "p1")):
            if col is None:
                continue
            clear = ((r_all[:, col] + a_all[:, col] >= depth_abs) | parent_called(col)) & \
                (np.minimum(r_all[:, col], a_all[:, col]) == 0)
            cls[(me == hom) & clear & (other == -1)] = tag
        drop(lone_hom & ~by_parents, "not_segregating")
        drop(((pattern == 7) | ((g1 == 1) & (g2 == 1))) & ~lone_het, "intercross")
        drop(pattern == 5, "impossible_classes")
    else:
        # classes shown beyond doubt that the design cannot give
        if cross == "bc":
            impossible = present[:, 0] & present[:, 2]
        elif cross in ("dh", "gametes"):
            impossible = present[:, 1]
        else:
            impossible = np.zeros(m, dtype=bool)
        if have_parent:
            drop((g1 == 1) | (g2 == 1), "parent_heterozygous")
            drop((g1 >= 0) & (g1 == g2), "not_segregating")
            drop((g1 == -1) & (g2 == -1), "parent_missing")
            second = np.where(g2 >= 0, g2 == 2, g1 == 0).astype(np.int8)     # the allele of parent 2 is ALT
            if cross == "bc":
                ok = why == ""
                # the recurrent parent is the one whose homozygous class the offspring show: summed over the
                # chromosome, the fit without parent 2's class against the fit without parent 1's
                rec1 = np.where(second == 1, fits["ll_without"][2], fits["ll_without"][0])
                rec2 = np.where(second == 1, fits["ll_without"][0], fits["ll_without"][2])
                recurrent = 1 if rec1[ok].sum() >= rec2[ok].sum() else 2
                info["recurrent"] = f"parent{recurrent}"
                allele = second if recurrent == 1 else (1 - second).astype(np.int8)
            else:
                allele = second
        elif cross == "bc":
            allele = alt_segregates.astype(np.int8)
        if both_parents:
            # the parents say that the site segregates; the offspring only veto a class the design cannot give,
            # or show by their reads that the site does not segregate (no_seg, below)
            if cross == "bc":
                impossible = np.where(allele == 1, present[:, 2], present[:, 0])
            vouched = (g1 >= 0) & (g2 >= 0) & (g1 != 1) & (g2 != 1) & (g1 != g2)
        else:
            drop(lone_hom, "not_segregating")
        drop(impossible, "impossible_classes")

    polar = cross == "bc" or (cross != "f1" and have_parent)
    # "everyone heterozygous" (paralogs, collapsed duplicates, parents homozygous for different alleles)
    drop(lone_het & ~by_parents & no_seg, "all_heterozygous")
    # the parents say that the marker segregates, but the offspring show one class: that parent's haplotypes
    # are fixed in the sample here (or the parents' genotypes are wrong)
    drop(by_parents & (lone_het | lone_hom) & no_seg, "not_segregating")
    ok = np.nonzero(why == "")[0]
    p_local = _local_ratio_p(r[ok], a[ok], rho, haploid, _rows(called, ok), fits["error"],
                             fits["pi"][ok], allele[ok], cls[ok], cross in PRESENCE_CROSSES, polar)
    why[ok[p_local < fc.LOCAL_RATIO_P]] = "local_ratio"
    if cross == "f1":
        drop(lone_het & (g1 == 1) & (g2 == 1), "intercross")

    keep = why == ""
    kr, ka = r[keep], a[keep]
    al = allele[keep]
    kept_called = _rows(called, keep)
    k = np.where(al[:, None] == 1, ka, kr).astype(np.int32)
    n = (kr + ka).astype(np.int32)
    if cross in PRESENCE_CROSSES:
        rho = fit_het_dispersion(n - k, k) if keep.any() and not gt_only else rho
        depth_abs = absent_depth(rho)
    x = evidence(k, n, rho, cross, haploid, kept_called)
    reasons, counts = np.unique(why[~keep], return_counts=True)
    info.update({"het_dispersion": float(rho), "absent_depth": int(depth_abs), "error": fc.ERROR_PRIOR,
                 "genotype_error": float(fits["error"]), "technology": tech, "technology_reason": tech_reason,
                 "gt_only": gt_only, "phase_known": polar})
    return Markers(chrom=obs.chrom, pos=obs.pos[keep].astype(np.int64), cls=cls[keep], x=x, n=n, k=k,
                   locus=_loci(obs.pos[keep], int(read_len)), dropped={str(k_): int(c) for k_, c in zip(reasons, counts)},
                   samples=names, allele=al, src=np.nonzero(keep)[0], reason=np.full(int(keep.sum()), "", dtype=object),
                   drop_pos=obs.pos[~keep].astype(np.int64), drop_reason=why[~keep], fit=info,
                   called=kept_called if isinstance(kept_called, np.ndarray) else None, vouched=vouched[keep],
                   kind=(4 * (g1 >= 0) + 2 * (g2 >= 0) + (allele if have_parent else 0)).astype(np.int8)[keep])
