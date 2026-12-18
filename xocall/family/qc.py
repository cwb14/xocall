"""Quality flags of the family calls, the duplicate-sample check, and segregation ratios along the genome.

Only crossovers the exposure vouches for (filter PASS from the caller: not low_support, near_end or
ambiguous_parent) are tested, counted in a background rate or counted per offspring.

shared_breakpoint  too much genetic length in one place for recombination, hotspots included. Crossovers of
                   one chromosome and track are grouped into clusters whose intervals share a common core;
                   k switching meioses among the n the exposure observes there are compared with the most the
                   place could carry, n x (background rate x interval width + HOTSPOT_MAX_CM / 100). The
                   background is the larger of the chromosome's mean rate and the rate of the cluster's own
                   flanks, taken at its upper confidence limit (see shared_sites). One-sided exact Poisson,
                   Bonferroni over the clusters tested at SHARED_BREAK_P. Switches at a phase joint are also
                   weighed against the joint's own support (joint_test). Flagged cores leave the exposure of
                   their track. Every tested cluster is a row of shared_sites().
mixed_sample       reads of a second genome. (1) Every design: the offspring's long homozygous blocks show the
                   allele it should lack more often than genotype error allows. Evidence is counted in loci (each
                   locus by the share of its reads that are wrong), because a wrong genotype puts all reads of its
                   locus on the wrong allele; loci of decoded short tracts are explained and left out: one-sided
                   tail against the larger of the fitted genotype error and the other offspring's share, with
                   the spread of the other offspring, and an excess that a second genome in MIXED_MIN_SHARE of the
                   reads would give (mixed). (2) Recombinant inbred lines, where a sib's
                   reads make the line look heterozygous wherever the two differ: reads inside the line's own
                   heterozygous blocks off 1/2 (het_balance), or more heterozygous segments than selfing leaves
                   (het_segments). The unit there is the segment: incomplete inbreeding leaves a few, which can be
                   long, a mixture of two sibs has many on every chromosome. The signals of a line are combined
                   by Bonferroni, and the lines by Bonferroni at MIXED_P. (3) An F2, where the reads of several
                   plants look heterozygous everywhere, as in an almost empty library that holds reads of its
                   neighbors: heterozygous over more of the map than the one selfing leaves (het_all).
not_inbred         a recombinant inbred line that is heterozygous over more of the genetic map than selfing leaves
                   (het_length, one of the signals above), or in more segments but fewer than a mixture of two
                   sibs would show: an F1, an outcross, or a line selfed for fewer generations than its family.
too_little_data    an offspring in which a crossover is less than DETECT_MIN times as likely to be seen as in its
                   well-covered sibs (detectable): its zero says nothing about recombination. It is in no other
                   test of its crossovers, and not judged as a duplicate.
outlier_count      an offspring with more or fewer crossovers than the family's rate allows at its own exposure (the
                   genome it was seen over times the chance that a crossover there is seen): two-sided, with the
                   spread of the other offspring (outliers), Bonferroni over the offspring tested at OUTLIER_P
close_pair         a crossover less than CLOSE_PAIR_BP from another one of the same offspring and track, in a family
                   that has more such pairs than its own rate explains (close_pairs); tested on the crossovers that
                   passed everything else
The spread of the other offspring is estimated without the exact values of the highest SPREAD_TRIM of them
(_cv_weights, _spread), and an offspring found to be an artifact leaves the rate and the spread of the rest
(_family_tail), so that several artifacts in one family do not hide each other.
A sample named by the user (keep) is counted whatever its flags say; the flags stay, with the word 'kept'.
Sample-level flags apply to every crossover of that sample. Flagged crossovers stay in the table and
are left out of every rate; flagged samples are left out of the exposure.
"""
import functools
import math

import numpy as np
import pandas as pd
from scipy import linalg, special, stats

from . import _constants as fc

SAMPLE_FLAGS = ("too_little_data", "mixed_sample", "not_inbred", "outlier_count")
FLAG_ORDER = ("shared_breakpoint", "ambiguous_parent") + SAMPLE_FLAGS + ("low_support", "near_end", "close_pair")
# one filter value per crossover: the first that applies in this order
SEGREGATION_COLUMNS = ["chrom", "start", "end", "track", "n_a", "n_b", "share_a", "p", "n_het"]
SITE_COLUMNS = ["chrom", "start", "end", "track", "k", "n", "share", "expected_max", "p", "flagged", "joint_support"]
_GRID = 1000                 # places per chromosome at which inheritance is compared between samples: blocks span
                             # many of them, and the comparison stays one small matrix product
_MIN_SHARED = math.ceil(1.0 / (1.0 - fc.DUPLICATE_IDENTITY))   # places two samples must share before one
                             # disagreement can be told from the identity bound
_SPREAD_DRAWS = 40           # quantiles of the spread's sampling distribution a tail is averaged over: p near 0.001
                             # comes out 4% lower than with 1,000 of them (median)
_CV = np.linspace(0.0, 2.0, 41)   # coefficients of variation of the rates between offspring that are weighed; 2 is
                             # far above any family whose members are alike enough to be compared
_GENERATIONS_MAX = 30        # selfings after which no heterozygous segment is left in any family
_MIXTURE_P = 0.05            # so few segments being this rare rules out a mixture of two sibs (conventional)
_LENGTH_STEPS = 300          # places of the map at which a line is heterozygous or not: 0.3% of the map
_PLACES = 200                # places per chromosome at which the chance to see a crossover is worked out: steps of 0.5%
_BISECT = 50                 # halvings of the flank width: from a chromosome's length to well below one bp


def _weight_at(ex, chrom: str, x: np.ndarray) -> np.ndarray:
    """Exposure weight (observing meioses) at positions x."""
    b, e, w = ex.segments(chrom)
    if w.size == 0:
        return np.zeros(np.size(x))
    i = np.clip(np.searchsorted(b, x, side="right") - 1, 0, w.size - 1)
    return np.where((x >= b[i]) & (x < e[i]), w[i], 0.0)


def _total(ex, chrom: str) -> float:
    b, e, w = ex.segments(chrom)
    return float((w * (e - b)).sum())


def _cumulative(ex, chrom: str):
    """X(x): exposure (meioses x bp) left of x, vectorized."""
    b, e, w = ex.segments(chrom)
    b, ln, w = b.astype(np.float64), (e - b).astype(np.float64), w.astype(np.float64)
    cum = np.r_[0.0, np.cumsum(w * ln)]

    def X(x):
        x = np.asarray(x, dtype=np.float64)
        if b.size == 0:
            return np.zeros(x.shape)
        i = np.searchsorted(b, x, side="right") - 1
        j = np.clip(i, 0, b.size - 1)
        return np.where(i >= 0, cum[j] + w[j] * np.clip(x - b[j], 0.0, ln[j]), 0.0)
    return X


def _smeared(s: np.ndarray, e: np.ndarray):
    """F(x): crossovers left of x, each spread evenly over its interval [s, e) (where in it the switch lies is
    unknown), vectorized. F(b) - F(a) counts the crossovers in [a, b)."""
    w = np.maximum(e - s, 1).astype(np.float64)
    os_, oe = np.argsort(s, kind="stable"), np.argsort(e, kind="stable")
    ss, ee = s[os_].astype(np.float64), e[oe].astype(np.float64)
    a1, b1 = np.r_[0.0, np.cumsum(1.0 / w[os_])], np.r_[0.0, np.cumsum(ss / w[os_])]
    c1, d1 = np.r_[0.0, np.cumsum(1.0 / w[oe])], np.r_[0.0, np.cumsum(ee / w[oe])]

    def F(x):
        x = np.asarray(x, dtype=np.float64)
        i, j = np.searchsorted(ss, x, side="left"), np.searchsorted(ee, x, side="left")
        return x * a1[i] - b1[i] - x * c1[j] + d1[j]
    return F


def _flanks(cs, ce, mem_s, mem_e, mem_c, F, X, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(crossovers, exposure) of the flanks of each cluster: [cs - L, cs) and [ce, ce + L), L the smallest
    width at which they hold FLANK_CROSSOVERS crossovers other than the cluster's own (each crossover spread
    over its interval), or the whole chromosome when it holds fewer. mem_*: start, end and cluster of every
    member row. All clusters at once."""
    nc = cs.size
    cs, ce = cs.astype(np.float64), ce.astype(np.float64)
    ms, me = mem_s.astype(np.float64), mem_e.astype(np.float64)
    mw = np.maximum(me - ms, 1.0)

    def count(L):
        c = F(cs) - F(cs - L) + F(ce + L) - F(ce)
        lo, hi = cs[mem_c], ce[mem_c]
        own = (np.clip(np.minimum(me, lo) - np.maximum(ms, lo - L[mem_c]), 0.0, None)
               + np.clip(np.minimum(me, hi + L[mem_c]) - np.maximum(ms, hi), 0.0, None)) / mw
        return c - np.bincount(mem_c, weights=own, minlength=nc)

    lo, hi = np.zeros(nc), np.full(nc, float(size))
    reach = count(hi) >= fc.FLANK_CROSSOVERS - 1e-9
    for _ in range(_BISECT):
        mid = (lo + hi) / 2.0
        ok = count(mid) >= fc.FLANK_CROSSOVERS - 1e-9
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
    L = np.where(reach, hi, float(size))
    return np.maximum(count(L), 0.0), X(cs) - X(cs - L) + X(ce + L) - X(ce)


def clusters(s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Cluster id per interval: intervals sharing a common core, found by stabbing at the smallest end not yet
    covered (each interval joins the first stab point it contains). O(n log n)."""
    n = s.size
    out = np.full(n, -1, dtype=np.int64)
    by_end = np.argsort(e, kind="stable")
    by_start = np.argsort(s, kind="stable")
    ss = s[by_start]
    active, ptr, cid = [], 0, 0
    for i in by_end:
        if out[i] >= 0:
            continue
        x = e[i] - 1
        hi = int(np.searchsorted(ss, x, side="right"))
        active.extend(by_start[ptr:hi].tolist())
        ptr = hi
        members = [j for j in active if out[j] < 0]
        out[members] = cid
        active = []
        cid += 1
    return out


def joint_test(k: int, n: float, gap: float, rate: float, support: float) -> bool:
    """Switches at a phase joint against the joint's own support. If the joint's orientation were wrong, the
    offspring that do not recombine across the gap would all seem to switch there. With c the most a gap
    can recombine (rate x gap + HOTSPOT_MAX_CM / 100, at most 1/2), k switchers among n weigh
    (2k - n) log10((1 - c) / c) for a wrong orientation; the joint was made at `support` (log10 odds of its
    orientation). Flagged when the posterior log10 odds of a wrong orientation exceed -LOD_MIN."""
    c = min(0.5 - 1e-9, rate * max(gap, 1.0) + fc.HOTSPOT_MAX_CM / 100.0)
    w = math.log10((1.0 - c) / c)
    return (2 * k - n) * w - support > -fc.LOD_MIN


def shared_sites(xo: pd.DataFrame, exposure, joints=None) -> tuple[np.ndarray, pd.DataFrame]:
    """(flagged mask per row, one row per tested cluster: SITE_COLUMNS). exposure: {track: Exposure} (or one
    Exposure for every track) of every observed offspring; joints: [(chrom, track, left, right, support)]:
    the last marker before and the first after a phase joint, and its LOD.

    Only rows with filter PASS (or every row when there is no filter column) are clustered, tested and counted:
    the exposure holds exactly those. A cluster is tested when k >= 2 switching meioses are at most the n the
    exposure observes at its core, or when its core touches a joint. The question is how much genetic length
    its marker gap can hold: expected_max = n x (r x mean interval width + HOTSPOT_MAX_CM / 100), where the mean
    interval width stands for the core (every interval holding the core collects switches from a stretch that
    wide) and r is the larger of
      - the chromosome and track's mean rate, refitted without the flagged crossovers until the flags stay the
        same (the artifacts under test do not raise the background they are tested against), and
      - the rate of the cluster's flanks, widened on both sides until they hold FLANK_CROSSOVERS crossovers
        outside the cluster, at its upper confidence limit (exact Poisson) at level beta = SHARED_BREAK_P /
        (2 x clusters tested). It is computed once from every other crossover, flagged or not, so that it
        cannot cascade. The p-value is the Poisson tail at that rate plus beta, a valid p-value when a nuisance
        rate is estimated (Berger and Boos 1994, doi:10.1080/01621459.1994.10476836); flagged below
        SHARED_BREAK_P / clusters tested."""
    flagged = np.zeros(len(xo), dtype=bool)
    joints = list(joints or [])
    vouched = (xo["filter"].astype(str) == "PASS").to_numpy() if "filter" in xo.columns else np.ones(len(xo), bool)
    groups, sites = [], []
    for (chrom, track), g in xo[vouched].groupby(["chrom", "track"], sort=False):
        ex = exposure.get(track) if isinstance(exposure, dict) else exposure
        if ex is None or chrom not in ex.chrom_sizes:
            continue
        total = _total(ex, chrom)
        if total <= 0:
            continue
        s, e = g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64)
        cl = clusters(s, e)
        jt = [j for j in joints if j[0] == chrom and j[1] == track]
        order = np.argsort(cl, kind="stable")
        rows_g = xo.index.get_indexer(g.index)
        groups.append((rows_g, total))
        here = []
        for mem in np.split(order, np.flatnonzero(np.diff(cl[order])) + 1):
            k = int(mem.size)
            cs, ce = int(s[mem].max()), int(e[mem].min())
            ce = max(ce, cs + 1)
            at = [j for j in jt if j[2] < ce and j[3] >= cs]
            if k < 2 and not at:
                continue
            n = float(_weight_at(ex, chrom, np.array([(cs + ce) // 2]))[0])
            if n <= 0 or k > n:                # the exposure does not hold these switches: no test
                continue
            here.append(dict(chrom=chrom, start=cs, end=ce, track=track, k=k, n=n, rows=rows_g[mem], mem=mem,
                             width=float(np.mean(e[mem] - s[mem])), at=at, group=len(groups) - 1))
        if here:
            mem_c = np.concatenate([np.full(x["mem"].size, i) for i, x in enumerate(here)])
            mem = np.concatenate([x["mem"] for x in here])
            cnt, expo = _flanks(np.array([x["start"] for x in here]), np.array([x["end"] for x in here]),
                                s[mem], e[mem], mem_c, _smeared(s, e), _cumulative(ex, chrom),
                                int(ex.chrom_sizes[chrom]))
            for x, c, q in zip(here, cnt, expo):
                x["flank"] = (float(c), float(q))
            sites += here
    n_tests = sum(1 for x in sites if x["k"] >= 2)
    beta = fc.SHARED_BREAK_P / (2.0 * max(n_tests, 1))
    for x in sites:
        c, q = x["flank"]
        x["local"] = float(stats.gamma.ppf(1.0 - beta, c + 1.0)) / q if q > 0 else 0.0
    for _ in range(20):
        rate = [float((~flagged[r]).sum()) / tot for r, tot in groups]
        new = np.zeros(len(xo), dtype=bool)
        for x in sites:
            r = max(rate[x["group"]], x["local"])
            x["lam"] = x["n"] * (r * x["width"] + fc.HOTSPOT_MAX_CM / 100.0)
            x["p"] = (min(1.0, float(stats.poisson.sf(x["k"] - 1, x["lam"])) + beta) if x["k"] >= 2
                      else np.nan)
            x["joint"] = any(joint_test(x["k"], x["n"], j[3] - j[2], r, j[4]) for j in x["at"])
            x["flagged"] = bool(x["joint"] or (not np.isnan(x["p"]) and x["p"] < fc.SHARED_BREAK_P / max(n_tests, 1)))
            if x["flagged"]:
                new[x["rows"]] = True
        if (new == flagged).all():
            break
        flagged = new
    rows = [[x["chrom"], x["start"], x["end"], x["track"], x["k"], x["n"], x["k"] / x["n"],
             x["lam"], x["p"], x["flagged"], max((j[4] for j in x["at"]), default=np.nan)] for x in sites]
    return flagged, pd.DataFrame(rows, columns=SITE_COLUMNS)


def _trimmed_mean(cut: float, df: np.ndarray) -> float:
    """Mean deviance per degree of freedom of the lowest share 1 - cut when nothing but chance varies: chi-square
    with df degrees of freedom each."""
    if cut <= 0:
        return 1.0
    top = special.chdtri(df, cut) / df                     # the quantile lies between those of the single offspring
    lo, hi = float(top.min()), float(top.max())
    while hi - lo > 1e-6 * hi:
        q = (lo + hi) / 2
        lo, hi = (q, hi) if special.chdtr(df, q * df).mean() < 1.0 - cut else (lo, q)
    return float((df * special.chdtr(df + 2, hi * df)).sum() / (df * special.chdtr(df, hi * df)).sum())


def _spread(dev: np.ndarray, df: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(spread, degrees of freedom of that estimate) per offspring, from the others: how many times larger than by
    chance their deviances dev (df degrees of freedom each) are. The highest SPREAD_TRIM of the others are left
    out, and the mean of the rest is divided by what it would be by chance (_trimmed_mean). The degrees of freedom
    are 2 x mean^2 / variance of such a trimmed mean. Spread 1 with infinite degrees of freedom when fewer than two
    others are left."""
    m = dev.size
    spread, nu = np.ones(m), np.full(m, np.inf)
    o = np.argsort(dev / df, kind="stable")
    rank = np.empty(m, dtype=np.int64)
    rank[o] = np.arange(m)
    cd, cf = np.r_[0.0, np.cumsum(dev[o])], np.r_[0.0, np.cumsum(df[o])]
    cut = math.ceil(fc.SPREAD_TRIM * (m - 1))
    left = m - 1 - cut
    if left < 2:
        return spread, nu
    f = cut / (m - 1)
    low = rank < left                          # itself among the lowest: one more of the others takes its place
    tot = np.where(low, cd[left + 1] - dev, cd[left])
    den = np.where(low, cf[left + 1] - df, cf[left])
    q = float(special.chdtri(1, f))
    c1, c3, c5 = (float(special.chdtr(k, q)) for k in (1, 3, 5))
    over = q * (1.0 - c1)                      # variance of a trimmed mean from residuals cut off at q
    var = 3.0 * c5 + q * over - (c3 + over) ** 2
    return tot / den / _trimmed_mean(f, df), 2.0 * c3 ** 2 / var * (cf[-1] - df)


def _over_spread(tail, spread: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """tail(spread) averaged over the uncertainty of the spread (spread x nu / chi-square with nu degrees of
    freedom, as Student's t does for a variance), never below the spread of chance alone (1)."""
    known = ~np.isfinite(nu)
    out = np.zeros(spread.size)
    for x in (np.arange(_SPREAD_DRAWS) + 0.5) / _SPREAD_DRAWS:
        f = np.where(known, 1.0, nu / special.chdtri(np.where(known, 1.0, nu), 1.0 - x))
        out += tail(np.maximum(1.0, spread * np.where(known, 1.0, f)))
    return out / _SPREAD_DRAWS


def _upper(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """P(count >= x) per offspring (rows) and coefficient of variation _CV (columns): Poisson counts whose rates
    are gamma distributed between offspring, variance mean + (CV x mean)^2."""
    k = np.ceil(x - 1e-9)[:, None]
    size = 1.0 / _CV[1:] ** 2
    mu = mean[:, None]
    out = np.empty((x.size, _CV.size))
    out[:, :1] = special.gammainc(np.maximum(k, 1.0), mu)
    out[:, 1:] = special.betainc(np.maximum(k, 1.0), size, mu / (mu + size))
    return np.where(k > 0, out, 1.0)


def _lower(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """P(count <= x), rows and columns as in _upper."""
    return 1.0 - _upper(np.floor(x + 1e-9) + 1.0, mean)


def _log_chance(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Log probability of the counts x, rows and columns as in _upper (counts in shares of loci need not be whole)."""
    size = 1.0 / _CV[1:] ** 2
    x, mu = x[:, None], mean[:, None]
    out = np.empty((x.shape[0], _CV.size))
    out[:, :1] = special.xlogy(x, mu) - mu
    out[:, 1:] = (special.gammaln(x + size) - special.gammaln(size) + size * np.log(size / (mu + size))
                  + special.xlogy(x, mu / (mu + size)))
    return out - special.gammaln(x + 1.0)


def _cv_weights(x: np.ndarray, mean: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Per offspring (rows) the weight of every coefficient of variation _CV of the rates between offspring, from
    the counts x of the others against their expected counts (likelihood, every CV equally likely before).
    The highest SPREAD_TRIM of the others enter only as 'at least as far out as the rest' (a censored likelihood),
    so one artifact in ten cannot widen the spread, and no correction for the trimming is needed. out: offspring
    already found to be artifacts; they are not among the others and count toward that share."""
    m = x.size
    ref = np.flatnonzero(~out)
    z = (x - mean) / np.sqrt(mean)
    o = ref[np.argsort(-z[ref], kind="stable")]             # highest first
    rank = np.full(m, m, dtype=np.int64)
    rank[o] = np.arange(o.size)
    like = _log_chance(x, mean)
    cut = min(max(math.ceil(fc.SPREAD_TRIM * (m - 1)) - int(out.sum()), 0), max(o.size - 2, 0))
    total = np.empty_like(like)
    for own in (False, True):                               # itself among the highest: the next one takes its place
        who = (rank <= cut) if own else (rank > cut)
        top, edge = o[:cut + own], z[o[min(cut + own, o.size - 1)]]
        rest = like[o[cut + own:]].sum(axis=0)
        far = np.log(np.maximum(_upper(mean[top] + edge * np.sqrt(mean[top]), mean[top]), 1e-300))
        total[who] = rest + far.sum(axis=0)
        if own:
            inside = np.flatnonzero(who)
            total[inside] -= far[rank[inside]]
        else:
            total[who] -= np.where((~out)[who, None], like[who], 0.0)
    w = np.exp(total - total.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def _family_tail(count: np.ndarray, size: np.ndarray, level: float, floor: float = 0.0,
                 prior: tuple = (0.0, 0.0), least: float = 0.0,
                 two_sided: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(upper-tail p, or twice the smaller tail when two_sided, rate used) per offspring of its count against the
    rate of the rest of the family
    (counts over sizes; prior: a count and a size added to both) times its own size, or against the rate floor when
    that is larger. Rates may differ between offspring: a real difference is proportional to the expected count,
    so counts are Poisson with gamma-distributed rates, averaged over the spread the others allow (_cv_weights).
    An offspring found at p < level / offspring, with a rate at least `least` above
    the one it is tested against, is an artifact and no longer belongs to the rest of the family: the others are
    tested again without it, until none is added, so that artifacts neither raise the rate nor widen the spread that
    the next one is measured against. NaN where the expected count is zero."""
    c, e = np.asarray(count, dtype=np.float64), np.asarray(size, dtype=np.float64)
    p, rate = np.full(c.size, np.nan), np.full(c.size, np.nan)
    test = e > 0
    out = np.zeros(c.size, dtype=bool)
    while True:
        ref = test & ~out
        with np.errstate(divide="ignore", invalid="ignore"):
            pooled = (c[ref].sum() - c * ref + prior[0]) / (e[ref].sum() - e * ref + prior[1])
        pooled = np.where(test, np.nan_to_num(pooled, nan=0.0, posinf=0.0), 0.0)
        rate = np.maximum(pooled, floor)
        use = test & (pooled > 0)
        if not use.any():
            return p, rate
        p = np.full(c.size, np.nan)
        weight = _cv_weights(c[use], (pooled * e)[use], out[use])
        p[use] = (_upper(c[use], (rate * e)[use]) * weight).sum(axis=1)
        far = c >= (rate + least) * e
        if two_sided:
            low = (_lower(c[use], (rate * e)[use]) * weight).sum(axis=1)
            p[use] = np.minimum(1.0, 2.0 * np.minimum(p[use], low))
            far |= c <= (rate - least) * e
        new = out | ((np.nan_to_num(p, nan=1.0) < level / int(use.sum())) & far)
        if (new == out).all():
            return p, rate
        out = new


def mixed(wrong_loci: np.ndarray, loci: np.ndarray, error: float | None = None) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """(p, rate used, flagged) per offspring. wrong_loci: the allele an offspring should lack in its long
    homozygous blocks, in loci (each locus counts by the share of its reads that show it); loci: its loci
    with reads there. One-sided tail of wrong_loci against loci x the larger of `error` (the fitted genotype
    error, a share of loci) and the pooled share of the other offspring (ERROR_PRIOR counted as one wrong locus
    in 1 / ERROR_PRIOR), with the spread of the other offspring (_family_tail: DNA quality differs between
    samples, and genotype error with it), Bonferroni over the offspring tested at MIXED_P. A wrong genotype puts
    every read of its locus on the wrong allele, so loci, not reads, are the independent units; either rate
    explains what every offspring shows, and a second genome shows at many loci at once. Flagged only when the
    excess is what a second genome in MIXED_MIN_SHARE of the reads adds (two sibs differ at half of the loci)."""
    floor = float(error) if error is not None and np.isfinite(error) else 0.0
    least = fc.MIXED_MIN_SHARE / 2
    p, rate = _family_tail(wrong_loci, loci, fc.MIXED_P, floor, (1.0, 1.0 / fc.ERROR_PRIOR), least)
    enough = np.asarray(wrong_loci) >= (np.nan_to_num(rate) + least) * np.asarray(loci)
    return p, rate, enough & (np.nan_to_num(p, nan=1.0) < fc.MIXED_P / max(int(np.isfinite(p).sum()), 1))


def loo_tail(counts: np.ndarray, exposure: np.ndarray, level: float = fc.OUTLIER_P) -> np.ndarray:
    """One-sided upper-tail p per offspring of its count against the rate of the rest of the family times its own
    exposure, with the spread of the other offspring (_family_tail): what the family varies by is measured on the
    others, so an extreme offspring does not hide itself, and a family whose members truly differ keeps its high
    end. NaN where the offspring has no exposure or the rest of the family has no count."""
    return _family_tail(counts, exposure, level)[0]


def outliers(counts: np.ndarray, exposure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(p, flagged) per offspring: its crossover count against the rest of the family at its own exposure (meioses
    x bp it could show a crossover in), too many or too few, with the spread of the other offspring (_family_tail,
    two-sided), Bonferroni over the offspring tested at OUTLIER_P. A few crossovers more or fewer than the
    others is the tail of the family, not an artifact. NaN without exposure."""
    p = _family_tail(counts, exposure, fc.OUTLIER_P, two_sided=True)[0]
    tested = int(np.isfinite(p).sum())
    return p, np.nan_to_num(p, nan=1.0) < fc.OUTLIER_P / max(tested, 1)


def detectable(blocks: pd.DataFrame, rates: dict, units: list) -> np.ndarray:
    """Share of the family's marked genome, per offspring, in which a crossover of that offspring would be seen.

    A crossover at x is seen when the offspring's own evidence reaches LOD_MIN on both sides before its next
    crossover or the end of the marked stretch: exp(-rate x (left + right)), left and right the distances over which
    its decoded blocks collect LOD_MIN (a block's LOD spread evenly over it), zero where an end comes first.
    Averaged over _PLACES places of every chromosome and track, weighted by length; 0 for an offspring without
    blocks. blocks: call.BLOCK_COLUMNS; rates: {(chrom, track): crossovers per bp of one offspring}."""
    index = {u: i for i, u in enumerate(units)}
    out, total = np.zeros(len(units)), 0.0
    for key, g in blocks.groupby(["chrom", "track"], sort=False):
        lo, hi = float(g["start"].min()), float(g["end"].max())
        x = lo + (np.arange(_PLACES) + 0.5) * (hi - lo) / _PLACES
        total += hi - lo
        g = g.sort_values(["unit", "start"], kind="stable")
        ends = g[["start", "end"]].to_numpy(np.float64)
        lod = np.minimum(g["lod"].to_numpy(np.float64), 1e9)
        name = g["unit"].astype(str).to_numpy()
        cut = np.r_[0, np.flatnonzero(name[1:] != name[:-1]) + 1, name.size]
        for a, b in zip(cut[:-1], cut[1:]):
            if name[a] not in index:
                continue
            at = ends[a:b].ravel()
            have = np.repeat(np.r_[0.0, np.cumsum(lod[a:b])], 2)[1:-1]          # evidence left of every block end
            here = np.interp(x, at, have)
            ok = (here >= fc.LOD_MIN) & (have[-1] - here >= fc.LOD_MIN)
            reach = np.interp(here + fc.LOD_MIN, have, at) - np.interp(here - fc.LOD_MIN, have, at)
            out[index[name[a]]] += (hi - lo) * np.where(ok, np.exp(-rates.get(key, 0.0) * reach), 0.0).mean()
    return out / total if total > 0 else out


def too_little(share: np.ndarray) -> np.ndarray:
    """Offspring whose share of the genome in which a crossover would be seen (detectable) is less than DETECT_MIN of
    that of their well-covered sibs (the upper quartile, which stands while up to three in four are empty), or none.
    Compared with sibs, not with 1: where markers are sparse every offspring shows less, and power.tsv says so."""
    share = np.asarray(share, dtype=np.float64)
    if not share.size:
        return np.zeros(0, dtype=bool)
    return (share <= 0) | (share < fc.DETECT_MIN * np.quantile(share, 0.75))


def het_balance(blocks: np.ndarray, reads: np.ndarray, counted: np.ndarray, saturated: np.ndarray) -> np.ndarray:
    """p per line that the reads of its heterozygous blocks sit at the family's balance. A true heterozygous block
    carries each allele in half its reads, or in the share the other lines' heterozygous blocks show when reads
    are biased toward one allele (the one that fits the line better: another line's second genome moves that
    share); a sib's reads make a block look heterozygous at about the share they make up. The
    binomial deviance of the line's blocks against that balance (one degree of freedom per block with reads; from
    call.HET_EVIDENCE: blocks, reads, counted reads and the saturated sum) is scaled by the spread of the other
    lines' deviance (_spread), chi-square upper tail. NaN for a line without heterozygous reads."""
    b = np.asarray(blocks, dtype=np.float64)
    n = np.asarray(reads, dtype=np.float64)
    o = np.asarray(counted, dtype=np.float64)
    sat = np.asarray(saturated, dtype=np.float64)
    p = np.full(b.size, np.nan)
    has = (b > 0) & (n > 0)
    if not has.any():
        return p
    with np.errstate(divide="ignore", invalid="ignore"):
        rest = np.where(n.sum() - n > 0, (o.sum() - o) / (n.sum() - n), 0.5)
    q = np.clip(np.stack([rest, np.full(b.size, 0.5)]), 1e-12, 1 - 1e-12)
    d = np.maximum(0.0, 2.0 * (sat - o * np.log(q) - (n - o) * np.log1p(-q))).min(axis=0)[has]
    spread, nu = _spread(d, b[has])
    p[has] = _over_spread(lambda phi: special.chdtrc(b[has], d / phi), spread, nu)
    return p


@functools.lru_cache(maxsize=256)
def segments_after_selfing(t: int, morgans: tuple) -> np.ndarray:
    """Distribution of the number of heterozygous segments left in a line after t selfings of a fully heterozygous
    plant, over chromosomes of the given genetic lengths (Morgans per meiosis): P(0), P(1), ...
    A place stays heterozygous through one selfing when the two gametes carry different homologs there; along
    the chromosome that changes at every crossover of either gamete (2 per Morgan), independently of the other
    selfings, so the heterozygous sequence is where all t selfings kept it. The number of selfings that did not
    (0..t) is a birth-death chain along the chromosome and a segment starts whenever it reaches 0; the
    distribution follows from its generating function at the roots of unity (exact, crossovers without
    interference)."""
    n = np.arange(t + 1)
    mean = sum(0.5 ** t * (1 + 2 * t * length) for length in morgans)
    size = 2 ** math.ceil(math.log2(64 + 8 * mean))
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    gen = np.zeros((size, t + 1, t + 1), dtype=complex)
    gen[:, n[:-1], n[:-1] + 1] = 2 * (t - n[:-1])
    gen[:, n[1:], n[1:] - 1] = 2 * n[1:]
    gen[:, 1, 0] *= z
    gen[:, n, n] = -2 * t
    start = np.repeat(stats.binom.pmf(n, t, 0.5)[None, :].astype(complex), size, axis=0)
    start[:, 0] *= z
    total = np.ones(size, dtype=complex)
    for length in sorted(set(morgans)):
        total = total * np.einsum("mi,mij->m", start, linalg.expm(gen * length)) ** morgans.count(length)
    return np.clip(np.fft.ifft(total).real, 0.0, None)


def _generations(share: float) -> list[tuple[int, float]]:
    """[(selfings, weight)]: a heterozygous share of 1 / 2^t after t selfings; a share between two generations
    mixes the two so that the mean share is kept."""
    t = min(max(math.log2(1.0 / share), 1.0), float(_GENERATIONS_MAX))
    lo = int(min(math.floor(t), _GENERATIONS_MAX - 1))
    w = min(max((share - 0.5 ** (lo + 1)) / (0.5 ** lo - 0.5 ** (lo + 1)), 0.0), 1.0)
    return [(lo, w), (lo + 1, 1.0 - w)]


@functools.lru_cache(maxsize=256)
def length_after_selfing(t: int, morgans: tuple) -> np.ndarray:
    """Distribution of the heterozygous genetic length left in a line after t selfings of a fully heterozygous plant, on
    _LENGTH_STEPS even places of the map: P(n of them heterozygous), n = 0, 1, ... The same process as in
    segments_after_selfing (a place is heterozygous while none of the t selfings fixed it), its generating
    function at the roots of unity taken from place to place."""
    total = sum(morgans)
    n = np.arange(t + 1)
    q = np.diag(np.full(t + 1, -2.0 * t))
    q[n[:-1], n[:-1] + 1] = 2 * (t - n[:-1])
    q[n[1:], n[1:] - 1] = 2 * n[1:]
    places = [max(1, round(_LENGTH_STEPS * x / total)) for x in morgans]
    size = sum(places) + 1
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    gen = np.ones(size, dtype=complex)
    for length, k in zip(morgans, places):
        step = linalg.expm(q * (length / k))
        v = np.repeat(stats.binom.pmf(n, t, 0.5)[None, :].astype(complex), size, axis=0)
        v[:, 0] *= z
        for _ in range(k - 1):
            v = v @ step
            v[:, 0] *= z
        gen = gen * v.sum(axis=1)
    return np.clip(np.fft.ifft(gen).real, 0.0, None)


def het_lengths(blocks: pd.DataFrame, crossovers: pd.DataFrame, morgans: dict) -> dict:
    """{unit: (heterozygous, all) genetic length in Morgans} of the decoded blocks that reach LOD_MIN in
    recombinant inbred lines and F2 offspring (dosage 1). morgans: {chrom: genetic length}. Places become genetic
    positions by the family's own crossovers (every line's, plus one spread evenly over the chromosome): a centromere
    that never recombines is many bp and no genetic length, and stays heterozygous or becomes fixed as one place."""
    out: dict = {}
    b = blocks[blocks["lod"] >= fc.LOD_MIN]
    for c, g in b.groupby(b["chrom"].astype(str), sort=False):
        s, e = g["start"].to_numpy(np.float64), g["end"].to_numpy(np.float64)
        lo, hi = s.min(), e.max()
        x = np.sort(crossovers.loc[crossovers["chrom"].astype(str) == c, "mid"].to_numpy(np.float64))

        def at(y):
            return (np.searchsorted(x, y) + (y - lo) / max(hi - lo, 1.0)) / (x.size + 1)
        size = np.maximum(at(e) - at(s), 0.0) * morgans.get(c, 0.0)
        for u, het, m in zip(g["unit"].astype(str), g["state"].astype(str).isin(("het", "1")), size):
            h, a = out.get(u, (0.0, 0.0))
            out[u] = (h + (m if het else 0.0), a + m)
    return out


def het_length(het: np.ndarray, seen: np.ndarray, segments: np.ndarray, morgans) -> tuple[np.ndarray, np.ndarray]:
    """(p, expected share) per line: is it heterozygous over more of the genetic map (het of seen Morgans) than t
    selfings leave? t follows from the other lines' heterozygous share 1 / 2^t, to which one segment of
    the length usual after t selfings (1 / 2t Morgans) is added, so that a line whose sibs are all fixed is not
    compared with zero. The share rests on as many events as the others have segments, few in a late generation: p is
    averaged over that uncertainty (gamma, the posterior of a Poisson mean). p = chance of as much in
    a line after t selfings (length_after_selfing)."""
    h, a, k = (np.asarray(x, dtype=np.float64) for x in (het, seen, segments))
    p, share = np.full(h.size, np.nan), np.full(h.size, np.nan)
    lengths = tuple(round(float(x), 3) for x in morgans if x > 0)
    if not lengths:
        return p, share
    for i in np.flatnonzero((a > 0) & (a.sum() - a > 0)):
        rest, size = h.sum() - h[i], a.sum() - a[i]
        lo, hi = 1.0, float(_GENERATIONS_MAX)
        for _ in range(_BISECT):
            t = (lo + hi) / 2
            lo, hi = (t, hi) if size * 0.5 ** t > rest + 0.5 / t else (lo, t)
        share[i] = 0.5 ** lo
        n = int(round(_LENGTH_STEPS * h[i] / sum(lengths)))
        events = k.sum() - k[i] + 1.0
        near = special.gammaincinv(events, (np.arange(_SPREAD_DRAWS) + 0.5) / _SPREAD_DRAWS) / events * share[i]
        p[i] = min(1.0, sum(w * float(length_after_selfing(g, lengths)[n:].sum())
                            for x in near for g, w in _generations(max(x, 1e-12))) / _SPREAD_DRAWS)
    return p, share


def het_all(het: np.ndarray, seen: np.ndarray, morgans) -> np.ndarray:
    """p per F2 offspring: chance that the one selfing of the F1 leaves as much of the map heterozygous (het of seen
    Morgans, het_lengths) as it shows, or more (length_after_selfing). False calls make the map too long, and a longer
    map holds the share closer to 1/2; so for an offspring that would be flagged the map is shortened until the
    shares of its sibs spread as widely as they do: over chromosomes of l Morgans the variance of the share around 1/2
    is sum((4 l - 1 + exp(-4 l)) / 32) / (sum of l)^2, places x apart being heterozygous together with correlation
    exp(-4 x). Offspring found heterozygous everywhere do not count among the sibs."""
    h, a = np.asarray(het, dtype=np.float64), np.asarray(seen, dtype=np.float64)
    lengths = np.array([float(x) for x in morgans if x > 0])
    p = np.full(h.size, np.nan)
    test = a > 0
    if not lengths.size or not test.any():
        return p
    share = np.where(test, h / np.where(test, a, 1.0), 0.5)

    def tail(scale):
        x = length_after_selfing(1, tuple(np.round(lengths * scale, 3)))
        x = np.r_[np.cumsum(x[::-1])[::-1], 0.0]
        return np.minimum(x[np.floor((x.size - 2) * share + 1e-9).astype(np.int64)], 1.0)

    def variance(scale):
        x = 4 * lengths * scale
        return float((x - 1 + np.exp(-x)).sum() / 2 / x.sum() ** 2)

    level = fc.MIXED_P / int(test.sum())
    first = np.where(test, tail(1.0), np.nan)
    p, out = first.copy(), np.zeros(h.size, dtype=bool)
    while True:
        new = out.copy()
        for i in np.flatnonzero(test & (np.nan_to_num(first, nan=1.0) < level)):
            sibs = test & ~out
            sibs[i] = False
            lo, hi = 0.0, 1.0
            if sibs.any():
                spread = float(((share[sibs] - 0.5) ** 2).mean())
                for _ in range(10 if variance(1.0) < spread else 0):              # to 0.1% of the length
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if variance(mid) > spread else (lo, mid)
            p[i] = tail(hi)[i]
            new[i] |= p[i] < level
        if (new == out).all():
            return p
        out = new


def het_segments(segments: np.ndarray, het_loci: np.ndarray, loci: np.ndarray,
                 morgans) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p, expected number, p of a mixture) per line: does it hold more heterozygous segments than incomplete inbreeding
    leaves? The family's selfings t follow from its heterozygous share H = 1 / 2^t, in which the line itself counts
    with one segment of its mean length (so a line whose sibs are all fixed is not compared with zero); a share
    between two generations mixes the two. p = chance of as many segments in a line after t selfings
    (segments_after_selfing), or against the sibs' own numbers and their spread (loo_tail) when that is larger: in
    real data every line may show segments of another origin (collapsed repeats).
    p of a mixture: chance that a mixture of two sibs shows as few segments. Two fixed lines differ over half of the
    genome, and whether they do changes at every breakpoint of either (2 per Morgan each): the same process
    as one selfing on chromosomes twice as long."""
    k = np.asarray(segments, dtype=np.float64)
    h = np.asarray(het_loci, dtype=np.float64)
    loc = np.asarray(loci, dtype=np.float64)
    p, mean, mixture = (np.full(k.size, np.nan) for _ in range(3))
    lengths = tuple(round(float(x), 3) for x in morgans if x > 0)
    if not lengths or loc.sum() <= 0:
        return p, mean, mixture
    share = (h.sum() - h + h / np.maximum(k, 1.0)) / loc.sum()
    sibs = np.nan_to_num(loo_tail(k, loc), nan=0.0)
    two = segments_after_selfing(1, tuple(2 * x for x in lengths))
    for i in np.flatnonzero((loc > 0) & (share > 0)):
        tail = mean[i] = 0.0
        for g, part in _generations(share[i]):
            d = segments_after_selfing(g, lengths)
            tail += part * float(d[int(k[i]):].sum())
            mean[i] += part * float((d * np.arange(d.size)).sum())
        p[i] = max(min(tail, 1.0), sibs[i])
        mixture[i] = min(float(two[:int(k[i]) + 1].sum()), 1.0)
    return p, mean, mixture


def flag(crossovers: pd.DataFrame, per_unit: pd.DataFrame, exposure, cross: str, joints=None,
         shared: np.ndarray | None = None, error: float | None = None, morgans=None,
         keep=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the filter values of this module to the crossovers (which keep their own filter otherwise) and the sample
    flags to per_unit. per_unit: columns unit, wrong_loci and hom_loci (see mixed), optionally wrong_reads and
    hom_reads (for wrong_share), exposure (meioses x bp each offspring could show a crossover in; equal for all
    when absent), detect_share (detectable; without it nobody has too little data) and, for recombinant inbred lines,
    the columns of call.HET_EVIDENCE and het_morgans and
    seen_morgans (het_lengths; also for F2). exposure: one
    model.Exposure, or {track: Exposure}; joints as in shared_sites; shared: a precomputed mask from shared_sites;
    error: the fitted genotype error (see mixed); morgans: genetic length per meiosis of each chromosome
    (recombinant inbred lines and F2: without it heterozygous segments are not tested); keep: samples counted whatever
    their flags say.
    Returns (crossovers, per_unit) with per_unit gaining crossovers (PASS), crossovers_flagged, count_p,
    outlier_count, wrong_share, mixed_p (the smallest p of the line's signals times their number; a signal below
    MIXED_MIN_SHARE counts as 1), mixed_sample, het_p (het_length, or het_all in an F2, times the same number),
    not_inbred, too_little_data,
    flags ('none', or the flags with 'kept' added for a sample in keep), left_out (flagged and not kept) and
    flag_note (which evidence, in words; also for a line that is noted but not flagged). The count of an offspring
    holds its crossovers the exposure vouches for (filter PASS from the caller) outside shared sites."""
    xo = crossovers.reset_index(drop=True).copy()
    pu = per_unit.reset_index(drop=True).copy()
    is_shared = shared_sites(xo, exposure, joints)[0] if shared is None else np.asarray(shared, dtype=bool)
    units = pu["unit"].astype(str).to_numpy()
    rows_unit = xo["unit"].astype(str).to_numpy()
    filt = xo["filter"].astype(str).to_numpy(dtype=object)
    counted = (filt == "PASS") & ~is_shared
    counts = pd.Series(rows_unit[counted]).value_counts().reindex(units, fill_value=0).to_numpy(np.float64)
    expo = pu["exposure"].to_numpy(np.float64) if "exposure" in pu.columns else np.ones(units.size)
    little = np.zeros(units.size, dtype=bool)
    if "detect_share" in pu.columns:                  # what could be seen in it, not how much genome its reads touch
        share = pu["detect_share"].to_numpy(np.float64)
        little = too_little(share)
        expo = np.where(little, 0.0, expo * share)
    p_count, is_out = outliers(counts, expo) if units.size else (np.zeros(0), np.zeros(0, bool))
    hom_p, hom_rate, _ = (mixed(pu["wrong_loci"].to_numpy(np.float64), pu["hom_loci"].to_numpy(np.float64), error)
                          if units.size else (np.zeros(0), np.zeros(0), None))
    few = np.zeros(units.size, dtype=bool)
    if units.size:                                    # too small an excess is no signal, however significant
        least = (np.nan_to_num(hom_rate) + fc.MIXED_MIN_SHARE / 2) * pu["hom_loci"]
        small = np.isfinite(hom_p) & (pu["wrong_loci"] < least).to_numpy()
        few = small & (np.nan_to_num(hom_p, nan=1.0) < fc.MIXED_P / max(int(np.isfinite(hom_p).sum()), 1))
        hom_p = np.where(small, 1.0, hom_p)
    signals = {"hom": hom_p}
    segs = expected = None
    het_p = np.full(units.size, np.nan)
    het_cols = {"het_blocks", "het_reads", "het_counted", "het_saturated", "het_loci", "decoded_loci"}
    if cross == "ril" and het_cols <= set(pu.columns) and units.size:
        signals["balance"] = het_balance(*(pu[k].to_numpy(np.float64) for k in ("het_blocks", "het_reads",
                                                                                 "het_counted", "het_saturated")))
        if morgans is not None:
            segs = het_segments(*(pu[k].to_numpy(np.float64) for k in ("het_blocks", "het_loci", "decoded_loci")),
                                morgans)
            signals["segments"] = segs[0]
            if {"het_morgans", "seen_morgans"} <= set(pu.columns):
                het_p, expected = het_length(pu["het_morgans"], pu["seen_morgans"], pu["het_blocks"], morgans)
    elif cross == "f2" and morgans is not None and units.size and {"het_morgans", "seen_morgans"} <= set(pu.columns):
        signals["het_all"] = het_all(pu["het_morgans"], np.where(little, 0.0, pu["seen_morgans"]), morgans)
    sig = np.vstack(list(signals.values())) if units.size else np.zeros((1, 0))
    n_sig = np.isfinite(sig).sum(axis=0) + np.isfinite(het_p)
    with np.errstate(invalid="ignore"):
        adj = np.where(n_sig > 0, np.minimum(1.0, np.nanmin(np.where(np.isfinite(sig), sig, np.inf), axis=0) * n_sig),
                       np.nan)
    level = fc.MIXED_P / max(int((n_sig > 0).sum()), 1)
    is_mixed = np.nan_to_num(adj, nan=1.0) < level
    het_p = np.minimum(1.0, signals.get("het_all", het_p) * n_sig)
    not_inbred = (np.nan_to_num(het_p, nan=1.0) < level) & (cross == "ril")
    if segs is not None:                     # what the number of segments says: many, as two sibs differ, or too few
        read = np.zeros(units.size, dtype=bool)
        for k in ("hom", "balance"):
            read |= np.nan_to_num(signals[k], nan=1.0) * n_sig < level
        many = np.nan_to_num(segs[0], nan=1.0) * n_sig < level
        sibs = np.nan_to_num(segs[2], nan=0.0) >= _MIXTURE_P
        not_inbred = (not_inbred | many) & ~read & ~(many & sibs)
        is_mixed = is_mixed & ~not_inbred
    pu["too_little_data"] = little
    pu["count_p"] = p_count
    pu["outlier_count"] = is_out
    if {"wrong_reads", "hom_reads"} <= set(pu.columns):
        wrong, hom = pu["wrong_reads"].to_numpy(np.int64), pu["hom_reads"].to_numpy(np.int64)
        pu["wrong_share"] = np.where(hom > 0, wrong / np.maximum(hom, 1), np.nan)
    else:
        pu["wrong_share"] = np.nan
    pu["mixed_p"] = adj
    pu["mixed_sample"] = is_mixed
    pu["het_p"] = het_p
    pu["not_inbred"] = not_inbred
    pu["flag_note"] = _notes(pu, signals, n_sig, level, counts, expo, hom_rate, few, segs, expected)
    kept = np.isin(units, [str(u) for u in keep])
    sample_flag = {}
    for u, *hit in zip(units[~kept], *(pu[k][~kept] for k in SAMPLE_FLAGS)):
        sample_flag[u] = next((k for k, v in zip(SAMPLE_FLAGS, hit) if v), None)
    by_unit = np.array([sample_flag.get(u) for u in rows_unit], dtype=object)
    weaker = np.isin(filt.astype(str), ["PASS", "low_support", "near_end"])
    filt = np.where((by_unit != None) & weaker, by_unit, filt)          # noqa: E711 (element-wise test)
    filt = np.where(is_shared, "shared_breakpoint", filt)
    xo["filter"] = filt.astype(str) if len(xo) else xo["filter"]
    per_offspring(xo, pu)
    pu["flags"] = [",".join([n for n, v in zip(SAMPLE_FLAGS, hit) if v] + ["kept"] * bool(k)) if any(hit) else "none"
                   for k, *hit in zip(kept, *(pu[k] for k in SAMPLE_FLAGS))]
    pu["left_out"] = pu[list(SAMPLE_FLAGS)].to_numpy(dtype=bool).any(axis=1) & ~kept
    return xo, pu


def per_offspring(xo: pd.DataFrame, pu: pd.DataFrame) -> None:
    """Enter crossovers (PASS) and crossovers_flagged of each offspring into pu."""
    ok = (xo["filter"].astype(str) == "PASS").to_numpy()
    for col, rows in (("crossovers", ok), ("crossovers_flagged", ~ok)):
        pu[col] = xo.loc[rows, "unit"].astype(str).value_counts().reindex(pu["unit"].astype(str),
                                                                          fill_value=0).to_numpy()


def close_pairs(crossovers: pd.DataFrame, observed: dict, n_units: int, twice=None) -> tuple[np.ndarray, dict]:
    """(mask of the crossovers to flag close_pair, numbers for run.json).

    crossovers: of every track; those with filter PASS are looked at. observed: {track: bp x offspring in which a
    crossover could be seen}; n_units: offspring that count. Crossovers of one offspring and track whose
    neighbor is less than CLOSE_PAIR_BP away (between the middles) come in runs, mostly pairs; a run is one
    event. The number of pairs expected when crossovers are independent (no interference, an upper limit for one
    meiosis; a track that shows two meioses has the rate of both) is the larger of two estimates, both from the
    crossovers outside such runs, so that false ones do not hide themselves: the track's mean rate, and the pairs that
    close between two different offspring over n_units - 1, which follows the rate along the chromosome (where
    crossovers crowd toward the chromosome ends, the mean rate expects far too few). All runs are flagged when there
    are more than the 1 - CLOSE_PAIR_P quantile of a Poisson with that mean and more than twice the mean; otherwise
    nothing is. twice: mask of crossovers that another sample of the same individual shows too; flagged with the others,
    but not counted. Numbers: crossovers (in runs), pairs (runs), expected_crossovers (2 x expected pairs), flagged."""
    xo = crossovers.reset_index(drop=True)
    close = np.zeros(len(xo), dtype=bool)
    p = xo[xo["filter"].astype(str) == "PASS"]
    twice = np.zeros(len(xo), dtype=bool) if twice is None else np.asarray(twice, dtype=bool)
    p = p.assign(mid=(p["start"] + p["end"]) / 2).sort_values(["track", "unit", "chrom", "mid"], kind="stable")
    runs = 0
    if len(p) > 1:
        key = p[["track", "unit", "chrom"]].to_numpy()
        same = (key[1:] == key[:-1]).all(axis=1)
        near = np.r_[False, same & (np.diff(p["mid"].to_numpy()) < fc.CLOSE_PAIR_BP), False]
        close[p.index] = near[1:] | near[:-1]
        runs = int((near[1:] & ~near[:-1] & ~twice[p.index]).sum())
    alone = p[~close[p.index] & ~twice[p.index]]
    mean = local = 0.0
    for t, g in alone.groupby("track"):
        mean += fc.CLOSE_PAIR_BP * len(g) ** 2 / observed[t] if observed.get(t, 0) > 0 else 0.0
        for _, h in g.groupby("chrom"):                 # none of these have a close neighbor in their own offspring
            x = np.sort(h["mid"].to_numpy())
            after = np.searchsorted(x, x + fc.CLOSE_PAIR_BP) - np.arange(x.size) - 1
            local += float(after.sum()) / max(n_units - 1, 1)
    expected = max(mean, local)
    fires = runs > stats.poisson.ppf(1.0 - fc.CLOSE_PAIR_P, expected) and expected < runs / 2
    return close & fires, dict(crossovers=int(close.sum()), pairs=runs, expected_crossovers=2.0 * expected,
                               flagged=bool(fires))


def _within(x: np.ndarray, bp: float) -> int:
    """Number of pairs of positions x that are at most bp apart."""
    x = np.sort(x)
    return int((np.searchsorted(x, x + bp, side="right") - np.arange(x.size) - 1).sum())


def crowded(crossovers: pd.DataFrame, observed: dict, n_units: int, cross: str, twice=None) -> dict:
    """Whether the run has more crossovers close together than recombination makes, the mark of false calls: a stretch
    of markers that do not follow inheritance puts two of them into an offspring, one at each end.

    Counted are the pairs of crossovers of one offspring and track closer than CROWDED_M Morgans of the run's own map
    (a distance in bp per track), among those with filter PASS (before close_pair). Expected: the pairs that close
    between two different offspring, over n_units - 1, which follows the rate along the chromosome, hotspots included.
    Crossovers of one meiosis are independent at most, and interference makes pairs rarer, so more than expected
    cannot be recombination, whatever its rate: high-rate species do not exceed it. Breakpoints of recombinant inbred
    lines come from several meioses in a row and are expected RIL_CROWDING times as often. Flagged above the
    1 - CROWDED_P quantile of a Poisson with that mean and at CROWDED_FOLD times the mean or more. observed, twice as
    in close_pairs. Returns pairs, expected, distance_bp (the largest over the tracks), flagged."""
    xo = crossovers.reset_index(drop=True)
    p = xo[(xo["filter"].astype(str) == "PASS") & ~(np.zeros(len(xo), bool) if twice is None else np.asarray(twice))]
    pairs, expected, far = 0, 0.0, 0.0
    for t, g in p.groupby("track", sort=False):
        if observed.get(t, 0) <= 0 or n_units < 2:
            continue
        bp = fc.CROWDED_M * observed[t] / len(g)
        far = max(far, bp)
        for _, h in g.groupby("chrom", sort=False):
            own = sum(_within(v.to_numpy(), bp) for _, v in h.groupby("unit", sort=False)["mid"])
            pairs += own
            expected += (_within(h["mid"].to_numpy(), bp) - own) / (n_units - 1)
    expected *= fc.RIL_CROWDING if cross == "ril" else 1.0
    fires = pairs > stats.poisson.ppf(1.0 - fc.CROWDED_P, expected) and pairs >= fc.CROWDED_FOLD * expected
    return dict(pairs=pairs, expected=expected, distance_bp=int(far), flagged=bool(fires))


def _notes(pu: pd.DataFrame, signals: dict, n_sig: np.ndarray, level: float, counts: np.ndarray,
           expo: np.ndarray, hom_rate: np.ndarray, few: np.ndarray, segs=None, expected=None) -> list[str]:
    """The evidence behind each sample flag, in words, with its size. The allele an offspring should lack in its
    homozygous blocks is named with both causes it can have (a few times its sibs' rate is also what an
    offspring with more genotype errors shows), up to ERROR_FOLD_MAX times its sibs' rate; heterozygous blocks
    off 1/2 are a second genome; more heterozygous segments or length than selfing leaves name the causes they can
    have. An offspring whose excess of the allele it should lack is significant but below MIXED_MIN_SHARE (few) is
    noted and not flagged."""
    out = []
    tot_c, tot_e = counts.sum(), expo.sum()
    het = pu["het_loci"].to_numpy(np.float64) if "het_loci" in pu.columns else None
    dec = pu["decoded_loci"].to_numpy(np.float64) if "decoded_loci" in pu.columns else None
    for i in range(len(pu)):
        words = []
        if pu["too_little_data"].iat[i]:
            share = pu["detect_share"].iat[i]
            words.append(f"so few reads that {'no crossover' if share <= 0 else f'only {share:.0%} of its crossovers'} "
                         "could be seen")
        if pu["mixed_sample"].iat[i]:
            hit = {k: np.isfinite(v[i]) and v[i] * n_sig[i] < level for k, v in signals.items()}
            if hit.get("hom"):
                exp_hom = hom_rate[i] * pu["hom_loci"].iat[i]
                unsure = pu["wrong_loci"].iat[i] < fc.ERROR_FOLD_MAX * exp_hom
                words.append(f"the allele it should lack shows at {pu['wrong_loci'].iat[i]:.0f} loci of its homozygous "
                             f"blocks where its sibs' genotype error gives {exp_hom:.0f}: a second genome"
                             + (", or more genotype errors than its sibs" if unsure else ""))
            if hit.get("balance"):
                off = pu["het_off_half"].iat[i] / max(pu["het_reads"].iat[i], 1) if "het_off_half" in pu.columns \
                    else np.nan
                words.append(f"the reads of its heterozygous blocks are off 1/2 (by {off:.2f} on average): a second "
                             "genome")
            if hit.get("het_all"):
                share = pu["het_morgans"].iat[i] / max(pu["seen_morgans"].iat[i], 1e-12)
                words.append(f"heterozygous over {share:.0%} of its genetic map, where the selfing of an F1 leaves "
                             "about half: reads of several plants (an almost empty library holds those of its "
                             "neighbors), or an F1")
            if hit.get("segments"):
                words.append(f"heterozygous in {pu['het_blocks'].iat[i]:.0f} segments ({het[i] / max(dec[i], 1):.0%} "
                             f"of its loci) where lines as inbred as this family keep {segs[1][i]:.1f} on average: "
                             "a second genome, an outcross, or a line selfed for far fewer generations")
        if pu["not_inbred"].iat[i]:
            k = int(pu["het_blocks"].iat[i])
            what = f"heterozygous in {k} segment{'s' if k != 1 else ''}"
            if expected is not None and np.isfinite(expected[i]):
                share = pu["het_morgans"].iat[i] / max(pu["seen_morgans"].iat[i], 1e-12)
                what += (f" over {share:.0%} of its genetic map, where lines as inbred as this family keep "
                         f"{expected[i]:.1%}")
            words.append(what + ": more heterozygous than any line of this family should be: an F1, an outcross, or "
                         "fewer generations of selfing"
                         + (", or a mixture of two sibs" if segs[2][i] >= _MIXTURE_P else ""))
        if few[i] and not pu["mixed_sample"].iat[i]:
            sibs = hom_rate[i] * pu["hom_loci"].iat[i]
            words.append(f"not flagged: the allele it should lack shows at {pu['wrong_loci'].iat[i]:.0f} loci of its "
                         f"homozygous blocks where its sibs' genotype error gives {sibs:.0f}, "
                         f"fewer than a second genome in {fc.MIXED_MIN_SHARE:.0%} of its reads would add")
        if pu["outlier_count"].iat[i]:
            exp = (tot_c - counts[i]) / max(tot_e - expo[i], 1e-300) * expo[i]
            words.append(f"{int(counts[i])} crossover{'' if counts[i] == 1 else 's'} where the family's rate gives "
                         f"{exp:.1f} at its exposure")
        out.append("; ".join(words))
    return out


def grid(positions_by_chrom: dict) -> dict:
    """Places per chromosome at which inheritance is compared: the given positions (e.g. the loci of the
    tracks), at most _GRID per chromosome, evenly spread over them."""
    out = {}
    for c, p in positions_by_chrom.items():
        p = np.unique(np.asarray(p, dtype=np.int64))
        if p.size > _GRID:
            p = p[np.linspace(0, p.size - 1, _GRID).astype(np.int64)]
        out[c] = p
    return out


def states_on_grid(blocks: pd.DataFrame, places: dict, units: list | None = None) -> dict:
    """{unit: int8 array}: the decoded state of each unit at every place of every (chromosome, track), from
    its blocks that reach LOD_MIN; -1 where no such block covers the place. Same order for every unit."""
    b = blocks[blocks["lod"] >= fc.LOD_MIN]
    codes = {s: i for i, s in enumerate(sorted(set(blocks["state"].astype(str))))}
    units = sorted(set(blocks["unit"].astype(str))) if units is None else list(units)
    keys = sorted({(str(c), str(t)) for c, t in zip(blocks["chrom"], blocks["track"])})
    parts = {u: [] for u in units}
    for c, t in keys:
        g = places.get(c, np.zeros(0, dtype=np.int64))
        sel = b[(b["chrom"].astype(str) == c) & (b["track"].astype(str) == t)]
        per = {u: np.full(g.size, -1, dtype=np.int8) for u in units}
        for u, s, e, st in zip(sel["unit"].astype(str), sel["start"], sel["end"], sel["state"].astype(str)):
            if u in per:
                per[u][np.searchsorted(g, s, side="left"):np.searchsorted(g, e, side="left")] = codes[st]
        for u in units:
            parts[u].append(per[u])
    return {u: (np.concatenate(v) if v else np.zeros(0, dtype=np.int8)) for u, v in parts.items()}


def sibs_alike_chance(segments: int, cross: str) -> float:
    """Chance that two sibs agree on `segments` independent segregating segments (crossover-delimited
    stretches of each track): 1/2 per segment for a two-state track (one meiosis, or a RIL line's homozygous
    states); 3/8 per segment for f2 dosages (both sibs 0, both 1 or both 2: 1/16 + 1/4 + 1/16)."""
    p0 = 3.0 / 8.0 if cross == "f2" else 0.5
    return float(p0 ** max(int(segments), 0))


def duplicates(states_by_unit: dict) -> list[tuple[str, str, float]]:
    """Candidate pairs for same_individual: samples whose decoded inheritance agrees at >= DUPLICATE_IDENTITY
    of the places both show (at least _MIN_SHARED places): [(sample, sample, identity)], each pair once, best
    first. A screen only: two libraries of one plant differ at a few places next to crossovers at most."""
    names = list(states_by_unit)
    if len(names) < 2:
        return []
    s = np.stack([np.asarray(states_by_unit[u], dtype=np.int8) for u in names])
    seen = (s >= 0).astype(np.float32)
    both = seen @ seen.T
    same = np.zeros_like(both)
    for c in np.unique(s[s >= 0]):
        a = (s == c).astype(np.float32)
        same += a @ a.T
    with np.errstate(invalid="ignore", divide="ignore"):
        ident = np.where(both > 0, same / both, 0.0)
    i, j = np.nonzero(np.triu((ident >= fc.DUPLICATE_IDENTITY) & (both >= _MIN_SHARED), k=1))
    out = [(names[a], names[b], float(ident[a, b])) for a, b in zip(i, j)]
    return sorted(out, key=lambda x: -x[2])


def same_individual(blocks: pd.DataFrame, a: str, b: str, cross: str) -> dict:
    """Whether samples a and b are one individual. (1) Nowhere does a block of one at LOD >= LOD_MIN contradict
    such a block of the other over more than SHORT_TRACT_BP (shorter disagreements are the same breakpoint
    placed by different reads). (2) The evidence against two sibs that happen to agree reaches LOD_MIN: lod =
    -log10 sibs_alike_chance(segments). segments = the stretches, cut at the crossovers of either, in which both
    samples show the same state, each by evidence of LOD_MIN of its own inside the stretch (a block's LOD spread
    evenly over it): agreement that a nearly empty library could not have contradicted counts nothing. (3) In a design
    that can be heterozygous, one of these stretches at least is homozygous: samples heterozygous everywhere (F1s,
    mixtures of several plants) all look alike. Returns {contradicted_bp, segments, chance, lod, verdict}: verdict
    'duplicate', 'possible' (no contradiction, but too little evidence) or 'different'."""
    bl = blocks[(blocks["lod"] >= fc.LOD_MIN) & blocks["unit"].astype(str).isin([a, b])]
    contradicted, segments, hom = 0, 0, 0
    for _, g in bl.groupby(["chrom", "track"], sort=False):
        (s, e, lod, st), (s2, e2, lod2, st2) = (
            (h["start"].to_numpy(np.int64), h["end"].to_numpy(np.int64), h["lod"].to_numpy(np.float64),
             h["state"].astype(str).to_numpy()) for h in (g[g["unit"].astype(str) == x] for x in (a, b)))
        shared = np.minimum(e[:, None], e2) - np.maximum(s[:, None], s2)
        same = st[:, None] == st2
        contradicted += int(shared[~same & (shared > fc.SHORT_TRACT_BP)].sum())
        shown = same & (shared > 0) & (np.minimum((lod / (e - s))[:, None], lod2 / (e2 - s2)) * shared
                                       >= fc.LOD_MIN * (1 - 1e-9))
        segments += int(shown.sum())
        hom += int((shown & ~np.isin(st, ("het", "1"))[:, None]).sum())
    chance = sibs_alike_chance(segments, cross) if segments else 1.0
    if contradicted > 0:
        verdict = "different"
    elif chance < 10.0 ** -fc.LOD_MIN and hom:
        verdict = "duplicate"
    else:
        verdict = "possible"
    return dict(contradicted_bp=contradicted, segments=segments, chance=chance, lod=-math.log10(chance),
                verdict=verdict)


# ---------------------------------------------------------------------------------------------------
# segregation

def segregation(blocks: pd.DataFrame, windows: pd.DataFrame, cross: str, units: list | None = None) -> pd.DataFrame:
    """Offspring classes at the midpoint of every window (chrom, start, end; 0-based half-open) per track,
    from the decoded blocks that reach LOD_MIN, and a test of the Mendelian ratio: two-sided exact binomial
    of a against b at 1/2; f2: chi-square of the three dosage classes against 1:2:1 (2 df). share_a is the
    share of a alleles (f2: of dosage-0 alleles). units: the offspring to count (default all)."""
    b = blocks[blocks["lod"] >= fc.LOD_MIN]
    if units is not None:
        b = b[b["unit"].astype(str).isin(set(map(str, units)))]
    rows = []
    for chrom, wg in windows.groupby(windows["chrom"].astype(str), sort=False):
        bc = b[b["chrom"].astype(str) == chrom]
        for track, bt in bc.groupby(bc["track"].astype(str), sort=False):
            s, e, st = bt["start"].to_numpy(np.int64), bt["end"].to_numpy(np.int64), bt["state"].astype(str).to_numpy()
            for w0, w1 in zip(wg["start"].to_numpy(np.int64), wg["end"].to_numpy(np.int64)):
                mid = (w0 + w1) // 2
                here = st[(s <= mid) & (e > mid)]
                if cross == "f2":
                    na, nh, nb = int((here == "0").sum()), int((here == "1").sum()), int((here == "2").sum())
                else:
                    na, nh, nb = int((here == "a").sum()), int((here == "het").sum()), int((here == "b").sum())
                tot = na + nh + nb
                if tot == 0:
                    continue
                if cross == "f2":
                    share = (2 * na + nh) / (2 * tot)
                    p = float(stats.chisquare([na, nh, nb], tot * np.array([0.25, 0.5, 0.25])).pvalue)
                else:
                    share = na / (na + nb) if na + nb else np.nan
                    p = float(stats.binomtest(na, na + nb, 0.5).pvalue) if na + nb else np.nan
                rows.append((chrom, int(w0), int(w1), track, na, nb, share, p, nh))
    return pd.DataFrame(rows, columns=SEGREGATION_COLUMNS)
