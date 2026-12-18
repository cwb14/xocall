"""Checks of the markers against the reads: markers whose allele balance differs from their neighbors',
markers that disagree with the reads around them, the spread of the miscall rate between reads, and sites
where more reads switch than any hotspot explains (phase errors, marker or assembly artifacts).

The read alleles come in the compact layout of the allele caches: off (offsets of each read's markers), idx
(marker index on the chromosome, ascending within a read) and allele (0 = a1, 1 = a2). Markers of one read
in one phase set form a segment; markers of different phase sets are never compared.
"""
import numpy as np
from scipy import stats
from scipy.special import gammaln

from . import _constants as K

_EXACT_POINTS = 2_000_000      # table points per batch of the exact balance test (temporary arrays: ~100 bytes each)
_SLACK = 1 + 1e-6               # the screening bound equals the p-value in some tables, and log-gamma sums of tens of
                               # millions of reads round it up by up to 2.4e-7 of its value
_EM_ROUNDS = 100                # rounds of the mixture of one_allele_share: its share then changes by far less than a percent
_THETA_MAX = 50.0              # log odds ratios used in the screening bound are clipped here (any value keeps it valid)


def _elements(off: np.ndarray, use: np.ndarray, idx: np.ndarray, keep: np.ndarray | None):
    """Marker elements of the reads selected by `use` (and of the markers kept): element indices and read
    numbers."""
    n = np.diff(off)
    rid = np.repeat(np.arange(n.size, dtype=np.int64), n)
    sel = use[rid]
    if keep is not None:
        sel &= keep[idx]
    el = np.flatnonzero(sel)
    return el, rid[el]


def two_alleles(off: np.ndarray, idx: np.ndarray, allele: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The layout (off, idx, allele) without the markers where a read shows a base of neither parent."""
    k = allele < 2
    return np.r_[0, np.cumsum(k)][off], idx[k], allele[k]


def _segments(rid: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """True where a new segment starts (a new read, or a change of phase set within a read)."""
    new = np.ones(rid.size, dtype=bool)
    new[1:] = (rid[1:] != rid[:-1]) | (ps[1:] != ps[:-1])
    return new


def marker_counts(off, idx, allele, ps, use, keep=None) -> tuple[int, np.ndarray, np.ndarray]:
    """Per marker: reads that test it and reads that disagree. A read tests a marker when the majority
    allele of its other markers to the left (in the same segment) and the majority to the right agree; it
    disagrees when the marker shows the other allele. A crossover read never disagrees by its switch (the
    two sides differ, or the marker sits on the majority's side), nor does a run of bad markers hide
    itself, as long as most of a read's markers are good. Returns (first marker index, tested,
    disagreeing), the arrays covering marker indices first .. first + len - 1."""
    el, rid = _elements(off, use, idx, keep)
    if el.size == 0:
        return 0, np.zeros(0, np.int64), np.zeros(0, np.int64)
    i = idx[el].astype(np.int64)
    s = np.where(allele[el] == 0, 1, -1).astype(np.int64)
    new = _segments(rid, ps[i])
    first = np.flatnonzero(new)
    last = np.r_[first[1:], el.size]
    seg = np.cumsum(new) - 1
    cs = np.r_[0, np.cumsum(s)]
    j = np.arange(el.size)
    left = np.sign(cs[j] - cs[first[seg]])
    right = np.sign(cs[last[seg]] - cs[j + 1])
    tested = (left == right) & (left != 0)
    dis = tested & (s != left)
    lo = int(i.min())
    size = int(i.max()) - lo + 1
    return lo, np.bincount(i[tested] - lo, minlength=size), np.bincount(i[dis] - lo, minlength=size)


def triplet_counts(off, idx, allele, pos, ps, use, keep=None) -> tuple[np.ndarray, np.ndarray]:
    """Per read: (minority loci, loci with agreeing flanks) over non-overlapping triplets of neighboring
    loci of each segment: loci 0-1-2, 3-4-5, and so on (markers closer than LOCUS_GAP_BP are one locus,
    with their majority allele; ties are dropped, as call.collapse does). Disjoint triplets are
    independent given the read's miscall rate e, so among the triplets whose flanks agree the minority
    count is binomial in q(e) = e(1-e) / ((1-e)^2 + e^2); a crossover or a chimera junction never makes a
    minority. Reads not in `use` get 0, 0."""
    nreads = off.size - 1
    el, rid = _elements(off, use, idx, keep)
    zero = np.zeros(nreads, np.int64)
    if el.size == 0:
        return zero, zero.copy()
    i = idx[el].astype(np.int64)
    a = allele[el].astype(np.int64)
    x = pos[i]
    seg_new = _segments(rid, ps[i])
    loc_new = seg_new.copy()
    loc_new[1:] |= np.diff(x) >= K.LOCUS_GAP_BP
    lid = np.cumsum(loc_new) - 1
    ones = np.bincount(lid, weights=a)
    cnt = np.bincount(lid)
    ok = 2 * ones != cnt
    la = (2 * ones > cnt)[ok]
    lseg = (np.cumsum(seg_new) - 1)[loc_new][ok]
    lrid = rid[loc_new][ok]
    if la.size == 0:
        return zero, zero.copy()
    snew = np.ones(la.size, dtype=bool)
    snew[1:] = lseg[1:] != lseg[:-1]
    sstart = np.flatnonzero(snew)
    sid = np.cumsum(snew) - 1
    t = np.arange(la.size) - sstart[sid]
    slen = np.diff(np.r_[sstart, la.size])[sid]
    c = np.flatnonzero((t % 3 == 1) & (t + 1 < slen))
    agree = la[c - 1] == la[c + 1]
    minority = agree & (la[c] != la[c - 1])
    k = np.bincount(lrid[c], weights=minority, minlength=nreads).astype(np.int64)
    n = np.bincount(lrid[c], weights=agree, minlength=nreads).astype(np.int64)
    return k, n


def count_pairs(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Distinct (k, n) pairs with n > 0 and their number of reads: an array of rows (k, n, reads)."""
    m = n > 0
    if not m.any():
        return np.zeros((0, 3), np.int64)
    pairs, counts = np.unique(np.column_stack([k[m], n[m]]), axis=0, return_counts=True)
    return np.column_stack([pairs, counts]).astype(np.int64)


def merge_pairs(tables: list[np.ndarray]) -> np.ndarray:
    """Sum count_pairs tables."""
    t = [x for x in tables if x.size]
    if not t:
        return np.zeros((0, 3), np.int64)
    allp = np.concatenate(t)
    pairs, inv = np.unique(allp[:, :2], axis=0, return_inverse=True)
    return np.column_stack([pairs, np.bincount(inv.ravel(), weights=allp[:, 2]).astype(np.int64)])


def allele_counts(off: np.ndarray, idx: np.ndarray, allele: np.ndarray, n_markers: int, use: np.ndarray,
                  keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per marker (n_markers of them, indices into idx): reads showing either allele, and of them reads
    showing a2. Reads outside `use` and markers outside `keep` are not counted."""
    reads = np.repeat(np.arange(use.size), np.diff(off))
    m = use[reads]
    if keep is not None:
        m &= keep[idx]
    i = idx[m]
    return (np.bincount(i, minlength=n_markers).astype(np.int64),
            np.bincount(i, weights=allele[m], minlength=n_markers).astype(np.int64))


def one_allele_share(n: np.ndarray, k2: np.ndarray, block: np.ndarray, error: float) -> float:
    """Share of the markers at which the pool shows one allele only, from the reads at each marker (n, k2 of them a2): a
    mixture, fitted by EM, of markers with both alleles, at the share of a2 of their block (block: a number per marker;
    segregation distortion moves whole regions), and markers where every read but for miscalls (error) shows a1, or a2.
    At a low depth a marker can show one allele by chance, which the mixture allows for."""
    m = n > 0
    if not m.any():
        return 0.0
    n, k2, (_, block) = n[m].astype(np.float64), k2[m].astype(np.float64), np.unique(block[m], return_inverse=True)
    binom = lambda p: k2 * np.log(p) + (n - k2) * np.log1p(-p)
    only = np.stack([binom(error), binom(1 - error)])
    s, w = np.full(block.max() + 1, 0.5), np.array([0.8, 0.1, 0.1])
    for _ in range(_EM_ROUNDS):
        x = np.log(w)[:, None] + np.vstack([binom(np.clip(s, error, 1 - error)[block]), only])
        x = np.exp(x - x.max(axis=0))
        x /= x.sum(axis=0)
        s = (np.bincount(block, weights=x[0] * k2) + 0.5) / (np.bincount(block, weights=x[0] * n) + 1)
        w = np.maximum(x.mean(axis=1), 1e-12)
    return float(w[1] + w[2])


def _side_sums(key: np.ndarray, x: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Sums of x over the markers in [key - width, key) and in (key, key + width] (key sorted)."""
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(key.size)
    left = c[i] - c[np.searchsorted(key, key - width, side="left")]
    right = c[np.searchsorted(key, key + width, side="right")] - c[i + 1]
    return left, right


def _by_phase_set(pos: np.ndarray, ps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(order of a chromosome's markers by phase set, then position; their sorted keys for _side_sums, phase sets so
    far apart that no side sum mixes two of them)."""
    o = np.lexsort((pos, ps))
    g = np.cumsum(np.r_[True, ps[o][1:] != ps[o][:-1]]) - 1 if pos.size else np.zeros(0, np.int64)
    lo = int(pos.min()) if pos.size else 0
    gap = (int(pos.max()) - lo if pos.size else 0) + 2 * K.ALLELE_BALANCE_BP + 1
    if pos.size and (int(g[-1]) + 1) * gap >= 2 ** 62:
        raise ValueError("allele_balance: too many phase sets for one chromosome")
    return o, g * gap + (pos[o] - lo)


def side_shares(pos: np.ndarray, ps: np.ndarray, n: np.ndarray, k2: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per side of every marker of a chromosome, (reads on parent 2, reads) summed over the markers within
    ALLELE_BALANCE_BP in its phase set."""
    o, key = _by_phase_set(np.asarray(pos, np.int64), np.asarray(ps, np.int64))
    out = [(np.empty(pos.size), np.empty(pos.size)) for _ in range(2)]
    for j, x in enumerate((k2, n)):
        for side, v in zip(out, _side_sums(key, x[o], K.ALLELE_BALANCE_BP)):
            side[j][o] = v
    return out


def _lchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def balance_bound(k, n, kk, nn, up=0.0, down=0.0) -> np.ndarray:
    """A lower bound on balance_p (same arguments), cheap enough for every marker, so that only markers
    that could be dropped get the exact test. Upper tail P_psi(X >= k), psi the odds ratio of s + up
    against s: (1) it only shrinks when psi is lowered to any psi' <= psi (Fisher's noncentral
    hypergeometric is stochastically increasing in its odds ratio); (2) it holds the point P_psi'(X = k);
    (3) that point is at least P_1(X = k) psi'^k / (1 - pi + pi psi')^n, pi = (k + kk) / (n + nn), since a
    sample drawn without replacement has a moment generating function no larger than one drawn with
    replacement (Hoeffding 1963, theorem 4). psi' is the value making (3) largest (the marker's own odds
    ratio from the binomial, when below psi); the lower tail alike, and the bound is twice the smaller.
    Without a tolerance it is twice the point probability of the table. NaN where nn = 0."""
    k, n, kk, nn = (np.asarray(v, dtype=np.float64) for v in (k, n, kk, nn))
    up = np.broadcast_to(np.asarray(up, dtype=np.float64), k.shape)
    down = np.broadcast_to(np.asarray(down, dtype=np.float64), k.shape)
    lp = _lchoose(n, k) + _lchoose(nn, kk) - _lchoose(n + nn, k + kk)
    s = (kk / np.maximum(nn, 1)).ravel()
    hi = _log_or(s, up.ravel()).reshape(k.shape)
    lo = _log_or(s, -down.ravel()).reshape(k.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        pi = (k + kk) / (n + nn)
        own = np.log(k / (n - k)) - np.log(pi / (1 - pi))
        lpi, lqi = np.log(pi), np.log1p(-pi)
    own = np.clip(np.nan_to_num(own, nan=0.0), -_THETA_MAX, _THETA_MAX)

    def tilt(t):
        return k * t - n * np.logaddexp(lqi, lpi + t)

    lb = lp + np.minimum(tilt(np.minimum(hi, own)), tilt(np.maximum(lo, own)))
    return np.where(nn > 0, np.minimum(1.0, 2 * np.exp(lb)), np.nan)


def _log_or(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    """log odds ratio of share s + d against share s (d = 0: 0; beyond 0 or 1: -inf or +inf)."""
    t = s + d
    out = np.zeros(s.size)
    move = d != 0
    hi, lo = move & ((t >= 1) | (s <= 0)) & (d > 0), move & ((t <= 0) | (s >= 1)) & (d < 0)
    mid = move & ~hi & ~lo
    out[hi], out[lo] = np.inf, -np.inf
    out[mid] = np.log(t[mid] / (1 - t[mid])) - np.log(s[mid] / (1 - s[mid]))
    return out


def _lse(w: np.ndarray, starts: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """log of the sum of exp(w) over each segment (segments start at `starts`; seg: segment of each w)."""
    m = np.maximum.reduceat(w, starts)
    ok = np.isfinite(m)
    base = np.where(ok, m, 0.0)
    with np.errstate(divide="ignore"):
        return np.where(ok, base + np.log(np.add.reduceat(np.exp(w - base[seg]), starts)), -np.inf)


def balance_p(k, n, kk, nn, up=0.0, down=0.0) -> np.ndarray:
    """Exact two-sided p-value that the marker's a2 share (k of n reads) lies within [s - down, s + up] of
    its side's share s (kk of nn reads): Fisher's noncentral hypergeometric distribution of k given the
    margins, at the odds ratios of s + up and s - down against s; twice the smaller tail. Without a
    tolerance (up = down = 0) this is the exact test of two proportions (hypergeometric). Sums are taken
    over every table with the same margins, in log space, so tiny tails stay exact. NaN where nn = 0."""
    k, n, kk, nn = (np.asarray(v, dtype=np.int64).ravel() for v in (k, n, kk, nn))
    up = np.broadcast_to(np.asarray(up, dtype=np.float64), k.shape).ravel()
    down = np.broadcast_to(np.asarray(down, dtype=np.float64), k.shape).ravel()
    p = np.full(k.size, np.nan)
    todo = np.flatnonzero(nn > 0)
    if todo.size == 0:
        return p
    tot = k + kk
    lo_x = np.maximum(0, tot - nn)
    size = np.minimum(n, tot) - lo_x + 1
    s = kk / np.maximum(nn, 1)
    lu, ld = _log_or(s, up), _log_or(s, -down)
    at = 0
    while at < todo.size:                     # batches of about _EXACT_POINTS table points
        stop = at + max(1, int(np.searchsorted(np.cumsum(size[todo[at:]]), _EXACT_POINTS, side="right")))
        b = todo[at:stop]
        at = stop
        sz = size[b]
        starts = np.cumsum(sz) - sz
        seg = np.repeat(np.arange(b.size), sz)
        x = lo_x[b][seg] + np.arange(int(sz.sum())) - starts[seg]
        nb, tb, nnb = n[b][seg], tot[b][seg], nn[b][seg]
        w0 = -(gammaln(x + 1) + gammaln(nb - x + 1) + gammaln(tb - x + 1) + gammaln(nnb - tb + x + 1))
        kb = k[b][seg]

        def tail(lpsi, upper):
            fin = np.isfinite(lpsi)
            w = w0 + x * np.where(fin, lpsi, 0.0)[seg]
            t = _lse(np.where(x >= kb if upper else x <= kb, w, -np.inf), starts, seg) - _lse(w, starts, seg)
            return np.where(fin, t, 0.0)          # an odds ratio of 0 or infinity puts all weight in the tail

        lt = np.minimum(tail(lu[b], True), tail(ld[b], False))
        p[b] = np.minimum(1.0, 2 * np.exp(lt))
    return p


def _tolerance(s: np.ndarray, err: float) -> tuple[np.ndarray, np.ndarray]:
    """How far above and below the side's a2 share s a marker's share may lie when the marker is miscalled
    at most MARKER_ERROR_FOLD x err in the reads of either haplotype: the reads of one haplotype at that
    rate and those of the other at 0 (with the neighbors at err)."""
    f = K.MARKER_ERROR_FOLD - 1
    return err * ((1 - s) * f + s), err * (s * f + (1 - s))


def _screen(bound: np.ndarray, tau: float) -> np.ndarray:
    """The markers whose p-value may lie below tau, from their screening bounds: the ones to test exactly."""
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(bound < tau * _SLACK)


def allele_balance(chroms: list, err: float = 0.0) -> list:
    """Markers whose allele balance differs from that of their neighbors. chroms: per chromosome (pos
    sorted, ps phase sets, n reads showing either allele, k2 reads showing a2; pool samples). err: the
    reads' miscall rate per locus, which sets how far a marker's share may lie from its neighbors' before
    it matters to a call (_tolerance, MARKER_ERROR_FOLD; 0: no tolerance). Each marker is compared with the
    pooled counts of the markers within ALLELE_BALANCE_BP on each side in its phase set (balance_p per
    side). Its p-value is the larger of the two (the one side when the other has no counts), so a marker
    is dropped only when it differs from both sides: a true marker agrees with at least one side even at
    the edge of a region of segregation distortion. Drop: p below ALLELE_BALANCE_ALPHA over the markers
    tested (Bonferroni over all chromosomes). Only markers whose screening bound (balance_bound, a proven
    lower bound on the p-value) lies below that threshold get the exact test. The dropped markers then
    leave the neighbors' counts and every marker is tested again, so that a marker beside an artifact is
    judged against clean neighbors; this repeats until the dropped set no longer changes (or comes back to
    an earlier one, which ends it as well). Returns per chromosome (dropped mask, p-values: exact where the
    marker could be dropped, elsewhere the screening bound, NaN where untested; expected a2 count from the
    counts of both sides)."""
    state = []
    for pos, ps, n, k2 in chroms:
        pos, ps = np.asarray(pos, np.int64), np.asarray(ps, np.int64)
        n, k2 = np.asarray(n, np.int64), np.asarray(k2, np.int64)
        state.append((n, k2, *_by_phase_set(pos, ps)))
    drop = [np.zeros(x[0].size, bool) for x in state]
    m = None
    seen = set()
    while True:
        sides = []
        for c, (n, k2, o, key) in enumerate(state):
            act = ~drop[c]
            sums = []
            for v in (n * act, k2 * act):
                left, right = (np.empty(n.size, np.int64) for _ in range(2))
                left[o], right[o] = _side_sums(key, v[o], K.ALLELE_BALANCE_BP)
                sums.append((left, right))
            (ln, rn), (lk, rk) = sums
            tol = [_tolerance(kk / np.maximum(nn, 1), err) for kk, nn in ((lk, ln), (rk, rn))]
            with np.errstate(invalid="ignore"):
                bound = np.fmax(balance_bound(k2, n, lk, ln, *tol[0]), balance_bound(k2, n, rk, rn, *tol[1]))
            bound[n == 0] = np.nan
            sides.append((ln, rn, lk, rk, bound, tol))
        if m is None:
            m = int(sum((~np.isnan(x[4])).sum() for x in sides))
        tau = K.ALLELE_BALANCE_ALPHA / max(m, 1)
        nxt, pv, ex = [], [], []
        for (n, k2, _, _), (ln, rn, lk, rk, bound, tol) in zip(state, sides):
            p = bound.copy()
            cand = _screen(bound, tau)
            if cand.size:
                pp = [balance_p(k2[cand], n[cand], kk[cand], nn[cand], up[cand], down[cand])
                      for (kk, nn), (up, down) in zip(((lk, ln), (rk, rn)), tol)]
                p[cand] = np.fmax(*pp)
            with np.errstate(invalid="ignore"):
                nxt.append(p < tau)
            pv.append(p)
            ex.append(n * (lk + rk) / np.maximum(ln + rn, 1))
        key = b"".join(np.packbits(x).tobytes() for x in nxt)
        if all((a == b).all() for a, b in zip(nxt, drop)) or key in seen:
            return list(zip(nxt, pv, ex))
        seen.add(key)
        drop = nxt


def bad_markers(tested: np.ndarray, disagree: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Markers whose disagreement exceeds what MARKER_ERROR_FOLD times the miscall rate explains: one-sided
    binomial test of `disagree` out of `tested` at rate MARKER_ERROR_FOLD x expected / tested (the null:
    no worse than that), Bonferroni over the markers tested (tested > 0) at MARKER_ALPHA. Returns (dropped
    mask, p-values; 1 where untested)."""
    tested = np.asarray(tested, dtype=np.int64)
    disagree = np.asarray(disagree, dtype=np.int64)
    p = np.ones(tested.size)
    t = tested > 0
    m = int(t.sum())
    if m == 0:
        return np.zeros(tested.size, dtype=bool), p
    rate = np.clip(K.MARKER_ERROR_FOLD * np.asarray(expected, dtype=np.float64)[t] / tested[t], 1e-12, 1.0)
    p[t] = stats.binom.sf(disagree[t] - 1, tested[t], rate)
    return p < K.MARKER_ALPHA / m, p


# ---------------------------------------------------------------- recurrent switches

def site_test(k, n, width, rho) -> tuple[np.ndarray, np.ndarray]:
    """One-sided exact binomial p-value of k switching reads among n spanning reads against the most one
    site can carry: share = rho x width + HOTSPOT_MAX_CM / 100 (rho: crossovers per bp of read window;
    width: mean interval width of the site's reads, since every interval holding the site collects
    switches from a stretch that wide), at most 1/2. Returns (p-values, that largest share)."""
    k = np.asarray(k, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    share = np.minimum(0.5, float(rho) * np.maximum(np.asarray(width, dtype=np.float64), 1.0)
                       + K.HOTSPOT_MAX_CM / 100.0)
    return stats.binom.sf(k - 1, n, share), share


def site_background(total: float, here, span: float, k, n, width) -> float:
    """Crossovers per bp of read window away from recurrent sites: total switching reads of the sample over its
    span, less those at sites (here: per site) that have two or more switching reads and p below SITE_ALPHA each
    (site_test). Their reads are taken out and the sites tested again at the lower rate until no further site drops
    out: recurrent artifacts raise the fitted rate, and at that rate more switching reads would pass."""
    here, two = np.asarray(here, dtype=np.float64), np.asarray(k) >= 2
    out = np.zeros(here.size, dtype=bool)
    while span > 0:
        rho = max(0.0, float(total) - float(here[out].sum())) / span
        more = out | (two & (site_test(k, n, width, rho)[0] < K.SITE_ALPHA))
        if (more == out).all():
            return rho
        out = more
    return 0.0


def site_flags(k, p) -> tuple[np.ndarray, int]:
    """Flagged sites: p below SITE_ALPHA over the number of sites tested (every cluster of called reads is
    a site tested; Bonferroni), and two or more switching reads (one read alone cannot recur). Returns
    (flagged mask, number tested)."""
    k = np.asarray(k, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    m = int(k.size)
    return (k >= 2) & (p < K.SITE_ALPHA / max(m, 1)), m


def clusters(start: np.ndarray, end: np.ndarray):
    """Group crossover intervals [start, end] (switch positions start <= x <= end) that overlap or touch,
    directly or through others; touching intervals (one ends at a marker, the next starts right after it)
    differ only in which side of that marker the switch lies, as when one read misreads it. Returns
    (cluster id per interval, and per cluster the common stretch [a, b] held by the most intervals, the
    number k of intervals that hold or touch it, and whether each interval holds or touches it). Cluster
    ids follow the order of the start positions."""
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    n = start.size
    if n == 0:
        z = np.zeros(0, np.int64)
        return z, z.copy(), z.copy(), z.copy(), np.zeros(0, bool).reshape(0)
    o = np.lexsort((end, start))
    s, e = start[o], end[o]
    reach = np.maximum.accumulate(e)
    new = np.ones(n, dtype=bool)
    new[1:] = s[1:] > reach[:-1] + 1
    cid_sorted = np.cumsum(new) - 1
    cid = np.empty(n, np.int64)
    cid[o] = cid_sorted
    bounds = np.r_[np.flatnonzero(new), n]
    nc = bounds.size - 1
    a, b = np.empty(nc, np.int64), np.empty(nc, np.int64)
    for c in range(nc):
        lo, hi = bounds[c], bounds[c + 1]
        if hi - lo == 1:
            a[c], b[c] = s[lo], e[lo]
            continue
        pts = np.r_[s[lo:hi], e[lo:hi] + 1]
        dv = np.r_[np.ones(hi - lo, np.int64), -np.ones(hi - lo, np.int64)]
        q = np.lexsort((dv, pts))                        # ends before starts at one position
        pts, dv = pts[q], dv[q]
        up, first = np.unique(pts, return_index=True)
        depth = np.cumsum(np.add.reduceat(dv, first))
        j = int(np.argmax(depth[:-1])) if up.size > 1 else 0
        a[c], b[c] = up[j], up[j + 1] - 1
    holds = (start <= b[cid] + 1) & (end >= a[cid] - 1)
    k = np.bincount(cid, weights=holds, minlength=nc).astype(np.int64)
    return cid, a, b, k, holds


def spanning(u: np.ndarray, v: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of windows [u, v) (switch positions u .. v - 1) that hold the whole stretch [a, b], for each
    stretch: u <= a and v > b, counted as #(u <= a) - #(v <= b) + #(a < u, v <= b)."""
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if u.size == 0 or a.size == 0:
        return np.zeros(a.size, np.int64)
    o = np.argsort(u, kind="stable")
    us, vu = u[o], v[o]
    vs = np.sort(v)
    n_u = np.searchsorted(us, a, side="right")
    n_v = np.searchsorted(vs, b, side="right")
    i0, i1 = n_u, np.searchsorted(us, b, side="right")          # windows starting in (a, b]
    cnt = np.maximum(i1 - i0, 0)
    inside = np.zeros(a.size, np.int64)
    if cnt.sum():
        rep = np.repeat(np.arange(a.size), cnt)
        j = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(i0, cnt)
        inside = np.bincount(rep, weights=vu[j] <= b[rep], minlength=a.size).astype(np.int64)
    return (n_u - n_v + inside).astype(np.int64)


def phase_set_breaks(pos: np.ndarray, ps: np.ndarray, breaks) -> np.ndarray:
    """Phase sets with a break before each position in `breaks`: markers at or after a break start a new
    set, named by the 1-based position of its first marker (as a VCF PS); markers before the first break
    keep theirs."""
    pos = np.asarray(pos, dtype=np.int64)
    ps = np.asarray(ps, dtype=np.int64)
    br = np.unique(np.asarray(breaks, dtype=np.int64))
    if br.size == 0 or pos.size == 0:
        return ps.copy()
    block = np.searchsorted(br, pos, side="right")
    out = ps.copy()
    moved = np.flatnonzero(block > 0)
    if moved.size:
        key = np.column_stack([ps[moved], block[moved]])
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        out[moved] = pos[moved][first][inv.ravel()] + 1
    return out


def site_text(k: int, n: int, share: float, p: float, m: int) -> str:
    """'k of n reads switch, ...' for logs and notes."""
    return (f"{k} of {n} spanning reads switch or lean toward a switch, more than the {share:.3g} "
            f"one site can carry (background over "
            f"the interval plus a {K.HOTSPOT_MAX_CM:g}-cM hotspot): binomial p = {p:.3g}, Bonferroni over {m:,} "
            f"site{'s' if m != 1 else ''} tested")
