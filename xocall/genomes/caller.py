"""Haplotype-state caller along a pairwise comparison, on callable coordinates.

Model: SNVs are a Poisson process whose rate is set by a hidden state, "identical" (I: recent coalescence
plus assembly error) or "divergent" (D: founder-level divergence), and within each state by a rate class.
The pair's SNV counts over callable windows are fitted as a mixture of two log-normal rate distributions
(the identical and the divergent component). A pair can be a mosaic only when two components beat one by
LOD >= MOSAIC_MIN_LOD (the BIC margin counted on the effective number of independent windows: N / tau, tau
the autocorrelation time along the reference of what the two components leave unexplained), are separated
(Ashman's D), and cross at a window-scale valley v, where a window looks equally like either (valley). Each
component is discretized into a few rate classes (Gauss-Hermite nodes and weights; as many as it takes for the
calls to settle, pairs._decode), none on the
other state's side of v (emission_model); within a state the class is redrawn about once per window (the scale
at which the mixture describes rates).
Blocks (segment.py, exact): the best path of a unit through the two states, in which every switch costs the
minimum LOD, cuts it into stretches; a stretch is thus divergent when divergent classes explain it better than
identical ones do, and is supported against leaving it out by that LOD for each switch it adds. The blocks are the
cuts at switches of the path that hold at least lmin callable bases each (set by the caller: longer than nearly
all genes, so a conserved gene cannot make an I block, and far above non-crossover conversion tracts) and agree
with the path at the most bases; a shorter stretch lies inside a block.
The mixture is refitted on windows that lie inside the blocks, away from the switches, and the blocks are found
again, until it is stable (fit_class_model): a window across a switch mixes the two states. On the same windows
the contrast of the two classes is measured (class_contrast), which decides whether the lower one is identical
by recent ancestry (contrast).
Two haplotypes without recent shared ancestry can still have a common ancestor young enough for few SNVs, so a low
rate alone does not make a block identical. The rates and lengths of all identical blocks of a pair are therefore
looked at together (fit_ancestry): recent ancestry gives a peak of rates, older ancestry an even spread above it. A
block more likely of the second kind, or one whose whole rate lies on the other side of v, keeps its place, but its
switches are flagged (block_doubts) and count nowhere.
v and the observed SNV rates of the identical and divergent blocks (rate_i, rate_d) are reported.
No annotation is read.
A switch is a boundary between two blocks of one unit. Switch interval: the support interval of the junction, i.e.
every junction position within lmin callable bases of the decoded boundary whose log-likelihood (each side at its
local SNV rate, over those lmin bases) lies within SUPPORT_LOD of the best, on the reference: from just after the
last callable base before the leftmost such position to the rightmost such position.
"""
import logging
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaincc, gammaincinv, gammaln, logsumexp, ndtri

from . import _constants as K
from . import segment as G

log = logging.getLogger("xocall")


def emission_model(mu, s2, v, W=K.WINDOW_BP, n=None):
    """Class emission model of the two states from the fitted count mixture (natural-log rate components
    N(mu_k, s2_k), identical first): each component discretized at n Gauss-Hermite nodes (the fewest of
    EMISSION_CLASSES unless given; class rates e^node, class weights the normalized Gauss-Hermite weights). v: the
    rate per bp at which a window looks like either state (the valley); a class beyond it, on the other state's side, is put at v, since a
    stretch at such a rate belongs to the other state: the spread of a component wide from windows across switches
    would otherwise give the identical state a class among the divergent ones. Within a state the class is
    redrawn by its weight once per W callable bases on average: the mixture was fitted with the rate
    constant within a window of W bases, so that is the scale on which it describes rate variation.
    Returns a dict of lists (JSON-ready): rates, weights, state (0 = I, 1 = D), class_switch (per bp)."""
    x, wt = np.polynomial.hermite.hermgauss(int(n or K.EMISSION_CLASSES[0]))
    rates, weights, state = [], [], []
    for k in range(2):
        r = np.exp(mu[k] + math.sqrt(2.0 * s2[k]) * x)
        rates += (np.minimum(r, v) if k == 0 else np.maximum(r, v)).tolist()
        weights += (wt / math.sqrt(math.pi)).tolist()
        state += [k] * x.size
    return dict(rates=rates, weights=weights, state=state, class_switch=1.0 / W)


def _spectral(lam, w, c_in):
    """Spectral form of one state's class process: class b is entered at rate c_in x w_b (w normalized), and
    an SNV ends a gap at the class rate lam. The process is reversible with stationary distribution w, so its
    generator G is similar to the symmetric S G S^-1, S = diag(sqrt(w)). Returns (ev, U, s), ev ascending."""
    w = w / w.sum()
    Q = c_in * np.tile(w, (w.size, 1))
    np.fill_diagonal(Q, 0.0)
    G_ = Q - np.diag(Q.sum(axis=1) + lam)
    s = np.sqrt(w)
    ev, U = np.linalg.eigh(s[:, None] * G_ / s[None, :])
    return ev, np.ascontiguousarray(U), s


def segment_model(emission, lod) -> G.Model:
    """The rate classes of an emission model (emission_model) as segment.py takes them, with LOD lod as the cost of a
    switch."""
    state = np.asarray(emission["state"], dtype=np.int64)
    lam, w = (np.stack([np.asarray(emission[x], dtype=np.float64)[state == k] for k in range(2)])
              for x in ("rates", "weights"))
    w = w / w.sum(axis=1, keepdims=True)
    ev, U, s = (np.ascontiguousarray(np.stack(x)) for x in
                zip(*(_spectral(lam[k], w[k], float(emission["class_switch"])) for k in range(2))))
    return G.Model(lam, np.log(w), ev, U, s, float(lod) * math.log(10))


def to_callable(pos, starts, cum):
    """Reference position (inside a callable interval) to callable coordinate; cum = iv_cum(starts, ends)."""
    i = np.searchsorted(starts, pos, side="right") - 1
    return cum[i] + (pos - starts[i])


def to_ref(u, starts, cum):
    """Callable coordinate to reference position; u == total maps to the end of the last interval."""
    u = np.asarray(u, dtype=np.int64)
    j = np.searchsorted(cum, u, side="right") - 1
    j = np.minimum(j, starts.size - 1)
    return starts[j] + (u - cum[j])


def _support(cur, u, lmin, drop=K.SUPPORT_LOD):
    """Support interval of the junction at each boundary between adjacent blocks (cur: int64 (m, 3) of
    callable start, end, label). The junction x is the callable coordinate of the first base of the right
    block. Over the callable bases within lmin of the decoded boundary (and inside the two blocks), each
    side has its local SNV rate (SNVs + 0.5 over its callable bases in that window): the rate next to the
    junction, which is what places it, rather than the block's average. The log-likelihood of x is
    j ln(r_a / r_b) + (r_b - r_a) x + const (j = SNVs left of x): linear between SNVs. The interval holds
    every x whose log-likelihood lies within drop (LOD, log10) of the best. Returns (x_lo, x_hi), inclusive,
    int64 arrays of length m - 1; with an array of drops, arrays (drops, m - 1)."""
    nb = cur.shape[0] - 1
    if nb <= 0:
        shape = (0,) if np.ndim(drop) == 0 else (np.size(drop), 0)
        return np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    b = cur[1:, 0]
    w0 = np.maximum(cur[:-1, 0], b - lmin)                  # data window [w0, w1) of each boundary
    w1 = np.minimum(cur[1:, 1], b + lmin)
    i0 = np.searchsorted(u, w0, side="left")
    ib = np.searchsorted(u, b, side="left")
    m = np.searchsorted(u, w1, side="left") - i0           # SNVs in each window
    ra = (ib - i0 + 0.5) / (b - w0)
    rb = (i0 + m - ib + 0.5) / (w1 - b)
    ln_r = np.log(ra / rb)
    slope = rb - ra
    npc = m + 1                                             # pieces between SNVs
    first = np.cumsum(npc) - npc
    k = np.repeat(np.arange(nb), npc)
    j = np.arange(int(npc.sum())) - first[k]
    uu = u if u.size else np.zeros(1, dtype=np.int64)
    top = uu.size - 1
    left = np.where(j > 0, uu[np.clip(i0[k] + j - 1, 0, top)] + 1, w0[k] + 1) - b[k]   # relative to b
    right = np.where(j < m[k], uu[np.clip(i0[k] + j, 0, top)], w1[k] - 1) - b[k]
    left = np.maximum(left, w0[k] + 1 - b[k])
    right = np.minimum(right, w1[k] - 1 - b[k])
    ok = left <= right
    f_l = j * ln_r[k] + slope[k] * left
    f_r = j * ln_r[k] + slope[k] * right
    top_p = np.where(ok, np.maximum(f_l, f_r), -np.inf)
    d = np.atleast_1d(np.asarray(drop, dtype=np.float64))[:, None]     # one row per drop
    thr = np.maximum.reduceat(top_p, first)[k] - d * math.log(10)
    keep = ok & (top_p >= thr)
    sl = slope[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = (thr - j * ln_r[k]) / sl
    lo = np.where(sl > 0, np.maximum(left, np.ceil(cut)), left)
    hi = np.where(sl < 0, np.minimum(right, np.floor(cut)), right)
    lo = np.where(keep, lo, np.inf)
    hi = np.where(keep, hi, -np.inf)
    x_lo = np.minimum.reduceat(lo, first, axis=1).astype(np.int64) + b
    x_hi = np.maximum.reduceat(hi, first, axis=1).astype(np.int64) + b
    return (x_lo[0], x_hi[0]) if np.ndim(drop) == 0 else (x_lo, x_hi)


def describe_blocks(st, cur, u, T, starts, cum, model, lmin, support_lod=K.SUPPORT_LOD):
    """The blocks cur of a path st (segment.blocks, segment.stretches: callable start, end, state) as dicts: s, e,
    lab (0 = I, 1 = D);
    n SNVs and T callable bases, rate; rs, re on the reference (first and last callable base, half-open) and
    span = re - rs; extent: lmin plus what the block holds beyond lmin callable bases, with the gaps that fall to
    it (that many callable bases times span / T), so that extent - lmin is the physical length in which the block
    could have ended; lod, its evidence against leaving it out (segment.block_lods); sup_lo, sup_hi, the
    support interval at LOD drop support_lod, on callable coordinates, of the junction on its right (-1 for the last
    block)."""
    s, e, lab = cur[:, 0], cur[:, 1], cur[:, 2]
    n = np.searchsorted(u, e, side="left") - np.searchsorted(u, s, side="left")
    size = e - s
    rs, re_ = to_ref(s, starts, cum), to_ref(np.maximum(e - 1, s), starts, cum) + 1
    ext = np.rint(lmin + np.maximum(size - lmin, 0) * ((re_ - rs) / np.maximum(size, 1))).astype(np.int64)
    lod = G.block_lods(u, T, st, cur, model)
    x_lo, x_hi = _support(cur, u, lmin, support_lod)
    x_lo, x_hi = np.r_[x_lo, -1], np.r_[x_hi, -1]
    return [dict(s=int(s[i]), e=int(e[i]), lab=int(lab[i]), n=int(n[i]), T=int(size[i]),
                 rate=float((n[i] + 0.5) / max(int(size[i]), 1)), rs=int(rs[i]), re=int(re_[i]),
                 span=int(re_[i] - rs[i]), extent=int(ext[i]), lod=float(lod[i]), sup_lo=int(x_lo[i]),
                 sup_hi=int(x_hi[i])) for i in range(cur.shape[0])]


def blocks(st, x, lmin, v):
    """The blocks of a path st of unit x (u, T, starts, cum), segment.blocks: a divergent one holds at least the SNVs
    of lmin callable bases at the boundary rate v."""
    u, _, starts, cum = x
    span = to_ref(st[:, 1] - 1, starts, cum) + 1 - to_ref(st[:, 0], starts, cum)
    return G.blocks(st, lmin, span, np.searchsorted(u, st[:, 1]) - np.searchsorted(u, st[:, 0]), v * lmin)


def own_counts(st, cur, u):
    """SNVs and callable bases of each block (cur) in the stretches (st) of its own state."""
    i, j = np.searchsorted(st[:, 0], cur[:, 0]), np.searchsorted(st[:, 1], cur[:, 1]) + 1
    n, size = np.searchsorted(u, st[:, 1]) - np.searchsorted(u, st[:, 0]), st[:, 1] - st[:, 0]
    out = []
    for x in (n, size):
        c = np.stack([np.r_[0, np.cumsum(np.where(st[:, 2] == s, x, 0))] for s in range(2)])
        out.append(c[cur[:, 2], j] - c[cur[:, 2], i])
    return tuple(out)


def _peak_and_older(n, T, extra, whole, test):
    """Log-likelihood of each block's SNVs n on T callable bases and of its length beyond the minimum block (extra;
    whole: 0 where a unit end cuts the block, which is then at least that long) under the two kinds of ancestry of
    a test (fit_ancestry), with the nodes of the log rate and their weights under the first."""
    m = math.exp(test["mean"])
    b = max((test["v"] - m) / 2, m * 1e-3)
    r, L = _terms(n, T, gammaln(n + 1.0), np.array([test["mean"]]), np.array([test["var"]]))
    recent = logsumexp(L[:, 0], axis=1)
    g = np.exp(L[:, 0] - recent[:, None])
    # Poisson counts of a rate m + Exp(b): gamma integral from m up
    T1 = T + 1 / b
    x = T1 * m
    tail = gammaincc(n + 1, x)
    far = tail < 1e-290                         # below the smallest float soon: its leading term, exact for x >> n
    tail = np.where(far, n * np.log(x) - x - gammaln(n + 1.0) - np.log1p(-np.minimum(n / x, 0.5)),
                    np.log(np.where(far, 1.0, tail)))
    older = m / b - np.log(b * T1) + n * np.log(T / T1) + tail
    recent = recent - extra / test["length"] - whole * math.log(test["length"])
    older = older - extra / test["length_older"] - whole * math.log(test["length_older"])
    return recent, older, r[:, 0], g


def p_recent(n, T, extra, cut, test):
    """Chance that an identical block comes from the recent ancestry of its pair (fit_ancestry), from the SNVs n and
    callable bases T of its stretches of its own state, its callable bases beyond the minimum block (extra) and
    whether a unit end cuts it."""
    n, T, extra = (np.atleast_1d(np.asarray(x, dtype=np.float64)) for x in (n, T, extra))
    f0, f1 = _peak_and_older(n, T, np.maximum(extra, 0.0), 1.0 - np.atleast_1d(cut), test)[:2]
    return 1 / (1 + np.exp(np.clip(f1 - f0, -700, 700)) * (1 - test["share"]) / test["share"])


def _ancestry_ll(n, T, extra, whole, mu, s2, size, t):
    """Log-likelihood of a test t of fit_ancestry, its few pseudo-blocks included, with what the EM step needs: the two
    terms of each block, their sum, and the nodes and weights of the log rate."""
    f0, f1, r, g = _peak_and_older(n, T, extra, whole, t)
    l0, l1 = math.log(t["share"]) + f0, math.log(1 - t["share"]) + f1
    both = np.logaddexp(l0, l1)
    ll = float(both.sum()) + 0.5 * math.log(t["share"] * (1 - t["share"])) - 0.5 * math.log(t["var"]) \
        - ((t["mean"] - mu) ** 2 + s2) / (2 * t["var"]) \
        - sum(size / t[k] + math.log(t[k]) for k in ("length", "length_older"))
    return ll, l0, both, r, g


def fit_ancestry(n, T, extra, cut, mu, s2, v):
    """Two kinds of ancestry among the identical blocks of a pair, from the rate and the length of all of them.

    Recent: the ancestry that makes a pair identical. The rates of its blocks pile up around one value (log-normal,
    seen through Poisson counts), wide where that ancestry has several ages. Older: where two genomes share no recent
    ancestor their divergence is a coalescence time, which takes every value from zero up. Those near zero give
    stretches far below the rest of the divergent sequence, with good evidence, yet divergent by history. No value
    near zero is preferred, so their rates spread evenly from the recent rate m up (new mutations and errors add m to
    all); fewer of those near the boundary v get a block of their own. They are given an exponential above m with its
    mean halfway to v. Each kind has its own mean length beyond the minimum block (exponential), and the older kind may
    not be the longer one, since it had more generations to be cut.
    Fitted by EM from several starts. The identical component of the window mixture (mu, s2: log rate) counts as one
    more recent block, and the mean length as one more block of each kind: this decides where a pair has a few blocks
    and nothing where it has many. With a few blocks the peak is thus as wide as that component and few are flagged;
    the share expected to be real then says less.
    n, T, extra, cut: as in p_recent. Returns the test as a dict (JSON-ready): share (of the recent kind), mean, var
    (of its log rate), length, length_older (beyond the minimum block), v, blocks (how many it was fitted on)."""
    n, T, extra = (np.asarray(x, dtype=np.float64) for x in (n, T, extra))
    extra, whole = np.maximum(extra, 0.0), 1.0 - np.asarray(cut, dtype=np.float64)
    y, size = np.sort(np.log((n + 0.5) / T)), max(float(extra.sum() / max(whole.sum(), 1.0)), 1.0)
    best = None
    for m0, v0, share in ((mu, s2, 0.8), (mu, 0.01, 0.5), (y[y.size // 4], 0.02, 0.5), (y[y.size // 8], 0.02, 0.3)):
        t = dict(share=share, mean=float(m0), var=float(v0), length=size, length_older=size, v=float(v),
                 blocks=int(n.size))
        old = -np.inf
        for _ in range(K.MIXTURE_MAX_ITER):
            ll, l0, both, r, g = _ancestry_ll(n, T, extra, whole, mu, s2, size, t)
            if ll - old < 1e-5:
                break
            old, p = ll, np.exp(l0 - both)
            q, k = 1 - p, g * p[:, None]
            m = float((k * r).sum() + mu) / float(p.sum() + 1)
            var = (float((k * (r - m) ** 2).sum()) + (m - mu) ** 2 + s2) / (p.sum() + 1)
            a, b = ((float((x * extra).sum()) + size) / (float((x * whole).sum()) + 1) for x in (p, q))
            if b > a:
                a = b = (float(extra.sum()) + 2 * size) / (float(whole.sum()) + 2)
            t = dict(t, share=float((p.sum() + 0.5) / (n.size + 1)), mean=float(m), length=a, length_older=b,
                     var=float(max(var, K.MIXTURE_MIN_SD ** 2)))
        if best is None or ll > best[0] + 1e-3:
            best = (ll, t)
    return best[1]


RANGE_STEPS = 20            # refits for each end of real_range: 14 doublings reach any bound, the rest narrow it down


def real_range(n, T, extra, cut, mu, s2, test, weight):
    """Likelihood interval of the share of a pair's passing switches that are real: the lowest and the highest share
    among all tests (all five parameters free) within RANGE_LOD of the likelihood of the fitted one.
    n, T, extra, cut, mu, s2: the identical blocks, as in fit_ancestry, which gave test; weight: the passing switches
    beside each, all taken as passing whatever the test. The share is the mean of their chances (p_recent). Each end
    is searched for from the fitted test, refitting it under a growing pull on the share; the furthest share seen
    within the bound counts, so that a search that stops early gives a range too narrow, never one too wide."""
    n, T, extra, weight = (np.asarray(x, dtype=np.float64) for x in (n, T, extra, weight))
    extra, whole = np.maximum(extra, 0.0), 1.0 - np.asarray(cut, dtype=np.float64)
    size = max(float(extra.sum() / max(whole.sum(), 1.0)), 1.0)
    logv, seen = math.log(test["v"]), {}

    def at(x):
        key = x.tobytes()
        if key not in seen:
            t = dict(test, share=1 / (1 + math.exp(-x[0])), mean=float(x[1]), var=math.exp(2 * x[2]),
                     length=math.exp(x[3]), length_older=math.exp(x[3] - x[4]))
            ll, l0, both = _ancestry_ll(n, T, extra, whole, mu, s2, size, t)[:3]
            seen[key] = ll, float((weight * np.exp(l0 - both)).sum() / weight.sum())
        return seen[key]

    x0 = np.array([math.log(test["share"] / (1 - test["share"])), test["mean"], 0.5 * math.log(test["var"]),
                   math.log(test["length"]), math.log(test["length"] / test["length_older"])])
    low = at(x0)[0] - K.RANGE_LOD * math.log(10)
    box = [(-12.0, 12.0), (min(test["mean"], mu) - 5, logv), (math.log(K.MIXTURE_MIN_SD), math.log(10.0)),
           (math.log(size) - 7, math.log(size) + 7), (0.0, 14.0)]
    for sign in (1, -1):
        # the likelihood refitted under a pull on the share, twice as strong each time until the bound is passed, then
        # halfway between the last pull inside and the first one outside; each from the last fit inside
        x, pull, inner, outer = np.clip(x0, *np.array(box).T), 1.0, 0.0, None
        for _ in range(RANGE_STEPS):
            y = minimize(lambda z: sign * pull * at(z)[1] - at(z)[0], x, method="L-BFGS-B", bounds=box,
                         options=dict(eps=1e-5)).x
            if at(y)[0] >= low:
                x, inner = y, pull
            else:
                outer = pull
            pull = 2 * pull if outer is None else (inner + outer) / 2
    inside = [s for ll, s in seen.values() if ll >= low]
    return min(inside), max(inside)


def block_doubts(st, cur, u, lmin, v, test):
    """Chance that each block (cur) of a path st is of the state it was called: for an identical block p_recent, for a
    divergent one 1. A block whose whole sequence, short stretches of the other state included, has a rate on the
    other side of the boundary rate v looks like the other state: 0."""
    n, T = own_counts(st, cur, u)
    size, ident = cur[:, 1] - cur[:, 0], cur[:, 2] == 0
    whole = (np.searchsorted(u, cur[:, 1]) - np.searchsorted(u, cur[:, 0])) / size
    cut = np.r_[True, np.zeros(max(len(cur) - 2, 0), dtype=bool), [True] * (len(cur) > 1)]
    p = np.ones(len(cur))
    if ident.any():
        p[ident] = p_recent(n[ident], T[ident], size[ident] - lmin, cut[ident], test)
    return np.where(np.where(ident, whole > v, whole < v), 0.0, p)


def switches_from_blocks(st, u, starts, cum):
    """Switch intervals on reference coordinates (0-based, half-open) between adjacent I/D blocks: the
    support interval of the junction (describe_blocks' sup_lo, sup_hi: the first callable base of the right
    block lies in [sup_lo, sup_hi]) as reference positions of the junction's first base, from just after
    the last callable base before sup_lo to sup_hi inclusive, so that a non-callable gap where the junction
    may lie is inside the interval."""
    ks = [k for k in range(len(st) - 1) if st[k]["lab"] != st[k + 1]["lab"]]
    if not ks:
        return []
    ulo = np.array([int(st[k]["sup_lo"]) for k in ks], dtype=np.int64)
    uhi = np.array([int(st[k]["sup_hi"]) for k in ks], dtype=np.int64)
    los, his = (to_ref(ulo - 1, starts, cum) + 1).tolist(), (to_ref(uhi, starts, cum) + 1).tolist()
    out = []
    for k, lo, hi, x_lo, x_hi in zip(ks, los, his, ulo.tolist(), uhi.tolist()):
        a, b = st[k], st[k + 1]
        dside, iside = (a, b) if a["lab"] == 1 else (b, a)
        out.append(dict(start=lo, end=hi, width=hi - lo, ori="D>I" if a["lab"] == 1 else "I>D",
                        d_rate=dside["rate"], i_rate=iside["rate"], left_span=a["span"], right_span=b["span"],
                        left_T=a["T"], right_T=b["T"], left_lod=a["lod"], right_lod=b["lod"], u_lo=x_lo, u_hi=x_hi))
    return out


def window_rates(units, W=K.WINDOW_BP):
    """SNV count per window of W callable bases, over all units together (units shorter than W add none).
    A unit is a tuple whose first two items are u (sorted callable coordinates) and T (callable length)."""
    out = [np.bincount(x[0] // W, minlength=x[1] // W + 1)[:x[1] // W] for x in units if x[1] >= W]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def _window_places(units, chroms, W=K.WINDOW_BP):
    """Chromosome code and reference position (the middle callable base) of each window of window_rates.
    units: tuples (u, T, starts, cum) and chroms the chromosome of each; chroms None: every unit is a
    sequence of its own, placed on its callable coordinates."""
    code, seq, pos = {}, [], []
    for i, x in enumerate(units):
        m = x[1] // W
        mid = np.arange(m, dtype=np.int64) * W + W // 2
        pos.append(mid if chroms is None else to_ref(mid, x[2], x[3]))
        seq.append(np.full(m, code.setdefault(i if chroms is None else chroms[i], len(code))))
    return np.concatenate(seq), np.concatenate(pos)


def autocorr_time(y, seq, pos, W=K.WINDOW_BP):
    """Integrated autocorrelation time tau of the values y (mean zero) of windows at reference positions pos
    on sequences seq (integer codes), and the number of lags summed. The variance of a sum of N such values
    is tau times that of N independent ones, so the N windows count as N / tau.
    The lag of two windows is their distance on the reference, whatever unit each lies in: neighboring units
    share the rate of their region. Lags are counted in steps of the median distance between successive
    windows (W where everything is callable). rho(t) is the sum of y_i y_j over the window pairs at lag t
    over the sum of y^2, so only the pairs that exist count: tau is in windows, not in reference bases, where
    part of the sequence is not callable. Dependence between sequences is not seen (worst_autocorr_time).
    Where the sum stops: Geyer's initial monotone sequence, which MCMC software uses for effective sample
    sizes: pair sums G_k = rho(2k) + rho(2k + 1) up to the first that is not positive, made non-increasing.
    It needs no tuning constant. tau is at least 1 (independent windows)."""
    o = np.lexsort((pos, seq))
    y, seq, pos = np.asarray(y, dtype=np.float64)[o], seq[o], pos[o]
    ss = float((y * y).sum())
    cut = np.flatnonzero(np.diff(seq)) + 1
    gaps = np.delete(np.diff(pos), cut - 1)
    if ss <= 0 or gaps.size == 0:
        return 1.0, 0
    step = max(W, int(np.median(gaps)))
    parts = [((p - p[0]) // step, v) for p, v in zip(np.split(pos, cut), np.split(y, cut))]
    acov = np.zeros(2 * (max(int(b[-1]) for b, _ in parts) // 2 + 1))
    for b, v in parts:
        n = int(b[-1]) + 1
        k = 1 << int(2 * n - 1).bit_length()
        f = np.fft.rfft(np.bincount(b, v, n), k)
        acov[:n] += np.fft.irfft(f * np.conj(f), k)[:n]
    rho = acov / ss
    g = rho[0::2] + rho[1::2]
    stop = np.flatnonzero(g <= 0)
    g = np.minimum.accumulate(g[:stop[0]] if stop.size else g)
    return max(2.0 * float(g.sum()) - float(rho[0]), 1.0), 2 * int(g.size)


def worst_autocorr_time(y, seq):
    """Largest autocorrelation time of y (mean zero) that its sequences (integer codes seq) allow, and the
    mean number of windows per sequence (over windows, so that a few long sequences outweigh many scraps).
    Dependence falls with distance, so windows further apart than a sequence is long are no more alike than
    two windows of one sequence are on average, r. At worst every two of the N windows are that alike:
    1 + (N - 1) r, and no more than N. Without dependence inside the sequences r is 0 up to its sampling
    error, and so is what may lie beyond them. A single sequence has nothing beyond it (its r is at most 0)."""
    _, k = np.unique(seq, return_inverse=True)
    size = np.bincount(k).astype(np.float64)
    ss, pairs = float((y * y).sum()), float((size * (size - 1)).sum())
    mean_size = float((size * size).sum() / size.sum())
    if ss <= 0 or pairs == 0:
        return 1.0, mean_size
    r = (float((np.bincount(k, y) ** 2).sum()) - ss) / pairs / (ss / y.size)
    return min(1.0 + (y.size - 1) * max(r, 0.0), float(y.size)), mean_size


_GH_X, _GH_W = np.polynomial.hermite.hermgauss(K.QUADRATURE_NODES)
_LOG_GH = np.log(_GH_W) + _GH_X ** 2 + 0.5 * math.log(2.0)


def _modes(n, c, mu, s2):
    """Mode m and scale tau of the log rate r given n SNVs on c bases, under each component N(mu, s2):
    m solves n - c e^r - (r - mu) / s2 = 0 (safeguarded Newton), tau = 1 / sqrt(c e^m + 1 / s2).
    n, c: (m,); mu, s2: (K,). Returns two (m, K) arrays."""
    r = np.broadcast_to(np.log((n[:, None] + 0.5) / c[:, None]), (n.size, mu.size)).copy()
    for _ in range(100):
        ce = c[:, None] * np.exp(r)
        step = np.clip((n[:, None] - ce - (r - mu) / s2) / (ce + 1.0 / s2), -2.0, 2.0)
        r += step
        if np.abs(step).max() < 1e-10:
            break
    return r, 1.0 / np.sqrt(c[:, None] * np.exp(r) + 1.0 / s2)


def _terms(n, c, lgn, mu, s2):
    """Adaptive Gauss-Hermite nodes r (m, K, Q) and log terms L with logsumexp over Q of L equal to
    log of the integral of Poisson(n; c e^r) N(r; mu, s2) over r."""
    m, tau = _modes(n, c, mu, s2)
    r = m[:, :, None] + math.sqrt(2.0) * tau[:, :, None] * _GH_X
    logf = (n[:, None, None] * (np.log(c)[:, None, None] + r) - c[:, None, None] * np.exp(r) - lgn[:, None, None]
            - 0.5 * np.log(2 * np.pi * s2)[None, :, None] - (r - mu[None, :, None]) ** 2 / (2 * s2[None, :, None]))
    return r, _LOG_GH + np.log(tau)[:, :, None] + logf


def _count_ll(n, c, lgn, wt, mu, s2, w):
    """Log-likelihood of the count mixture, and the window posteriors over (component, node): returns
    (loglik, nodes r (m, K, Q), posterior weights g (m, K, Q) multiplied by the window counts wt)."""
    r, L = _terms(n, c, lgn, mu, s2)
    A = np.log(w)[None, :, None] + L
    lp = logsumexp(A, axis=(1, 2))
    return float((wt * lp).sum()), r, np.exp(A - lp[:, None, None]) * wt[:, None, None]


def _count_em(n, c, wt, mu, s2, w, tol=None, max_iter=None):
    """Fit a mixture of log-normal SNV rates observed through Poisson counts: window i holds n SNVs on c
    callable bases, its log rate is drawn from component k ~ N(mu_k, s2_k) with weight w_k, s_k >=
    MIXTURE_MIN_SD. The log-likelihood integrates over the log rate by adaptive Gauss-Hermite quadrature.
    EM steps run from the start until the mean log-likelihood per window gains less than MIXTURE_EM_TOL
    per step; then L-BFGS-B maximizes the same likelihood to convergence (tol, MIXTURE_TOL), with its
    exact gradient from the E-step (Fisher's identity). EM alone approaches a component with a single rate
    (SD at its bound, mean tied to it) only as 1/sqrt(iterations). n, c, wt: distinct (count, bases) rows
    and how many windows share each. Returns (loglik, mu, s2, w, converged) at the returned parameters."""
    tol = K.MIXTURE_TOL if tol is None else tol
    max_iter = K.MIXTURE_MAX_ITER if max_iter is None else max_iter
    mu, s2, w = (np.asarray(a, dtype=np.float64).copy() for a in (mu, s2, w))
    k = mu.size
    s2 = np.maximum(s2, K.MIXTURE_MIN_SD ** 2)
    lgn = gammaln(n + 1.0)
    N = wt.sum()
    ll, r, g = _count_ll(n, c, lgn, wt, mu, s2, w)
    for _ in range(max_iter):
        gk = g.sum(axis=(0, 2))
        if not (gk / N > 0).all():
            break                       # a component's weight is gone (below the smallest float): no step
        mu = (g * r).sum(axis=(0, 2)) / gk
        s2 = np.maximum((g * (r - mu[None, :, None]) ** 2).sum(axis=(0, 2)) / gk, K.MIXTURE_MIN_SD ** 2)
        w = gk / N
        prev = ll
        ll, r, g = _count_ll(n, c, lgn, wt, mu, s2, w)
        if (ll - prev) / N < K.MIXTURE_EM_TOL:
            break

    def unpack(x):
        a = np.r_[0.0, x[2 * k:]]
        e = np.exp(a - a.max())
        return x[:k], np.exp(2 * x[k:2 * k]), e / e.sum()

    def f(x):
        m, v, ww = unpack(x)
        L, rr, gg = _count_ll(n, c, lgn, wt, m, v, ww)
        d = rr - m[None, :, None]
        grad = np.concatenate([(gg * d).sum(axis=(0, 2)) / v, (gg * (d * d / v[None, :, None] - 1)).sum(axis=(0, 2)),
                               (gg.sum(axis=(0, 2)) - N * ww)[1:]])
        return -L / N, -grad / N

    # search box, far outside any meaningful fit, so that quadrature nodes stay finite: means within 10
    # log units of the observed window rates, SD up to 10 log units, weight logit within +-30
    y = np.log((n + 0.5) / c)
    box_mu = (float(y.min()) - 10.0, float(y.max()) + 10.0)
    x0 = np.concatenate([np.clip(mu, *box_mu), np.clip(0.5 * np.log(s2), math.log(K.MIXTURE_MIN_SD), math.log(10.0)),
                         np.clip(np.log(w[1:] / w[0]), -30.0, 30.0)])
    bounds = [box_mu] * k + [(math.log(K.MIXTURE_MIN_SD), math.log(10.0))] * k + [(-30.0, 30.0)] * (k - 1)
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=max_iter, ftol=tol, gtol=1e-10))
    x = res.x if -res.fun * N >= ll else x0
    mu, s2, w = unpack(x)
    ll = _count_ll(n, c, lgn, wt, mu, s2, w)[0]
    ok = bool(res.success or res.nit < max_iter)
    return ll, mu, s2, w, ok


def _lloyd(x, c):
    """1-D two-means (Lloyd) from centers c; returns the boolean mask of the low cluster."""
    low = None
    for _ in range(1000):
        new = x <= (c[0] + c[1]) / 2
        if new.all() or not new.any() or (low is not None and np.array_equal(new, low)):
            return new
        low = new
        c = (x[low].mean(), x[~low].mean())
    return low


def _two_means_splits(x):
    """Distinct two-means partitions of x: the exact optimum (scan of all cut points of the sorted data)
    and Lloyd's iterations from the quartiles and from the extremes."""
    xs = np.sort(x)
    n = xs.size
    c1, c2 = np.cumsum(xs), np.cumsum(xs * xs)
    k = np.arange(1, n)
    within = (c2[k - 1] - c1[k - 1] ** 2 / k) + ((c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k))
    splits = [x <= xs[int(np.argmin(within))]]
    splits.append(_lloyd(x, tuple(np.quantile(x, [0.25, 0.75]))))
    splits.append(_lloyd(x, (xs[0], xs[-1])))
    out = []
    for s in splits:
        if 0 < s.sum() < n and not any(np.array_equal(s, t) for t in out):
            out.append(s)
    return out


def _fit_counts(n, c):
    """One- and two-component fits of window counts n on c callable bases (see _count_em). The
    two-component fit starts from each two-means partition of log((n + 0.5) / c) and the best
    log-likelihood wins. Why this start: the window rate distribution of a mosaic is two-moded by
    construction (identical and divergent), the mixture locates the valley between the two modes, and the
    decision rules in `valley` refuse a pair where that does not hold.
    Returns (fit1, fit2); each (loglik, mu, s2, w, converged) in natural-log rate units, fit2 sorted by
    mean, or None when no two-way split of the windows exists."""
    rows, inv, wt = np.unique(np.column_stack([n, c]), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nu, cu, wt = rows[:, 0].astype(np.float64), rows[:, 1].astype(np.float64), wt.astype(np.float64)
    y = np.log((n + 0.5) / c)
    fit1 = _count_em(nu, cu, wt, [y.mean()], [y.var()], [1.0])
    best = None
    for low in _two_means_splits(y):
        a, b = y[low], y[~low]
        f = _count_em(nu, cu, wt, [a.mean(), b.mean()], [a.var(), b.var()], [a.size / y.size, b.size / y.size])
        if best is None or f[0] > best[0]:
            best = f
    if best is not None:
        o = np.argsort(best[1])
        best = (best[0], best[1][o], best[2][o], best[3][o], best[4])
    return fit1, best


def _window_crossing(mu, s2, w, W):
    """SNV count per window of W callable bases at which the two components look alike: the weighted
    predictive probabilities w_k P_k(n) (Poisson counts of a log-normal rate, by the same quadrature as the
    fit) are equal. Searched between the components' median counts W e^mu_1 and W e^mu_2: the first count
    at which the divergent component is at least as probable, interpolated linearly in the log ratio with
    the count below it. None when the sign does not change between the two, or when a component is empty or
    not finite."""
    if not (np.isfinite(mu).all() and np.isfinite(s2).all() and (np.asarray(w) > 0).all()):
        return None
    lo = int(math.floor(W * math.exp(mu[0])))
    hi = max(int(math.ceil(W * math.exp(mu[1]))), lo + 1)
    n = np.arange(lo, hi + 1, dtype=np.float64)
    _, L = _terms(n, np.full(n.size, float(W)), gammaln(n + 1.0), mu, s2)
    lp = np.log(w)[None, :] + logsumexp(L, axis=2)
    d = lp[:, 1] - lp[:, 0]
    up = np.flatnonzero(d >= 0)
    if d[0] >= 0 or up.size == 0:
        return None
    k = int(up[0])
    return float(n[k - 1] + d[k - 1] / (d[k - 1] - d[k]))


def _class_table(top, mu, s2, w, W):
    """For SNV counts 0 to top in a window of W callable bases: their probability in each component (a Poisson
    count of a log-normal rate), and the posterior of the components given the count."""
    k = np.arange(top + 1, dtype=np.float64)
    lp = logsumexp(_terms(k, np.full(k.size, float(W)), gammaln(k + 1.0), mu, s2)[1], axis=2)
    post = np.log(w) + lp
    return np.exp(lp), np.exp(post - logsumexp(post, axis=1, keepdims=True))


def state_residuals(n, mu, s2, w, W=K.WINDOW_BP):
    """What the two components leave unexplained in each window's SNV count n (W callable bases): the
    mid-distribution quantile of n within component k, u_k = P_k(N < n) + P_k(N = n) / 2, minus 1/2,
    averaged over the components by the window's posterior. P_k is the Poisson count of a log-normal rate,
    so a window is compared with its own state's counts on a probability scale. Over both states together
    the residual has mean zero. Where the components do not overlap it has mean zero in each state, whatever
    its rate (blocks of identical and divergent sequence leave no step, also where the identical rate is near
    zero). Where they overlap, identical blocks lie a little below zero and divergent ones above it, which
    adds dependence and so can only cost a call. Poisson noise is independent between windows, and a rate
    that varies within a state along the sequence remains as dependence between neighbors."""
    p, post = _class_table(int(n.max()), mu, s2, w, W)
    u = np.cumsum(p, axis=0) - p / 2 - 0.5
    return (post * u).sum(axis=1)[np.asarray(n, dtype=np.int64)]


def _tied_ll(n, c, lgn, wt, gap, starts):
    """Highest log-likelihood of the count mixture (_count_ll) whose two medians lie gap (natural log) apart, over
    the lower median, the two spreads and the weights, from each of starts (mu, s2, w); and where it is reached."""
    def f(x):
        m, v = np.array([x[0], x[0] + gap]), np.exp(2 * x[1:3])
        p = 1 / (1 + math.exp(-x[3]))
        ll, r, g = _count_ll(n, c, lgn, wt, m, v, np.array([p, 1 - p]))
        d = r - m[None, :, None]
        ds = (g * (d * d / v[None, :, None] - 1)).sum(axis=(0, 2))
        return -ll, -np.array([((g * d).sum(axis=(0, 2)) / v).sum(), ds[0], ds[1], g[:, 0].sum() - wt.sum() * p])
    y, best = np.log((n + 0.5) / c), None
    low = math.log(K.MIXTURE_MIN_SD)
    for mu, s2, w in starts:
        box = [(float(y.min()) - 10 - gap, float(y.max()) + 10), (low, math.log(10)), (low, math.log(10)), (-30, 30)]
        x0 = np.clip([mu[0], *(0.5 * np.log(s2)), math.log(w[0] / w[1])], *np.transpose(box))
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=box)
        if best is None or -r.fun > best[0]:
            p = 1 / (1 + math.exp(-r.x[3]))
            best = (-float(r.fun), (np.array([r.x[0], r.x[0] + gap]), np.exp(2 * r.x[1:3]), np.array([p, 1 - p])))
    return best


def class_contrast(n, mu, s2, w, tau, W=K.WINDOW_BP):
    """Contrast of the two classes: how many fold the typical (median) SNV rate of the divergent class lies above
    that of the identical class, with its CONTRAST_CONFIDENCE interval. Returns (fold, low end, high end; nan where
    the windows set none). n: SNV count of each window (W callable bases), which (mu, s2, w) was fitted on. The
    medians are exp(mu): a window across a switch holds some of both rates, and a few of them among the identical
    windows would set that class's mean rate, but not its median.
    The interval is that of the likelihood: every contrast at which the best mixture lies within the confidence's
    chi-square limit of the best of all, the log-likelihoods divided by tau, the dependence between windows. The
    spreads and weights are fitted again at each contrast. Where most windows of the identical class hold no SNV,
    its median and its spread trade against each other, and an interval at the fitted spread is far too narrow."""
    rows, wt = np.unique(np.asarray(n, dtype=np.int64), return_counts=True)
    rows, wt = rows.astype(np.float64), wt.astype(np.float64)
    at = rows, np.full(rows.size, float(W)), gammaln(rows + 1.0), wt
    gap = float(mu[1] - mu[0])
    drop = tau * float(ndtri((1 + K.CONTRAST_CONFIDENCE) / 2)) ** 2 / 2
    best = _count_ll(*at, mu, s2, w)[0]

    def edge(sign):
        """Contrast on one side at which the log-likelihood has fallen by drop: steps outward, then halves."""
        inner, step, start = gap, 0.1, (mu, s2, w)

        def ll(g):
            return _tied_ll(*at, g, [start, (start[0] + (start[0][1] - start[0][0] - g), start[1], start[2])])
        while True:
            outer = inner + sign * step
            if abs(outer - gap) > 25.0:                      # no limit on this side
                return float("nan")
            got = ll(outer)
            if best - got[0] > drop:
                break
            inner, start, step = outer, got[1], 2 * step
        while abs(outer - inner) > 5e-3:                     # half a percent of the contrast
            mid = (inner + outer) / 2
            got = ll(mid)
            if best - got[0] > drop:
                outer = mid
            else:
                inner, start = mid, got[1]
        return math.exp(inner)
    return math.exp(min(gap, 700.0)), edge(-1), edge(1)


def contrast_floor(n, mu, s2, w, W=K.WINDOW_BP):
    """The least the contrast can be when the identical class holds too few SNVs to give its median (the fitted
    median lies below one SNV over all the class's callable bases): the divergent class's median over the upper
    exact Poisson limit (two-sided, CONTRAST_CONFIDENCE) of the identical class's rate, from its SNVs and its
    callable bases (each window counted by its posterior). None where the median is measured."""
    n = np.asarray(n, dtype=np.int64)
    post = _class_table(int(n.max()), mu, s2, w, W)[1][n, 0]
    bases, snv = float(post.sum()) * W, float((post * n).sum())
    if not bases > 0 or math.exp(mu[0]) * bases >= 1.0:
        return None
    upper = float(gammaincinv(snv + 1.0, (1 + K.CONTRAST_CONFIDENCE) / 2)) / bases
    return float(math.exp(mu[1]) / upper)


def _no_mosaic(why):
    return f"no mosaic of identical and divergent stretches found: {why}"


def contrast(windows, mu, s2, w, W=K.WINDOW_BP):
    """Contrast of the two classes of a fitted mixture on its windows (count, chromosome code, reference place).

    Two classes of rate are not yet an identical one. The low class is taken as identical by recent shared
    ancestry only if its rate lies at least MIN_FOLD below that of the high class, at the low end of the interval
    of that contrast (class_contrast): being identical is what is claimed, so the evidence must exclude the
    smaller contrasts that regions of one genome show anyway. The interval is taken at tau, the dependence the
    windows show (autocorr_time). That is an assumption: on a reference in pieces a stronger one
    hidden between the pieces would widen it.

    Returns a dict: fold, fold_lo, fold_hi, fold_at_least, enough (fold_lo reaches MIN_FOLD). Where the identical
    class holds too few SNVs to give its median, the contrast has no best value, only a least one (contrast_floor, or
    the low end of the interval where that is lower): fold and fold_lo are then that, fold_hi is nan and
    fold_at_least True."""
    n, seq, pos = windows
    tau, _ = autocorr_time(state_residuals(n, mu, s2, w, W), seq, pos, W)
    fold, lo, hi = class_contrast(n, mu, s2, w, tau, W)
    floor = contrast_floor(n, mu, s2, w, W)
    if floor is not None:
        fold = lo = min(lo, floor)
        hi = float("nan")
    return dict(fold=fold, fold_lo=lo, fold_hi=hi, fold_at_least=floor is not None, enough=lo >= K.MIN_FOLD)


_CANNOT_TELL = "cannot tell whether this pair is a mosaic of identical and divergent stretches: "


def cannot_tell(doubts):
    """The reason of a pair left open, from its doubts (phrases, or reasons made here before)."""
    return _CANNOT_TELL + ". Also, ".join(d.removeprefix(_CANNOT_TELL) for d in doubts)


def _eff_lod(ll1, ll2, N, tau):
    """BIC of the one- and the two-component model at N / tau effective windows, and the LOD of two over one."""
    ln = math.log(N / tau)
    one, two = -2 * ll1 / tau + 2 * ln, -2 * ll2 / tau + 5 * ln
    return one, two, (one - two) / (2 * math.log(10))


def valley(units, W=K.WINDOW_BP, chroms=None):
    """Boundary rate v (per bp) between the identical (low) and divergent (high) SNV-rate components of a
    pair, from the SNV counts of its windows of W callable bases (windows without an SNV included), and the
    decision whether the pair is a mosaic. units: tuples (u, T, starts, cum); chroms: the chromosome of each
    unit, so that windows of neighboring units are compared by their distance on the reference (None: each
    unit is a sequence of its own, and (u, T) is enough).

    Model: window i holds n_i SNVs on c_i = W callable bases; its log rate comes from one of two normal
    components (identical, divergent) and n_i ~ Poisson(rate x c_i). Fitted by EM to convergence (see
    _count_em, _fit_counts); a one-component model is fitted too.

    Decision: the two-component model must beat the one-component model by LOD MOSAIC_MIN_LOD, and Ashman's
    D must reach MIN_ASHMAN_D. Both likelihoods treat windows as independent, but a rate that stays alike
    over many windows is seen many times. tau, the autocorrelation time (autocorr_time) of what the two
    components leave unexplained (state_residuals), measures that for the rate variation within a class; the
    N windows count as N_eff = N / tau: both log-likelihoods are multiplied by N_eff / N, the usual magnitude
    adjustment for dependent observations, and the BIC penalty uses ln N_eff. The persistence of the states
    is what the two-component model claims, so it does not lower N_eff; it earns nothing either: each
    effective window pays for its own state (-ln of the state's weight), and for persistent states a Markov
    chain, whose best likelihood is never below this one, would pay less. Half the BIC margin approximates
    the natural log of the Bayes factor, so mosaic_lod = (BIC_one_eff - BIC_two_eff) / (2 ln 10).

    Where the reference sequences are shorter than MIN_SEQ_TAU times tau, the dependence has not died out
    inside them and tau is only a lower bound. The pair is then called only if it also reaches
    MOSAIC_MIN_LOD under the strongest dependence those sequences allow (worst_autocorr_time). On a reference
    in pieces mosaic_lod is an upper bound in any case: that test assumes that the dependence decays
    exponentially, and one that decays slowly passes it and stays partly unseen.

    Where only the short reference stands in the way, the pair is left open rather than refused: the reason
    begins "cannot tell" and info["cannot_tell"] is True. Two classes of rate are not yet an identical one: that
    is decided on the windows inside the blocks (contrast).

    A two-class fit that gives a class less than one of the windows (a line whose two copies differ at a few
    sites only) is no fit of two classes: the pair is not a mosaic, and info["too_few_snvs"] is True, as when
    no window holds an SNV.

    v is the SNV count per window at which the two components' weighted predictive probabilities are equal
    (_window_crossing), divided by W. If that crossing does not exist between the two means, v is nan and
    reason says why, as for the other checks. With fewer than MIN_RATE_WINDOWS windows nothing is fitted.
    Returns (v, info). info keys: means, sds (log10 rate units, identical first), weights, bimodal, reason
    ('' when bimodal), n_windows (windows fitted), n_windows_all, n_windows_snv (windows with an SNV),
    bic_one, bic_two (over the N windows as if independent), tau, n_eff, acf_window (lags summed),
    bic_one_eff, bic_two_eff (at N_eff), mosaic_lod, tau_max and mosaic_lod_min (tau and LOD under the
    strongest dependence the reference sequences allow; tau and mosaic_lod where they are long enough),
    ashman_d, fold (ratio of the two medians on these windows, those across switches included, which lower it where
    stretches are short; no decision is made on it), separation_sd (mean difference
    in pooled SDs), one_mean, one_sd (log10), converged (both EM fits)."""
    n = window_rates(units, W)
    N = int(n.size)
    info = dict(means=[], sds=[], weights=[], bimodal=False, reason="", n_windows=N, n_windows_all=N,
                n_windows_snv=int((n > 0).sum()), bic_one=float("nan"), bic_two=float("nan"),
                ashman_d=float("nan"), separation_sd=float("nan"), one_mean=float("nan"), one_sd=float("nan"),
                converged=True, tau=float("nan"), n_eff=float("nan"), acf_window=0, bic_one_eff=float("nan"),
                bic_two_eff=float("nan"), mosaic_lod=float("nan"), tau_max=float("nan"),
                mosaic_lod_min=float("nan"), fold=float("nan"), cannot_tell=False, too_few_snvs=False)
    nan = float("nan")
    if N < K.MIN_RATE_WINDOWS:
        info["reason"] = (f"not bimodal: only {N} windows of {W} callable bp, fewer than the {K.MIN_RATE_WINDOWS} "
                          "needed to fit two SNV-rate modes")
        return nan, info
    if n.sum() == 0:
        info["reason"] = _no_mosaic(f"no SNV in {N} windows of {W} callable bp")
        info["too_few_snvs"] = True
        return nan, info
    c = np.full(N, float(W))
    fit1, fit2 = _fit_counts(n.astype(np.float64), c)
    ln10 = math.log(10)
    info.update(one_mean=float(fit1[1][0] / ln10), one_sd=float(math.sqrt(fit1[2][0]) / ln10),
                bic_one=-2 * fit1[0] + 2 * math.log(N))
    if fit2 is None:
        info["reason"] = _no_mosaic(f"all {N} windows have the same SNV rate ({int(n[0])} SNVs per {W} bp)")
        info["converged"] = bool(fit1[4])
        return nan, info
    ll2, mu, s2, w, ok2 = fit2
    if not (np.isfinite(mu).all() and np.isfinite(s2).all() and (w * N >= 1).all()):
        snv = int(n.sum())
        info["reason"] = _no_mosaic(f"{snv:,} SNV{'s' if snv != 1 else ''} in {N} windows of {W} callable bp "
                                    f"leave{'s' if snv == 1 else ''} one of two classes of SNV rate empty (the best "
                                    "two-class fit gives it less than one window)")
        info["too_few_snvs"] = True
        info["converged"] = bool(fit1[4])
        return nan, info
    y, (seq, pos) = state_residuals(n, mu, s2, w, W), _window_places(units, chroms, W)
    tau, lags = autocorr_time(y, seq, pos, W)
    worst, size = worst_autocorr_time(y, seq)
    worst = max(worst, tau) if size < K.MIN_SEQ_TAU * tau else tau
    ne = N / tau
    bic1e, bic2e, lod = _eff_lod(fit1[0], ll2, N, tau)
    lod_min = _eff_lod(fit1[0], ll2, N, worst)[2]
    d = float(math.sqrt(2.0) * (mu[1] - mu[0]) / math.sqrt(s2.sum()))
    sep = float((mu[1] - mu[0]) / math.sqrt(float((w * s2).sum())))
    r = _window_crossing(mu, s2, w, W)
    info.update(means=(mu / ln10).tolist(), sds=(np.sqrt(s2) / ln10).tolist(), weights=w.tolist(),
                bic_two=-2 * ll2 + 5 * math.log(N), tau=tau, n_eff=float(ne), acf_window=lags,
                bic_one_eff=float(bic1e), bic_two_eff=float(bic2e), mosaic_lod=float(lod), tau_max=float(worst),
                mosaic_lod_min=float(lod_min), ashman_d=d,
                fold=float(math.exp(min(mu[1] - mu[0], 700.0))),
                separation_sd=sep, converged=bool(fit1[4] and ok2))
    if not lod >= K.MOSAIC_MIN_LOD:
        need = f"LOD {K.MOSAIC_MIN_LOD:g} needed"
        got = math.floor(lod * 10) / 10             # rounded down, so that 2.97 does not read as 3.0
        fit = (f"two classes of SNV rate fit better than one by only LOD {got:.1f} ({need})" if lod > 0 else
               f"one class of SNV rate fits as well as two (LOD {got:.1f} for two, {need})")
        reason = _no_mosaic(f"{fit}; its {N} windows of {W} callable bp count as {ne:.0f} independent ones")
    elif not d >= K.MIN_ASHMAN_D:
        reason = _no_mosaic(f"the two SNV-rate components overlap (Ashman's D {d:.2f}, below {K.MIN_ASHMAN_D:g})")
    elif r is None:
        reason = _no_mosaic(f"the two SNV-rate components, as a window of {W} callable bp sees them, do not cross "
                            "between their means")
    else:
        reason = ""
        if not lod_min >= K.MOSAIC_MIN_LOD:
            info["cannot_tell"] = True
            reason = cannot_tell([
                f"the reference sequences are too short (on average {size * W / 1000:.0f} kb of "
                "callable sequence each) to show how far along the genome the SNV rate stays alike. Two "
                f"classes of SNV rate win by LOD {math.floor(lod * 10) / 10:.1f} if every sequence has a "
                f"rate of its own, but by only LOD {math.floor(lod_min * 10) / 10:.1f} if neighboring "
                f"sequences share theirs (LOD {K.MOSAIC_MIN_LOD:g} needed). A longer, scaffolded reference "
                "(whole chromosomes) would help"])
    info.update(bimodal=reason == "", reason=reason)
    return (r / W if r is not None and reason == "" else nan), info


def _inside_windows(cuts, units, lmin, chroms=None, W=K.WINDOW_BP):
    """Windows of W callable bases inside the blocks, away from the switches: as many as fit between the support
    intervals of the junctions on a block's two sides, centered there. cuts: the blocks of each unit. Returns
    (SNV count of each window, code of its chromosome, its place on the reference: the middle callable base)."""
    code, n, seq, pos = {}, [], [], []
    for i, (cur, (u, _, starts, cum)) in enumerate(zip(cuts, units)):
        x_lo, x_hi = _support(cur, u, lmin)
        a, z = np.r_[cur[0, 0], x_hi], np.r_[x_lo, cur[-1, 1]]
        m = np.maximum(z - a, 0) // W
        k = np.repeat(np.arange(m.size), m)
        at = (a + (z - a - m * W) // 2)[k] + W * (np.arange(k.size) - (np.cumsum(m) - m)[k])
        n.append(np.searchsorted(u, at + W) - np.searchsorted(u, at))
        pos.append(to_ref(at + W // 2, starts, cum))
        seq.append(np.full(k.size, code.setdefault(i if chroms is None else chroms[i], len(code))))
    return tuple(np.concatenate(x) if x else np.zeros(0, dtype=np.int64) for x in (n, seq, pos))


def fit_class_model(units, mu, s2, w, lmin, lodmin=3.0, iters=10, W=K.WINDOW_BP, chroms=None, classes=None):
    """Class model of a pair, from its window mixture (mu, s2, w: natural-log rate components, identical first):
    find the blocks with it, refit the mixture (_count_em, from the current components) on the windows inside the
    blocks, away from the switches (_inside_windows), and go on until the components are stable. A window
    across a switch mixes the two states and widens whichever component takes it. The windows are not assigned
    to states, so a component cannot grow by taking the other state's windows. units: tuples (u, T, starts,
    cum); chroms: the chromosome of each; classes: rate classes per state. Returns a dict: emission (emission_model),
    mu, s2, w, v (valley of that mixture, per bp), paths and cuts (the stretches and the blocks of every unit under it),
    windows (_inside_windows it was fitted on),
    converged (False when the iteration cap was reached while the components still moved), iterations, and failed:
    why the refit could not keep two classes ('' when it could; the last model with two is returned then)."""
    mu, s2, w = (np.asarray(x, dtype=np.float64).copy() for x in (mu, s2, w))
    v = _window_crossing(mu, s2, w, W) / W
    conv, failed, windows, it = False, "", (np.zeros(0, dtype=np.int64),) * 3, -1

    def best():
        emission = emission_model(mu, s2, v, W, classes)
        model = segment_model(emission, lodmin)
        paths = [G.stretches(x[0], x[1], model) for x in units]
        return emission, paths, [blocks(st, x, lmin, v) for st, x in zip(paths, units)]

    emission, paths, cuts = best()
    for it in range(iters):
        got = _inside_windows(cuts, units, lmin, chroms, W)
        n = got[0]
        if n.size == 0:
            failed = f"no window of {W} callable bp lies inside a block, to refit the classes of SNV rate on"
            break
        rows, wt = np.unique(n, return_counts=True)
        _, mu2, s22, w2, _ = _count_em(rows.astype(np.float64), np.full(rows.size, float(W)), wt.astype(np.float64),
                                       mu, s2, w)
        o = np.argsort(mu2)
        mu2, s22, w2 = mu2[o], s22[o], w2[o]
        if not (np.isfinite(mu2).all() and np.isfinite(s22).all() and (w2 * n.size >= 1).all()):
            failed = (f"refitted on the {n.size} windows of {W} callable bp inside blocks, one of the two classes of "
                      "SNV rate is left empty (less than one window)")
            break
        r = _window_crossing(mu2, s22, w2, W)
        if r is None:
            failed = (f"the refitted SNV-rate components, as a window of {W} callable bp sees them, do not cross "
                      "between their means")
            break
        conv = bool(np.all(np.abs(mu2 - mu) < 0.01) and np.all(np.abs(np.sqrt(s22) - np.sqrt(s2)) < 0.01))
        log.debug(f"  iteration {it}: switches={sum(len(c) - 1 for c in cuts)} windows={n.size} log10 means="
                  f"{np.round(mu2 / math.log(10), 3).tolist()} sd={np.round(np.sqrt(s22) / math.log(10), 3).tolist()}")
        mu, s2, w, v, windows = mu2, s22, w2, r / W, got
        emission, paths, cuts = best()
        if conv:
            break
    return dict(emission=emission, mu=mu, s2=s2, w=w, v=v, paths=paths, cuts=cuts, windows=windows, converged=conv,
                iterations=it + 1, failed=failed)
