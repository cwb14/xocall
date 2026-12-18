"""Stretches of a chromosome that the reference puts where the offspring say they do not belong.

Linkage places a stretch: its offspring carry the haplotypes of its true neighbors. Where the reference has a
fragment in the wrong place, every offspring with a crossover between the two places seems to switch haplotype at one
end of the fragment and back at the other. Two explanations are weighed for every stretch between two places where
offspring switch, over all tracks together:
  it sits where the reference puts it: each of those offspring has a crossover in the marker gap at one end and
      another in the gap at the other end, at the family's own rate and the widths of the gaps;
  it is out of place: the two sides are each other's neighbors, and the stretch continues the haplotypes of some other
      gap of the chromosome (either way around, in either phase), or of none (it is from elsewhere).
One misplacement explains all the switches at once, while crossovers have to be paid for one by one. Two things keep
true crossovers from looking like a misplacement. The stretch was picked because offspring switch at its ends, so its
ends are paid for: a junction falls into one given gap with chance (gap / chromosome). And the place was picked as the
best of many: the chance is multiplied by the number of places that differ (one more than the crossovers of the
family) and of ways to lay the stretch there. One offspring with a double crossover, however close, then never reaches
LOD_MIN: its two crossovers fall into the two given gaps as easily as two junctions do.
"""
import copy
import math

import numpy as np
from numba import njit

from .. import hmm
from . import _constants as fc
from .decode import messages_batch

_FAR = 10 ** 12                  # bp put between two segments when decoding: their states are then unrelated
_TINY = np.finfo(np.float64).tiny
_STAYS = 1e-3                    # a smaller share of switches inside a stretch is none, for the bound of _most (speed)
_SAME = 1e-6                     # states whose likelihoods differ by less are not told apart by the data
_PAIR_ROWS = 2000                # gaps compared with all others at once (memory)


def _trans(p, k):
    """Transition matrices (..., K, K) for switch chances p: K = 2 one meiosis, K = 3 the dosage of two."""
    p = np.asarray(p, dtype=np.float64)
    if k == 2:
        return np.stack([np.stack([1 - p, p], -1), np.stack([p, 1 - p], -1)], -2)
    s, d, o = (1 - p) ** 2, p * p, p * (1 - p)
    return np.stack([np.stack([s, 2 * o, d], -1), np.stack([o, s + d, o], -1), np.stack([d, 2 * o, s], -1)], -2)


def _prior(k):
    return np.full(2, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])


def _sum_log(x):
    """Sum over the offspring (last axis) of log10."""
    return np.log10(np.maximum(x, _TINY)).sum(axis=-1)


@njit(cache=True)
def _through(lik, trans, start, stops):
    """Likelihood (stops, offspring, K, K) of the loci start .. stop for every state at `start` and every state at
    each stop (increasing), each scaled to a largest value of 1."""
    n, k = lik.shape[1], lik.shape[2]
    out = np.empty((stops.size, n, k, k))
    a, b = np.empty((k, k)), np.empty((k, k))
    for i in range(n):
        a[:, :] = 0.0
        for s in range(k):
            a[s, s] = lik[start, i, s]
        at = 0
        for t in range(start, stops[-1] + 1):
            if t > start:
                top = 0.0
                for u in range(k):
                    for v in range(k):
                        x = 0.0
                        for s in range(k):
                            x += a[u, s] * trans[t - 1, s, v]
                        b[u, v] = x * lik[t, i, v]
                        top = max(top, b[u, v])
                for u in range(k):
                    for v in range(k):
                        a[u, v] = b[u, v] / top
            while at < stops.size and stops[at] == t:
                out[at, i] = a
                at += 1
    return out


def _widest(x):
    """Per offspring, the largest x[a, a] and the largest x[a, b] of matrices x (offspring, K, K)."""
    eye = np.eye(x.shape[1], dtype=bool)
    return np.where(eye, x, 0.0).max((1, 2)), np.where(eye, 0.0, x).max((1, 2))


def _most(x):
    """The most that matrices x (offspring, K, K) can give per place: (most, loose), most (offspring + 1): what the
    offspring from each one on add to rest, loose: the offspring whose share of extra comes on top.
    With `same` and `other` from _widest an offspring gives at most log10(same D + other O) at a place (_between), D and
    O being the sums of left[a] right[b] / base over a = b and over a != b. Where other is at most _STAYS same (no
    switch inside the stretch, nearly every offspring of a short one) that is log10 same and a term of the place
    alone, log10(D + _STAYS O), which rest sums; for the others it is at most log10(same + other) + log10(D + O), and
    extra is the difference of the two terms of the place."""
    same, other = _widest(x)
    loose = other > _STAYS * same
    most = np.log10(np.maximum(np.where(loose, same + other, same), _TINY))
    return np.r_[np.cumsum(most[::-1])[::-1], 0.0], np.nonzero(loose)[0]


@njit(cache=True)
def _between(left, right, base, rest, extra, x, most, loose, whole, floor):
    """Per place, the sum over the offspring of log10(left x right / base): left, right (places, offspring, K), base
    (places, offspring), x (offspring, K, K). A place that cannot reach its floor gets -inf as soon as that is clear
    (most, loose, rest, extra: _most; whole: per place, the most that all offspring together can give)."""
    n_p, n, k = left.shape
    out = np.empty(n_p)
    for g in range(n_p):
        if whole[g] < floor[g]:
            out[g] = -np.inf
            continue
        tot, at, more = 0.0, 0, whole[g] - most[0] - rest[g, 0]
        for lo in range(0, n, 16):
            if tot + most[lo] + rest[g, lo] + more < floor[g]:
                tot = -np.inf
                break
            hi = min(lo + 16, n)
            prod = 1.0
            for i in range(lo, hi):
                s = 0.0
                for a in range(k):
                    r = 0.0
                    for b in range(k):
                        r += x[i, a, b] * right[g, i, b]
                    s += left[g, i, a] * r
                prod *= max(s, 1e-15) / max(base[g, i], 1e-15)
            tot += math.log10(prod)
            while at < loose.size and loose[at] < hi:
                more -= extra[g, loose[at]]
                at += 1
        out[g] = tot
    return out


@njit(cache=True)
def _seated(x, lefts, rights, mirror):
    """The largest log10 likelihood over the offspring of a stretch with matrices x (offspring, K, K) between any of
    lefts and any of rights (ways, offspring, K), and with its phase mirrored where that is open."""
    n, k = x.shape[0], x.shape[1]
    best = -np.inf
    for i in range(lefts.shape[0]):
        for j in range(rights.shape[0]):
            for flip in range(2 if mirror else 1):
                tot, prod = 0.0, 1.0
                for o in range(n):
                    s = 0.0
                    for u in range(k):
                        for v in range(k):
                            s += lefts[i, o, u] * (x[o, k - 1 - u, k - 1 - v] if flip else x[o, u, v]) * rights[j, o, v]
                    prod *= max(s, 1e-18)
                    if o % 16 == 15:
                        tot += math.log10(prod)
                        prod = 1.0
                best = max(best, tot + math.log10(prod))
    return best


def _aligned(liks, pos, cuts):
    """Per track, a mask of the gaps between loci with a segment boundary. A boundary lies anywhere between two
    neighboring markers of its track; boundaries of two tracks that can lie in the same gap are put there, so that a
    stretch with boundaries at its ends in both tracks has the same ends in both."""
    spans = []
    for j, (lik, c) in enumerate(zip(liks, cuts)):
        own = np.nonzero((lik != 1.0).any(axis=(1, 2)))[0]
        for x in np.searchsorted(pos, c):
            left, right = own[own < x], own[own >= x]
            if left.size and right.size:
                spans.append((int(right[0]) - 1, int(left[-1]), j))
    out = [np.zeros(pos.size - 1, dtype=bool) for _ in liks]
    at = -1
    for end, first, j in sorted(spans):                  # gap g is the one between loci g and g + 1
        if first > at:
            at = end
        out[j][at] = True
    return out


class _Map:
    """The decoded tracks of a chromosome on their common loci, with what the test needs of every gap."""

    def __init__(self, liks, pos, cuts, r, mirror, swap):
        self.liks, self.pos, self.r, self.mirror, self.swap = liks, pos, r, mirror, swap and len(liks) == 2
        self.k, self.n = liks[0].shape[2], liks[0].shape[1]
        self.prior = _prior(self.k)
        self.gap = np.diff(pos)
        self.span = float(pos[-1] - pos[0])
        self.cut = _aligned(liks, pos, cuts)
        self.trans = [_trans(np.where(cut, 0.5, hmm.haldane_switch(self.gap, r)), self.k) for cut in self.cut]
        self._decode()

    def _decode(self):
        self.head, self.tail = [], []
        for lik, cut in zip(self.liks, self.cut):
            far = self.pos + np.r_[0, np.cumsum(cut)] * _FAR
            h, t = messages_batch(lik, far, self.r)
            self.head.append(h.astype(np.float64))
            self.tail.append(t.astype(np.float64))
        # what the loci left of each gap say of the state behind it, and those right of it of the state before it
        step = _trans(hmm.haldane_switch(self.gap, self.r), self.k)
        self.ahead = [h[:-1] @ step for h in self.head]
        self.back = [t[1:] @ np.swapaxes(step, 1, 2) for t in self.tail]

    def without(self, a, b):
        """The same map decoded without the loci a + 1 .. b: what is left says nothing of them."""
        out = copy.copy(self)
        out.liks = [lik.copy() for lik in self.liks]
        for lik in out.liks:
            lik[a + 1:b + 1] = 1.0
        out._decode()
        return out

    def switches(self):
        """Per gap, offspring and track (gaps, offspring x tracks): chance that the state changes across it."""
        out = []
        for h, t, tr in zip(self.head, self.tail, self.trans):
            to = (h[:-1] @ tr) * t[1:]
            stay = h[:-1] * np.einsum("gaa->ga", tr)[:, None, :] * t[1:]
            out.append(1.0 - stay.sum(-1) / np.maximum(to.sum(-1), _TINY))
        return np.concatenate(out, axis=1)

    def saved(self):
        """Per gap, offspring and track (gaps, offspring x tracks): the most that the offspring can save (log10) if its
        loci left and right of the gap need not be neighbors, against the likelihood of the gap as it is: complete
        linkage (in either phase where it is open) or none, whichever is better. Close to 0 unless it switches there; 0
        at a segment boundary."""
        out = []
        for h, t, tr, cut in zip(self.head, self.tail, self.trans, self.cut):
            here = ((h[:-1] @ tr) * t[1:]).sum(-1)
            most = np.maximum((h[:-1] * t[1:]).sum(-1), (self.prior * t[1:]).sum(-1))
            if self.mirror:
                most = np.maximum(most, (h[:-1] * t[1:, :, ::-1]).sum(-1))
            x = np.log10(np.maximum(most, _TINY) / np.maximum(here, _TINY))
            x[cut] = 0.0
            out.append(np.maximum(x, 0.0))
        return np.concatenate(out, axis=1)

    def stretches(self, pairs):
        """(a, b, matrices (_through) per track of the loci a + 1 .. b) for every row (a, b) of pairs. Those that end at
        the last locus are made in one pass from there, the others in one pass per a."""
        last = self.pos.size - 1
        for a in np.unique(pairs[pairs[:, 1] < last, 0]):
            stops = pairs[(pairs[:, 0] == a) & (pairs[:, 1] < last), 1]
            mats = [_through(lik, tr, a + 1, stops) for lik, tr in zip(self.liks, self.trans)]
            for i, b in enumerate(stops):
                yield int(a), int(b), [x[i] for x in mats]
        starts = pairs[pairs[:, 1] == last, 0][::-1]
        if starts.size:
            mats = [_through(np.ascontiguousarray(lik[::-1]), np.ascontiguousarray(np.swapaxes(tr[::-1], 1, 2)), 0,
                             last - 1 - starts) for lik, tr in zip(self.liks, self.trans)]
            for i, a in enumerate(starts):
                yield int(a), last, [np.swapaxes(x[i], 1, 2) for x in mats]

    def sides(self):
        """For a stretch put into every gap: what the loci left and right of it say of its first and of its last
        state (gaps, offspring, K), per track, and the likelihood of the gap without it. The last two rows are the
        places before the first locus and behind the last one. Each track's tuple ends with what every offspring gives
        at its best place, as top in at_places takes it: without and with its extra (place_most)."""
        half = _trans(hmm.haldane_switch(np.maximum(self.gap, 1) / 2.0, self.r), self.k)
        tip = _trans(hmm.haldane_switch(np.median(self.gap) / 2.0, self.r), self.k)
        out = []
        for h, t, tr, cut in zip(self.head, self.tail, self.trans, self.cut):
            left = h[:-1] @ half
            right = t[1:] @ np.swapaxes(half, 1, 2)
            base = ((h[:-1] @ tr) * t[1:]).sum(-1)
            free_l, free_r = np.broadcast_to(self.prior, h[0].shape), np.ones(h[0].shape)
            left = np.concatenate([left, free_l[None], (h[-1] @ tip)[None]])
            right = np.concatenate([right, (t[0] @ tip.T)[None], free_r[None]])
            base = np.concatenate([base, (self.prior * t[0]).sum(-1)[None], np.ones((1, self.n))])
            same = np.einsum("gna,gna->gn", left, right)
            other = np.maximum(left.sum(-1) * right.sum(-1) - same, 0.0)
            low = np.maximum(base, _TINY)
            stays = np.log10(np.maximum(same + _STAYS * other, _TINY) / low)
            rest = np.zeros((base.shape[0], self.n + 1))
            rest[:, :-1] = np.cumsum(stays[:, ::-1], axis=1)[:, ::-1]
            extra = np.log10(np.maximum(same + other, _TINY) / low) - stays
            out.append((left, right, base, np.nonzero(cut)[0], rest, extra, stays.max(0), (stays + extra).max(0)))
        return out

    def _turn(self, mats):
        """The matrices of a stretch read from its other end."""
        return [np.swapaxes(x, 1, 2) * self.prior[None, None, :] / self.prior[None, :, None] for x in mats]

    def _orders(self):
        """Ways to pair the tracks of a stretch with those of a place."""
        n = len(self.liks)
        return [tuple(range(n))] + ([tuple(range(n))[::-1]] if self.swap else [])

    def at_places(self, mats, sides, need):
        """Per place (the gaps, then the two ends): log10 likelihood of a stretch (mats: per track, (offspring, K, K))
        there over that of the place without it, in the best orientation, phase and, where the parents are unknown,
        pairing of its tracks with those of the place. -inf where it is less than need."""
        def on(x, side, whole, floor):
            left, right, base, cut, rest, extra = side[:6]
            floor = floor.copy()
            floor[cut] = np.inf                          # these come next
            x = np.ascontiguousarray(x)
            out = _between(left, right, base, rest, extra, x, *_most(x), whole, floor)
            for g in cut:
                out[g] = self._against(x, side, g).sum()
            return out

        def top(x, side):                                # no arrangement of track x at a place gives more
            most, loose = _most(x)
            mask = np.zeros(self.n)
            mask[loose] = 1.0
            return most[0] + side[4][:, 0] + side[5] @ mask
        # the track whose markers tell the states apart best first: it rules out most places
        tells = [np.log10(np.maximum(d.min(-1), 1e-3 * d.max(-1)) / d.max(-1)).sum()
                 for d in (np.einsum("naa->na", x) for x in mats)]
        first = np.argsort(tells)
        best = None
        for m in (mats, self._turn(mats)):
            bound = [[top(x, side) for side in sides] for x in m]
            for order in self._orders():
                tot = 0.0
                left = sum(bound[i][j] for i, j in enumerate(order))
                if left.max() < need and not any(c.any() for c in self.cut):
                    continue
                for i in first:
                    left = left - bound[i][order[i]]
                    tot = tot + np.max([on(f, sides[order[i]], bound[i][order[i]], need - tot - left)
                                        for f in self._flips(m[i])], axis=0)
                best = tot if best is None else np.maximum(best, tot)
        if best is None:
            return np.full(self.gap.size + 2, -np.inf)
        return np.where(best >= need, best, -np.inf)

    def place_most(self, mats, sides):
        """At least the largest value of at_places over all places: top of at_places with every offspring at its own
        best place, in the best arrangement. Infinite where a track has a segment boundary (no such bound there)."""
        if any(c.any() for c in self.cut):
            return np.inf
        best = -np.inf
        for m in (mats, self._turn(mats)):
            most = []
            for x in m:
                same, other = _widest(x)
                loose = other > _STAYS * same
                most.append((np.log10(np.maximum(np.where(loose, same + other, same), _TINY)).sum(), loose))
            for order in self._orders():
                best = max(best, sum(got + np.where(loose, sides[j][7], sides[j][6]).sum()
                                     for (got, loose), j in zip(most, order)))
        return float(best)

    def offspring_at(self, mats, sides, y):
        """Per offspring, the value of at_places at place y, in the arrangement that is best over all of them."""
        best = None
        for m in (mats, self._turn(mats)):
            for order in self._orders():
                own = 0.0
                for i, j in enumerate(order):
                    got = [self._against(f, sides[j], y) for f in self._flips(m[i])]
                    own = own + max(got, key=lambda x: x.sum())
                if best is None or own.sum() > best.sum():
                    best = own
        return best

    def _flips(self, x):
        return (x, x[:, ::-1, ::-1]) if self.mirror else (x,)

    def _against(self, x, side, y):
        """Per offspring, log10 of the likelihood of matrix x at place y over that of the place without it. Between
        two segments a stretch is next to either of them."""
        left, right, base, cut = side[0][y], side[1][y], side[2][y], side[3]
        if y not in cut:
            return np.log10(np.maximum(np.einsum("na,nab,nb->n", left, x, right), _TINY) / np.maximum(base, _TINY))
        before = np.log10(np.maximum(np.einsum("na,nab->n", left, x), _TINY))
        behind = np.log10(np.maximum(np.einsum("a,nab,nb->n", self.prior, x, right), _TINY)
                          / np.maximum((self.prior * right).sum(-1), _TINY))
        return before if before.sum() >= behind.sum() else behind

    def here(self, mats, a, b):
        """log10 likelihood of the loci a + 1 .. b where they sit, between gap a and gap b (a = -1, b = last locus:
        an end of the chromosome). An error of the phasing is no error of the reference: the stretch or what follows it
        may be mirrored or, where the parents are unknown, the stretch be in the wrong track, and the best of these
        counts. Across a boundary between segments no linkage counts too."""
        last = self.pos.size - 1
        one = {}
        for j in range(len(mats)):
            cut = self.cut[j]
            lefts, rights = [np.full((self.n, self.k), self.prior)], [np.ones((self.n, self.k))]
            if a >= 0:
                lefts = [self.ahead[j][a]] + (lefts if cut[a] else [])
            if b < last:
                rights = [self.back[j][b]] + ([self.back[j][b][:, ::-1]] if self.mirror else [])
                if cut[b]:
                    rights += [np.repeat((self.prior * self.tail[j][b + 1]).sum(-1, keepdims=True), self.k, axis=1)]
            lefts, rights = np.stack(lefts), np.stack(rights)
            for i in range(len(mats)) if self.swap else (j,):
                one[i, j] = _seated(np.ascontiguousarray(mats[i]), lefts, rights, self.mirror)
        return max(sum(one[i, j] for i, j in enumerate(order)) for order in self._orders())

    def joined(self, a, b):
        """log10 likelihood of the loci left of gap a and right of gap b next to each other, without those between, in
        the better phase where it is open (as in here)."""
        if a < 0 or b == self.pos.size - 1:
            return 0.0 if a >= 0 else float(sum(_sum_log((self.prior * t[b + 1]).sum(-1)) for t in self.tail))
        out = 0.0
        tr = _trans(hmm.haldane_switch(self.gap[a] + self.gap[b], self.r), self.k)
        for h, t, cut in zip(self.head, self.tail, self.cut):
            ways = [_sum_log(((h[a] @ tr) * t[b + 1]).sum(-1))]
            if self.mirror:
                ways.append(_sum_log(((h[a][:, ::-1] @ tr) * t[b + 1]).sum(-1)))
            if cut[a:b + 1].any():
                ways.append(_sum_log((self.prior * t[b + 1]).sum(-1)))
            out += max(ways)
        return out


def _choose(found):
    """The stretches that together explain the most: the set with the largest sum of LODs in which any two neighbors
    are separated by more loci than the smaller of them has. Closer ones would both be credited with the switches
    between them, and what lies between would be the odd one out, not they. Nor can a stretch go next to another one
    that leaves: then the best supported stretch of all goes alone, and the rest is looked at again without it."""
    def clash(f, g):
        return any(x["place"] is not None and x["place"][0] <= y["last"] and x["place"][1] >= y["first"]
                   for x, y in ((f, g), (g, f)))
    out = _best_set(found)
    if any(clash(f, g) for i, f in enumerate(out) for g in out[:i]):
        out = [max(found, key=lambda f: f["lod"])]
    return out


def _best_set(found):
    """The set of _choose without its last condition, left to right."""
    found = sorted(found, key=lambda f: f["b"])
    size = np.array([f["b"] - f["a"] for f in found])
    a, b = np.array([f["a"] for f in found]), np.array([f["b"] for f in found])
    best, came = np.zeros(len(found)), np.full(len(found), -1)
    for i, f in enumerate(found):
        ok = np.nonzero(a[i] - b[:i] > np.minimum(size[:i], size[i]))[0]
        if ok.size:
            came[i] = ok[best[ok].argmax()]
        best[i] = f["lod"] + (best[came[i]] if came[i] >= 0 else 0.0)
    out, i = [], int(best.argmax()) if found else -1
    while i >= 0:
        out.append(found[i])
        i = int(came[i])
    return out[::-1]


def _around(v, y, last):
    """First and last locus of the neighborhood of place y: the places next to each other whose LOD (v) is within one
    unit of the best, the usual support interval of linkage mapping. Places: the gaps 0 .. last - 1, then (last) before
    the first locus and (last + 1) behind the last one."""
    g = {last: 0, last + 1: last - 1}.get(y, y)
    lo, hi = g, g
    while lo > 0 and v[lo - 1] >= v[y] - 1.0:
        lo -= 1
    while hi < last - 1 and v[hi + 1] >= v[y] - 1.0:
        hi += 1
    return lo, hi + 1


@njit(cache=True)
def _alike_states(x, y):
    """How well the states x and y (K) say the same, and the same in mirror image: the sum of their products over that
    of their largest, at most 1. An offspring that is sure of neither state pays nothing for joining the two."""
    k = x.size
    as_is, flipped, a, b = 0.0, 0.0, 0.0, 0.0
    for v in range(k):
        as_is += x[v] * y[v]
        flipped += x[v] * y[k - 1 - v]
        a, b = max(a, x[v]), max(b, y[v])
    top = max(a * b, 1e-30)
    return min(max(as_is / top, 1e-15), 1.0), min(max(flipped / top, 1e-15), 1.0)


@njit(cache=True)
def _both_ends(a, b, saved, heads, tails, track, mirror):
    """Per pair of gaps (a, b): the most that the offspring can save (log10) when the loci between the two leave. Only
    one that switches at both ends saves anything: at most twice the geometric mean of what it saves at each (never
    below the smaller of the two, so that the product over all pairs of gaps is one matrix product, _candidates), and
    at most the sum of the two less what it costs to join its states left of a to those right of b. That is nothing
    when they are the same, and a crossover when they differ: an offspring with one crossover somewhere between, its
    place unknown, saves nothing. heads, tails (loci, offspring x tracks, K): _Map.head, _Map.tail side by side; track:
    the track of each column. Where the phase is open, what follows may be mirrored in either track."""
    out = np.zeros(a.size)
    n = saved.shape[1]
    for c in range(a.size):
        i, j = a[c], b[c] + 1
        o = 0
        while o < n:
            t, same, other = track[o], 0.0, 0.0
            less, held = 1.0, 0
            while o < n and track[o] == t:
                x, y = saved[i, o], saved[j - 1, o]
                if x * y > fc.MISPLACED_SAVED_MIN ** 2:
                    as_is, flipped = _alike_states(heads[i, o], tails[j, o])
                    most = 2.0 * math.sqrt(x * y)
                    same += max(0.0, min(most, x + y + math.log10(as_is)))
                    other += max(0.0, min(most, x + y + math.log10(flipped)))
                    less *= min(flipped / as_is, 1.0)
                    held += 1
                elif mirror:
                    as_is, flipped = _alike_states(heads[i, o], tails[j, o])
                    less *= min(flipped / as_is, 1.0)
                    held += 1
                if held == 16:
                    other += math.log10(less)
                    less, held = 1.0, 0
                o += 1
            out[c] += max(same, other + math.log10(less)) if mirror else same
    return out


@njit(cache=True)
def _short_most(saved, heads, tails, lik, trans, track, prior, mirror, pay, barred, reach):
    """Every stretch of up to `reach` loci inside the chromosome, gap before and gap behind it not barred, that gains
    anything when it leaves, is turned or goes elsewhere: rows (gap before, gap behind), and for each the larger LOD of
    the first two, summed over all offspring as in misplaced, and the most that all gain by the third (-inf where those
    that save something at both ends do not pay for the ends). A few markers against an offspring cost it less as errors
    than as two crossovers, so in a stretch this short the gain can be more than what is saved at its ends
    (_both_ends)."""
    n_l, n, k = heads.shape
    out, value = [], []
    m, w = np.zeros((n, k, k)), np.empty((k, k))
    left = np.zeros((n, k))
    for g in range(n_l - 2):
        if barred[g]:
            continue
        for o in range(n):
            tr = trans[track[o]]
            for v in range(k):
                left[o, v] = 0.0
                for u in range(k):
                    left[o, v] += heads[g, o, u] * tr[g, u, v]
                    m[o, u, v] = 0.0
                m[o, v, v] = lik[g + 1, o, v]
        for j in range(g + 1, min(g + reach, n_l - 2) + 1):
            none = turned = away = away_all = 0.0
            o = 0
            while o < n:
                t, same, other, go, go_other, every, every_other = track[o], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                p_same = p_other = p_none = p_turned = 1.0          # products of up to 16 offspring between logs
                p_every = p_every_other = 1.0
                held = 0
                tr = trans[t]
                while o < n and track[o] == t:
                    x = m[o]
                    if j > g + 1:
                        top = 0.0
                        for u in range(k):
                            for v in range(k):
                                w[u, v] = 0.0
                                for q in range(k):
                                    w[u, v] += x[u, q] * tr[j - 1, q, v]
                                w[u, v] *= lik[j, o, v]
                                top = max(top, w[u, v])
                        for u in range(k):
                            for v in range(k):
                                x[u, v] = w[u, v] / top
                    here = back = alone = as_is = flipped = 0.0
                    for v in range(k):
                        right = 0.0
                        for q in range(k):
                            right += tr[j, v, q] * tails[j + 1, o, q]
                        for u in range(k):
                            here += left[o, u] * x[u, v] * right
                            back += left[o, u] * x[v, u] * right
                            alone += prior[u] * x[u, v]
                        as_is += left[o, v] * tails[j + 1, o, v]
                        flipped += left[o, v] * tails[j + 1, o, k - 1 - v]
                    here = max(here, 1e-15)
                    best = 0.0
                    for u in range(k):
                        for v in range(k):
                            best = max(best, x[u, v])
                    g1 = max(1.0, max(as_is, 1e-15) * best / here)
                    g2 = max(1.0, max(flipped, 1e-15) * best / here)
                    if saved[g, o] * saved[j, o] > fc.MISPLACED_SAVED_MIN ** 2:
                        go += math.log10(g1)
                        go_other += math.log10(g2)
                    p_every *= g1
                    p_every_other *= g2
                    p_same *= max(as_is, 1e-15) / here
                    p_other *= max(flipped, 1e-15) / here
                    p_none *= max(alone, 1e-15)
                    p_turned *= max(back, 1e-15) / here
                    o += 1
                    held += 1
                    if held == 16 or o == n or track[o] != t:
                        same += math.log10(p_same)
                        other += math.log10(p_other)
                        none += math.log10(p_none)
                        turned += math.log10(p_turned)
                        every += math.log10(p_every)
                        every_other += math.log10(p_every_other)
                        p_same = p_other = p_none = p_turned = p_every = p_every_other = 1.0
                        held = 0
                # in mirror image what follows costs the others a crossover each
                away += max(go, go_other + min(other - same, 0.0)) if mirror else go
                away_all += max(every, every_other + min(other - same, 0.0)) if mirror else every
                if mirror:
                    same = max(same, other)
                none += same
            if barred[j]:
                continue
            paid = pay[g] + pay[j]
            if max(none, turned, away) > paid:
                out.append((g, j))
                value.append((max(none, turned) - paid, away_all - paid if away > paid else -math.inf))
    return out, value


def _candidates(world, pay, any_cut, bar, far):
    """Stretches worth a look: (gap before, gap behind) per row (gap -1: from the first locus, the last gap + 1: to the
    last one); a short one also where another place may give it a LOD of far or more (before any correction). A stretch can
    gain only what the offspring save that switch at both its ends, or at its one end inside the chromosome, and it
    pays for these ends (pay): where that leaves less than bar nothing need be computed. At a segment boundary new
    linkage may add to it, so there the other end need only pay for itself; such a stretch does not reach over a place
    where every track has a boundary, nothing showing it to be one piece. Short stretches, and those between the gaps
    at which the offspring save most, are looked at on weaker grounds (MISPLACED_SHORT_LOCI, MISPLACED_JUNCTIONS)."""
    saved = world.saved()
    last = saved.shape[0]
    per_gap = saved.sum(axis=1)
    cuts = np.nonzero(any_cut)[0]
    ends = np.nonzero((per_gap - pay >= bar) | any_cut)[0]
    heads, tails = np.concatenate(world.head, axis=1), np.concatenate(world.tail, axis=1)
    track = np.repeat(np.arange(len(world.head)), world.n)
    rows = [np.stack([np.full(ends.size, -1), ends], 1), np.stack([ends, np.full(ends.size, last)], 1)]
    # the gaps at which the offspring save most beyond the price (junctions), and a few loci at an end (as below): the
    # part up to either end of the chromosome
    junctions = np.nonzero((per_gap >= pay) & ~any_cut)[0]
    most_saved = np.argsort(pay[junctions] - per_gap[junctions], kind="stable")[:fc.MISPLACED_JUNCTIONS]
    junctions = np.sort(junctions[most_saved])
    short = min(fc.MISPLACED_SHORT_LOCI, last)
    for at, left in ((np.r_[:short, junctions], True), (np.r_[last - short:last, junctions], False)):
        out = np.full(at.size, -1 if left else last)
        rows.append(np.stack([out, at] if left else [at, out], 1))
    paid = np.nonzero((per_gap >= pay) | any_cut)[0]
    parts = np.r_[0, np.cumsum(np.all(world.cut, axis=0))]            # boundaries of every track before each gap
    for c in cuts:
        before, behind = paid[paid < c], paid[paid > c]
        before, behind = before[parts[c] - parts[before + 1] == 0], behind[parts[behind] - parts[c + 1] == 0]
        rows += [np.stack([before, np.full(before.size, c)], 1), np.stack([np.full(behind.size, c), behind], 1)]
    at = np.nonzero((2.0 * per_gap - pay >= bar) & ~any_cut)[0]
    root = np.sqrt(saved[at]).astype(np.float32)
    lik = np.concatenate(world.liks, axis=1)
    trans = np.stack(world.trans)
    for lo in range(0, at.size, _PAIR_ROWS):
        i, j = np.nonzero(2.0 * (root[lo:lo + _PAIR_ROWS] @ root[lo:].T) - pay[at[lo:lo + _PAIR_ROWS], None]
                          - pay[at[lo:]] >= bar)
        a, b = at[lo + i[i < j]], at[lo + j[i < j]]
        near = b - a <= (last + 1) // 2
        a, b = a[near], b[near]
        got = _both_ends(a, b, saved, heads, tails, track, world.mirror) - pay[a] - pay[b]
        rows.append(np.stack([a, b], 1)[got >= bar])
    # every pair of junctions
    seen = world.switches()
    i, j = np.triu_indices(junctions.size, 1)
    a, b = junctions[i], junctions[j]
    near = b - a <= (last + 1) // 2
    rows.append(np.stack([a[near], b[near]], 1))
    # short ones: an offspring that has a crossover in the gap that is the stretch's new place gains by it too, the
    # crossover having more room there
    short, value = _short_most(saved, heads, tails, lik, trans, track, world.prior, world.mirror, pay, any_cut,
                               fc.MISPLACED_SHORT_LOCI)
    if len(short):
        short, value = np.array(short, dtype=np.int64), np.array(value)
        cross = seen.sum(axis=1)
        room = np.array([(cross * np.log10(1.0 + (world.pos[j] - world.pos[i + 1]) / np.maximum(world.gap, 1))).max()
                         for i, j in short])
        there = value[:, 1] + room >= far
        rows.append(short[there | (value[:, 0] >= bar)])
    rows = np.unique(np.concatenate(rows), axis=0)
    return rows[rows[:, 1] - rows[:, 0] <= (last + 1) // 2]


def misplaced(liks: list, pos: np.ndarray, cuts: list, r: float, mirror: bool, swap: bool) -> list[dict]:
    """Stretches of loci that do not belong where they sit (see the module docstring).

    liks    per track, likelihood (loci, offspring, K) of the observations under each state, on the common loci of
            the tracks; ones where a track has no marker
    pos     locus positions, increasing
    cuts    per track, the positions at which a new segment begins
    r       crossover rate per bp and meiosis to start from; the test uses the family's own (one round of counting the
            switches of the decoded offspring)
    mirror  whether the phase of a stretch is open (False when the parents give it)
    swap    whether the two tracks may change roles at another place (parents unknown)
    Returns one dict per stretch, left to right: first, last (loci), lod (against sitting there as it is, after
    correction), kind:
      'place'   inherited like another place of the chromosome; place: first and last locus of the neighborhood it
                fits best, within one LOD unit; home: first and last locus of all the places that fit less than LOD_MIN
                worse than the best, which is where it can belong (one offspring with a crossover in a narrow gap
                makes a sharp peak there, not a home); data: offspring that say anything about its states; agree: those
                of them whose own evidence does not speak against the best place
      'turned'  fits where it is, the other way around
      'none'    linked to no place of the chromosome
    Of two neighboring stretches that should change places the one with fewer loci is the one out of place.
    """
    if pos.size < 3:
        return []
    k, n = liks[0].shape[2], liks[0].shape[1]
    total = n * len(liks) * (2 if k == 3 else 1)
    world = _Map(liks, pos, cuts, r, mirror, swap)
    any_cut = np.any(world.cut, axis=0)
    seen = world.switches()
    count = float(seen[~any_cut].sum())
    world = _Map(liks, pos, cuts, (1.0 + count) / (total * max(world.span, 1.0)), mirror, swap)
    last = pos.size - 1
    pay = np.where(any_cut, 0.0, np.log10(world.span / np.maximum(world.gap, 1)))
    places = math.log10(1.0 + count)
    ways = math.log10(2 * (2 ** len(liks) if mirror else 1) * (2 if world.swap else 1))
    found, sides = [], None
    far = fc.LOD_MIN + places + ways
    rows = _candidates(world, pay, any_cut, fc.LOD_MIN, far)

    def weigh(a, b, m, world, sides):
        """The stretch of the loci a + 1 .. b as one of the dicts above, or None. sides(): world.sides()."""
        here, joined = world.here(m, a, b), world.joined(a, b)
        gain = joined - here - (pay[a] if a >= 0 else 0.0) - (pay[b] if b < last else 0.0)
        none = gain + sum(_sum_log(np.einsum("a,nab->n", world.prior, x)) for x in m)
        turned = world.here(world._turn(m), a, b) - joined + gain - math.log10(2.0)
        there, at = -np.inf, sides()
        if max(none, turned) >= fc.LOD_MIN or gain + world.place_most(m, at) >= far:
            # LOD_MIN less than needed, so that every place that the data cannot tell from the best one is known
            v = world.at_places(m, at, places + ways - gain)
            v[max(a, 0):b + 1] = -np.inf
            if a < 0:
                v[-2] = -np.inf
            if b == last:
                v[-1] = -np.inf
            y = int(v.argmax())
            there = gain + v[y] - places - ways
        lod = max(there, none, turned)
        if lod < fc.LOD_MIN:
            return None
        f = dict(a=a, b=b, first=a + 1, last=b, lod=float(lod), kind="none", place=None, home=None, agree=None,
                 data=None)
        if there >= fc.LOD_MIN and there - none >= fc.LOD_MIN and there > turned:
            lo, hi = _around(v, y, last)
            if (a + 1 - hi if hi <= a else lo - b) >= b - a:
                own = world.offspring_at(m, at, y)
                alone = sum(np.log10(np.maximum(np.einsum("a,nab->n", world.prior, x), _TINY)) for x in m)
                data = np.any([np.ptp(lik[a + 1:b + 1], axis=2).max(axis=0) > _SAME for lik in liks], axis=0)
                fits = np.nonzero(v >= v[y] - fc.LOD_MIN)[0]
                fits = np.where(fits < last, fits, np.where(fits == last, 0, last - 1))
                f.update(kind="place", place=(lo, hi), home=(int(fits.min()), int(fits.max()) + 1),
                         agree=int((data & (own >= alone)).sum()), data=int(data.sum()))
            elif turned >= fc.LOD_MIN:               # it changes places with fewer loci than its own: they moved
                f.update(kind="turned", lod=float(turned))
            else:
                return None
        elif turned == lod:
            f["kind"] = "turned"
        return f

    def all_sides():
        nonlocal sides
        sides = sides or world.sides()
        return sides
    for a, b, m in world.stretches(rows):
        f = weigh(a, b, m, world, all_sides)
        if f is not None:
            found.append(f)
    # what the map says of a place near a stretch comes in part from the stretch's own loci, which then count twice: the
    # ones chosen are weighed again against a map without them
    sure = set()
    while True:
        out = _choose(found)
        f = next((f for f in out if f["kind"] == "place" and (f["a"], f["b"]) not in sure), None)
        if f is None:
            return out
        a, b = f["a"], f["b"]
        sure.add((a, b))
        (m,) = (x for *_, x in world.stretches(np.array([[a, b]])))
        rest = world.without(a, b)
        new = weigh(a, b, m, rest, rest.sides)
        found = [new if g is f else g for g in found if g is not f or new is not None]
