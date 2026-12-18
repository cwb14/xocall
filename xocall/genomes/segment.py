"""Identical (I) and divergent (D) blocks of a unit: its best path, and the blocks that path supports.

The SNVs of a unit lie at callable positions pos[0] < ... < pos[n - 1] in [0, T). Each state has its rate classes
(caller.emission_model): a stretch draws a class by its weight, the class is redrawn now and then along it, and
SNVs fall at the rate of the class.

1. Stretches. The path cuts [0, T) into stretches of alternating state, of any length. Its score is the
   log-likelihood of the SNVs, along the best classes at the SNVs (summed over the classes in the gaps between
   them), less a fixed cost for each switch; the path with the highest score of all is taken. Giving a stretch the
   state of its neighbors leaves a path too, which takes its switches away, so every stretch of the best one is
   supported against leaving it out by at least the cost of the switches it adds.
2. Blocks. A short stretch cannot be a block (a conserved gene in divergent sequence, a cluster of SNVs in identical
   sequence) and lies inside one. The blocks are cut at switches of the path, are large enough when there are more
   than one, and give the fewest bases a state other than that of their stretch (of equals, the fewest blocks).
   Large enough: the stretches of its own state in an identical block hold at least lmin callable bases, since
   missing SNVs mean nothing where nothing was compared. Those of a divergent block span at least lmin bases of the
   reference, compared or not (divergent sequence aligns worse), and hold the SNVs that lmin bases at the boundary
   rate would (caller.blocks), which a cluster beside a gap does not. A block inside a unit thus begins and ends with
   a stretch of its own state, and such stretches make up at least half of it.

To ask for blocks of lmin bases in step 1 instead would stretch each short cluster of SNVs to lmin over identical
sequence, where that costs less than leaving the cluster out.

Where a switch lies: beside an SNV of its divergent side. The whole gap between the last SNV on one side and the
first on the other counts as identical, its most likely state (no identical class is faster than a divergent
one). A D stretch therefore runs from its first to its last SNV, an I stretch fills the place between two D
stretches (and may hold no SNV), and the log-likelihoods of the stretches add up (_span_ll).

Both steps are exact and take time proportional to the number of SNVs. With the tables of two units (scores), the
unit joined from them at any place is segmented (splice) without going through its SNVs again.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit

NONE = -1e300                 # log score of what cannot be
VIA, EDGE, END = 50, 100, 101
# links between stretches, beyond the class of the neighboring one: VIA + class, the stretch of state D beyond an
# I stretch without SNVs; EDGE, such an I stretch and then the edge of the unit; END, the edge of the unit


class Model(NamedTuple):
    """Rate classes of the two states (row 0 = I, 1 = D; caller.segment_model): class rates, log weights, the
    spectral form of each state's class process (ev, U, root: caller._spectral), and the cost of a switch (natural
    log)."""
    lam: np.ndarray
    logw: np.ndarray
    ev: np.ndarray
    U: np.ndarray
    root: np.ndarray
    cost: float


class Scores(NamedTuple):
    """A unit and, for each of its SNVs i, state s and class c there: F, the best score of a path up to SNV i, and
    first[i, s, c], the first SNV of its last stretch; B, that of what follows SNV i, and last[i, s, c], the last
    SNV of the stretch that goes on (both -1 for a D stretch that an I stretch without SNVs parts from the edge of
    the unit). before[i, s] and after[i, s]: what lies beyond a stretch of state s whose first or last SNV is i (the
    class there, or a link above)."""
    pos: np.ndarray
    T: int
    F: np.ndarray
    first: np.ndarray
    before: np.ndarray
    B: np.ndarray
    last: np.ndarray
    after: np.ndarray


@njit(cache=True)
def _log_within(g, ev, U, root, out):
    """out[a, b] = log P(no SNV over g callable bases, class b at their end | class a at their start) within one
    state, exact for its reversible class process: S^-1 U diag(e^(ev g)) U^T S, S = diag(root)."""
    k = ev.size
    if g <= 0:
        for a in range(k):
            for b in range(k):
                out[a, b] = 0.0 if a == b else NONE
        return
    top = ev[k - 1]
    e = np.exp((ev - top) * g)
    for a in range(k):
        for b in range(k):
            t = 0.0
            for i in range(k):
                t += U[a, i] * U[b, i] * e[i]
            out[a, b] = top * g + math.log(t * root[b] / root[a]) if t > 0.0 else NONE


@njit(cache=True)
def _lse(v):
    m = v.max()
    if m <= NONE:
        return NONE
    t = 0.0
    for x in v:
        t += math.exp(x - m)
    return m + math.log(t)


@njit(cache=True)
def _gap(g, ev, U, root, X, S):
    """Over a gap of g callable bases without an SNV: X[s, a, b] as in _log_within for each state s, and S[s, a], the
    log probability of no SNV in it from class a at one of its ends."""
    for s in range(2):
        _log_within(g, ev[s], U[s], root[s], X[s])
        for a in range(S.shape[1]):
            S[s, a] = _lse(X[s, a])


@njit(cache=True)
def _join(f, b, X, S, logw, cost, out, link):
    """Best way over a gap (_gap) from scores f[s, a] on its one side to each state and class on the other: out[s,
    b], and link[s, b], the class it comes from, plus 1000 when in the other state or beyond an I stretch without
    SNVs (then plus VIA). b[s, b]: added to each (log rates at the SNV there, and what follows it)."""
    k = f.shape[1]
    empty = _lse(logw[0] + S[0])                      # a whole I stretch in the gap
    d = int(np.argmax(f[1]))
    i = int(np.argmax(f[0] + S[0]))
    for c in range(k):
        for s in range(2):
            m, l = NONE, 0
            for a in range(k):
                x = f[s, a] + X[s, a, c]
                if x > m:
                    m, l = x, a
            # the gap belongs to the I side
            x = f[1, d] - cost + logw[0, c] + S[0, c] if s == 0 else f[0, i] + S[0, i] - cost + logw[1, c]
            if x > m:
                m, l = x, 1000 + (d if s == 0 else i)
            if s == 1:
                x = f[1, d] - 2 * cost + empty + logw[1, c]
                if x > m:
                    m, l = x, 1000 + VIA + d
            out[s, c] = m + b[s, c]
            link[s, c] = l


@njit(cache=True)
def _edge(S, logw, cost, out, link):
    """Best start at the edge of a unit, over a gap to its first SNV (or, the class process being reversible, from
    its last SNV to its end): out[s, c] for state s and class c at the SNV, the weight of c included, and link[s]."""
    for c in range(S.shape[1]):
        out[0, c], out[1, c] = logw[0, c] + S[0, c], logw[1, c] + S[1, c]
        link[0, c] = link[1, c] = 1000 + END
        x = _lse(logw[0] + S[0]) - cost + logw[1, c]
        if x > out[1, c]:
            out[1, c], link[1, c] = x, 1000 + EDGE


@njit(cache=True)
def _pass(pos, T, cost, lam, logw, ev, U, root, back):
    """F, first and before of a unit (Scores), or with back B, last and after: the same pass from its other end, in
    which the score of a class leaves out its own weight and the rate at its SNV (what follows, given it)."""
    n, k = pos.size, lam.shape[1]
    loglam = np.log(lam)
    F, far = np.empty((n, 2, k)), np.empty((n, 2, k), dtype=np.int32)
    beyond = np.zeros((n, 2), dtype=np.int8)
    X, S, f, link = np.zeros((2, k, k)), np.zeros((2, k)), np.zeros((2, k)), np.zeros((2, k), dtype=np.int64)
    for m in range(n):
        i = n - 1 - m if back else m
        if m == 0:
            _gap(float(T - pos[i] if back else pos[i]), ev, U, root, X, S)
            _edge(S, logw, cost, F[i], link)
            F[i] += loglam
        else:
            j = i + 1 if back else i - 1
            _gap(float(abs(pos[i] - pos[j])), ev, U, root, X, S)
            _join(F[j], loglam, X, S, logw, cost, F[i], link)
        for s in range(2):
            for c in range(k):
                if link[s, c] < 1000:
                    far[i, s, c] = far[j, s, link[s, c]]
                elif link[s, c] == 1000 + EDGE:          # the one link that may differ between classes
                    far[i, s, c] = -1
                else:
                    far[i, s, c], beyond[i, s] = i, link[s, c] - 1000
    if back:                                         # both passes count SNV i and its class: once is enough
        F -= logw + loglam
    return F, far, beyond


@njit(cache=True)
def _walk(pos, far, beyond, i, s, c, edge, shift, out):
    """The D stretches from SNV i, in state s and class c there, on to one edge of the unit (edge: its first base 0,
    with first and before, or its end T, with last and after), as (start, end) in the order met, moved by shift."""
    back = edge > 0
    while True:
        j = far[i, s, c]
        if j < 0:
            j, code = pos.size - 1 if back else 0, EDGE
        else:
            code = beyond[j, s]
        if s == 1:
            z = edge if code == END else pos[j] + back + shift
            out.append((pos[i] + shift, z) if back else (z, pos[i] + 1 + shift))
        if code >= EDGE:
            return
        i = j + 1 if back else j - 1
        if code >= VIA:
            c = code - VIA
        else:
            s, c = 1 - s, int(code)


@njit(cache=True)
def _fill(d, T):
    """All stretches (start, end, state) of [0, T), from its D stretches in order: I is what lies between."""
    out = np.empty((2 * len(d) + 1, 3), dtype=np.int64)
    m, at = 0, np.int64(0)
    for s, e in d:
        if s > at:
            out[m, 0], out[m, 1], out[m, 2] = at, s, 0
            m += 1
        out[m, 0], out[m, 1], out[m, 2] = s, e, 1
        m += 1
        at = e
    if at < T:
        out[m, 0], out[m, 1], out[m, 2] = at, T, 0
        m += 1
    return out[:m]


@njit(cache=True)
def _blocks(st, lmin, span, snv, few):
    """Blocks (start, end, state) from stretches (step 2 of the module docstring). Cost of a block: its bases in
    stretches of the other state, times the number of stretches + 1, plus one for the block. best[j]: the least cost of
    what ends with stretch j, at a switch. The least best[i - 1] - other[s, i] over the stretches i at which a block
    of state s long enough at j can begin moves on with j."""
    m = st.shape[0]
    T = st[m - 1, 1]
    unit = np.int64(m + 1)
    other = np.zeros((2, m + 1), dtype=np.int64)      # bases before stretch i that are not of state s
    for i in range(m):
        for s in range(2):
            other[s, i + 1] = other[s, i] + (st[i, 1] - st[i, 0] if st[i, 2] != s else 0)
    size = np.zeros((2, m + 1), dtype=np.int64)       # what counts toward the minimum, before stretch i
    held = np.zeros(m + 1, dtype=np.int64)            # SNVs of divergent stretches before stretch i
    for i in range(m):
        d = st[i, 2]
        size[0, i + 1] = size[0, i] + (st[i, 1] - st[i, 0] if d == 0 else 0)
        size[1, i + 1] = size[1, i] + (span[i] if d == 1 else 0)
        held[i + 1] = held[i] + (snv[i] if d == 1 else 0)
    big = np.int64(1) << 62
    best, frm = np.full(m, big), np.zeros(m, dtype=np.int64)
    low, arg, nxt = np.full(2, big), np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
    top, topi, tops = big, 0, 0
    for j in range(m):
        for s in range(2):
            if j < m - 1 and st[j, 2] != s:
                continue
            i = nxt[s]
            while i <= j and size[s, j + 1] - size[s, i] >= lmin and (s == 0 or held[j + 1] - held[i] >= few):
                before = np.int64(0) if i == 0 else best[i - 1] if st[i, 2] == s else big
                if before < big and before - other[s, i] * unit < low[s]:
                    low[s], arg[s] = before - other[s, i] * unit, i
                i += 1
            nxt[s] = i
            if j < m - 1:
                if low[s] < big:
                    best[j], frm[j] = low[s] + other[s, j + 1] * unit + 1, arg[s]
            else:
                for x, i in ((low[s], arg[s]), (np.int64(0), np.int64(0))):      # or one block, of any length
                    if x < big and x + other[s, m] * unit + 1 < top:
                        top, topi, tops = x + other[s, m] * unit + 1, i, s
    cuts = [(topi, tops)]
    while cuts[-1][0] > 0:
        j = cuts[-1][0] - 1
        cuts.append((frm[j], int(st[j, 2])))
    out = np.empty((len(cuts), 3), dtype=np.int64)
    for x in range(len(cuts)):
        i, s = cuts[len(cuts) - 1 - x]
        out[x, 0], out[x, 1], out[x, 2] = st[i, 0], T, s
        if x:
            out[x - 1, 1] = st[i, 0]
    return out


@njit(cache=True)
def _best(x):
    """Place (state, class) of the greatest of x[s, c]."""
    i = int(np.argmax(x))
    return i // x.shape[1], i % x.shape[1]


@njit(cache=True)
def _splice(Ap, AF, Af, Ab, ua, Bp, BT, BB, Bl, Ba, ub, cost, lam, logw, ev, U, root):
    """Stretches of the unit made of A's SNVs left of ua and B's from ub on. With all of A and none of B (ub = BT =
    ua = T): those of A."""
    p, q, shift = int(np.searchsorted(Ap, ua)), int(np.searchsorted(Bp, ub)), ua - ub
    T, k = BT + shift, lam.shape[1]
    X, S, link = np.zeros((2, k, k)), np.zeros((2, k)), np.zeros((2, k), dtype=np.int64)
    x = np.zeros((2, k))
    d = [(np.int64(0), np.int64(0))]
    d.pop()
    if p == 0 and q == Bp.size:
        return _fill(d, T)
    if p == 0 or q == Bp.size:
        _gap(float(Bp[q] + shift if p == 0 else T - Ap[p - 1]), ev, U, root, X, S)
        _edge(S, logw, cost, x, link)
        if p == 0:
            s, c = _best(x + np.log(lam) + BB[q])
            _walk(Bp, Bl, Ba, q, s, c, T, shift, d)
            if s == 1 and link[s, c] == 1000 + END:
                d[0] = (np.int64(0), d[0][1])
            return _fill(d, T)
        s, c = _best(x - logw + AF[p - 1])
        _walk(Ap, Af, Ab, p - 1, s, c, np.int64(0), np.int64(0), d)
        if s == 1 and link[s, c] == 1000 + END:
            d[0] = (d[0][0], T)
        return _fill(d[::-1], T)
    _gap(float(Bp[q] + shift - Ap[p - 1]), ev, U, root, X, S)
    _join(AF[p - 1], np.log(lam) + BB[q], X, S, logw, cost, x, link)
    s, c = _best(x)
    l = int(link[s, c])
    one = l < 1000                                   # the stretch goes on across the place
    l = l if one else l - 1000
    via = l >= VIA
    _walk(Ap, Af, Ab, p - 1, s if one or via else 1 - s, l - VIA if via else l, np.int64(0), np.int64(0), d)
    d = d[::-1]
    m = len(d)
    _walk(Bp, Bl, Ba, q, s, c, T, shift, d)
    if one and s == 1:
        d[m - 1] = (d[m - 1][0], d[m][1])
        del d[m]
    return _fill(d, T)


def stretches(pos, T: int, model: Model) -> np.ndarray:
    """The best path of a unit with SNVs at pos (sorted callable coordinates) in [0, T): its stretches, int64 (m, 3)
    of start, end (exclusive), state (0 = I, 1 = D), of any length."""
    pos, T = np.ascontiguousarray(pos, dtype=np.int64), int(T)
    F, first, before = _pass(pos, T, model.cost, *model[:5], False)
    return _splice(pos, F, first, before, T, pos[:0], T, F, first, before, T, model.cost, *model[:5])


def blocks(st: np.ndarray, lmin: int, span=None, snv=None, few: float = 0.0) -> np.ndarray:
    """The blocks that a path's stretches support (module docstring, step 2), as the same kind of table. span: the
    reference bases each stretch spans (its callable bases when not given); snv: its SNVs, of which a divergent
    block holds at least few."""
    span = st[:, 1] - st[:, 0] if span is None else np.asarray(span, dtype=np.int64)
    snv = np.zeros(len(st), dtype=np.int64) if snv is None else np.asarray(snv, dtype=np.int64)
    return _blocks(st, int(lmin), span, snv, float(few))


def scores(pos, T: int, model: Model) -> Scores:
    """What splice needs of a unit."""
    pos, T = np.ascontiguousarray(pos, dtype=np.int64), int(T)
    return Scores(pos, T, *_pass(pos, T, model.cost, *model[:5], False), *_pass(pos, T, model.cost, *model[:5], True))


def splice(a: Scores, ua: int, b: Scores, ub: int, model: Model) -> np.ndarray:
    """The best path of the chimera of unit a left of callable base ua and unit b from ub on: that of stretches() on
    the chimera."""
    return _splice(a.pos, a.F, a.first, a.before, int(ua), b.pos, b.T, b.B, b.last, b.after, int(ub), model.cost,
                   *model[:5])


@njit(cache=True)
def _span_ll(pos, T, s, e, state, loglam, logw, ev, U, root):
    """Log-likelihood of one stretch [s, e) of the state given, along the best classes at its SNVs. An I
    stretch includes the gaps up to the SNVs on its two sides; a D stretch only those at the ends of the unit."""
    k = loglam.shape[1]
    i0, i1 = np.searchsorted(pos, s), np.searchsorted(pos, e)
    X, S = np.zeros((2, k, k)), np.zeros((2, k))
    left = 0 if i0 == 0 else pos[i0 - 1]
    right = T if i1 == pos.size else pos[i1]
    if i0 == i1:
        _gap(float(right - left), ev, U, root, X, S)
        return _lse(logw[state] + S[state])
    v, w, Y = np.zeros(k), np.zeros(k), np.zeros((k, k))
    _gap(float(pos[i0] - left), ev, U, root, X, S)
    for b in range(k):
        v[b] = logw[state, b] + loglam[state, b] + (S[state, b] if state == 0 or s == 0 else 0.0)
    for i in range(i0 + 1, i1):
        _log_within(float(pos[i] - pos[i - 1]), ev[state], U[state], root[state], Y)
        for b in range(k):
            w[b] = (v + Y[:, b]).max() + loglam[state, b]
        v[:] = w
    if state == 0 or e == T:
        _gap(float(right - pos[i1 - 1]), ev, U, root, X, S)
        for b in range(k):
            v[b] += S[state, b]
    return v.max()


@njit(cache=True)
def _block_lods(pos, T, st, bl, lam, logw, ev, U, root):
    loglam = np.log(lam)
    own = np.zeros(st.shape[0] + 1)
    for i in range(st.shape[0]):
        own[i + 1] = own[i] + _span_ll(pos, T, st[i, 0], st[i, 1], st[i, 2], loglam, logw, ev, U, root)
    out = np.zeros(bl.shape[0])
    for k in range(bl.shape[0]):                     # with the stretches of the other state on its two sides
        i = max(int(np.searchsorted(st[:, 0], bl[k, 0])) - 1, 0)
        j = min(int(np.searchsorted(st[:, 1], bl[k, 1])) + 2, st.shape[0])
        out[k] = own[j] - own[i] - _span_ll(pos, T, st[i, 0], st[j - 1, 1], 1 - bl[k, 2], loglam, logw, ev, U, root)
    return out / math.log(10)


def block_lods(pos, T: int, st: np.ndarray, bl: np.ndarray, model: Model) -> np.ndarray:
    """Evidence for each block (blocks) of a path (stretches), in LOD: the log-likelihood of the SNVs with the block's
    stretches of its state against that without any, all of the block being of the state of its neighbors (the other
    state, for a unit of one block). At least the cost of the switches this takes away."""
    return _block_lods(np.ascontiguousarray(pos, dtype=np.int64), int(T), st, bl, *model[:5])
