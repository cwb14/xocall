"""Interval algebra on numpy arrays. Intervals are 0-based, half-open [start, end)."""
import numpy as np

_LO = np.iinfo(np.int64).min
_HI = np.iinfo(np.int64).max


def merge_iv(starts, ends):
    """Merge half-open intervals (touching ones too). Returns sorted, disjoint (starts, ends) arrays."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if starts.size == 0:
        return starts, ends
    o = np.argsort(starts, kind="stable")
    s, e = starts[o], ends[o]
    ce = np.maximum.accumulate(e)
    brk = np.empty(s.size, dtype=bool)
    brk[0] = True
    brk[1:] = s[1:] > ce[:-1]
    idx = np.flatnonzero(brk)
    return s[idx], ce[np.r_[idx[1:] - 1, s.size - 1]]


def iv_cum(starts, ends):
    """Covered length before each sorted disjoint interval (length n+1); use with cov_upto."""
    lens = np.asarray(ends, dtype=np.int64) - np.asarray(starts, dtype=np.int64)
    return np.r_[0, np.cumsum(lens)]


def cov_upto(pos, starts, ends, cum):
    """Number of covered bases in [0, pos) for sorted disjoint intervals (vectorized over pos)."""
    pos = np.asarray(pos, dtype=np.int64)
    if starts.size == 0:
        return np.zeros(pos.shape, dtype=np.int64)
    i = np.searchsorted(starts, pos, side="right")  # intervals with start <= pos
    j = np.maximum(i - 1, 0)
    partial = np.where(i > 0, np.minimum(pos, ends[j]) - starts[j], 0)
    return cum[j] + np.maximum(partial, 0)


def cov_between(a, b, starts, ends, cum):
    """Covered bases in [a, b) for arrays a, b."""
    return cov_upto(b, starts, ends, cum) - cov_upto(a, starts, ends, cum)


def overlaps_any(a, b, starts, ends):
    """Boolean per query: does [a, b) overlap any sorted disjoint interval?"""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    i = np.searchsorted(ends, a, side="right")  # first interval with end > a
    ok = i < starts.size
    res = np.zeros(a.shape, dtype=bool)
    res[ok] = starts[i[ok]] < b[ok]
    return res


def _clip(s, e, gs, ge):
    """Pieces of each interval (s, e) inside sorted disjoint intervals (gs, ge); returns starts, ends, parent."""
    s = np.asarray(s, dtype=np.int64)
    e = np.asarray(e, dtype=np.int64)
    j0 = np.searchsorted(ge, s, side="right")   # first piece ending after s
    j1 = np.searchsorted(gs, e, side="left")    # first piece starting at or after e
    n = np.maximum(j1 - j0, 0)
    parent = np.repeat(np.arange(s.size, dtype=np.int64), n)
    first = np.repeat(np.cumsum(n) - n, n)
    j = np.repeat(j0, n) + (np.arange(parent.size, dtype=np.int64) - first)
    os_ = np.maximum(s[parent], gs[j])
    oe = np.minimum(e[parent], ge[j])
    keep = oe > os_
    return os_[keep], oe[keep], parent[keep]


def subtract(s, e, ms, me):
    """Remove masked intervals (ms, me; any order, may overlap) from intervals s, e (any order).
    Returns the kept pieces (starts, ends) and, for each piece, the index of the interval it came from."""
    ms, me = merge_iv(ms, me)
    gs = np.r_[np.int64(_LO), me]
    ge = np.r_[ms, np.int64(_HI)]
    return _clip(s, e, gs, ge)


def intersect(s, e, ms, me):
    """Pieces of intervals s, e (any order) that fall inside intervals ms, me (any order, may overlap).
    Returns (starts, ends, parent index) like subtract."""
    ms, me = merge_iv(ms, me)
    return _clip(s, e, ms, me)


def mask_multi(starts, ends):
    """Merged intervals covered two or more times by the given (possibly overlapping) intervals."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if starts.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.r_[starts, ends]
    d = np.r_[np.ones(starts.size, dtype=np.int64), -np.ones(ends.size, dtype=np.int64)]
    o = np.lexsort((d, pos))  # ends (-1) before starts (+1) at the same position
    pos, d = pos[o], d[o]
    cov = np.cumsum(d)
    sel = np.flatnonzero((cov[:-1] >= 2) & (pos[1:] > pos[:-1]))
    return merge_iv(pos[sel], pos[sel + 1])
