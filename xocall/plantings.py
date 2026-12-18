"""Planted crossovers shared among sequences: how many each sequence gets, and the recall of a whole run
from them. A total is shared among the sequences in proportion to their span (expected, allocate, spread),
so that planting time does not grow with the number of sequences; with a cap (the pool door), a sequence
above its share's cap gets the cap, and the recall of the run then weights every sequence by its span
(overall, weighted): the capped sequences each form a group, the others one group sampled at a single rate.
With the cap at the total (the genomes door, which plants in rounds) every sequence is sampled at one
rate."""
import numpy as np
from scipy import stats


def expected(span: dict, total: int, cap: int) -> dict:
    """Expected plantings per sequence from {sequence: span}: shares of `total` in proportion to the span, at
    most `cap` each (what a capped sequence cannot take goes to the others), 0 without a span. They add up to
    min(total, cap x sequences with a span)."""
    w = np.array([max(0.0, float(v)) for v in span.values()])
    out = np.zeros(w.size)
    left = np.argsort(-w, kind="stable")[:int((w > 0).sum())]          # largest first
    rest = min(int(total), int(cap) * left.size)
    while left.size and rest * w[left[0]] >= cap * w[left].sum() * (1 - 1e-9):
        out[left[0]] = cap                                             # the largest takes the cap
        rest -= cap
        left = left[1:]
    if left.size:
        out[left] = rest * w[left] / w[left].sum()
    return dict(zip(span, out.tolist()))


def spread(share, rng) -> np.ndarray:
    """Whole numbers with the given expected values (summing to a whole number), each rounded up or down at
    random: the cumulative shares, shifted by one uniform draw, are cut at the whole numbers (systematic
    sampling). Every item is sampled in proportion to its share, also those with shares far below 1, and the
    total is kept."""
    c = np.r_[0.0, np.cumsum(np.asarray(share, dtype=np.float64))]
    c[-1] = round(c[-1])
    return np.diff(np.floor(c + rng.random())).astype(np.int64)


def allocate(span: dict, rng, total: int, cap: int) -> dict:
    """Plantings per sequence: the expected ones, rounded by spread over the sequences in random order (so
    that no pattern in their order can line up with the cuts); a capped sequence gets the cap exactly."""
    names, e = list(span), np.array(list(expected(span, total, cap).values()))
    out = np.where(e >= cap, cap, 0)
    o = rng.permutation(np.flatnonzero((e > 0) & (e < cap)))
    out[o] = spread(e[o], rng)
    return dict(zip(names, out.tolist()))


def exact_interval(k: float, n: float, confidence: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) central interval of k / n at the confidence level; NaN when n is 0."""
    if n <= 0:
        return np.nan, np.nan
    a = (1 - confidence) / 2
    return (float(stats.beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0,
            float(stats.beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0)


def weighted(w, k, n, confidence: float) -> tuple[float, float, float]:
    """Recall over groups of plantings, each weighted by w (its span), and its interval: (recall, lo, hi), NaN
    when nothing was detectable. k, n: found and detectable plantings of each group. Interval: Korn-Graubard,
    the exact interval at an effective sample size, made for weighted proportions from grouped samples (Ward
    2019, doi:10.1177/1536867X19874221). The effective size is the binomial size with the variance of the
    weighted mean, and at most the one its weights alone allow, 1 / sum(w^2 / n), since a group in which
    everything was found shows no variance but is not certain. With one group it is the plain exact interval.
    A group with weight but nothing detectable could have any recall: it is left out of the recall, and the
    interval allows it 0 to 1."""
    w, k, n = (np.asarray(x, dtype=np.float64) for x in (w, k, n))
    ok = n > 0
    if not ok.any():
        return np.nan, np.nan, np.nan
    share = w[ok].sum() / w.sum()
    w, k, n = w[ok] / w[ok].sum(), k[ok], n[ok]
    p = k / n
    r = min(1.0, float(w @ p))
    size = 1 / float((w ** 2 / n).sum())
    var = float((w ** 2 * p * (1 - p) / n).sum())
    if var > 0:
        size = min(size, r * (1 - r) / var)
    lo, hi = exact_interval(r * size, size, confidence)
    return r, float(share * lo), float(share * hi + 1 - share)


def overall(per_chrom: dict, span: dict, total: int, cap: int, confidence: float) -> tuple[float, float, float]:
    """Recall of the whole run, the sequences weighted by their shares of the span, and its interval: (recall,
    lo, hi), NaN when nothing detectable was planted. per_chrom: {sequence: summed counts (hits, detectable)
    or None}; span: {sequence: span}, total and cap as given to allocate.

    The sequences at the cap got fewer plantings than their spans call for, so each is a group of its own;
    the others were all sampled at one rate, in proportion to their spans, so their pooled counts already
    weight them by span and they form one group. The recall is the mean of the groups' recalls, weighted by
    their spans (weighted). A sequence below the cap whose plantings were not made or not detectable when
    that cannot be chance is a group of its own, which could have any recall: half of all plantings join two
    of one kind, so none of e detectable has the chance 1/2^e. A sequence due one or two plantings often has
    none detectable; it stays in its group, where sampling in proportion to span accounts for it."""
    e = expected(span, total, cap)
    groups: dict = {}
    for c, s in span.items():
        if s > 0:
            r = per_chrom.get(c) or {}
            failed = not r.get("detectable") and 0.5 ** e[c] < 1 - confidence
            g = groups.setdefault(c if failed or e[c] >= cap else None, [0.0, 0, 0])
            for i, v in enumerate((s, r.get("hits", 0), r.get("detectable", 0))):
                g[i] += v
    w, k, n = (np.array(x, dtype=np.float64) for x in zip(*groups.values())) if groups else (np.zeros(0),) * 3
    return weighted(w, k, n, confidence)
