"""Planted crossovers: how well crossover reads are found on this data, from the run's own reads.

Crossovers are planted evenly over the informative read span, the exposure the rates use, so a recall is the
share of crossovers found among those the reads could show. The pool door shares PLANTED_TOTAL plantings per
sample (more when there are many calls, numbers) among the sequences (allocate) and their stretches (spread) by that
span, so every window of the genome gets its part, plants after its last round in the
worker processes, on each stretch's own parental reads (plant), and sums the counts per sequence (add, table). The share
of the planted crossovers that were called (chance) turns the number of called reads into the crossover rate (rate).
The recall of the whole run (overall) weights every sequence by its share of the span, however many sequences
there are and however the plantings were shared out. planted() does the same for reads held in memory."""
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from .. import plantings
from . import _constants as K
from . import call

COLUMNS = ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi", "median_width", "false_hit",
           "scope"]
OVERALL = "all"                     # name of the last power.tsv row, over every sequence


def header(side: int) -> str:
    """Comment lines at the top of power.tsv; side: the run's shortest callable side."""
    return (f"# informative read span: the sequence more than {side:,} bp inside the outermost markers of each "
            "read, which the rates divide by. Crossovers were planted evenly over it; those nearer the read ends cannot "
            "be seen and are not part of it\n"
            "# last row (all; scope run): the share found over the whole span, so each sequence counts by its share of "
            "the span; its n_planted and n_detectable are the sums of the rows above (scope sequence). Where none of a "
            "sequence's plantings was detectable although chance cannot explain it, the interval allows that sequence "
            "any recall; sequences with too few plantings to tell are taken to be like the others")


HEADER = header(K.MIN_SIDE_BP)
_ROW = 7                            # numbers kept per planting (plant)
PLANTED_COLUMNS = ["chrom", "pos", "detectable", "found", "start", "end", "called", "sample"]
PLANTED_HEADER = ("# intervals are 0-based, half-open; one row per crossover planted into the reads of a pool sample, first "
                  "those of the sample of power.tsv: pos, the first base right of the switch; detectable, the two joined "
                  "reads carry different haplotypes; found, called as a crossover whose interval holds pos (start <= pos "
                  "<= end: the switch may fall on either boundary); called, called as a crossover at all")


def numbers(calls: int) -> tuple[int, int]:
    """(plantings per sample, at most so many per sequence) for samples with up to `calls` called reads."""
    n = K.PLANTED_PER_CALL * int(calls)
    return max(K.PLANTED_TOTAL, n), max(K.PLANTED_PER_CHROM, n)


def expected(span: dict, total: int = K.PLANTED_TOTAL, cap: int = K.PLANTED_PER_CHROM) -> dict:
    """Expected plantings per sequence (plantings.expected) at this door's total and cap."""
    return plantings.expected(span, total, cap)


spread = plantings.spread


def allocate(span: dict, rng, total: int = K.PLANTED_TOTAL, cap: int = K.PLANTED_PER_CHROM) -> dict:
    """Plantings per sequence (plantings.allocate) at this door's total and cap."""
    return plantings.allocate(span, rng, total, cap)


def _open(read: tuple, x: int, side: int) -> bool:
    """Whether a switch at x lies in the read's informative span, in any phase set: the window of
    call.evidence, at least `side` bp inside its first and last locus."""
    pos, al, ps = read[:3]
    for v in np.unique(ps):
        first, last, _ = call.collapse(*call.split_third(pos[ps == v], al[ps == v])[:2])
        if first.size and first[0] + side <= x < last[-1] + 1 - side:
            return True
    return False


def plant(starts, ends, read, err, n: int, rng, end_rate: float, side: int = K.MIN_SIDE_BP) -> dict:
    """Plant n crossovers by splicing two overlapping parental reads. starts, ends: the reads' reference
    spans (0-based half-open); read(i) returns read i's markers and called states: (pos, allele, ps,
    {phase set: 'parent1' | 'parent2'}). A base x is drawn uniformly over all reads' bases, with the read i
    that holds it, and kept when it lies in read i's informative span, so crossovers are spread evenly over
    that span. The shorter side of x takes the markers of another read j that covers that side fully, the
    longer side keeps those of i. The spliced read has the footprint of a real read and is called like any
    read, at the run's miscall rates err (a call.ErrorPrior, or one rate), terminal-switch rate end_rate and shortest
    callable side.

    read(i) returns None for a read that is not parental (or not called): it is passed over, as if only
    parental reads had been given, so a caller need not call the reads before (only those drawn; it should
    remember them, since a read can be drawn again). Plantings fall short of n when 20 x n draws of parental
    reads do not give them (short windows, or no other parental read covers the short side).

    A planting is detectable when i and j were called as different haplotypes in the phase set at x; a hit
    is a detectable planting called as a crossover whose 95% credible interval holds x; called counts those called,
    wherever the interval lies, and leak sums 1 / (their odds at CALL_RATE_CM), for false_calls; false counts the
    plantings of two same-haplotype reads called as a crossover. Plantings across two phase sets are counted
    in made only. Returns dict(made, detectable, hits, called, leak, same, false, and rows: per planting x, detectable,
    found, the interval's start and end and the bp from its middle to the nearer end of the read's markers, -1 when
    not found, and called)."""
    out = dict(made=0, detectable=0, hits=0, called=0, leak=0.0, same=0, false=0, rows=np.zeros((0, _ROW), np.int64))
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if n <= 0 or starts.size == 0:
        return out
    o = np.argsort(starts, kind="stable")
    starts, ends = starts[o], ends[o]
    longest = int((ends - starts).max())
    weight = ends - starts
    bases, missed, allowed = np.cumsum(weight), 0, starts.size // 4
    rows, tried = [], 0
    while len(rows) < n and tried < 20 * n and bases[-1] > 0:
        b = int(rng.integers(bases[-1]))
        i = int(np.searchsorted(bases, b, side="right"))
        x = int(ends[i] - (bases[i] - b))                  # first base of the right-hand side
        Ri = read(o[i])
        if Ri is None:
            weight[i] = 0                                  # taken out of the draw once enough have been met
            missed += 1
            if missed > allowed:
                bases, missed, allowed = np.cumsum(weight), 0, np.count_nonzero(weight) // 4
            continue
        tried += 1
        if not _open(Ri, x, side):
            continue
        left_short = x - starts[i] < ends[i] - x
        u, v = (starts[i], x) if left_short else (x, ends[i])
        lo = np.searchsorted(starts, v - longest, side="left")
        hi = np.searchsorted(starts, u, side="right")
        cand = np.arange(lo, hi)
        cand = cand[(cand != i) & (ends[cand] >= v)]
        Rj = None
        for j in rng.permutation(cand):                    # the first parental one: uniform among them
            Rj = read(o[j])
            if Rj is not None:
                break
        if Rj is None:
            continue
        rows.append((x, 0, 0, -1, -1, -1, 0))
        L, R = (Rj, Ri) if left_short else (Ri, Rj)
        ml = (L[0] >= starts[i]) & (L[0] < x)
        mr = (R[0] >= x) & (R[0] < ends[i])
        near = [p[m][k] for p, m, k in ((L[2], ml, -1), (R[2], mr, 0)) if m.any()]
        if not near or (len(near) == 2 and near[0] != near[1]):
            continue
        p = near[0].item()
        sl, sr = L[3].get(p), R[3].get(p)
        if sl is None or sr is None:
            continue
        res = call.call_read_sets(np.r_[L[0][ml], R[0][mr]], np.r_[L[1][ml], R[1][mr]], np.r_[L[2][ml], R[2][mr]],
                                  err, 0.0, end_rate, side)
        hit = res["kind"] == "crossover"
        if sl != sr:
            out["detectable"] += 1
            found = hit and res["interval"][0] <= x <= res["interval"][1]
            out["hits"] += found
            out["called"] += hit
            if hit:
                s, e = res["informative_span"]
                out["leak"] += 1 / (K.CALL_RATE_CM * 1e-8 * (e - s) * 10.0 ** min(res["lod"], 300))
            rows[-1] = (x, 1, 1, *res["interval"], res["short_side"], 1) if found else (x, 1, 0, -1, -1, -1, hit)
        else:
            out["same"] += 1
            out["false"] += hit
    out["made"] = len(rows)
    if rows:
        out["rows"] = np.array(rows, dtype=np.int64)
    return out


def add(total: dict | None, part: dict | None) -> dict | None:
    """Sum of two plant() results (None: nothing planted)."""
    if part is None or total is None:
        return part if total is None else total
    return {k: np.concatenate([total[k], part[k]]) if k == "rows" else total[k] + part[k] for k in total}


def _interval(k: float, n: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) central interval of k / n at RECALL_CONFIDENCE; NaN when n is 0."""
    return plantings.exact_interval(k, n, K.RECALL_CONFIDENCE)


def overall(per_chrom: dict, span: dict, total: int = K.PLANTED_TOTAL,
            cap: int = K.PLANTED_PER_CHROM) -> tuple[float, float, float]:
    """Recall of the whole run, the sequences weighted by their shares of the informative read span, and its
    95% interval: (recall, lo, hi), NaN when nothing detectable was planted (plantings.overall). per_chrom:
    {sequence: summed plant() counts or None}; span: {sequence: informative read span}, total and
    cap, as given to allocate."""
    return plantings.overall(per_chrom, span, total, cap, K.RECALL_CONFIDENCE)


class Rate(NamedTuple):
    """A crossover rate, or the chance that a crossover is called, with its interval at RECALL_CONFIDENCE."""
    value: float
    lo: float
    hi: float


def chance(counts: dict, span: dict, samples: int = 1, total: int = K.PLANTED_TOTAL,
           cap: int = K.PLANTED_PER_CHROM) -> Rate:
    """The chance that a crossover in the informative read span is called, anywhere: overall() of the plantings called,
    whether or not their interval holds the planted position. counts, span, total, cap: as for overall, with keys of any
    kind when several samples were planted into (total: plantings of each)."""
    called = {k: None if c is None else dict(c, hits=c["called"]) for k, c in counts.items()}
    return Rate(*plantings.overall(called, span, samples * total, cap, K.RECALL_CONFIDENCE))


def false_calls(counts: dict, span: dict) -> float:
    """Reads without a crossover that are expected to be called, from base miscalls and read ends as the read model has
    them. A read is called when the odds of a crossover at CALL_RATE_CM reach 1. Evidence that is B times as probable
    with a crossover as without turns up without one 1/B times as often as with one, so the calls without a crossover
    are the mean of 1/B over the planted crossovers that are called (0 for the others); with B = odds / (CALL_RATE_CM
    x span of the read), summed over the reads: CALL_RATE_CM x informative span x the mean of 1/odds. counts (plant),
    span: per sequence; sequences without a detectable planting are taken to be like the others."""
    n = {k: c for k, c in counts.items() if c is not None and c["detectable"]}
    w = sum(span[k] for k in n)
    mean = sum(span[k] * c["leak"] / c["detectable"] for k, c in n.items()) / w if w else 0.0
    return K.CALL_RATE_CM * 1e-8 * sum(span.values()) * mean


def rate(called: int, span: float, p: Rate, false: float = 0.0) -> Rate | None:
    """Crossovers per bp of informative read span from the reads called: called / (span x p), p being the chance that a
    crossover there is called. Interval: the exact Poisson limits of the count and the limits of p, taken as independent
    errors of a product (their distances from the estimate on the log scale add up in squares); with no read called, the
    upper Poisson limit at the smallest chance. The lower limit leaves room for `false` calls expected without any
    crossover (false_calls): it is 0 when the lower Poisson limit of the count is not above them. None when no rate
    can be told: no span, or no planted crossover called."""
    if not span or not p.value > 0:
        return None
    a = (1 - K.RECALL_CONFIDENCE) / 2
    top = stats.chi2.ppf(1 - a, 2 * called + 2) / 2
    if called == 0:
        return Rate(0.0, 0.0, float(top / span / p.lo) if p.lo > 0 else np.inf)
    low = stats.chi2.ppf(a, 2 * called) / 2 - false
    v = called / (span * p.value)
    down = np.hypot(np.log(called / low), np.log(p.hi / p.value)) if low > 0 else np.inf
    up = np.hypot(np.log(top / called), np.log(p.value / p.lo)) if p.lo > 0 else np.inf
    return Rate(float(v), float(v * np.exp(-down)), float(v * np.exp(up)))


def minus(a: Rate, b: Rate) -> Rate:
    """a - b of two rates, not below 0, with its interval if they are independent (the distances of their limits add up
    in squares); for two rates from the same reads, which err together, the interval is too wide."""
    d = a.value - b.value
    return Rate(*(max(0.0, float(x)) for x in (d, d - np.hypot(a.value - a.lo, b.hi - b.value),
                                                d + np.hypot(a.hi - a.value, b.value - b.lo))))


def _row(chrom: str, c: dict | None, scope: str) -> dict:
    c = c or dict(made=0, detectable=0, hits=0, called=0, leak=0.0, same=0, false=0, rows=np.zeros((0, _ROW), np.int64))
    lo, hi = _interval(c["hits"], c["detectable"])
    found = c["rows"][c["rows"][:, 2] == 1]
    return dict(chrom=chrom, n_planted=c["made"], n_detectable=c["detectable"],
                recall=c["hits"] / c["detectable"] if c["detectable"] else np.nan, recall_lo=lo, recall_hi=hi,
                median_width=float(np.median(found[:, 4] - found[:, 3])) if len(found) else np.nan,
                false_hit=c["false"] / c["same"] if c["same"] else np.nan, scope=scope)


def table(per_chrom: dict, span: dict, total: int = K.PLANTED_TOTAL, cap: int = K.PLANTED_PER_CHROM) -> pd.DataFrame:
    """power.tsv rows from {sequence: summed plant() counts or None} and {sequence: informative read span}:
    n_planted, n_detectable, recall = hits / detectable with its exact interval (recall_lo, recall_hi),
    median_width of the hits' intervals, false_hit = false / same, scope ('sequence'). The last row, OVERALL
    (scope 'run', since a sequence may be called 'all' too), sums the counts; its recall and interval are
    overall()'s. No sequences: no rows."""
    rows, both = [], None
    for chrom, c in per_chrom.items():
        both = add(both, c)
        rows.append(_row(chrom, c, "sequence"))
    if rows:
        recall, lo, hi = overall(per_chrom, span, total, cap)
        rows.append(dict(_row(OVERALL, both, "run"), recall=recall, recall_lo=lo, recall_hi=hi))
    return pd.DataFrame(rows, columns=COLUMNS)


def planted_table(per_sample: dict) -> pd.DataFrame:
    """work/planted.tsv (PLANTED_COLUMNS) from {sample: {sequence: summed plant() counts or None}}: one row per planted
    crossover, by sample, sequence and position."""
    got = [(s, c, r["rows"]) for s, per in per_sample.items() for c, r in per.items() if r is not None and len(r["rows"])]
    a = np.concatenate([r[np.argsort(r[:, 0], kind="stable")] for *_, r in got]) if got else np.zeros((0, _ROW), np.int64)
    sample, chrom = (np.repeat(np.array([x[i] for x in got], dtype=object), [len(x[2]) for x in got]) for i in (0, 1))
    found = a[:, 2] == 1
    return pd.DataFrame({"chrom": chrom, "pos": a[:, 0], "detectable": a[:, 1] == 1, "found": found,
                         **{k: pd.Series(a[:, j], dtype="Int64").where(found) for k, j in (("start", 3), ("end", 4))},
                         "called": a[:, 6] == 1, "sample": sample}, columns=PLANTED_COLUMNS)


def planted(read_records, err, n, seed, end_rate) -> pd.DataFrame:
    """Plant n crossovers per chromosome on reads held in memory (see plant): read_records are dicts with
    chrom, start, end (the read's reference span, 0-based half-open), pos, allele, ps (its markers) and
    states ({phase set: 'parent1' | 'parent2'} as called); reads without states are skipped. The
    chromosomes' spans are taken as the reads' summed lengths."""
    rng = np.random.default_rng(seed)
    by_chrom: dict[str, list] = {}
    for r in read_records:
        if r.get("states"):
            by_chrom.setdefault(r["chrom"], []).append(r)
    counts, span = {}, {}
    for chrom, recs in by_chrom.items():
        span[chrom] = sum(r["end"] - r["start"] for r in recs)
        counts[chrom] = plant([r["start"] for r in recs], [r["end"] for r in recs],
                              lambda i, recs=recs: tuple(recs[i][x] for x in ("pos", "allele", "ps", "states")),
                              err, n, rng, end_rate)
    return table(counts, span)


# ---------------------------------------------------------------- calls too close to the read ends

class SideTest(NamedTuple):
    """Short sides of the called reads against those of the planted crossovers found (side_test)."""
    false_share: float          # estimated share of the called reads that are not crossovers (nan: cannot be told)
    lo: float                   # and its 95% interval
    hi: float
    p: float                    # one-sided exact test that the calls have more short sides
    cut: float                  # the median short side of the planted crossovers


def side_test(called, planted) -> SideTest:
    """Whether reads called as crossovers switch nearer to an end than crossovers do. A crossover falls anywhere along
    a read's informative span, so its short side (bp from the switch to the nearer end of the read's markers) is
    distributed as in the planted crossovers that were found, which were drawn evenly over the span of these very
    reads. Calls made by a wrong read end or a failing stretch of markers pile up just beyond the shortest side that
    is called. Beyond the median of the planted short sides every call is taken for a crossover; crossovers then have
    as many calls below it, and what exceeds them is false. So false calls with two long sides are not seen, and the
    estimate is a lower bound if there are many of them. p: Fisher's exact test of the calls and the plantings on
    either side of the median. Interval: from the beta posteriors of the two shares (Jeffreys priors)."""
    c, p = np.asarray(called, dtype=np.float64), np.asarray(planted, dtype=np.float64)
    if c.size == 0 or p.size == 0:
        return SideTest(np.nan, np.nan, np.nan, 1.0, np.nan)
    cut = float(np.median(p))
    cl, pl = int((c >= cut).sum()), int((p >= cut).sum())
    test = stats.fisher_exact([[c.size - cl, cl], [p.size - pl, pl]], alternative="greater").pvalue
    rng = np.random.default_rng(1)
    draw = lambda k, n: rng.beta(k + 0.5, n - k + 0.5, 20_000)
    lo, hi = np.quantile(1 - draw(cl, c.size) / draw(pl, p.size), [0.025, 0.975])
    share = 1 - (cl / c.size) / (pl / p.size)
    return SideTest(*(float(np.clip(x, 0, 1)) for x in (share, lo, hi)), float(test), cut)


def shortest_side(called, planted, side: int) -> int:
    """The shortest side (bp) from which on the called reads no longer show more short sides than the planted
    crossovers (side_test at SIDE_ALPHA, each time among the calls and plantings with at least that side): `side`
    itself when there is no excess, else just beyond the short side of one of the calls."""
    c, p = np.sort(np.asarray(called, dtype=np.int64)), np.asarray(planted, dtype=np.int64)
    for t in [side, *(np.unique(c) + 1)]:
        if side_test(c[c >= t], p[p >= t]).p >= K.SIDE_ALPHA:
            return int(max(t, side))
    return int(side)
