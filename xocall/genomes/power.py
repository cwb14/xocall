"""Planted crossovers: how well this run finds historical crossovers, measured on its own pairs.

For one called pair and one chromosome, two callable places a and b are drawn at random in blocks that pass the
filter (caller.block_doubts): a uniform over the callable bases that have at least the minimum block of their own block (as the pair called it) to their
left, b likewise with the minimum block to their right. A chimera is joined from the pair's unit left of a
and its unit right of b: callable intervals and markers as they are, the right part shifted so that b lands
on a. Both sides of the junction thus hold a stretch the caller can call, and power is measured at the
run's own resolution (a crossover closer than the minimum block to another is out of reach by design). The
chimera goes through the same path, blocks and switch intervals as the pair itself (its emission model, the run's
minimum block). The planting is detectable when the states (identical /
divergent) at a and at b differ. It is found when a new switch of the chimera that passes the filter lies less than one minimum
block from the junction (no pair can show two junctions closer than that, so such a switch stands for it).
A switch is new when the pair's own call of the two units has none like it there: a switch of the unit
left of a, or of the unit right of b, carried into the chimera, of the same orientation and with an
overlapping support interval, was there before the planting and finds nothing.
recall = found / detectable; interval_coverage = the share of found junctions that lie inside the support
interval of their nearest switch (the caller's switch interval); false_hit = found among plantings that
join two stretches of the same state; median_width = median width (bp) of the found switch intervals.
recall_any (with n_detectable_any) is the same measure for n more junctions whose places a and b are drawn
uniformly over all callable bases of such blocks, so a junction may leave a stretch shorter than the minimum block: the
share of all state-changing crossovers the run finds, where recall is the share of those it could find.
Every share comes with its exact binomial (Clopper-Pearson) 95% interval (columns _lo, _hi). A pair plants
in rounds until POWER_DETECTABLE of its plantings join two states, or POWER_PLANTS_MAX were made
(round_size), each round shared among its sequences by callable length (plantings.allocate), so that the
precision of a pair's recall and calibration does not depend on how its reference is cut; a sequence
planted at least POWER_ROW_MIN times has a row of its own (table), and the run's row weights every pair by
its callable bases (run_row).

Calibrated switch intervals. The caller's interval (the SUPPORT_LOD drop, here the core) holds the junction
less often on real data than the model promises, and nearly all the misses lie beyond its edge on the
identical side: SNVs cluster in divergent sequence, so the last SNV before the junction often lies further
off than the local rate predicts. Each found junction therefore also records the smallest drop of a grid
(SUPPORT_LOD to SUPPORT_LOD_MAX in steps of SUPPORT_LOD_STEP) at which the interval of its switch holds it,
and those at which its edge on the identical side and its edge on the divergent side do (inf when none
does); intervals widen with the drop, so the shares held are monotone in it. Plantings alternate between two
halves (by their order on the chromosome's random stream). calibrate() gives each edge the smallest drop of
the grid at which at most half of 1 - INTERVAL_COVERAGE of one half's junctions lie beyond it (SUPPORT_LOD_MAX
if none does), and measures the coverage at those drops, and at the core, on the other half; one pair of
drops for the run, and on an edge where its pairs measurably differ a drop of their own for the pairs that
differ, never narrower than the run's for a pair with few junctions. switch_intervals() recomputes a called
pair's switch intervals at those drops from its blocks and markers; blocks do not change.
"""
import math
import zlib

import numpy as np
import pandas as pd
from scipy import stats

from .. import plantings
from ..intervals import iv_cum
from . import _constants as K
from . import caller as C
from . import segment as G

COLUMNS = ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi", "interval_coverage",
           "interval_coverage_lo", "interval_coverage_hi", "median_width", "false_hit", "n_detectable_any",
           "recall_any", "recall_any_lo", "recall_any_hi", "n_planted_any", "scope"]
SEQUENCE, OTHERS, RUN_SCOPE = "sequence", "other sequences", "run"     # scope of a row
OTHER, ALL = "other", "all"       # chrom of the row of a pair's other sequences, and of the run's row
COUNT_COLUMNS = ["chrom", "n", "made", "detectable", "found", "inside", "same", "detectable_any", "found_any"]
# counts of one pair and sequence (plant_counts): n plantings allotted to it; made, those with the minimum
# block on each side (n, or 0 where no block is that long); detectable, found, inside (found and inside the
# core interval), same (found although joining one state) among them; detectable_any, found_any among the
# n planted anywhere
JUNCTION_COLUMNS = ["chrom", "k", "half", "pos", "source", "identical_side", "detectable", "found", "need",
                    "need_identical", "need_divergent", "core_start", "core_end", "starts", "ends"]
# one row per planting with at least the minimum block on each side. k: planting number on the chromosome,
# half = k % 2; pos: reference position (0-based) of the junction's first right-hand base, on the left
# part's coordinates; source: reference position of that base in the right part (the chimera's coordinates
# are the reference left of pos and the reference minus (source - pos) from pos on); identical_side: left,
# right, both or neither; found: detectable and a new switch less than the minimum block away; for found
# ones need (the drop of drops() its interval needs, inf when none), need_identical, need_divergent (the drop
# its edge on the junction's identical side, and on its divergent side, needs; need is the larger),
# core_start, core_end (its SUPPORT_LOD interval) and starts, ends (its interval at every drop of drops(),
# comma-joined), all in chimera coordinates.


def drops() -> np.ndarray:
    """The grid of LOD drops scored for every found junction."""
    n = int(round((K.SUPPORT_LOD_MAX - K.SUPPORT_LOD) / K.SUPPORT_LOD_STEP))
    return K.SUPPORT_LOD + K.SUPPORT_LOD_STEP * np.arange(n + 1)


def binomial_interval(k: int, n: int, level: float = K.RECALL_CONFIDENCE) -> tuple[float, float]:
    """Exact (Clopper-Pearson) central interval of a proportion k / n; NaN when n is 0."""
    if n <= 0:
        return np.nan, np.nan
    a = (1 - level) / 2
    lo = float(stats.beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0
    hi = float(stats.beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def _called(cur, u, lmin):
    """Blocks (segment.blocks) as (starts, ends (callable coordinates), states (0 = I, 1 = D)) and its switches as
    an array of rows junction, sup_lo, sup_hi, state on the left: the junction is the callable coordinate of the
    right block's first base, [sup_lo, sup_hi] its support interval."""
    lo, hi = C._support(cur, u, lmin)
    return cur[:, 0], cur[:, 1], cur[:, 2], np.column_stack([cur[1:, 0], lo, hi, cur[:-1, 2]])


def _new(switches: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Which of the chimera's switches (rows as in _called) are not among the old ones (same orientation,
    overlapping support intervals; both on the chimera's callable coordinates)."""
    a, o = switches[:, None, :], old[None, :, :]
    return ~((a[:, :, 3] == o[:, :, 3]) & (o[:, :, 1] <= a[:, :, 2]) & (a[:, :, 1] <= o[:, :, 2])).any(axis=1)


def _ref_interval(lo, hi, starts, cum):
    """Reference interval [start, end) of support intervals [lo, hi] on callable coordinates, as the caller
    reports them (caller.switches_from_blocks: a gap where the junction may lie is inside)."""
    return C.to_ref(np.asarray(lo) - 1, starts, cum) + 1, C.to_ref(np.asarray(hi), starts, cum) + 1


def _first(grid, ok) -> float:
    i = np.flatnonzero(ok)
    return float(grid[i[0]]) if i.size else np.inf


def _need(cur, u, starts, cum, lmin, pa, grid):
    """Reference intervals [a, b) of the switch between two blocks (cur, two rows) at every drop of grid, and the
    smallest drop at which it holds the junction pa (reference position of its first right-hand base; inf
    when none does), at which its left edge does (a <= pa) and at which its right edge does (pa < b). The
    interval of a junction depends only on its two blocks (caller._support)."""
    x, y = C._support(cur, u, lmin, np.asarray(grid, dtype=np.float64))
    a, b = _ref_interval(x[:, 0], y[:, 0], starts, cum)
    return a, b, _first(grid, (a <= pa) & (pa < b)), _first(grid, a <= pa), _first(grid, pa < b)


def _junction(units, called, ia, ua, ib, ub, model, lmin, v, test, grid=None, tables=None):
    """Plant one junction: unit ia left of callable base ua joined to unit ib from ub. Returns (the states at
    the two places differ, distance in bp from the junction to the nearest new passing switch, inf when none is less than
    two minimum blocks of callable bases away, its reference interval, a dict:
    pos, the junction's reference position; source, that of its first right-hand base in unit ib; left,
    right, the states (0 identical, 1 divergent); with grid and a switch less than lmin away also need, the
    drop of grid its interval needs to hold the junction, need_identical, need_divergent, those its edges on
    the junction's identical and divergent side need (NaN unless the states differ), and starts, ends, its
    intervals at every drop of grid, in chimera coordinates (_chimera)). With the tables of each unit
    (segment.scores) the chimera is decoded by joining them (segment.splice), with the same result as
    decoding it whole. v: the pair's boundary rate; test: its two kinds of ancestry (caller.fit_ancestry)."""
    A, B = units[ia], units[ib]
    left, right = _states(called, ia, ua, ib, ub)
    starts, ends, cum, u, T, pa = _chimera(A, ua, B, ub)
    st = G.stretches(u, T, model) if tables is None else G.splice(tables[ia], ua, tables[ib], ub, model)
    cur = C.blocks(st, (u, T, starts, cum), lmin, v)
    info = dict(pos=int(pa), source=int(C.to_ref(np.array([ub]), B.starts, B.cum)[0]), left=left, right=right,
                need=np.nan, need_identical=np.nan, need_divergent=np.nan)
    dist, at = np.inf, None
    # an interval lies within lmin callable bases of its boundary: one further off cannot reach the junction's lmin
    near = np.flatnonzero(np.abs(cur[1:, 0] - ua) < 2 * lmin)
    if near.size:
        prob = C.block_doubts(st, cur, u, lmin, v, test)[near[0]:near[-1] + 2]
        cur = cur[near[0]:near[-1] + 2]
        sw = _called(cur, u, lmin)[3]
        a, b = called[ia][3], called[ib][3]
        old = np.concatenate([a[a[:, 0] < ua], b[b[:, 0] > ub] + [ua - ub, ua - ub, ua - ub, 0]])
        lo, hi = _ref_interval(sw[:, 1], sw[:, 2], starts, cum)
        d = np.where(_new(sw, old) & (np.minimum(prob[:-1], prob[1:]) >= 0.5), np.where(pa < lo, lo - pa, np.where(pa < hi, 0, pa - hi + 1)), np.inf)
        k = int(np.argmin(d))
        if np.isfinite(d[k]):
            dist, at = int(d[k]), (int(lo[k]), int(hi[k]))
    if grid is not None and dist < lmin:
        info["starts"], info["ends"], info["need"], by_left, by_right = _need(cur[k:k + 2], u, starts, cum, lmin, pa,
                                                                             grid)
        if left != right:
            info["need_identical"], info["need_divergent"] = (by_left, by_right) if left == 0 else (by_right, by_left)
    return left != right, dist, at, info


def _states(called, ia: int, ua: int, ib: int, ub: int) -> tuple[int, int]:
    """States (0 identical, 1 divergent) of the pair's own blocks at the two places a junction joins: left
    of callable base ua of unit ia and from ub of unit ib."""
    ka = max(int(np.searchsorted(called[ia][0], max(ua - 1, 0), side="right")) - 1, 0)
    kb = max(int(np.searchsorted(called[ib][0], ub, side="right")) - 1, 0)
    return int(called[ia][2][ka]), int(called[ib][2][kb])


class _Draw:
    """Uniform draws over a union of intervals [s, e) of callable coordinates in several units."""

    def __init__(self, pieces):                 # pieces: (unit index, s, e) with e > s
        self.unit = np.array([p[0] for p in pieces], dtype=np.int64)
        self.s = np.array([p[1] for p in pieces], dtype=np.int64)
        self.cum = np.r_[0, np.cumsum([p[2] - p[1] for p in pieces])].astype(np.int64)

    def __call__(self, rng):
        v = int(rng.integers(0, self.cum[-1]))
        k = int(np.searchsorted(self.cum, v, side="right")) - 1
        return int(self.unit[k]), int(self.s[k] + v - self.cum[k])


def _chimera(A, ua: int, B, ub: int):
    """Callable intervals, cum, markers (callable coordinates), callable length and the junction (reference
    position of its first right-hand base) of A's unit left of callable base ua joined to B's from ub. The
    chimera's coordinates are A's reference left of the junction pa and B's reference shifted by pa - pb
    from it on (pb: B's reference position of callable base ub)."""
    pa = int(C.to_ref(np.array([ua]), A.starts, A.cum)[0])
    pb = int(C.to_ref(np.array([ub]), B.starts, B.cum)[0])
    j = int(np.searchsorted(A.starts, pa, side="right")) - 1
    ls, le = A.starts[:j + 1].copy(), A.ends[:j + 1].copy()
    le[-1] = pa
    i = int(np.searchsorted(B.starts, pb, side="right")) - 1
    rs, re_ = B.starts[i:].copy(), B.ends[i:].copy()
    rs[0] = pb
    shift = pa - pb
    starts = np.r_[ls, rs + shift]
    ends = np.r_[le, re_ + shift]
    keep = ends > starts
    starts, ends = starts[keep], ends[keep]
    u = np.r_[A.u[A.u < ua], B.u[B.u >= ub] - ub + ua].astype(np.int64)
    return starts, ends, iv_cum(starts, ends), u, ua + (B.T - ub), pa


def plant_counts(pair_units, params, lmin: int, n, seed: int, splice: bool = True) -> tuple[pd.DataFrame,
                                                                                            pd.DataFrame]:
    """Planted crossovers of one pair: n per chromosome (a number, or {chromosome: number or (k0, number)},
    none where it is 0 or missing; with k0 the plantings k0, k0 + 1, ... of its stream). pair_units:
    PairResult.units; params: PairResult.params (emission, lod); lmin: minimum block. Each chromosome
    has its own random stream from (seed, chromosome name), so a chromosome gives the same plantings
    whichever other chromosomes are passed with it, its first m of n plantings are those it would get with
    m, and plantings k0 to k0 + m - 1 are those it gets after its first k0. Returns (COUNT_COLUMNS, one row
    per chromosome planted, and every planting with at least the minimum block on each side,
    JUNCTION_COLUMNS). A pair without a fitted model
    gives no rows. splice: decode each chimera by joining its units' tables (segment.splice; the same result,
    faster), else whole."""
    found_rows, rows = [], []
    grid = drops()
    if params.get("emission") is None:
        return _count_table([]), _junction_table([])
    model = C.segment_model(params["emission"], params["lod"])
    by_chrom: dict[str, list] = {}
    for x in pair_units:
        if x.T > 0:
            by_chrom.setdefault(x.chrom, []).append(x)
    v, test = params["v"], params["ancestry"]
    for chrom, units in by_chrom.items():
        want = n.get(chrom, 0) if isinstance(n, dict) else n
        k0, m = (int(want[0]), int(want[1])) if isinstance(want, (tuple, list)) else (0, int(want))
        if m <= 0:
            continue
        tables = [G.scores(x.u, x.T, model) for x in units] if splice else None
        called, sure = [], []
        for x in units:
            st = G.stretches(x.u, x.T, model)
            cur = C.blocks(st, (x.u, x.T, x.starts, x.cum), lmin, v)
            called.append(_called(cur, x.u, lmin))
            sure.append(C.block_doubts(st, cur, x.u, lmin, v, test) >= 0.5)

        def plant(ia, ua, ib, ub, g=None):
            return _junction(units, called, ia, ua, ib, ub, model, lmin, v, test, g, tables)

        # a: at least lmin callable bases of its block to its left; b: at least lmin to its right
        at = [(k, s, e) for k, (bs, be, _, _) in enumerate(called) for s, e, ok in zip(bs, be, sure[k]) if ok]
        left = _Draw([(k, s + lmin, e) for k, s, e in at if e - s > lmin])
        right = _Draw([(k, s, e - lmin) for k, s, e in at if e - s > lmin])
        anywhere = _Draw(at)
        c = dict(chrom=chrom, n=m, made=m if left.cum[-1] > 0 else 0, detectable=0, found=0, inside=0, same=0,
                 detectable_any=0, found_any=0)
        if left.cum[-1] > 0:
            rng = np.random.default_rng([int(seed), zlib.crc32(chrom.encode())])
            for k in range(k0 + m):
                ia, ua = left(rng)
                ib, ub = right(rng)
                if k < k0:                         # planted before: its draws only move the stream on
                    continue
                differ, dist, w, info = plant(ia, ua, ib, ub, grid)
                hit = bool(differ and dist < lmin)
                if differ:
                    c["detectable"] += 1
                    if hit:
                        c["found"] += 1
                        c["inside"] += int(dist == 0)
                elif dist < lmin:
                    c["same"] += 1
                side = ("both" if info["left"] == info["right"] == 0 else "neither" if info["left"] == info["right"]
                        else "left" if info["left"] == 0 else "right")
                found_rows.append((chrom, k, k % 2, info["pos"], info["source"], side, bool(differ), hit,
                                   info["need"] if hit else np.nan,
                                   info["need_identical"] if hit else np.nan,
                                   info["need_divergent"] if hit else np.nan, *(w if hit else (None, None)),
                                   ",".join(map(str, info["starts"])) if hit else "",
                                   ",".join(map(str, info["ends"])) if hit else ""))
        rng = np.random.default_rng([int(seed), zlib.crc32(chrom.encode()), 1])
        for k in range(k0 + m):
            ia, ua = anywhere(rng)
            ib, ub = anywhere(rng)
            if k < k0:
                continue
            a, b = _states(called, ia, ua, ib, ub)
            if a == b:                             # one state on both sides: counts nowhere, so not decoded
                continue
            differ, dist, _, _ = plant(ia, ua, ib, ub)
            c["detectable_any"] += int(differ)
            c["found_any"] += int(differ and dist < lmin)
        rows.append(c)
    return _count_table(rows), _junction_table(found_rows)


def _count_table(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COUNT_COLUMNS)
    return df.astype({c: object if c == "chrom" else np.int64 for c in COUNT_COLUMNS})


def _widths(jt: pd.DataFrame) -> dict:
    """{chromosome: widths of the switch intervals (the core) of its found junctions}."""
    f = jt[jt["found"].to_numpy(bool)]
    w = (f["core_end"].astype(np.int64) - f["core_start"].astype(np.int64)).to_numpy(np.int64)
    return {c: w[idx] for c, idx in f.groupby(f["chrom"].astype(str)).indices.items()}


def _row(chrom: str, c: dict, widths: np.ndarray, scope: str) -> dict:
    """A power table row (COLUMNS) from summed counts (COUNT_COLUMNS) and the widths of the found ones."""
    det, found, made, det_any = int(c["detectable"]), int(c["found"]), int(c["made"]), int(c["detectable_any"])
    lo, hi = binomial_interval(found, det)
    c_lo, c_hi = binomial_interval(int(c["inside"]), found)
    lo_any, hi_any = binomial_interval(int(c["found_any"]), det_any)
    return dict(chrom=chrom, n_planted=made, n_detectable=det, recall=found / det if det else np.nan,
                recall_lo=lo, recall_hi=hi, interval_coverage=int(c["inside"]) / found if found else np.nan,
                interval_coverage_lo=c_lo, interval_coverage_hi=c_hi,
                median_width=float(np.median(widths)) if len(widths) else np.nan,
                false_hit=int(c["same"]) / (made - det) if made > det else np.nan,
                n_detectable_any=det_any, recall_any=int(c["found_any"]) / det_any if det_any else np.nan,
                recall_any_lo=lo_any, recall_any_hi=hi_any, n_planted_any=int(c["n"]), scope=scope)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object if c in ("chrom", "scope") else np.float64) for c in COLUMNS})


def table(counts: pd.DataFrame, jt: pd.DataFrame, row_min: int | None = None) -> pd.DataFrame:
    """Power rows of one pair (COLUMNS) from its counts and junction table: one per chromosome planted at
    least row_min times (scope SEQUENCE), and one for all the others together (chrom OTHER, scope
    OTHERS); row_min: POWER_ROW_MIN unless given."""
    if not len(counts):
        return _empty()
    row_min = K.POWER_ROW_MIN if row_min is None else row_min
    widths = _widths(jt)
    none = np.zeros(0, dtype=np.int64)
    big = counts["n"].to_numpy(np.int64) >= row_min
    rows = [_row(str(r["chrom"]), r, widths.get(str(r["chrom"]), none), SEQUENCE)
            for _, r in counts[big].iterrows()]
    rest = counts[~big]
    if len(rest):
        w = [widths.get(str(c), none) for c in rest["chrom"]]
        rows.append(_row(OTHER, rest.drop(columns="chrom").sum(), np.concatenate(w) if w else none, OTHERS))
    return pd.DataFrame(rows, columns=COLUMNS)


def run_row(by_pair: dict) -> dict:
    """The power row over every pair and sequence of a run (chrom ALL, scope RUN) from {pair: (counts,
    junction table, {sequence: callable bases})}: counts summed; recall and recall_any weighted by span
    (plantings.weighted). A pair shares each round of its plantings among its sequences in proportion to
    their callable bases (plantings.allocate), so its pooled counts already weight its sequences by span and
    each pair is one group. A group weighs its callable bases times the share of its plantings that could
    show a crossover (a stretch of one state has none to find): detectable over planted, also on sequences
    where no planting could be made."""
    tot = dict.fromkeys(COUNT_COLUMNS[1:], 0)
    widths, groups = [], []
    for pair, (counts, jt, span) in by_pair.items():
        for k in tot:
            tot[k] += int(counts[k].sum())
        widths += list(_widths(jt).values())
        s = float(sum(v for v in span.values() if v > 0))
        if s > 0:
            groups.append([s] + [float(counts[k].sum()) for k in ("n", "detectable", "found", "detectable_any",
                                                                   "found_any")])
    row = _row(ALL, tot, np.concatenate(widths) if widths else np.zeros(0), RUN_SCOPE)
    if groups:
        span, n, det, found, det_any, found_any = np.array(groups, dtype=np.float64).T
        w = span * np.divide(det, n, out=np.zeros_like(det), where=n > 0)
        row["recall"], row["recall_lo"], row["recall_hi"] = plantings.weighted(w, found, det, K.RECALL_CONFIDENCE)
        w = span * np.divide(det_any, n, out=np.zeros_like(det_any), where=n > 0)
        row["recall_any"], row["recall_any_lo"], row["recall_any_hi"] = plantings.weighted(
            w, found_any, det_any, K.RECALL_CONFIDENCE)
    return row


def round_size(planted: int, detectable: int, target: int | None = None, ceiling: int | None = None) -> int:
    """Plantings for a pair's next round, from those it has made (planted, of them detectable): none when it
    has its target (POWER_DETECTABLE) of detectable ones or the ceiling (POWER_PLANTS_MAX) of plantings;
    first twice the target, since at most about half of all plantings join two states (2f(1 - f) <= 1/2
    for a share f of identical sequence); then the fewest n whose detectable ones reach what is missing (m)
    with two standard deviations to spare, counting both the binomial spread of the round and the
    uncertainty of the share f seen so far: n f - 2 sqrt(n f (1 - f) (1 + n / planted)) >= m; the rest up
    to the ceiling when no n does (a share too uncertain, or none detectable)."""
    target = K.POWER_DETECTABLE if target is None else target
    ceiling = K.POWER_PLANTS_MAX if ceiling is None else ceiling
    if detectable >= target or planted >= ceiling:
        return 0
    if planted == 0:
        return min(2 * target, ceiling)
    f, m = detectable / planted, target - detectable
    b = 4 * f * (1 - f)                          # (n f - m)^2 >= b n (1 + n / planted), with n f > m
    a = f * f - b / planted
    if detectable == 0 or a <= 0:
        return ceiling - planted
    p = 2 * f * m + b
    n = (p + math.sqrt(p * p - 4 * a * m * m)) / (2 * a)
    return int(min(math.ceil(n), ceiling - planted))


def planted(pair_units, params, lmin: int, n, seed: int, junctions: bool = False):
    """Planted-crossover recall of one pair, one row per chromosome (COLUMNS, scope SEQUENCE), n plantings
    per chromosome (plant_counts). junctions=True also returns every planting of the recall
    (JUNCTION_COLUMNS), as (table, junctions)."""
    counts, jt = plant_counts(pair_units, params, lmin, n, seed)
    out = table(counts, jt, row_min=0)
    return (out, jt) if junctions else out


def _junction_table(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=JUNCTION_COLUMNS)
    return df.astype(dict(chrom=object, k=np.int64, half=np.int64, pos=np.int64, source=np.int64, identical_side=object,
                          detectable=bool, found=bool, need=np.float64, need_identical=np.float64,
                          need_divergent=np.float64, core_start="Int64", core_end="Int64", starts=object,
                          ends=object))


_MAY_MISS = ("need", "need_identical", "need_divergent", "core_start", "core_end")   # NA where not found


def read_junctions(path: str) -> pd.DataFrame:
    """A junction table written as TSV (NA for missing values in the columns that may miss one; names, such
    as a chromosome called NA, stay as written)."""
    df = pd.read_csv(path, sep="\t", dtype={"chrom": str, "identical_side": str, "starts": str, "ends": str},
                     keep_default_na=False, na_values={c: ["NA"] for c in _MAY_MISS})
    df[["starts", "ends"]] = df[["starts", "ends"]].fillna("")
    return _junction_table(df.to_numpy().tolist()) if len(df) else _junction_table([])


def at_drop(jt: pd.DataFrame, drop: float) -> tuple[np.ndarray, np.ndarray]:
    """start, end of the found junctions' switch intervals at a drop of drops() (-1 where not found)."""
    i = int(np.flatnonzero(np.isclose(drops(), drop))[0])
    pick = (lambda v: int(v.split(",")[i]) if v else -1)
    return jt["starts"].map(pick).to_numpy(np.int64), jt["ends"].map(pick).to_numpy(np.int64)


def at_drops(jt: pd.DataFrame, drop_identical: float, drop_divergent: float) -> tuple[np.ndarray, np.ndarray]:
    """start, end of the found junctions' switch intervals with the edge on each junction's identical side
    at drop_identical and the other at drop_divergent (-1 where not found)."""
    ai, bi = at_drop(jt, drop_identical)
    ad, bd = at_drop(jt, drop_divergent)
    right = jt["identical_side"].to_numpy() == "right"
    return np.where(right, ad, ai), np.where(right, bi, bd)


def _share(held: np.ndarray):
    """(share of held, its exact interval, number) for a boolean array."""
    n, k = int(held.size), int(held.sum())
    lo, hi = binomial_interval(k, n)
    return (k / n if n else np.nan), lo, hi, n


def _held(t: pd.DataFrame, drop_identical: float, drop_divergent: float) -> np.ndarray:
    return (t["need_identical"].to_numpy(np.float64) <= drop_identical + 1e-9) & \
        (t["need_divergent"].to_numpy(np.float64) <= drop_divergent + 1e-9)


def _choose(need) -> tuple[float, bool]:
    """Smallest drop of the grid at which one edge of the interval leaves at most half of 1 -
    INTERVAL_COVERAGE of the junctions beyond it (need: the drops that edge needs; the share held taken as
    monotone in the drop), and whether it is reached; SUPPORT_LOD_MAX when it is not."""
    grid = drops()
    need = np.asarray(need, dtype=np.float64)
    cov = np.maximum.accumulate(np.array([(need <= d + 1e-9).mean() for d in grid]))
    ok = np.flatnonzero(cov >= 1 - (1 - K.INTERVAL_COVERAGE) / 2 - 1e-12)
    return (float(grid[ok[0]]), True) if ok.size else (float(grid[-1]), False)


def _choose_both(t: pd.DataFrame) -> dict:
    di, ri = _choose(t["need_identical"])
    dd, rd = _choose(t["need_divergent"])
    return dict(drop_identical=di, drop_divergent=dd, reached=bool(ri and rd), reached_identical=ri,
                reached_divergent=rd)


RUN, PAIR, AT_LEAST_RUN, TOO_FEW, NOT_CALIBRATED = ("run", "pair", "pair, at least run",
                                                   "run (too few planted junctions of its own)", "not calibrated")
# calibration of a pair: the run's drops; its own on an edge where it differs; the larger of the run's and its
# own (fewer than CALIBRATION_MIN_JUNCTIONS); the run's, too few to estimate its own (CALIBRATION_MIN_OWN)
EDGES = ("identical", "divergent")


def _per_half(half) -> int:
    return min(int((half == 0).sum()), int((half == 1).sum()))


def _enough(half) -> bool:
    return _per_half(half) >= K.CALIBRATION_MIN_JUNCTIONS


def _beyond(t: pd.DataFrame, edge: str, drop: float) -> np.ndarray:
    return t[f"need_{edge}"].to_numpy(np.float64) > drop + 1e-9


def _differ(found: dict, edge: str, drop: float) -> float:
    """P value of a chi-square test that the pairs' shares of junctions beyond the edge at the drop are equal
    (half 0 of each pair, the half that chooses); 1 with fewer than two pairs with junctions or when no
    share can differ."""
    tab = []
    for t in found.values():
        t = t[t["half"].to_numpy(np.int64) == 0]
        if len(t):
            b = _beyond(t, edge, drop)
            tab.append([int(b.sum()), int((~b).sum())])
    tab = np.array(tab)
    if len(tab) < 2 or (tab.sum(axis=0) == 0).any():
        return 1.0
    return float(stats.chi2_contingency(tab)[1])


def _differs_from_rest(found: dict, pair: str, edge: str, drop: float) -> float:
    """P value of Fisher's exact test that one pair's share of junctions beyond the edge at the drop equals
    that of the other pairs together (half 0)."""
    tab = np.zeros((2, 2), dtype=np.int64)
    for p, t in found.items():
        b = _beyond(t[t["half"].to_numpy(np.int64) == 0], edge, drop)
        tab[0 if p == pair else 1] += [int(b.sum()), int((~b).sum())]
    if (tab.sum(axis=0) == 0).any() or (tab.sum(axis=1) == 0).any():
        return 1.0
    return float(stats.fisher_exact(tab)[1])


def _measured(t: pd.DataFrame, drop_identical: float, drop_divergent: float) -> dict:
    """Coverage of the found junctions t at the two drops and at the core (SUPPORT_LOD on both sides), with
    the shares that lie beyond the edge on the identical side and beyond the edge on the divergent side."""
    c, c_lo, c_hi, n = _share(_held(t, drop_identical, drop_divergent))
    k, k_lo, k_hi, _ = _share(_held(t, K.SUPPORT_LOD, K.SUPPORT_LOD))
    ni, nd = t["need_identical"].to_numpy(np.float64), t["need_divergent"].to_numpy(np.float64)
    return dict(n_measure=n, coverage=c, coverage_lo=c_lo, coverage_hi=c_hi, coverage_core=k, coverage_core_lo=k_lo,
                coverage_core_hi=k_hi, miss_identical=float((ni > drop_identical + 1e-9).mean()) if n else np.nan,
                miss_divergent=float((nd > drop_divergent + 1e-9).mean()) if n else np.nan)


def _written(found: dict, cal: dict, held_out: bool) -> dict:
    """Coverage of the intervals as written, every pair at its own drops, over the junctions of all pairs
    (held_out: half 1 only), with the range over pairs, the pairs whose interval of coverage lies below
    INTERVAL_COVERAGE, and whether the whole falls short of it."""
    held, core, out_i, out_d = [np.zeros(0, dtype=bool)], [np.zeros(0, dtype=bool)], [np.zeros(0, dtype=bool)], \
        [np.zeros(0, dtype=bool)]
    for p, t in found.items():
        if held_out:
            t = t[t["half"].to_numpy(np.int64) == 1]
        di, dd = cal[p]["drop_identical"], cal[p]["drop_divergent"]
        held.append(_held(t, di, dd))
        core.append(_held(t, K.SUPPORT_LOD, K.SUPPORT_LOD))
        out_i.append(_beyond(t, "identical", di))
        out_d.append(_beyond(t, "divergent", dd))
    held, core, out_i, out_d = (np.concatenate(x) for x in (held, core, out_i, out_d))
    c, c_lo, c_hi, n = _share(held)
    k, k_lo, k_hi, _ = _share(core)
    m = dict(n_measure=n, coverage=c, coverage_lo=c_lo, coverage_hi=c_hi, coverage_core=k, coverage_core_lo=k_lo,
             coverage_core_hi=k_hi, miss_identical=float(out_i.mean()) if n else np.nan,
             miss_divergent=float(out_d.mean()) if n else np.nan)
    cov = {p: x["coverage"] for p, x in cal.items() if x["n_measure"]}
    m.update(coverage_min=min(cov.values()) if cov else np.nan, coverage_max=max(cov.values()) if cov else np.nan,
             pairs_below=[p for p, x in cal.items() if x["n_measure"] and x["coverage_hi"] < K.INTERVAL_COVERAGE],
             short_of_target=bool(m["n_measure"] and (m["coverage_hi"] < K.INTERVAL_COVERAGE or (
                 m["coverage"] < K.INTERVAL_COVERAGE and not all(x["reached"] for x in cal.values())))))
    return m


def calibrate(tables: dict) -> tuple[dict, dict]:
    """LOD drops of the two edges of the switch intervals from the found planted junctions of every called
    pair of a run (tables: {pair: JUNCTION_COLUMNS table}). The edge on the identical side and the edge on
    the divergent side each take the smallest drop of the grid at which at most half of 1 -
    INTERVAL_COVERAGE of half 0 of the run's junctions lie beyond it (equal tails; SUPPORT_LOD_MAX, reached
    False, when none does). The pairs share them (RUN) unless their shares beyond an edge differ (chi-square
    on half 0, P below CALIBRATION_DIFFER_P / 2 for one of the two edges). On an edge where they differ, a
    pair with CALIBRATION_MIN_JUNCTIONS in each half takes its own drop, chosen the same way on its half 0,
    if it differs there from the other pairs together (Fisher's exact test on half 0, P below
    CALIBRATION_DIFFER_P over the number of such pairs) (PAIR); a pair with fewer takes the larger of the
    run's drop and its own, since a noisy estimate may only widen its interval (AT_LEAST_RUN); one with
    fewer than CALIBRATION_MIN_OWN keeps the run's (TOO_FEW). Coverage is measured on half 1: each pair's at
    its drops, the run's over all pairs at the drops written, with the range over pairs. With fewer than
    CALIBRATION_MIN_JUNCTIONS in a half of the run, both edges of every pair take SUPPORT_LOD_FALLBACK
    (NOT_CALIBRATED), measured on all its junctions.
    Returns ({pair: dict(drop_identical, drop_divergent, calibration, reached (and reached_identical,
    reached_divergent: whether each edge reached its tail), n_choose, n_measure, coverage,
    coverage_lo, coverage_hi, coverage_core, coverage_core_lo, coverage_core_hi, miss_identical,
    miss_divergent)}, the run's: its own drops, calibration, reached and n_choose, the coverage keys of the
    intervals as written over all pairs, coverage_min, coverage_max, pairs_below, short_of_target,
    pairs_differ_p (the smaller of the two edges', times 2) and pairs_differ_p_identical, _divergent)."""
    found = {p: t[t["found"]] for p, t in tables.items()}
    every = pd.concat(found.values(), ignore_index=True) if found else \
        pd.DataFrame({c: pd.Series(dtype=np.float64) for c in ("half", "need_identical", "need_divergent")})
    h = every["half"].to_numpy(np.int64)
    if not _enough(h):
        fb = dict(drop_identical=K.SUPPORT_LOD_FALLBACK, drop_divergent=K.SUPPORT_LOD_FALLBACK,
                  calibration=NOT_CALIBRATED, reached=False, reached_identical=False, reached_divergent=False,
                  n_choose=0)
        out = {p: dict(fb, **_measured(t, K.SUPPORT_LOD_FALLBACK, K.SUPPORT_LOD_FALLBACK)) for p, t in found.items()}
        return out, dict(fb, pairs_differ_p=np.nan, pairs_differ_p_identical=np.nan, pairs_differ_p_divergent=np.nan,
                         **_written(found, out, held_out=False))
    chosen = _choose_both(every[h == 0])
    run_p = {e: _differ(found, e, chosen[f"drop_{e}"]) for e in EDGES}
    differ = {e: run_p[e] < K.CALIBRATION_DIFFER_P / len(EDGES) for e in EDGES}
    size = {p: _per_half(t["half"].to_numpy(np.int64)) for p, t in found.items()}
    big = [p for p in found if size[p] >= K.CALIBRATION_MIN_JUNCTIONS]
    out = {}
    for p, t in found.items():
        half = t["half"].to_numpy(np.int64)
        own = {e: _choose(t.loc[half == 0, f"need_{e}"]) for e in EDGES} if size[p] >= K.CALIBRATION_MIN_OWN else {}
        x = dict(calibration=RUN, n_choose=int((h == 0).sum()))
        reached = []
        for e in EDGES:
            run_d, run_r = chosen[f"drop_{e}"], chosen[f"reached_{e}"]
            d, r = run_d, run_r
            if differ[e]:
                if size[p] < K.CALIBRATION_MIN_OWN:
                    x["calibration"] = TOO_FEW
                elif size[p] < K.CALIBRATION_MIN_JUNCTIONS:
                    d = max(run_d, own[e][0])
                    r = (own[e][1] if own[e][0] >= run_d else True) and (run_r if run_d >= own[e][0] else True)
                    x["calibration"] = AT_LEAST_RUN
                elif _differs_from_rest(found, p, e, run_d) < K.CALIBRATION_DIFFER_P / len(big):
                    d, r = own[e]
                    x["calibration"] = PAIR
            x[f"drop_{e}"] = d
            x[f"reached_{e}"] = bool(r)
            reached.append(r)
        if x["calibration"] != RUN:
            x["n_choose"] = int((half == 0).sum())
        out[p] = dict(drop_identical=x["drop_identical"], drop_divergent=x["drop_divergent"],
                      calibration=x["calibration"], reached=all(reached), reached_identical=x["reached_identical"],
                      reached_divergent=x["reached_divergent"], n_choose=x["n_choose"],
                      **_measured(t[half == 1], x["drop_identical"], x["drop_divergent"]))
    run = dict(drop_identical=chosen["drop_identical"], drop_divergent=chosen["drop_divergent"], calibration=RUN,
               reached=chosen["reached"], reached_identical=chosen["reached_identical"],
               reached_divergent=chosen["reached_divergent"], n_choose=int((h == 0).sum()),
               pairs_differ_p=min(1.0, len(EDGES) * min(run_p.values())),
               pairs_differ_p_identical=run_p["identical"], pairs_differ_p_divergent=run_p["divergent"],
               **_written(found, out, held_out=True))
    return out, run


def switch_intervals(units, blocks: pd.DataFrame, switches: pd.DataFrame, lmin: int, drop: float,
                     drop_divergent: float | None = None) -> pd.DataFrame:
    """A called pair's switch table with start, end, width recomputed from its blocks (BLOCK_COLUMNS, as
    called) and the markers of its units (PairResult.units): the edge on each switch's identical side at LOD
    drop `drop`, the edge on its divergent side at drop_divergent (`drop` when None); the called intervals
    are kept as core_start, core_end (the SUPPORT_LOD core). Rows stay in the caller's order: unit by unit,
    junction by junction."""
    drop_divergent = drop if drop_divergent is None else drop_divergent
    out = switches.copy()
    out["core_start"], out["core_end"] = out["start"].to_numpy(np.int64), out["end"].to_numpy(np.int64)
    if not len(out):
        return out
    by = {(x.chrom, x.key): x for x in units}
    start, end = out["start"].to_numpy(np.int64).copy(), out["end"].to_numpy(np.int64).copy()
    swk = list(zip(out["chrom"].astype(str), out["unit"].astype(str)))
    first = {}
    for i, key in enumerate(swk):
        first.setdefault(key, i)
    for (chrom, key), b in blocks.groupby([blocks["chrom"].astype(str), blocks["unit"].astype(str)], sort=False):
        if len(b) < 2:
            continue
        x = by[(chrom, key)]
        s = C.to_callable(b["start"].to_numpy(np.int64), x.starts, x.cum).astype(np.int64)
        cur = np.column_stack([s, np.r_[s[1:], x.T], (b["state"].astype(str) == "D").to_numpy(np.int64)])
        a, z = _ref_interval(*C._support(cur, x.u, int(lmin), float(drop)), x.starts, x.cum)
        if drop_divergent != drop:
            ad, zd = _ref_interval(*C._support(cur, x.u, int(lmin), float(drop_divergent)), x.starts, x.cum)
            d_left = cur[:-1, 2] == 1                       # D>I: the identical side is on the right
            a, z = np.where(d_left, ad, a), np.where(d_left, z, zd)
        i = first[(chrom, key)]
        if swk[i:i + a.size] != [(chrom, key)] * a.size:
            raise ValueError(f"switch_intervals: switches of unit {chrom}:{key} do not follow its blocks")
        start[i:i + a.size], end[i:i + a.size] = a, z
    out["start"], out["end"], out["width"] = start, end, end - start
    return out
