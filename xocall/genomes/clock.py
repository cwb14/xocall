"""Recombination clock of each pair: identical-by-descent tracts, their ages, and breakpoints per SNV.

A tract is an identical (I) block of one pair (blocks flagged as of intermediate rate, whose ancestry may be old,
are left out). A block is called only when it holds at least the minimum block
lmin of callable bases. Its extent (the blocks' `extent` column, or their callable bases when the table has no such
column) is lmin plus the reference length of what it holds beyond that, gaps in the callable sequence included
(caller.describe_blocks). Under the pairwise SMC the length of a
tract of age t is exponential with rate 2 r t; given that it is at least lmin, its excess over lmin is
again exponential with rate 2 r t, so the formulas use x = extent - lmin:
  mutation clock       age_mut = SNVs / (2 x callable bp) of the tract's core (below), substitutions per
                       bp since the two haplotypes shared an ancestor (= mu x t); age_mut_gen =
                       age_mut / mu when mu is given;
  recombination clock  age_rec_gen = 1 / (2 r x), with the central 95% interval from x 2 r t ~ Exp(1).
Only interior tracts (switches at both ends) get a recombination age. A tract cut by the end of its unit
(a chromosome end, an alignment break, or a stretch the pair could not compare) is censored: its true
length is longer than seen. Interior tracts are short when tracts are not much shorter than the units (a
tract longer than its unit is never interior), so their ages lean old there; the pooled clock below
takes the cut tracts in as censored observations and has no such bias.
Selfing lowers the effective recombination rate r_e (a crossover between two identical homologs leaves no
trace), so tracts are longer and 1 / (2 r x) gives ages too young by the factor r_e / r.

Breakpoints per SNV (needs neither rate). A switch is seen only with at least lmin of callable sequence on
each side, so a tract is at risk of ending from lmin past its start, and a tract cut by a unit end could
have ended unseen within lmin of that end. Reading a unit left to right, a tract counts one breakpoint when
its right end is a switch, and its exposure is its extent less lmin, less lmin more when its right end is
cut; reading right to left, the same with the left end. Averaging the two directions, each tract counts
switch_ends / 2 breakpoints over the exposure x = extent - lmin x (2 - switch_ends / 2) (extent - lmin for
an interior tract). y = d x has expectation (mu / r) x (breakpoints) at every age, so
breakpoints_per_snv = sum of breakpoints / sum of y (clock_snvs) estimates r / mu (r_e / mu under
selfing). Its 95% interval: delta method for a ratio of sums over tracts (variance of breakpoints -
ratio x y across tracts), normal on the log scale.

SNV density. d = core_snv / core_callable, and age_mut = d / 2, are taken over the tract's core: where its
state is established (between the support intervals of its two switches; the divergent side's SNVs in a
junction's support interval would outnumber the one or two SNVs of a young tract), less lmin at each cut
end (where a divergent stretch at a unit end, too short for a block of its own, would lie). Without
units (no SNV positions) the core is the whole block. A divergent stretch shorter than the minimum block
inside a tract cannot form a block of its own: the caller absorbs it into the identical tract, whose SNV
density then counts its SNVs, so where such stretches are common breakpoints per SNV reads low (0.84, and
0.74-0.96 across runs, of r / mu in simulations of that regime).
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

from ..intervals import cov_upto
from . import _constants as K
from .events import pair_name, passing

TRACT_COLUMNS = ["pair", "chrom", "unit", "start", "end", "length", "extent", "callable", "n_snv", "core_callable",
                 "core_snv", "age_mut", "age_mut_gen", "age_rec_gen", "age_rec_lo", "age_rec_hi", "switch_ends",
                 "interior", "clock_snvs", "left_event", "right_event"]
SUMMARY_COLUMNS = ["pair", "tracts", "interior_tracts", "cut_tracts", "breakpoints", "clock_breakpoints",
                   "clock_snvs", "breakpoints_per_snv", "breakpoints_per_snv_lo", "breakpoints_per_snv_hi",
                   "median_tract_extent", "mean_tract_extent", "exp_cv", "exp_ks_p"]


def _empty() -> pd.DataFrame:
    types = dict(pair=object, chrom=object, unit=object, start=np.int64, end=np.int64, length=np.int64,
                 extent=np.int64, callable=np.int64, n_snv=np.int64, core_callable=np.int64, core_snv=np.int64,
                 switch_ends=np.int64, interior=bool, left_event=object, right_event=object)
    return pd.DataFrame({c: pd.Series(dtype=types.get(c, np.float64)) for c in TRACT_COLUMNS})


def _ends(b: pd.DataFrame, name: str, switches: pd.DataFrame | None):
    """For each block (rows of b in unit order): event id of the switch before and after it (None at a unit
    end or when the pair's switches are not given), and where its state is established: from the last base
    of the left switch's support interval to the first base of the right one's (the block's own ends at a
    unit end). Switch k of a unit lies between its blocks k and k + 1."""
    n = len(b)
    left, right = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
    lo, hi = b["start"].to_numpy(np.int64).copy(), b["end"].to_numpy(np.int64).copy()
    if switches is None or not len(switches):
        return left, right, lo, hi
    sw = switches[switches["pair"].astype(str) == name]
    by = {k: g.sort_values("start", kind="stable")
          for k, g in sw.groupby([sw["chrom"].astype(str), sw["unit"].astype(str)], sort=False)}
    for k, g in b.groupby(["chrom", "unit"], sort=False):
        w = by.get(k)
        rows = g.index.to_numpy()
        if w is None or len(w) != rows.size - 1:
            continue
        ev = w["event_id"].to_numpy(dtype=object)
        left[rows[1:]], right[rows[:-1]] = ev, ev
        lo[rows[1:]] = np.maximum(lo[rows[1:]], w["end"].to_numpy(np.int64) - 1)
        hi[rows[:-1]] = np.minimum(hi[rows[:-1]], w["start"].to_numpy(np.int64))
    return left, right, lo, hi


def _core(b: pd.DataFrame, lo: np.ndarray, hi: np.ndarray, cut_l: np.ndarray, cut_r: np.ndarray, units,
          lmin: int) -> tuple[np.ndarray, np.ndarray]:
    """SNVs and callable bases of each block's core: [lo, hi) less lmin at each cut end (the whole block's
    counts when its unit is not among units)."""
    n, cal = b["n_snv"].to_numpy(np.int64).copy(), b["callable"].to_numpy(np.int64).copy()
    if not units:
        return n, cal
    by = {(str(u.chrom), str(u.key)): u for u in units}
    for k, g in b.groupby(["chrom", "unit"], sort=False):
        u = by.get(k)
        if u is None:
            continue
        rows = g.index.to_numpy()
        a = lo[rows] + lmin * cut_l[rows]
        z = np.maximum(hi[rows] - lmin * cut_r[rows], a)
        c = cov_upto(z, u.starts, u.ends, u.cum) - cov_upto(a, u.starts, u.ends, u.cum)
        p = _ref_snvs(u)
        m = np.searchsorted(p, z, side="left") - np.searchsorted(p, a, side="left")
        good = c > 0
        n[rows[good]], cal[rows[good]] = m[good], c[good]
    return n, cal


def _ref_snvs(u) -> np.ndarray:
    """Reference positions of a unit's markers (callable coordinates u.u)."""
    if not u.u.size:
        return np.zeros(0, dtype=np.int64)
    j = np.searchsorted(u.cum, u.u, side="right") - 1
    return u.starts[j] + (u.u - u.cum[j])


def tracts(blocks_by_pair: dict, mu: float | None, rec_rate: float | None, lmin: int,
           switches: pd.DataFrame | None = None, units: dict | None = None) -> pd.DataFrame:
    """Every identical tract of every pair (TRACT_COLUMNS, 0-based half-open). blocks_by_pair:
    {pair key or name: blocks table (chrom, unit, start, end, state, n_snv, callable, extent, ...)}.
    mu: mutations per bp per generation; rec_rate: crossovers per bp per generation (meiosis); either may
    be None. lmin: the run's minimum block. switches: the pair switches with the event_id of each
    (events.PAIR_SWITCH_COLUMNS), which name the events at the two ends of each tract and bound its core.
    units: {pair key: pairs.Unit list}, the SNV positions for the core counts (module docstring)."""
    lo_q = -math.log(1 - (1 - K.CLOCK_CONFIDENCE) / 2)      # Exp(1) quantiles of the central interval
    hi_q = -math.log((1 - K.CLOCK_CONFIDENCE) / 2)
    parts = []
    for key, b in blocks_by_pair.items():
        if b is None or not len(b):
            continue
        name = pair_name(key)
        b = b.assign(chrom=b["chrom"].astype(str), unit=b["unit"].astype(str))
        corder = {c: i for i, c in enumerate(pd.unique(b["chrom"]))}
        b = b.assign(_c=b["chrom"].map(corder)).sort_values(["_c", "unit", "start"], kind="stable")
        b = b.reset_index(drop=True)
        grp = b.groupby(["chrom", "unit"], sort=False).cumcount().to_numpy()
        size = b.groupby(["chrom", "unit"], sort=False)["start"].transform("size").to_numpy()
        cut_l, cut_r = (grp == 0).astype(np.int64), (grp == size - 1).astype(np.int64)
        ends = 2 - cut_l - cut_r
        left, right, lo, hi = _ends(b, name, switches)
        ext = (b["extent"] if "extent" in b.columns else b["callable"]).to_numpy(np.int64)
        x = np.maximum(ext - lmin * (2 - ends / 2.0), 0.0)
        cn, cc = _core(b, lo, hi, cut_l, cut_r, (units or {}).get(key), int(lmin))
        y = cn / np.maximum(cc, 1) * x
        ident = (b["state"] == "I").to_numpy() & passing(b)
        t = pd.DataFrame({"pair": name, "chrom": b["chrom"].to_numpy()[ident], "unit": b["unit"].to_numpy()[ident],
                          "start": b["start"].to_numpy(np.int64)[ident], "end": b["end"].to_numpy(np.int64)[ident],
                          "extent": ext[ident], "callable": b["callable"].to_numpy(np.int64)[ident],
                          "n_snv": b["n_snv"].to_numpy(np.int64)[ident], "core_callable": cc[ident],
                          "core_snv": cn[ident], "switch_ends": ends[ident],
                          "interior": ends[ident] == 2, "clock_snvs": y[ident], "left_event": left[ident],
                          "right_event": right[ident], "_c": b["_c"].to_numpy()[ident]})
        parts.append(t.sort_values(["_c", "start"], kind="stable").drop(columns="_c"))
    if not parts:
        return _empty()
    t = pd.concat(parts, ignore_index=True)
    t["length"] = t["end"] - t["start"]
    x = t["extent"].to_numpy(np.float64) - float(lmin)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["age_mut"] = t["core_snv"] / (2.0 * t["core_callable"])
        t["age_mut_gen"] = t["age_mut"] / mu if mu else np.nan
        if rec_rate:
            scale = 1.0 / (2.0 * rec_rate * x)
            ok = t["interior"].to_numpy() & (x > 0)
            t["age_rec_gen"] = np.where(ok, scale, np.nan)
            t["age_rec_lo"] = np.where(ok, lo_q * scale, np.nan)
            t["age_rec_hi"] = np.where(ok, hi_q * scale, np.nan)
        else:
            t["age_rec_gen"] = t["age_rec_lo"] = t["age_rec_hi"] = np.nan
    return t[TRACT_COLUMNS]


def distinct(t: pd.DataFrame) -> pd.DataFrame:
    """Tracts with tracts of different pairs that end in the same two events (one tract shared by descent,
    seen in several pairs) kept once: the copy with the most callable bases. Tracts with an end that is not
    a switch of a known event are all kept."""
    known = (t["left_event"].notna() & t["right_event"].notna()).to_numpy()
    k = t[known].sort_values("callable", ascending=False, kind="stable")
    k = k.drop_duplicates(["left_event", "right_event"], keep="first")
    return pd.concat([k, t[~known]]).sort_index()


def _row(name: str, t: pd.DataFrame, breakpoints: int, lmin: int) -> dict:
    z = stats.norm.ppf(1 - (1 - K.CLOCK_CONFIDENCE) / 2)
    e = t["switch_ends"].to_numpy(np.float64) / 2.0
    y = t["clock_snvs"].to_numpy(np.float64)
    E, Y = float(e.sum()), float(y.sum())
    ratio = lo = hi = np.nan
    if Y > 0 and E > 0:
        ratio = E / Y
        n = e.size
        if n >= 2:
            se = math.sqrt(float(((e - ratio * y) ** 2).sum()) * n / (n - 1)) / E
            lo, hi = ratio * math.exp(-z * se), ratio * math.exp(z * se)
    L = t.loc[t["interior"].astype(bool), "extent"].to_numpy(np.float64)
    cv = ks = np.nan
    xi = np.maximum(L - float(lmin), 0.0)
    if xi.size >= 2 and xi.mean() > 0:
        cv = float(xi.std(ddof=1) / xi.mean())
        ks = float(stats.kstest(xi, "expon", args=(0, xi.mean())).pvalue)
    return dict(pair=name, tracts=int(len(t)), interior_tracts=int(L.size), cut_tracts=int(len(t) - L.size),
                breakpoints=int(breakpoints), clock_breakpoints=E, clock_snvs=Y, breakpoints_per_snv=ratio,
                breakpoints_per_snv_lo=lo, breakpoints_per_snv_hi=hi,
                median_tract_extent=float(np.median(L)) if L.size else np.nan,
                mean_tract_extent=float(L.mean()) if L.size else np.nan, exp_cv=cv, exp_ks_p=ks)


def summary(tracts: pd.DataFrame, events: pd.DataFrame, lmin: int) -> pd.DataFrame:
    """Per pair and overall ('all'): tracts, interior tracts, cut tracts (an end at a unit end), breakpoints
    (PASS distinct events the pair shows; for 'all' every PASS event), the clock's breakpoints and SNVs and
    breakpoints per SNV (an estimate of r / mu) with its 95% interval (module docstring), median and mean
    extent of interior tracts, and an exponential-fit check of their excess over lmin: exp_cv (coefficient
    of variation, 1 for one exponential, larger for tracts of mixed ages) and exp_ks_p (Kolmogorov-Smirnov
    p against that exponential; conservative, its mean is fitted). The 'all' row counts a tract shared by
    descent once (distinct)."""
    ev = events[events["filter"].astype(str) == "PASS"] if "filter" in events.columns else events
    shown = ev["pairs"].astype(str).str.split(",") if len(ev) else pd.Series(dtype=object)
    counts = pd.Series([p for ps in shown for p in ps], dtype=object).value_counts()
    rows = [_row(name, g, int(counts.get(name, 0)), lmin) for name, g in tracts.groupby("pair", sort=False)]
    rows.append(_row("all", distinct(tracts), len(ev), lmin))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
