"""Distinct historical crossovers from the switches of all pairs, and the lineage that carries each one.

Merging. Every block between two switches of a pair has at least the run's minimum block of observed
extent, so a pair cannot show two junctions closer than that. Switches of different pairs whose intervals
overlap, or lie less than one minimum block apart (the gap between the two intervals), are therefore
candidates for one junction. Candidates are joined greedily from the closest outward (distance between the
two intervals, 0 when they overlap; ties by the distance between the midpoints of their cores, below, which
lie near the junction where a calibrated interval widened on one side does not), and a join is made only
when
  - the two groups share no pair (two switches of one pair are never one event),
  - the gap between any two switch intervals of the joined group is less than one minimum block (no
    chaining), and
  - the joined group fits a split of the haplotypes (below); otherwise the groups stay separate events.
Each group is one event, counted once. Its interval is the intersection of its switch intervals when they
all overlap, otherwise their hull (the junction is somewhere in it). Distances are taken between intervals,
so two crossovers of different lineages stay separate events for certain only when they lie more than one
minimum block plus their two switch intervals apart. Closer ones join when together they fit one split (the
data cannot tell them from one crossover that two pairs place apart), so such an event may hold two close
crossovers counted as one; the cores of its switch intervals (below) then share no position, and it gets no
lineage. Two crossovers closer than their cores are wide are the exception: their cores still overlap, and
the event can carry a lineage that is neither's.
Switch tables may carry the core of each interval (core_start, core_end: its most likely part, a narrower
interval inside it). Merging, the event's interval and the states of the pairs use the intervals; whether the
pairs place the event at one position is read on the cores, since wide intervals of two close crossovers
overlap where their cores do not. An event's core is the intersection of its switches' cores, or their hull
when they share no position, clipped to the event's interval. Without core columns the core is the interval.

Lineage. A crossover on the branch leading to a set S of haplotypes changes the identical / divergent state
only of pairs that join S to the rest, and of none inside S or inside the rest. Each pair of haplotypes is,
at an event: switching (one of its switches is in the event); identical on both sides (an identical block
of the pair covers the event interval with bases on both sides); or uninformative (divergent on both
sides, not callable there, or not compared). A pair that stays divergent says nothing: the lineage that
recombined can be divergent from that pair's other haplotype on both sides. A pair with a switch of its own
within reach of the event (its interval overlaps the event's or lies less than one minimum block from it)
but not in the event is not read from its blocks there: where its block edge falls says nothing about the
two sides of this event (one crossover can be placed apart by two pairs, beyond their support intervals),
so it counts as uninformative, never as identical or divergent on both sides.
An event fits a split S | rest when no pair inside S or inside the rest switches, no pair across the split
is identical on both sides, and at least one pair across it switches. In other words: switching pairs join
haplotypes on opposite sides, identical pairs on the same side, uninformative pairs leave them free.
  no split fits          filter "inconsistent_pairs" (kept, out of every rate), lineage "unresolved";
  exactly one split fits filter PASS, lineage = its smaller side (names sorted, joined by ","); when its two
                         sides are of equal size the split cannot be oriented (one line against the
                         reference is the simplest case): lineage "unresolved", both sides candidates;
  several splits fit     filter PASS (one real crossover whose lineage the data cannot name: it enters
                         rates, never per-lineage counts), lineage "unresolved".
An event whose switch cores do not all share a position (its pairs place the junction at no common place)
gets lineage "unresolved" whatever splits fit: it may be two close crossovers of different lineages, whose
switches together fit a split that is neither's (two private crossovers of two lines fit the split of both
lines against the rest). It stays PASS, since at least one crossover is there.
unresolved_reason says why an event has no lineage, the first that applies: "no split fits"; "pairs
disagree on its position" (the switch cores share no position); "several splits fit"; "equal split"
(one split, of two equal sides); "within-sample pair" (below). It is empty when the event has a lineage.
lineage_candidates lists every lineage that could carry the crossover, joined by ";": the smaller side of
each fitting split, both sides of a split of two equal sides. When more splits fit than the 127 splits of
eight haplotypes (only possible above eight), it gives their number instead ("<N> splits"). An equal split
needs an even number of haplotypes: with three lines and the reference, every crossover carried by two of
the four haplotypes is unresolved, with both halves as candidates.
Without blocks the state of a pair that shows no switch is unknown, so it counts as uninformative.
When only the pairs of each line with the reference are given (runs of more than eight haplotypes), two close
crossovers carried by one line can cancel in its pair with the reference, which then reads identical across
both; the other pairs agree on one position, and the event can get a wrong lineage.
Switches of intermediate rate. A switch flagged by the caller (filter "intermediate_rate": one of its two blocks
may not be of the state it was called) takes no part in any of this: events are made from the other switches as if
it were not there, and a flagged block says nothing about its pair's state. A flagged switch less than one minimum
block from an event that its pair does not show joins it as a witness (its event_id; it changes nothing in the
event). The others are merged among themselves into events with filter "intermediate_rate", out of every rate and
without a lineage.
A pair (S, S) compares the two haplotypes of one diploid sample (within). Its switches join events, but its
haplotypes are not among `haplotypes`: an event that it shows has lineage "unresolved", and an event it
alone shows is PASS.
"""
import numpy as np
import pandas as pd

from ..model import CROSSOVER_COLUMNS
from . import _constants as K

EXTRA_COLUMNS = ["core_start", "core_end", "pairs", "lineage", "lineage_candidates", "unresolved_reason", "n_pairs",
                 "n_pairs_switching", "n_pairs_uninformative", "two_sided", "br_start", "br_end"]
EVENT_COLUMNS = CROSSOVER_COLUMNS + EXTRA_COLUMNS
PAIR_SWITCH_COLUMNS = ["chrom", "pair", "unit", "start", "end", "core_start", "core_end", "width", "ori", "d_rate",
                       "i_rate", "left_lod", "right_lod", "prob", "filter", "event_id"]
INCONSISTENT = "inconsistent_pairs"
UNRESOLVED = "unresolved"
NO_SPLIT, APART, SEVERAL, EQUAL, WITHIN, DOUBTFUL = (
    "no split fits", "pairs disagree on its position", "several splits fit", "equal split", "within-sample pair",
    "intermediate rate")
REASONS = (NO_SPLIT, APART, SEVERAL, EQUAL, WITHIN, DOUBTFUL)          # why a lineage is unresolved, first that applies
_MAX_CANDIDATES = 2 ** (K.MAX_ALL_PAIRS_HAPLOTYPES - 1) - 1
# every split of the largest run that compares all pairs; more fitting splits are counted, not listed
_INT = ("start", "end", "mid", "width", "support_left", "support_right", "core_start", "core_end", "n_pairs",
        "n_pairs_switching", "n_pairs_uninformative")
_NONE, _IDENT, _DIV = 0, 1, 2
_PAIRS = EVENT_COLUMNS.index("pairs")


def pair_name(key) -> str:
    """'X|Y' for a pair key (X, Y); a string key is returned as it is."""
    return "|".join(map(str, key)) if isinstance(key, tuple) else str(key)


def passing(t: pd.DataFrame) -> np.ndarray:
    """Rows of a block or switch table that pass its filter (all of them without such a column)."""
    return (t["filter"] == "PASS").to_numpy(bool) if "filter" in t.columns else np.ones(len(t), dtype=bool)


def empty_events() -> pd.DataFrame:
    types = {c: np.int64 for c in _INT}
    types.update(lod=np.float64, br_start=np.float64, br_end=np.float64, two_sided=bool)
    return pd.DataFrame({c: pd.Series(dtype=types.get(c, object)) for c in EVENT_COLUMNS})


def empty_pair_switches() -> pd.DataFrame:
    types = dict(start=np.int64, end=np.int64, core_start=np.int64, core_end=np.int64, width=np.int64,
                 d_rate=np.float64, i_rate=np.float64, left_lod=np.float64, right_lod=np.float64, prob=np.float64)
    return pd.DataFrame({c: pd.Series(dtype=types.get(c, object)) for c in PAIR_SWITCH_COLUMNS})


class _States:
    """State of each pair across [u0, u1): identical or divergent when one of its blocks covers the interval
    with bases on both sides (start < u0, end > u1), else none (not callable there, of intermediate rate, or
    unknown)."""

    def __init__(self, blocks_by_pair):
        self.index = {}
        for key, b in (blocks_by_pair or {}).items():
            per = {}
            if b is not None and len(b):
                for chrom, g in b.groupby(b["chrom"].astype(str), sort=False):
                    st = g["start"].to_numpy(np.int64)
                    o = np.argsort(st, kind="stable")
                    en = g["end"].to_numpy(np.int64)[o]
                    run = np.maximum.accumulate(en)
                    arg = np.maximum.accumulate(np.where(en == run, np.arange(en.size), 0))   # block of the max end
                    lab = np.where(g["state"].astype(str).to_numpy()[o] == "I", _IDENT, _DIV)
                    lab = np.where(passing(g)[o], lab, _NONE)
                    per[chrom] = (st[o], run, lab[arg])
            self.index[key] = per

    def one(self, key, chrom: str, u0: int, u1: int) -> int:
        got = self.index.get(key, {}).get(chrom)
        if got is None:
            return _NONE
        s, emax, lab = got
        k = int(np.searchsorted(s, u0, side="left"))                    # blocks starting before u0
        return int(lab[k - 1]) if k > 0 and emax[k - 1] > u1 else _NONE


def _colour(haplotypes: list[str], differ: list, same: list):
    """Two-colouring with `differ` pairs on opposite sides and `same` pairs on one side. Returns (colour,
    component) dicts, or None when no colouring exists."""
    adj = {h: [] for h in haplotypes}
    for a, b in differ:
        adj[a].append((b, 1))
        adj[b].append((a, 1))
    for a, b in same:
        adj[a].append((b, 0))
        adj[b].append((a, 0))
    colour, comp = {}, {}
    for start in haplotypes:
        if start in colour:
            continue
        colour[start], comp[start] = 0, len(set(comp.values()))
        stack = [start]
        while stack:
            x = stack.pop()
            for y, d in adj[x]:
                want = colour[x] ^ d
                if y not in colour:
                    colour[y], comp[y] = want, comp[start]
                    stack.append(y)
                elif colour[y] != want:
                    return None
    return colour, comp


def _sides(side: dict, haplotypes: list[str]) -> list[str]:
    """Lineages a split could stand for: its smaller side, or both sides when they are of equal size."""
    a = sorted(h for h in haplotypes if side[h] == side[haplotypes[0]])
    b = sorted(h for h in haplotypes if side[h] != side[haplotypes[0]])
    if len(a) == len(b):
        return [",".join(a), ",".join(b)]
    return [",".join(min(a, b, key=len))]


def _candidates(colour: dict, comp: dict, haplotypes: list[str]) -> list[str] | None:
    """Every lineage of every fitting split (each component but the first may flip its colours); None
    when there are more fitting splits than _MAX_CANDIDATES."""
    n = len(set(comp.values()))
    if 2 ** (n - 1) > _MAX_CANDIDATES:
        return None
    names = set()
    for flips in range(2 ** (n - 1)):
        side = {h: colour[h] ^ ((flips >> (comp[h] - 1)) & 1 if comp[h] else 0) for h in haplotypes}
        names.update(_sides(side, haplotypes))
    return sorted(names, key=lambda x: (x.count(","), x))


def _classify(state: dict, haplotypes: list[str], within_shows: bool, apart: bool = False):
    """(filter, lineage, lineage_candidates, unresolved_reason) of one event. state: {(a, b): "S" | "I" |
    "U"} for every pair of haplotypes (switching, identical on both sides, uninformative); apart: the
    event's switch intervals share no position."""
    differ = [k for k, v in state.items() if v == "S"]
    same = [k for k, v in state.items() if v == "I"]
    if not differ:
        return "PASS", UNRESOLVED, "", WITHIN                # a within-sample pair alone
    got = _colour(haplotypes, differ, same)
    if got is None:
        return INCONSISTENT, UNRESOLVED, "", NO_SPLIT
    colour, comp = got
    n_splits = 2 ** (len(set(comp.values())) - 1)
    cand = _candidates(colour, comp, haplotypes)
    text = f"{n_splits} splits" if cand is None else ";".join(cand)
    why = APART if apart else SEVERAL if n_splits > 1 else EQUAL if len(cand) > 1 else WITHIN if within_shows \
        else ""
    return "PASS", (UNRESOLVED if why else cand[0]), text, why


def _support(d_left: bool, d_rate: float, i_rate: float, left_t: int, right_t: int) -> tuple[int, int]:
    """SNVs in the block on each side of a switch, from the block rates (n + 0.5) / callable bases."""
    left, right = (d_rate * left_t, i_rate * right_t) if d_left else (i_rate * left_t, d_rate * right_t)
    return max(int(np.rint(left - 0.5)), 0), max(int(np.rint(right - 0.5)), 0)


def _interval(smin: int, smax: int, emin: int, emax: int) -> tuple[int, int]:
    """Event interval of a group: the intersection of its intervals when they all overlap, else the hull."""
    return (smax, emin) if smax < emin else (smin, emax)


class _Chrom:
    """Pair switches of one chromosome, the states of the pairs there, and the split test of a group."""

    def __init__(self, chrom, keys, haplotypes, states, st, en, pr, lmin):
        self.chrom, self.keys, self.haplotypes, self.states, self.lmin = chrom, keys, haplotypes, states, lmin
        self.hpairs = [(a, b) for i, a in enumerate(haplotypes) for b in haplotypes[i + 1:]]
        self.called = {frozenset(k): k for k in keys if k[0] != k[1]}
        self.own = {}                                       # pair index -> its switch starts, running max of ends
        for x in np.unique(pr):
            m = pr == x                                     # switches arrive sorted by start
            self.own[int(x)] = (st[m], np.maximum.accumulate(en[m]))
        self.index = {k: i for i, k in enumerate(keys)}

    def near(self, key, u0: int, u1: int) -> bool:
        """True when one of the pair's own switch intervals overlaps [u0, u1) or lies less than one minimum
        block from it (the reach within which two switches are candidates for one event)."""
        got = self.own.get(self.index[key])
        if got is None:
            return False
        s, emax = got
        k = int(np.searchsorted(s, u1 + self.lmin, side="left"))      # switches starting before u1 + lmin
        return k > 0 and int(emax[k - 1]) > u0 - self.lmin

    def state(self, pidx: set, u0: int, u1: int) -> dict:
        shown = {frozenset(self.keys[x]) for x in pidx}
        out = {}
        for hp in self.hpairs:
            key = self.called.get(frozenset(hp))
            if frozenset(hp) in shown:
                out[hp] = "S"
            elif key is not None and not self.near(key, u0, u1) and \
                    self.states.one(key, self.chrom, u0, u1) == _IDENT:
                out[hp] = "I"
            else:
                out[hp] = "U"
        return out

    def classify(self, pidx: set, u0: int, u1: int, apart: bool = False):
        st = self.state(pidx, u0, u1)
        within = any(self.keys[x][0] == self.keys[x][1] for x in pidx)
        return _classify(st, self.haplotypes, within, apart), st


def _groups(st: np.ndarray, en: np.ndarray, pr: np.ndarray, lmin: int, ch: _Chrom, cs: np.ndarray | None = None,
            ce: np.ndarray | None = None) -> np.ndarray:
    """Group id per switch (switches sorted by start) under the merging rule of the module docstring; cs, ce:
    the switches' cores (the intervals themselves when not given)."""
    n = st.size
    mid2 = (st + en) if cs is None else (cs + ce)                   # twice the midpoints of the cores
    edges = []
    for i in range(n):
        j = i + 1
        while j < n and st[j] - en[i] < lmin:                       # distance max(0, st[j] - en[i]) < lmin
            if pr[j] != pr[i]:
                edges.append((max(0, int(st[j] - en[i])), abs(int(mid2[j] - mid2[i])), i, j))
            j += 1
    edges.sort()
    root = np.arange(n)
    members = {i: [i] for i in range(n)}
    pairs = {i: {int(pr[i])} for i in range(n)}
    smin, smax = st.astype(np.int64).copy(), st.astype(np.int64).copy()
    emin, emax = en.astype(np.int64).copy(), en.astype(np.int64).copy()
    for _, _, i, j in edges:
        a, b = int(root[i]), int(root[j])
        if a == b or pairs[a] & pairs[b]:
            continue
        lo_s, hi_s = min(smin[a], smin[b]), max(smax[a], smax[b])
        lo_e, hi_e = min(emin[a], emin[b]), max(emax[a], emax[b])
        if hi_s - lo_e >= lmin:                                     # two intervals a minimum block apart
            continue
        u0, u1 = _interval(lo_s, hi_s, lo_e, hi_e)
        (filt, _, _, _), _ = ch.classify(pairs[a] | pairs[b], u0, u1)
        if filt == INCONSISTENT:
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            root[x] = a
        members[a] += members.pop(b)
        pairs[a] |= pairs.pop(b)
        smin[a], smax[a], emin[a], emax[a] = lo_s, hi_s, lo_e, hi_e
    return root


def _nearest(made, s: int, e: int, pair: str, lmin: int):
    """Index among the events made (rows of EVENT_COLUMNS) of the one nearest to a switch [s, e) of a pair that does
    not show it, less than lmin away; None without one."""
    best = None
    for k, r in enumerate(made):
        gap = max(0, s - r[2], r[1] - e)
        if gap < lmin and pair not in r[_PAIRS].split(",") and (best is None or gap < best[0]):
            best = (gap, k)
    return None if best is None else best[1]


def merge_events(switches_by_pair: dict[tuple[str, str], pd.DataFrame], haplotypes: list[str], lmin: int,
                 blocks_by_pair: dict[tuple[str, str], pd.DataFrame] | None = None, members: bool = False):
    """Distinct events from the switches of every called pair (see module docstring).

    switches_by_pair: {(X, Y): switch table (pairs.SWITCH_COLUMNS)} for every called pair, empty tables
    included; (S, S) is the within-sample pair of S. haplotypes: the lines and the reference (as named in
    the keys). lmin: the run's minimum block (bp); switches of different pairs closer than that are
    candidates for one event. blocks_by_pair: the called pairs' blocks (pairs.BLOCK_COLUMNS), from which a
    pair that shows no switch is identical or divergent on both sides of an event (one of its blocks covers
    the event interval with bases on both sides) or not callable there; pairs of haplotypes absent from
    switches_by_pair were not compared (uninformative).
    Returns EVENT_COLUMNS (with members=True also the pair switches, PAIR_SWITCH_COLUMNS, each with the
    event_id of its event): start/end/width = the event interval (0-based, half-open); unit = the pair of
    the narrowest member switch, left_state/right_state its I/D states, support_left/right the SNVs of its
    two flanking blocks, lod the weaker of its two block LODs; track = lineage; pairs = the pairs showing
    the event (in the order of switches_by_pair); n_pairs = n_pairs_switching = their number;
    n_pairs_uninformative = pairs of haplotypes divergent on both sides, not callable there, not compared,
    or with a switch of their own within reach that is not in the event; lineage_candidates and
    unresolved_reason (see module docstring); two_sided when member switches have the divergent state on
    both sides (one pair D on the left, another D on the right), and then br_start/br_end = the bracket of
    the junction from the two sides: from the latest start of a member with D on the left to the earliest
    end of a member with D on the right."""
    keys = list(switches_by_pair)
    order = {k: i for i, k in enumerate(keys)}
    parts = [df.assign(_pair=order[k], core_start=df["core_start"] if "core_start" in df else df["start"],
                       core_end=df["core_end"] if "core_end" in df else df["end"])
             for k, df in switches_by_pair.items() if df is not None and len(df)]
    if not parts:
        return (empty_events(), empty_pair_switches()) if members else empty_events()
    d = pd.concat(parts, ignore_index=True)
    d["chrom"] = d["chrom"].astype(str)
    corder = {c: i for i, c in enumerate(pd.unique(d["chrom"]))}
    d = d.assign(_c=d["chrom"].map(corder)).sort_values(["_c", "start", "end", "_pair"], kind="stable")
    d = d.reset_index(drop=True)
    states = _States(blocks_by_pair)
    rows, owner = [], np.zeros(len(d), dtype=np.int64)
    for _, g in d.groupby("_c", sort=True):
        chrom = str(g["chrom"].iloc[0])
        idx = g.index.to_numpy()
        st, en = g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64)
        wd, pr = g["width"].to_numpy(np.int64), g["_pair"].to_numpy(np.int64)
        cs, ce = g["core_start"].to_numpy(np.int64), g["core_end"].to_numpy(np.int64)
        dleft = (g["ori"] == "D>I").to_numpy()
        drate, irate = g["d_rate"].to_numpy(np.float64), g["i_rate"].to_numpy(np.float64)
        lt, rt = g["left_T"].to_numpy(np.int64), g["right_T"].to_numpy(np.int64)
        lod = np.minimum(g["left_lod"].to_numpy(np.float64), g["right_lod"].to_numpy(np.float64))
        ch = _Chrom(chrom, keys, haplotypes, states, st, en, pr, int(lmin))
        ok, n_before = passing(g), len(rows)
        for clear in (True, False):                                 # events of the passing switches, then the rest
            at = np.flatnonzero(ok == clear)
            if not clear and at.size:
                made = rows[n_before:]
                near = [_nearest(made, int(st[i]), int(en[i]), pair_name(keys[pr[i]]), int(lmin)) for i in at]
                joins = np.array([k is not None for k in near], dtype=bool)
                owner[idx[at[joins]]] = [n_before + k for k in near if k is not None]
                at = at[~joins]
            if not at.size:
                continue
            root = _groups(st[at], en[at], pr[at], int(lmin), ch, cs[at], ce[at])
            for r in pd.unique(root):
                mem = at[root == r]
                smax, emin = int(st[mem].max()), int(en[mem].min())
                s, e = _interval(int(st[mem].min()), smax, emin, int(en[mem].max()))
                pidx = set(pr[mem].tolist())
                apart = int(cs[mem].max()) >= int(ce[mem].min())         # the cores share no position
                (filt, lineage, cand, why), st_k = ch.classify(pidx, s, e, apart=apart)
                if not clear:
                    filt, lineage, cand, why = K.INTERMEDIATE, UNRESOLVED, "", DOUBTFUL
                c0, c1 = _interval(int(cs[mem].min()), int(cs[mem].max()), int(ce[mem].min()), int(ce[mem].max()))
                c0, c1 = max(c0, s), min(c1, e)                         # the core, inside the event's interval
                show = [keys[x] for x in sorted(pidx)]
                n_unin = sum(v == "U" for v in st_k.values())
                n = mem[np.lexsort((pr[mem], wd[mem]))[0]]                    # narrowest, then pair order
                sl, sr = _support(bool(dleft[n]), drate[n], irate[n], lt[n], rt[n])
                dl, dr = mem[dleft[mem]], mem[~dleft[mem]]
                lo = int(st[dl].max()) if dl.size else None
                hi = int(en[dr].min()) if dr.size else None
                two = lo is not None and hi is not None and hi > lo
                owner[idx[mem]] = len(rows)
                rows.append((chrom, s, e, (s + e) // 2, e - s, "genomes", pair_name(keys[pr[n]]), lineage,
                             "D" if dleft[n] else "I", "I" if dleft[n] else "D", sl, sr, float(lod[n]), filt, "",
                             c0, c1,
                             ",".join(pair_name(x) for x in show), lineage, cand, why, len(show), len(show), n_unin,
                             bool(two), float(lo) if two else np.nan, float(hi) if two else np.nan))
    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    ev = ev.assign(_c=ev["chrom"].map(corder), _k=np.arange(len(ev)))
    ev = ev.sort_values(["_c", "start", "end", "_k"], kind="stable")
    ids = np.empty(len(ev), dtype=object)
    ids[ev["_k"].to_numpy()] = [f"xo{i + 1}" for i in range(len(ev))]
    ev = ev.drop(columns=["_c", "_k"]).reset_index(drop=True)
    ev["event_id"] = [f"xo{i + 1}" for i in range(len(ev))]
    ev = ev.astype({c: np.int64 for c in _INT})
    if not members:
        return ev
    d = d.assign(**{c: v for c, v in (("prob", np.nan), ("filter", "PASS")) if c not in d})
    sw = d.assign(pair=[pair_name(keys[x]) for x in d["_pair"]], event_id=ids[owner])
    return ev, sw[PAIR_SWITCH_COLUMNS].reset_index(drop=True)
