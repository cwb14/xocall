"""Distinct historical crossovers from pair-level switches: switches of different pairs closer than the
minimum block join one event when they fit one split of the haplotypes, and the lineage (the split) that
the pairs showing it define."""
import numpy as np
import pandas as pd

from xocall.genomes import _constants as K
from xocall.genomes.events import EVENT_COLUMNS, PAIR_SWITCH_COLUMNS, merge_events
from xocall.genomes.pairs import SWITCH_COLUMNS
from xocall.model import CROSSOVER_COLUMNS

D_RATE, I_RATE = 5e-3, 2e-4
LMIN = 20_000


def sw(rows, chrom="chr1"):
    """Switch table from (start, end, ori[, left_T, right_T]) tuples; block rates D_RATE and I_RATE."""
    out = []
    for r in rows:
        s, e, ori = r[:3]
        lt, rt = (r[3], r[4]) if len(r) > 3 else (50_000, 50_000)
        out.append(dict(chrom=chrom, unit="0", start=s, end=e, width=e - s, ori=ori, d_rate=D_RATE,
                        i_rate=I_RATE, left_span=lt, right_span=rt, left_T=lt, right_T=rt, left_lod=12.0,
                        right_lod=7.5, prob=1.0, filter="PASS"))
    return pd.DataFrame(out, columns=SWITCH_COLUMNS)


def empty():
    return sw([])


def by_start(ev):
    return {int(r.start): r for r in ev.itertuples(index=False)}


def at(ev, pos):
    """The one event whose interval holds pos."""
    m = ev[(ev["start"] <= pos) & (pos < ev["end"])]
    assert len(m) == 1, (pos, len(m))
    return m.iloc[0]


def blocks(rows, chrom="chr1"):
    """Block table from (start, end, state) tuples."""
    return pd.DataFrame({"chrom": chrom, "unit": "0", "start": [r[0] for r in rows], "end": [r[1] for r in rows],
                         "state": [r[2] for r in rows], "n_snv": 100, "callable": [r[1] - r[0] for r in rows],
                         "rate": D_RATE, "lod": 20.0})


def test_three_haplotype_table():
    """The cases of the three-haplotype table (X, Y and the reference, all three pairs called; no blocks,
    so a pair that shows nothing is of unknown state and cannot contradict a split)."""
    hap = ["X", "Y", "ref"]
    xr = sw([(100_000, 100_400, "D>I"), (1_100_000, 1_100_400, "D>I"), (3_100_000, 3_100_300, "I>D"),
             (6_100_000, 6_100_200, "D>I")])
    yr = sw([(100_300, 100_900, "D>I"), (2_100_000, 2_100_700, "I>D"), (4_100_000, 4_100_250, "D>I"),
             (6_100_100, 6_100_500, "D>I")])
    xy = sw([(1_099_900, 1_100_300, "I>D"), (2_100_200, 2_100_500, "D>I"), (5_100_000, 5_100_350, "I>D"),
             (6_099_900, 6_100_600, "I>D")])
    ev = merge_events({("X", "ref"): xr, ("Y", "ref"): yr, ("X", "Y"): xy}, hap, LMIN)
    assert list(ev.columns[:len(CROSSOVER_COLUMNS)]) == CROSSOVER_COLUMNS
    assert list(ev.columns) == EVENT_COLUMNS
    assert len(ev) == 8
    r = at(ev, 100_350)
    assert r.lineage == "ref" and r.pairs == "X|ref,Y|ref" and r["filter"] == "PASS" and r.lineage_candidates == "ref"
    assert (r.start, r.end, r.width) == (100_300, 100_400, 100)              # intersection of the two intervals
    assert r.unit == "X|ref"                                                 # the narrowest switch
    r = at(ev, 1_100_100)
    assert r.lineage == "X" and r.pairs == "X|ref,X|Y" and r["filter"] == "PASS"
    r = at(ev, 2_100_300)
    assert r.lineage == "Y" and r.pairs == "Y|ref,X|Y" and r.unit == "X|Y" and r.start == 2_100_200
    # one pair alone: either of its two haplotypes' branches
    for pos, pair, cand in ((3_100_100, "X|ref", "X;ref"), (4_100_100, "Y|ref", "Y;ref"), (5_100_100, "X|Y", "X;Y")):
        r = at(ev, pos)
        assert r.lineage == "unresolved" and r.pairs == pair and r.unit == pair
        assert r.n_pairs == 1 and r["filter"] == "PASS" and r.lineage_candidates == cand
        assert r.n_pairs_switching == 1 and r.n_pairs_uninformative == 2
    # all three pairs at one place: no split separates every pair, so they are not one crossover; the two
    # closest switches that fit one split join (Y), the third stays an event of its own
    near = ev[(ev["start"] >= 6_099_000) & (ev["end"] <= 6_101_000)]
    assert len(near) == 2 and sorted(near["pairs"]) == ["X|ref", "Y|ref,X|Y"]
    assert near.set_index("pairs").loc["Y|ref,X|Y", "lineage"] == "Y"
    assert (ev["filter"] == "PASS").all()
    assert (ev["track"] == ev["lineage"]).all() and (ev["design"] == "genomes").all()
    # X lineage: X|ref has D on the left, X|Y D on the right: the junction is bracketed from both sides
    x = at(ev, 1_100_100)
    assert x.two_sided and (x.br_start, x.br_end) == (1_100_000, 1_100_300)
    assert not at(ev, 100_350).two_sided and np.isnan(at(ev, 100_350).br_start)
    assert ev["event_id"].is_unique and (ev["mid"] == (ev["start"] + ev["end"]) // 2).all()


def test_one_crossover_placed_apart_by_two_pairs():
    """Two pairs place one crossover of C a few hundred bp to a few kb apart (closer than any pair can show
    two junctions): one event, PASS. Apart, they would be two events with wrong lineages. Its switch
    intervals share no position, so it cannot be told from two close crossovers of other lineages: the
    lineage is withheld, C its only candidate."""
    hap = ["C", "P", "ref"]
    big = 3_000_000
    # C|ref and C|P both turn divergent, 915 bp apart; P|ref identical throughout. Alone, the C|ref switch
    # contradicts P|ref and C|P (both identical over it).
    cr = sw([(1_000_000, 1_000_300, "I>D")])
    cp = sw([(1_001_215, 1_001_500, "I>D")])
    bl = {("C", "ref"): blocks([(0, 1_000_150, "I"), (1_000_150, big, "D")]),
          ("P", "ref"): blocks([(0, big, "I")]),
          ("C", "P"): blocks([(0, 1_001_300, "I"), (1_001_300, big, "D")])}
    alone = merge_events({("C", "ref"): cr, ("P", "ref"): empty(), ("C", "P"): empty()}, hap, LMIN, blocks_by_pair=bl)
    assert alone["filter"].tolist() == ["inconsistent_pairs"]
    alone = merge_events({("C", "ref"): empty(), ("P", "ref"): empty(), ("C", "P"): cp}, hap, LMIN, blocks_by_pair=bl)
    assert alone["lineage"].tolist() == ["C"]
    ev = merge_events({("C", "ref"): cr, ("P", "ref"): empty(), ("C", "P"): cp}, hap, LMIN, blocks_by_pair=bl)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert r["filter"] == "PASS" and r.lineage == "unresolved" and r.pairs == "C|ref,C|P"
    assert r.lineage_candidates == "C" and r.unresolved_reason == "pairs disagree on its position"
    assert (r.start, r.end) == (1_000_000, 1_001_500)                    # apart: the hull
    # C|ref turns identical, C|P divergent 4.1 kb further on; P|ref divergent on both sides. Apart they read
    # as a crossover of the reference and one of P.
    cr = sw([(2_000_000, 2_000_400, "D>I")])
    cp = sw([(2_004_500, 2_004_900, "I>D")])
    bl = {("C", "ref"): blocks([(0, 2_000_200, "D"), (2_000_200, big, "I")]),
          ("P", "ref"): blocks([(0, big, "D")]),
          ("C", "P"): blocks([(0, 2_004_700, "I"), (2_004_700, big, "D")])}
    sw_by = {("C", "ref"): cr, ("P", "ref"): empty(), ("C", "P"): cp}
    apart = merge_events(sw_by, hap, 1_000, blocks_by_pair=bl)
    assert apart["lineage"].tolist() == ["ref", "P"]
    ev = merge_events(sw_by, hap, LMIN, blocks_by_pair=bl)
    r = ev.iloc[0]
    assert len(ev) == 1 and r["filter"] == "PASS" and r.lineage == "unresolved" and r.lineage_candidates == "C"
    assert (r.start, r.end) == (2_000_000, 2_004_900) and r.unresolved_reason == "pairs disagree on its position"


def _private_crossovers(x, d):
    """Switches and blocks of two private crossovers, of L1 at x and of L2 at x + d: both lines leave the
    founder they share for the founder of L3, L4 and the reference. Each line's three pairs with L3, L4 and
    the reference turn identical at its crossover; L1|L2 is divergent between the two, which the caller
    can show only when that stretch is at least the minimum block."""
    hap = ["L1", "L2", "L3", "L4", "ref"]
    big = 3_000_000
    sw_by, bl = {}, {}
    for line, at_, shift in (("L1", x, (0, 40, 20)), ("L2", x + d, (0, 30, 10))):
        for other, k in zip(("ref", "L3", "L4"), shift):
            key = (line, other)
            sw_by[key] = sw([(at_ + k, at_ + k + 300, "D>I")])
            bl[key] = blocks([(0, at_ + k + 150, "D"), (at_ + k + 150, big, "I")])
    for key in (("L3", "ref"), ("L4", "ref"), ("L3", "L4")):
        sw_by[key], bl[key] = empty(), blocks([(0, big, "I")])
    if d >= LMIN:
        sw_by[("L1", "L2")] = sw([(x + 10, x + 310, "I>D"), (x + d + 10, x + d + 310, "D>I")])
        bl[("L1", "L2")] = blocks([(0, x + 160, "I"), (x + 160, x + d + 160, "D"), (x + d + 160, big, "I")])
    else:
        sw_by[("L1", "L2")], bl[("L1", "L2")] = empty(), blocks([(0, big, "I")])
    return hap, sw_by, bl


def test_close_crossovers_of_two_lineages():
    """Two private crossovers, of L1 and of L2, 5 kb apart (closer than the minimum block, so L1|L2 shows
    neither): their six switches fit one split together, {L1, L2} against the rest, and join one event
    whose lineage L1,L2 would be wrong. Their switch intervals share no position, so the lineage is
    withheld; the event stays PASS. Three minimum blocks apart they are two events, lineages L1 and L2."""
    x = 1_000_000
    hap, sw_by, bl = _private_crossovers(x, 5_000)
    ev = merge_events(sw_by, hap, LMIN, blocks_by_pair=bl)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert r["filter"] == "PASS" and r.n_pairs == 6 and (r.start, r.end) == (x, x + 5_330)
    assert r.lineage == "unresolved" and r.lineage_candidates == "L1,L2"
    assert r.unresolved_reason == "pairs disagree on its position"
    hap, sw_by, bl = _private_crossovers(x, 3 * LMIN)
    ev = merge_events(sw_by, hap, LMIN, blocks_by_pair=bl)
    assert ev["lineage"].tolist() == ["L1", "L2"] and ev["n_pairs"].tolist() == [4, 4]
    assert (ev["filter"] == "PASS").all() and ev["unresolved_reason"].tolist() == ["", ""]


def test_close_crossovers_seen_on_the_cores():
    """The same two private crossovers 5 kb apart, with switch intervals widened to 8 kb around their
    300-bp cores: the wide intervals all overlap, the cores do not, and the lineage is still withheld
    ("pairs disagree on its position" is read on the cores). One crossover whose pairs' cores overlap keeps
    its lineage however wide the intervals."""
    x = 1_000_000
    hap, sw_by, bl = _private_crossovers(x, 5_000)
    wide = {k: v.assign(core_start=v["start"], core_end=v["end"], start=v["start"] - 4_000, end=v["end"] + 4_000)
            for k, v in sw_by.items()}
    ev = merge_events(wide, hap, LMIN, blocks_by_pair=bl)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert r.start < r.end and r["filter"] == "PASS" and r.n_pairs == 6
    assert r.lineage == "unresolved" and r.unresolved_reason == "pairs disagree on its position"
    hap, sw_by, bl = _private_crossovers(x, 3 * LMIN)
    wide = {k: v.assign(core_start=v["start"], core_end=v["end"], start=v["start"] - 4_000, end=v["end"] + 4_000)
            for k, v in sw_by.items()}
    ev = merge_events(wide, hap, LMIN, blocks_by_pair=bl)
    assert ev["lineage"].tolist() == ["L1", "L2"] and ev["unresolved_reason"].tolist() == ["", ""]


def test_overlapping_candidates_join_by_their_cores():
    """Among candidates whose intervals all overlap, the two whose cores lie closest join first. Calibrated
    intervals are lopsided (wide on the identical side), so their midpoints lie off the junction: here they
    would pair A|ref with A|B, while the cores of A|ref and B|ref lie 5 bp apart."""
    x = 1_000_000
    hap = ["A", "B", "ref"]

    def one(cs, ce, ori, s, e):
        return sw([(s, e, ori)]).assign(core_start=cs, core_end=ce)
    ev = merge_events({("A", "ref"): one(x + 700, x + 1_000, "D>I", x + 700, x + 6_000),
                       ("B", "ref"): one(x + 705, x + 1_005, "I>D", x - 4_295, x + 1_005),
                       ("A", "B"): one(x + 260, x + 560, "D>I", x + 260, x + 5_560)}, hap, LMIN)
    assert sorted(ev["pairs"]) == ["A|B", "A|ref,B|ref"]


def test_merging_limits():
    """Two switches of one pair never join; no event spans more than one minimum block (no chaining); the
    closest candidates join first; each pair switch carries the id of its event."""
    hap = ["A", "B", "C", "ref"]
    x = 1_000_000
    # B|ref lies 3.8 kb from A|ref's second switch and 5.8 kb from its first
    ev, psw = merge_events({("A", "ref"): sw([(x, x + 200, "D>I"), (x + 10_000, x + 10_200, "I>D")]),
                            ("B", "ref"): sw([(x + 6_000, x + 6_200, "D>I")])}, hap, LMIN, members=True)
    assert len(ev) == 2
    assert at(ev, x + 100).pairs == "A|ref"
    assert at(ev, x + 8_000).pairs == "A|ref,B|ref"                          # the hull of the two
    assert list(psw.columns) == PAIR_SWITCH_COLUMNS and len(psw) == 3
    ids = dict(zip(zip(psw["pair"], psw["start"]), psw["event_id"]))
    assert ids[("A|ref", x + 10_000)] == ids[("B|ref", x + 6_000)] != ids[("A|ref", x)]
    # A, B and C switch 0.5 and 1.1 minimum blocks apart: A and B join, C would stretch the event too far
    ev = merge_events({("A", "ref"): sw([(x, x + 100, "D>I")]), ("B", "ref"): sw([(x + 10_000, x + 10_100, "D>I")]),
                       ("C", "ref"): sw([(x + 22_000, x + 22_100, "D>I")])}, hap, LMIN)
    assert ev["pairs"].tolist() == ["A|ref,B|ref", "C|ref"]
    # distances are gaps between intervals: two junctions one minimum block apart (20 kb mid to mid) with 2-kb
    # intervals leave a gap of 18 kb and join; they stay apart from a gap of one minimum block (22 kb here)
    for gap, n in ((LMIN - 2_000, 1), (LMIN - 1, 1), (LMIN, 2)):
        ev = merge_events({("A", "ref"): sw([(x, x + 2_000, "D>I")]),
                           ("B", "ref"): sw([(x + 2_000 + gap, x + 4_000 + gap, "D>I")])}, hap, LMIN)
        assert len(ev) == n, gap


def test_pairs_that_cannot_see_the_event():
    """A pair divergent on both sides of an event, or not callable there, neither shows nor contradicts it;
    a pair identical on both sides contradicts every split across it."""
    hap = ["X", "Y", "ref"]
    xr_sw = sw([(500_000, 500_300, "D>I")])
    div = blocks([(0, 1_000_000, "D")])
    ident = blocks([(0, 1_000_000, "I")])
    gap = blocks([(0, 400_000, "D"), (600_000, 1_000_000, "D")])
    # X recombined onto a third founder: X|ref switches, X|Y stays divergent, Y|ref identical -> X
    ev = merge_events({("X", "ref"): xr_sw, ("Y", "ref"): empty(), ("X", "Y"): empty()}, hap, LMIN,
                      blocks_by_pair={("X", "ref"): div, ("Y", "ref"): ident, ("X", "Y"): div})
    r = ev.iloc[0]
    assert r["filter"] == "PASS" and r.lineage == "X" and r.n_pairs_uninformative == 1 and r.unresolved_reason == ""
    # the same, but Y|ref cannot tell (divergent on both sides, or not callable): X or ref
    for yr in (div, gap):
        ev = merge_events({("X", "ref"): xr_sw, ("Y", "ref"): empty(), ("X", "Y"): empty()}, hap, LMIN,
                          blocks_by_pair={("X", "ref"): div, ("Y", "ref"): yr, ("X", "Y"): div})
        r = ev.iloc[0]
        assert r["filter"] == "PASS" and r.lineage == "unresolved" and r.lineage_candidates == "X;ref"
        assert r.n_pairs_switching == 1 and r.n_pairs_uninformative == 2
        assert r.unresolved_reason == "several splits fit"
    # X|Y and Y|ref switch, X|ref identical on both sides -> Y
    ev = merge_events({("X", "ref"): empty(), ("Y", "ref"): sw([(500_000, 500_300, "D>I")]),
                       ("X", "Y"): sw([(500_100, 500_350, "I>D")])}, hap, LMIN,
                      blocks_by_pair={("X", "ref"): ident, ("Y", "ref"): div, ("X", "Y"): div})
    r = ev.iloc[0]
    assert r["filter"] == "PASS" and r.lineage == "Y" and r.n_pairs == 2 and r.n_pairs_uninformative == 0
    # X|ref switches but X|Y and Y|ref are identical on both sides: every candidate split has an identical
    # pair across it
    ev = merge_events({("X", "ref"): xr_sw, ("Y", "ref"): empty(), ("X", "Y"): empty()}, hap, LMIN,
                      blocks_by_pair={("X", "ref"): div, ("Y", "ref"): ident, ("X", "Y"): ident})
    r = ev.iloc[0]
    assert r["filter"] == "inconsistent_pairs" and r.lineage == "unresolved" and r.unresolved_reason == "no split fits"


def test_pair_switching_nearby_is_never_read_from_its_blocks():
    """A planted crossover of L1 at c4:461,099 (three lines, two founders; L2 and L3 carry L1's left founder,
    the reference its right one), as the caller placed it: all three L1 pairs switch, L1|L2 and L1|L3 with
    their block edge at 461,359, after the end of L1|ref's support interval (461,342). Read from its block
    edge, L1|L3 would be identical on both sides of L1|ref + L1|L2 (and L1|L2 of L1|ref + L1|L3), which
    refuses both joins; the crossover then splits into {L1|L2, L1|L3} (unresolved) and {L1|ref} with lineage
    "ref". A pair with a switch of its own within reach of an event is switching there, never identical on
    both sides: one event, lineage L1."""
    hap = ["L1", "L2", "L3", "ref"]
    sw_by = {("L1", "ref"): sw([(460_928, 461_342, "D>I")]), ("L2", "ref"): empty(), ("L3", "ref"): empty(),
             ("L1", "L2"): sw([(460_922, 461_496, "I>D")]), ("L1", "L3"): sw([(460_527, 461_496, "I>D")]),
             ("L2", "L3"): empty()}
    bl = {("L1", "ref"): blocks([(286_193, 460_928, "D"), (460_928, 588_690, "I")]),
          ("L2", "ref"): blocks([(155_436, 951_553, "D")]), ("L3", "ref"): blocks([(286_193, 568_544, "D")]),
          ("L1", "L2"): blocks([(286_380, 461_359, "I"), (461_359, 588_582, "D")]),
          ("L1", "L3"): blocks([(0, 461_359, "I"), (461_359, 792_233, "D")]),
          ("L2", "L3"): blocks([(286_134, 568_493, "I")])}
    ev = merge_events(sw_by, hap, LMIN, blocks_by_pair=bl)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert r["filter"] == "PASS" and r.lineage == "L1" and r.pairs == "L1|ref,L1|L2,L1|L3"
    assert (r.start, r.end) == (460_928, 461_342) and r.n_pairs_uninformative == 2     # L2|ref, L3|ref divergent


# ---- brute force: the stated rules, enumerated, against merge_events on random cases --------------------

def _brute_state(hp, members, called, sw_of, blocks_of, u0, u1, lmin):
    """S (shows the event), I (identical on both sides) or U (uninformative) for the pair of haplotypes hp."""
    if frozenset(hp) in members:
        return "S"
    key = called.get(frozenset(hp))
    if key is None:
        return "U"
    for s, e in sw_of[key]:                         # its own switch within reach of the event: switching there
        if max(0, max(s, u0) - min(e, u1)) < lmin:
            return "U"
    for s, e, state in blocks_of[key]:
        if s < u0 and e > u1:
            return "I" if state == "I" else "U"
    return "U"


def _brute_interval(ivs):
    ms, me = max(s for s, _ in ivs), min(e for _, e in ivs)
    return (ms, me) if ms < me else (min(s for s, _ in ivs), max(e for _, e in ivs))


def _brute_classify(haps, members, called, sw_of, blocks_of, u0, u1, lmin, apart=False):
    """(filter, lineage, set of candidate lineages, number of uninformative pairs, reason), every split
    enumerated; apart: the member switch intervals share no position."""
    hps = [(a, b) for i, a in enumerate(haps) for b in haps[i + 1:]]
    st = {hp: _brute_state(hp, members, called, sw_of, blocks_of, u0, u1, lmin) for hp in hps}
    n_u = sum(v == "U" for v in st.values())
    fits = []
    for mask in range(1, 2 ** (len(haps) - 1)):
        side = {h: (mask >> i) & 1 for i, h in enumerate(haps[:-1])} | {haps[-1]: 0}
        if all((v != "S" or side[a] != side[b]) and (v != "I" or side[a] == side[b]) for (a, b), v in st.items()):
            fits.append(side)
    if not fits:
        return "inconsistent_pairs", "unresolved", set(), n_u, "no split fits"
    names = set()
    for side in fits:
        a = sorted(h for h in haps if side[h] == 0)
        b = sorted(h for h in haps if side[h] == 1)
        names |= {",".join(a), ",".join(b)} if len(a) == len(b) else {",".join(min(a, b, key=len))}
    why = "pairs disagree on its position" if apart else "several splits fit" if len(fits) > 1 else \
        "equal split" if len(names) == 2 else ""
    return "PASS", ("unresolved" if why else next(iter(names))), names, n_u, why


def _brute_events(lst, haps, called, sw_of, blocks_of, lmin):
    """Greedy joins from the closest pair of switches outward (distance between intervals, then between
    midpoints): never two switches of one pair, every switch within one minimum block of every other, and
    the joined group fits a split. lst: (start, end, pair) in the order of merge_events."""
    n = len(lst)
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            (si, ei, pi), (sj, ej, pj) = lst[i], lst[j]
            gap = max(0, max(si, sj) - min(ei, ej))
            if pi != pj and gap < lmin:
                cand.append((gap, abs((si + ei) - (sj + ej)), i, j))
    group = {i: [i] for i in range(n)}
    gid = list(range(n))
    for _, _, i, j in sorted(cand):
        a, b = gid[i], gid[j]
        if a == b:
            continue
        mem = group[a] + group[b]
        prs = [lst[x][2] for x in mem]
        if len(set(prs)) < len(prs) or max(lst[x][0] for x in mem) - min(lst[x][1] for x in mem) >= lmin:
            continue
        u0, u1 = _brute_interval([lst[x][:2] for x in mem])
        if _brute_classify(haps, {frozenset(p) for p in prs}, called, sw_of, blocks_of, u0, u1, lmin)[0] != \
                "inconsistent_pairs":
            keep, drop = (a, b) if len(group[a]) >= len(group[b]) else (b, a)
            for x in group[drop]:
                gid[x] = keep
            group[keep] = mem
            del group[drop]
    return list(group.values())


def test_merge_equals_brute_force_on_random_cases():
    """Random cases of 4 and 5 haplotypes (all pairs, some pairs, or reference pairs only called), random
    blocks and switches scattered around a few places: merge_events gives the events, intervals, filters,
    lineages, candidates, uninformative counts and reasons for an unresolved lineage of a plain enumeration
    of every split."""
    rng = np.random.default_rng(2026)
    lmin, size = 1_000, 30_000
    n_cases = n_multi = n_near = n_apart = 0
    for _ in range(400):
        h = int(rng.integers(4, 6))
        haps = [f"L{i}" for i in range(h - 1)] + ["ref"]
        allp = [(a, b) for i, a in enumerate(haps) for b in haps[i + 1:]]
        if rng.random() < 0.3:
            cp = [p for p in allp if "ref" in p]
        else:
            cp = [p for p in allp if rng.random() < 0.85] or allp[:1]
        blocks_of = {}
        for p in cp:
            cuts = np.unique(rng.integers(500, size - 500, int(rng.integers(0, 5))))
            edges = np.r_[0, cuts, size]
            first = int(rng.integers(0, 2))
            blocks_of[p] = [(int(a), int(b), "ID"[(first + k) % 2])
                            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
        sw_of = {p: [] for p in cp}
        for c in rng.integers(2_000, size - 2_000, int(rng.integers(1, 4))):
            for p in cp:
                if rng.random() < 0.5:
                    s = int(c + rng.integers(-1_200, 1_200))
                    sw_of[p].append((s, s + int(rng.integers(1, 700))))
        if not any(sw_of.values()):
            continue
        sw_by = {p: sw([(s, e, "D>I" if rng.random() < 0.5 else "I>D") for s, e in sorted(sw_of[p])]) for p in cp}
        bl = {p: blocks(blocks_of[p]) for p in cp}
        ev, psw = merge_events(sw_by, haps, lmin, blocks_by_pair=bl, members=True)
        order = {p: k for k, p in enumerate(cp)}
        lst = sorted([(s, e, p) for p in cp for s, e in sw_of[p]], key=lambda r: (r[0], r[1], order[r[2]]))
        called = {frozenset(p): p for p in cp}
        want = _brute_events(lst, haps, called, sw_of, blocks_of, lmin)
        got = {}
        for x in psw.itertuples(index=False):
            got.setdefault(x.event_id, set()).add((int(x.start), int(x.end), x.pair))
        assert sorted(map(sorted, got.values())) == sorted(sorted((lst[i][0], lst[i][1], "|".join(lst[i][2]))
                                                                 for i in g) for g in want)
        evi = ev.set_index("event_id")
        for g in want:
            prs = [lst[i][2] for i in g]
            u0, u1 = _brute_interval([lst[i][:2] for i in g])
            apart = max(lst[i][0] for i in g) >= min(lst[i][1] for i in g)
            f, lin, names, n_u, why = _brute_classify(haps, {frozenset(p) for p in prs}, called, sw_of, blocks_of,
                                                     u0, u1, lmin, apart)
            eid = psw[(psw["start"] == lst[g[0]][0]) & (psw["pair"] == "|".join(prs[0]))]["event_id"].iloc[0]
            r = evi.loc[eid]
            cand = set(filter(None, str(r.lineage_candidates).split(";")))
            assert (int(r.start), int(r.end), r["filter"], r.lineage) == (u0, u1, f, lin)
            assert int(r.n_pairs_uninformative) == n_u and (f != "PASS" or cand == names)
            assert r.unresolved_reason == why
            n_multi += len(g) > 1
            n_apart += apart and f == "PASS" and len(names) == 1
            others = [p for p in cp if p not in prs]
            n_near += any(max(0, max(s, u0) - min(e, u1)) < lmin for p in others for s, e in sw_of[p])
        n_cases += 1
    assert n_cases > 350 and n_multi > 200 and n_near > 100       # joins and nearby switches are exercised
    assert n_apart > 100                                          # and lineages withheld only for being apart


def test_clade_event_counts_once():
    """Four lines and the reference, all ten pairs called. A crossover on the branch leading to A and B is
    shown by exactly the six pairs that separate {A, B} from {C, D, ref}: one event, lineage A,B."""
    hap = ["A", "B", "C", "D", "ref"]
    show = {("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("A", "ref"), ("B", "ref")}
    sw_by = {}
    for i, a in enumerate(hap):
        for b in hap[i + 1:]:
            rows = []
            if (a, b) in show:
                k = len(sw_by)
                rows.append((500_000 + 50 * k, 500_600 + 50 * k, "D>I"))
            if "C" in (a, b):
                rows.append((900_000, 900_300, "I>D"))          # private to C: C against everyone
            sw_by[(a, b)] = sw(rows)
    ev = merge_events(sw_by, hap, LMIN)
    assert len(ev) == 2
    clade, c = ev.iloc[0], ev.iloc[1]
    assert clade.lineage == "A,B" and clade.track == "A,B" and clade.n_pairs == 6 and clade["filter"] == "PASS"
    assert clade.pairs == "A|C,A|D,A|ref,B|C,B|D,B|ref" and clade.unit == "A|C"
    assert c.start == 900_000
    assert c.lineage == "C" and c.n_pairs == 4 and c["filter"] == "PASS"


def test_reference_pairs_only_unresolved():
    """Only line-against-reference pairs called (line pairs never compared, so uninformative). An event
    shown by some lines fits several splits (the lines not switching may go either way): unresolved, all
    PASS. Shown by every line against the reference, only the reference's own branch fits."""
    hap = ["A", "B", "C", "ref"]
    ar = sw([(100_000, 100_300, "D>I"), (200_000, 200_300, "D>I"), (300_000, 300_300, "D>I")])
    br = sw([(200_050, 200_400, "D>I"), (300_050, 300_400, "D>I")])
    cr = sw([(300_100, 300_500, "I>D")])
    ev = merge_events({("A", "ref"): ar, ("B", "ref"): br, ("C", "ref"): cr}, hap, LMIN)
    assert len(ev) == 3
    assert ev["lineage"].tolist() == ["unresolved", "unresolved", "ref"]
    assert (ev["filter"] == "PASS").all()
    assert ev["n_pairs"].tolist() == [1, 2, 3]
    # a split of two equal sides cannot be oriented: both sides are candidates
    assert ev["lineage_candidates"].tolist() == ["A;ref;A,B;A,C;B,ref;C,ref", "ref;A,B;C,ref", "ref"]
    assert ev["unresolved_reason"].tolist() == ["several splits fit", "several splits fit", ""]


def test_single_line_cannot_be_oriented():
    """One line against the reference: every switch is the split {A} | {ref}, which no third haplotype can
    orient: lineage unresolved, both sides candidates."""
    ev = merge_events({("A", "ref"): sw([(10_000, 10_500, "D>I"), (90_000, 90_100, "I>D")])}, ["A", "ref"], LMIN)
    assert ev["lineage"].tolist() == ["unresolved", "unresolved"] and (ev["filter"] == "PASS").all()
    assert ev["lineage_candidates"].tolist() == ["A;ref", "A;ref"]
    assert ev["unresolved_reason"].tolist() == ["equal split", "equal split"]


def test_unobserved_pair_is_not_held_against_the_event():
    """X|ref shows a switch where Y has no sequence (no block of X|Y or Y|ref covers it): the two pairs that
    could not see the place do not make the event inconsistent. Where both saw the place as identical on
    both sides and showed nothing, the event is inconsistent."""
    hap = ["X", "Y", "ref"]
    xr = sw([(100_000, 100_300, "D>I"), (500_000, 500_300, "D>I")])
    blocks_y = blocks([(0, 90_000, "I"), (120_000, 1_000_000, "I")])
    blocks_x = blocks([(0, 100_200, "D"), (100_200, 500_200, "I"), (500_200, 1_000_000, "D")])
    sw_by = {("X", "ref"): xr, ("Y", "ref"): empty(), ("X", "Y"): empty()}
    bl = {("X", "ref"): blocks_x, ("Y", "ref"): blocks_y, ("X", "Y"): blocks_y}
    ev = merge_events(sw_by, hap, LMIN, blocks_by_pair=bl)
    e = by_start(ev)
    assert e[100_000].filter == "PASS" and e[100_000].lineage == "unresolved"     # Y blind there
    assert e[100_000].n_pairs_uninformative == 2
    assert e[500_000].filter == "inconsistent_pairs"                              # Y saw it, no switch
    ev_all = merge_events(sw_by, hap, LMIN)                                       # no blocks: states unknown
    assert (ev_all["filter"] == "PASS").all() and (ev_all["lineage"] == "unresolved").all()


def test_within_sample_pair():
    """The two haplotypes of one diploid sample (pair S|S): a switch seen there alone is PASS with no
    lineage; one also seen by S|ref is one event."""
    hap = ["S", "ref"]
    ev = merge_events({("S", "ref"): sw([(400_000, 400_200, "D>I")]),
                       ("S", "S"): sw([(100_000, 100_900, "I>D"), (400_100, 400_700, "I>D")])}, hap, LMIN)
    assert len(ev) == 2
    a, b = at(ev, 100_500), at(ev, 400_150)
    assert a.unit == "S|S" and a["filter"] == "PASS" and a.lineage == "unresolved" and a.lineage_candidates == ""
    assert b.n_pairs == 2 and b.unit == "S|ref" and b.lineage == "unresolved" and b.lineage_candidates == "S;ref"
    assert (a.unresolved_reason, b.unresolved_reason) == ("within-sample pair", "equal split")
    # with a third haplotype the split of S|ref and S|T is one and unequal, but S|S shows the event too
    ev = merge_events({("S", "ref"): sw([(400_000, 400_200, "D>I")]), ("T", "ref"): empty(),
                       ("S", "T"): sw([(400_050, 400_250, "D>I")]), ("S", "S"): sw([(400_100, 400_700, "I>D")])},
                      ["S", "T", "ref"], LMIN, blocks_by_pair={("T", "ref"): blocks([(0, 1_000_000, "I")])})
    r = ev.iloc[0]
    assert len(ev) == 1 and r.lineage == "unresolved" and r.lineage_candidates == "S"
    assert r.unresolved_reason == "within-sample pair"


def test_support_and_lod_of_the_narrowest_switch():
    """support = SNVs in the block on each side of the narrowest switch, lod = its weaker side."""
    s = sw([(10_000, 10_400, "D>I", 40_100, 60_100)])     # rates (n + 0.5) / T: 200 SNVs left, 12 right
    ev = merge_events({("A", "ref"): s}, ["A", "ref"], LMIN)
    r = ev.iloc[0]
    assert (r.left_state, r.right_state) == ("D", "I")
    assert (r.support_left, r.support_right) == (200, 12)
    assert r.lod == 7.5


def test_no_switches_gives_empty_table():
    ev = merge_events({("A", "ref"): empty()}, ["A", "ref"], LMIN)
    assert len(ev) == 0 and list(ev.columns) == EVENT_COLUMNS
    assert ev["start"].dtype == np.int64


def test_core_intervals_follow_the_events():
    """Switch tables may carry the core of each interval (core_start, core_end: the most likely part).
    Events are made from the intervals; an event's core is the intersection of its members' cores, or their
    hull when they share no position, inside the event's interval. Without core columns the core is the
    interval itself."""
    hap = ["X", "Y", "ref"]
    xr = sw([(100_000, 104_000, "D>I")]).assign(core_start=[101_500], core_end=[102_200])
    yr = sw([(102_000, 106_000, "D>I")]).assign(core_start=[102_100], core_end=[102_600])
    xy = sw([(500_000, 503_000, "I>D")]).assign(core_start=[501_000], core_end=[501_400])
    ev, psw = merge_events({("X", "ref"): xr, ("Y", "ref"): yr, ("X", "Y"): xy}, hap, LMIN, members=True)
    assert "core_start" in EVENT_COLUMNS and "core_start" in PAIR_SWITCH_COLUMNS
    a, b = at(ev, 102_150), at(ev, 501_200)
    assert (a.start, a.end, a.core_start, a.core_end) == (102_000, 104_000, 102_100, 102_200)
    assert (b.start, b.end, b.core_start, b.core_end) == (500_000, 503_000, 501_000, 501_400)
    assert psw["core_start"].tolist() == [101_500, 102_100, 501_000]
    # cores that share no position: their hull, clipped to the event interval
    yr2 = sw([(102_000, 106_000, "D>I")]).assign(core_start=[103_000], core_end=[105_000])
    c = merge_events({("X", "ref"): xr, ("Y", "ref"): yr2}, hap, LMIN).iloc[0]
    assert (c.start, c.end, c.core_start, c.core_end) == (102_000, 104_000, 102_000, 104_000)
    plain = merge_events({("X", "ref"): sw([(100_000, 100_300, "D>I")])}, hap, LMIN).iloc[0]
    assert (plain.core_start, plain.core_end) == (100_000, 100_300)


def test_switches_of_intermediate_rate_stand_apart():
    """A flagged switch makes no event that counts and changes none: near a clear switch of another pair it joins that
    event as a witness, elsewhere it makes an event with its own filter; and a flagged identical block is no evidence
    that its pair is identical there."""
    hap = ["L1", "L2", "ref"]
    low = dict(prob=0.2, filter=K.INTERMEDIATE)
    clear = {("L1", "ref"): sw([(100_000, 100_300, "D>I")]), ("L1", "L2"): sw([(100_100, 100_400, "I>D")])}
    faint = sw([(100_050, 100_200, "D>I"), (400_000, 400_300, "D>I"), (600_000, 600_300, "I>D")]).assign(**low)
    ev0 = merge_events({**clear, ("L2", "ref"): empty()}, hap, LMIN)
    ev, psw = merge_events({**clear, ("L2", "ref"): faint}, hap, LMIN, members=True)
    assert ev["filter"].tolist() == ["PASS", K.INTERMEDIATE, K.INTERMEDIATE]
    pd.testing.assert_frame_equal(ev.iloc[:1], ev0)
    assert ev["lineage"].tolist()[1:] == ["unresolved"] * 2
    assert (ev["unresolved_reason"][1:] == "intermediate rate").all()
    w = psw[psw["pair"] == "L2|ref"]
    assert w["event_id"].tolist() == ["xo1", "xo2", "xo3"] and (w["filter"] == K.INTERMEDIATE).all()
    # two flagged switches of different pairs at one place are one event
    both = merge_events({("L1", "ref"): faint.iloc[1:2], ("L2", "ref"): faint.iloc[1:2]}, hap, LMIN)
    assert len(both) == 1 and both["pairs"][0] == "L1|ref,L2|ref" and both["filter"][0] == K.INTERMEDIATE
    # a pair identical on both sides puts L2 beside L1, one whose identical block is flagged says nothing
    sws = {("L1", "ref"): clear[("L1", "ref")], ("L1", "L2"): empty()}
    for p, want in (("PASS", "ref"), (K.INTERMEDIATE, "unresolved")):
        bl = {("L1", "L2"): blocks([(0, 500_000, "I")]).assign(filter=p)}
        assert merge_events(sws, hap, LMIN, blocks_by_pair=bl)["lineage"].tolist() == [want]
