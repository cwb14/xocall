"""Recombination clock: identical tracts of each pair, their ages by mutation and recombination (the
excess of a tract over the minimum block is exponential), and the breakpoints-per-SNV ratio with tracts
cut by unit ends taken in as censored observations."""
import math

import numpy as np
import pandas as pd

from xocall.genomes import clock
from xocall.genomes.pairs import Unit
from xocall.intervals import iv_cum

LMIN = 20_000
R = MU = 1e-8
NO_EVENTS = pd.DataFrame({"pairs": [], "filter": []})


def blocks(rows, chrom="chr1", unit="0"):
    """Blocks table from (start, end, state, n_snv, callable[, extent]) tuples; extent defaults to callable."""
    out = []
    for r in rows:
        s, e, st, n, c = r[:5]
        out.append(dict(chrom=chrom, unit=unit, start=s, end=e, state=st, n_snv=n, callable=c, rate=(n + 0.5) / c,
                        lod=10.0, extent=r[5] if len(r) > 5 else c))
    return pd.DataFrame(out)


def test_age_rec_formula():
    """The excess of a tract over the minimum block is exponential with rate 2 r t."""
    b = blocks([(0, 100_000, "D", 800, 100_000), (100_000, 200_000, "I", 10, 100_000),
                (200_000, 300_000, "D", 800, 100_000), (300_000, 350_000, "I", 4, 50_000)])
    t = clock.tracts({("A", "ref"): b}, mu=None, rec_rate=1e-8, lmin=LMIN)
    assert list(t.columns) == clock.TRACT_COLUMNS
    assert len(t) == 2 and t["pair"].tolist() == ["A|ref", "A|ref"]
    inner, end = t.iloc[0], t.iloc[1]
    assert inner.interior and not end.interior                 # the last tract runs to the end of its unit
    assert (inner.switch_ends, end.switch_ends) == (2, 1)
    assert inner.length == 100_000 and inner.extent == 100_000
    assert math.isclose(inner.age_rec_gen, 625.0)              # 1 / (2 x 1e-8 x (100,000 - 20,000))
    # 95% interval: (extent - lmin) x 2 r t ~ Exp(1)
    assert math.isclose(inner.age_rec_lo, -math.log(0.975) / 1.6e-3)
    assert math.isclose(inner.age_rec_hi, -math.log(0.025) / 1.6e-3)
    assert np.isnan(end.age_rec_gen) and np.isnan(end.age_rec_lo)     # censored: no age
    assert np.isnan(inner.age_mut_gen)                          # no mutation rate given


def test_age_mut():
    b = blocks([(0, 50_000, "D", 400, 50_000), (50_000, 160_000, "I", 10, 100_000, 105_000),
                (160_000, 200_000, "D", 300, 40_000)])
    t = clock.tracts({("A", "ref"): b}, mu=1e-8, rec_rate=None, lmin=LMIN)
    r = t.iloc[0]
    assert r.n_snv == 10 and r.callable == 100_000 and r.length == 110_000 and r.extent == 105_000
    assert math.isclose(r.age_mut, 5e-5)                        # 10 / (2 x 100,000) substitutions per bp
    assert math.isclose(r.age_mut_gen, 5_000.0)
    assert np.isnan(r.age_rec_gen)


def test_tracts_per_unit_and_pair():
    """A tract is interior only inside one unit; tracts of every pair are listed."""
    b1 = pd.concat([blocks([(0, 60_000, "I", 3, 60_000), (60_000, 90_000, "D", 200, 30_000)], unit="1"),
                    blocks([(100_000, 130_000, "D", 200, 30_000), (130_000, 200_000, "I", 2, 70_000),
                            (200_000, 240_000, "D", 200, 40_000)], unit="2")])
    b2 = blocks([(0, 500_000, "D", 4000, 500_000)])
    t = clock.tracts({("A", "ref"): b1, ("A", "B"): b2}, mu=None, rec_rate=None, lmin=LMIN)
    assert t["interior"].tolist() == [False, True] and t["start"].tolist() == [0, 130_000]
    assert set(t["pair"]) == {"A|ref"}


def test_breakpoints_per_snv():
    """Each tract counts switch_ends / 2 breakpoints over SNV density x (extent - lmin x (2 - switch_ends / 2)):
    three interior tracts (SNVs 10, 20 and 5 x 2 over 80 kb each: 8 + 16 + 8) and one cut at the unit end
    (99 SNVs in 400 kb over 370 kb): 3.5 breakpoints. Breakpoints of a pair = the PASS events it shows."""
    b = blocks([(0, 50_000, "D", 300, 50_000), (50_000, 150_000, "I", 10, 100_000),
                (150_000, 200_000, "D", 300, 50_000), (200_000, 300_000, "I", 20, 100_000),
                (300_000, 350_000, "D", 300, 50_000), (350_000, 450_000, "I", 5, 50_000, 100_000),
                (450_000, 500_000, "D", 300, 50_000), (500_000, 900_000, "I", 99, 400_000)])
    t = clock.tracts({("A", "ref"): b}, mu=None, rec_rate=None, lmin=LMIN)
    ev = pd.DataFrame({"pairs": ["A|ref", "A|ref", "A|ref,B|ref", "B|ref", "A|ref"],
                       "filter": ["PASS", "PASS", "PASS", "PASS", "inconsistent_pairs"]})
    s = clock.summary(t, ev, LMIN)
    assert list(s.columns) == clock.SUMMARY_COLUMNS
    row = s[s["pair"] == "A|ref"].iloc[0]
    assert row.tracts == 4 and row.interior_tracts == 3 and row.cut_tracts == 1 and row.breakpoints == 3
    assert math.isclose(row.clock_breakpoints, 3.5)
    snvs = 8 + 16 + 8 + 99 * 370 / 400
    assert math.isclose(row.clock_snvs, snvs) and math.isclose(t["clock_snvs"].sum(), snvs)
    assert math.isclose(row.breakpoints_per_snv, 3.5 / snvs)
    assert row.breakpoints_per_snv_lo < row.breakpoints_per_snv < row.breakpoints_per_snv_hi
    assert row.median_tract_extent == 100_000
    allrow = s[s["pair"] == "all"].iloc[0]
    assert allrow.breakpoints == 4 and math.isclose(allrow.breakpoints_per_snv, 3.5 / snvs)


def interior_tracts(t, n, rng):
    """One unit of n interior tracts of age t (extent lmin + Exp(2 r t), callable = extent, Poisson SNVs at
    2 mu t per bp) between divergent blocks."""
    ext = (LMIN + rng.exponential(1 / (2 * R * t), n)).astype(np.int64)
    snv = rng.poisson(2 * MU * t * ext)
    d = 30_000
    starts = np.r_[0, np.cumsum(ext + d)][:-1] + d
    rows = [(0, d, "D", 300, d)]
    for s, e, k in zip(starts, ext, snv):
        rows += [(int(s), int(s + e), "I", int(k), int(e)), (int(s + e), int(s + e + d), "D", 300, d)]
    return blocks(rows)


def test_ages_and_ratio_on_tracts_of_one_age():
    """Tracts of one age t: extent = lmin + Exp(2 r t). The 95% age interval covers t in 95% of tracts and
    breakpoints per SNV is r / mu within 5% at every age (20,000 tracts per age: a standard error of the
    ratio near 1%). Ages from the whole extent, without taking off the minimum block, would cover t in only
    81% of tracts and put the ratio at 0.33 at 5,000 generations."""
    rng = np.random.default_rng(1)
    for t in (100, 500, 2_000, 5_000):
        tr = clock.tracts({("A", "ref"): interior_tracts(t, 20_000, rng)}, MU, R, LMIN)
        cover = ((tr["age_rec_lo"] <= t) & (t <= tr["age_rec_hi"])).mean()
        assert 0.94 < cover < 0.96, (t, cover)
        assert abs(tr["age_rec_gen"].median() / (t / math.log(2)) - 1) < 0.05      # median of 1 / Exp = t / ln 2
        row = clock.summary(tr, NO_EVENTS, LMIN).iloc[0]
        assert abs(row.breakpoints_per_snv * MU / R - 1) < 0.05, (t, row.breakpoints_per_snv)


def test_breakpoints_per_snv_interval_coverage():
    """The delta-method interval of breakpoints per SNV covers r / mu in about 95% of samples of 300
    tracts of mixed ages."""
    rng = np.random.default_rng(2)
    hit = 0
    for _ in range(200):
        b = pd.concat([interior_tracts(t, 100, rng).assign(unit=str(t)) for t in (100, 1_000, 5_000)])
        row = clock.summary(clock.tracts({("A", "ref"): b}, None, None, LMIN), NO_EVENTS, LMIN).iloc[0]
        hit += row.breakpoints_per_snv_lo <= R / MU <= row.breakpoints_per_snv_hi
    assert 0.91 <= hit / 200 <= 0.99, hit


def cut_units(n_units, U, ages, rng):
    """Units of U bp cut from a stationary alternation of identical stretches (lmin + Exp(2 r t), t drawn
    from ages) and divergent ones (lmin + Exp, mean 100 kb), with Poisson SNVs; an end piece shorter than
    lmin takes its neighbor's state, as the caller's block filter does. Returns (blocks, units)."""
    rows, units = [], []
    for k in range(n_units):
        segs, pos, state = [], 0.0, int(rng.integers(0, 2))
        while pos < 6 * U:
            t = rng.choice(ages)
            L = LMIN + rng.exponential(1 / (2 * R * t) if state == 0 else 100_000)
            segs.append((pos, pos + L, state, 2 * MU * t if state == 0 else 8e-3))
            pos, state = pos + L, state ^ 1
        off = rng.uniform(U, 4 * U)
        cut = []
        for s, e, st, rate in segs:
            a, b = int(max(s, off) - off), int(min(e, off + U) - off)
            if b > a:
                cut.append([a, b, st, np.sort(rng.integers(a, b, rng.poisson(rate * (b - a))))])
        if len(cut) > 1 and cut[0][1] - cut[0][0] < LMIN:
            cut[1][0], cut[1][3] = 0, np.r_[cut[0][3], cut[1][3]]
            cut = cut[1:]
        if len(cut) > 1 and cut[-1][1] - cut[-1][0] < LMIN:
            cut[-2][1], cut[-2][3] = cut[-1][1], np.r_[cut[-2][3], cut[-1][3]]
            cut = cut[:-1]
        for a, b, st, p in cut:
            rows.append(dict(chrom="c", unit=str(k), start=a, end=b, state="ID"[st], n_snv=p.size, callable=b - a,
                             rate=0.0, lod=10.0, extent=b - a))
        snv = np.concatenate([c[3] for c in cut]).astype(np.int64)
        s, e = np.array([0]), np.array([U])
        units.append(Unit("c", str(k), s, e, iv_cum(s, e), U, snv))
    return pd.DataFrame(rows), units


def test_unit_ends_do_not_bias_the_clock():
    """Units of 500 kb against identical tracts of mean 70-520 kb: tracts that reach a unit end are censored
    observations, so breakpoints per SNV stays at r / mu, while interior tracts alone (the long ones rarely
    fit inside a unit) are biased high; the SNV density of a cut tract leaves out the minimum block at its
    cut end, where a short divergent piece flipped to identical would sit."""
    rng = np.random.default_rng(5)
    b, units = cut_units(6_000, 500_000, np.array([100, 300, 1_000]), rng)
    tr = clock.tracts({("A", "ref"): b}, None, None, LMIN, units={("A", "ref"): units})
    assert (tr["switch_ends"] < 2).mean() > 0.4
    row = clock.summary(tr, NO_EVENTS, LMIN).iloc[0]
    assert abs(row.breakpoints_per_snv * MU / R - 1) < 0.05, row.breakpoints_per_snv
    inner = tr[tr["interior"]]
    only = len(inner) / (inner["n_snv"] * (inner["extent"] - LMIN) / inner["callable"]).sum()
    assert only * MU / R > 1.3
    whole = clock.summary(clock.tracts({("A", "ref"): b}, None, None, LMIN), NO_EVENTS, LMIN).iloc[0]
    assert whole.breakpoints_per_snv * MU / R < 0.7                # densities of cut tracts over the whole block


def test_pooled_row_counts_a_shared_tract_once():
    """A and B identical by descent: A|ref and B|ref show the same tract, ending in the same two events.
    The 'all' row counts it once; cut tracts are counted per pair."""
    rows = [(0, 50_000, "D", 300, 50_000), (50_000, 150_000, "I", 10, 100_000), (150_000, 200_000, "D", 300, 50_000),
            (200_000, 300_000, "I", 5, 100_000)]
    sw = pd.DataFrame({"chrom": "chr1", "pair": ["A|ref", "A|ref", "A|ref", "B|ref", "B|ref", "B|ref"], "unit": "0",
                       "start": [49_900, 149_900, 199_900] * 2, "end": [50_100, 150_100, 200_100] * 2,
                       "event_id": ["xo1", "xo2", "xo3"] * 2})
    t = clock.tracts({("A", "ref"): blocks(rows), ("B", "ref"): blocks(rows)}, None, None, LMIN, switches=sw)
    assert t["left_event"].tolist() == ["xo1", "xo3"] * 2
    assert t["right_event"].fillna("").tolist() == ["xo2", ""] * 2              # the last tract: a unit end
    s = clock.summary(t, NO_EVENTS, LMIN).set_index("pair")
    assert s.loc["A|ref", "tracts"] == 2 and s.loc["all", "tracts"] == 3
    # one interior tract (10 SNVs per 100 kb over 80 kb) and two cut ones (5 per 100 kb over 70 kb each)
    assert math.isclose(s.loc["all", "breakpoints_per_snv"], (1 + 0.5 + 0.5) / (8 + 3.5 + 3.5))


def test_core_leaves_out_the_junctions():
    """SNV density and the mutation clock come from where a tract's state is established: divergent SNVs
    inside a junction's support interval, counted in the block, stay out of the tract's core."""
    edge = np.arange(100_000, 100_600, 100)                       # 6 divergent SNVs inside the left interval
    snv = np.r_[np.arange(0, 100_000, 125), edge, [150_000, 250_000], np.arange(300_000, 400_000, 125)]
    s, e = np.array([0]), np.array([400_000])
    unit = Unit("chr1", "0", s, e, iv_cum(s, e), 400_000, snv.astype(np.int64))
    b = blocks([(0, 100_000, "D", 800, 100_000), (100_000, 300_000, "I", 8, 200_000),
                (300_000, 400_000, "D", 800, 100_000)])
    sw = pd.DataFrame({"chrom": "chr1", "pair": "A|ref", "unit": "0", "start": [99_800, 299_700],
                       "end": [100_600, 300_300], "event_id": ["xo1", "xo2"]})
    t = clock.tracts({("A", "ref"): b}, MU, None, LMIN, switches=sw, units={("A", "ref"): [unit]})
    r = t.iloc[0]
    assert (r.n_snv, r.callable) == (8, 200_000)
    assert (r.core_snv, r.core_callable) == (2, 299_700 - 100_599)
    assert math.isclose(r.age_mut, 2 / (2 * 199_101)) and math.isclose(r.clock_snvs, 2 / 199_101 * 180_000)
    bare = clock.tracts({("A", "ref"): b}, MU, None, LMIN).iloc[0]               # no switches, no units
    assert (bare.core_snv, bare.core_callable) == (8, 200_000)


def test_exponential_check():
    """Interior tract excess over the minimum block drawn from one exponential (one age) gives a
    coefficient of variation near 1; a mixture of two ages gives more."""
    rng = np.random.default_rng(3)

    def run(lengths):
        rows, pos = [], 0
        for L in lengths:
            rows += [(pos, pos + 10_000, "D", 50, 10_000), (pos + 10_000, pos + 10_000 + int(L), "I", 1, int(L))]
            pos += 10_000 + int(L)
        rows.append((pos, pos + 10_000, "D", 50, 10_000))
        t = clock.tracts({("A", "ref"): blocks(rows)}, None, None, LMIN)
        return clock.summary(t, NO_EVENTS, LMIN).set_index("pair").loc["A|ref"]

    one = run(LMIN + rng.exponential(100_000, 2000))
    mix = run(LMIN + np.r_[rng.exponential(20_000, 1000), rng.exponential(300_000, 1000)])
    assert 0.9 < one.exp_cv < 1.1 and one.exp_ks_p > 0.01
    assert mix.exp_cv > 1.3 and mix.exp_ks_p < 1e-6


def test_no_tracts():
    t = clock.tracts({}, None, None, LMIN)
    assert len(t) == 0 and list(t.columns) == clock.TRACT_COLUMNS
    s = clock.summary(t, NO_EVENTS, LMIN)
    assert s["pair"].tolist() == ["all"] and s.iloc[0].tracts == 0
