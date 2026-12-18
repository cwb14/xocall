"""Planted crossovers: chimeras of two random callable places of one pair, called with that pair's fit;
recall, and the coverage of planted junctions by the caller's support intervals."""
import numpy as np
import pandas as pd
import pytest

from xocall.genomes import _constants as K
from xocall.genomes import caller as C
from xocall.genomes import segment as G
from xocall.genomes import pipeline, power
from xocall.genomes.pairs import Unit, call_pair
from xocall.intervals import iv_cum
from xocall.simulate.genomes import mosaic_pair


def mosaic_track(path, n_chroms=3, length=3_000_000, seed=1):
    """One unit per chromosome, identical and divergent stretches of 100-400 kb at rates 2e-4 and 8e-3."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_chroms):
        c = f"c{k + 1}"
        sw = np.cumsum(rng.integers(100_000, 400_000, 30))
        sw = sw[sw < length - 100_000].tolist()
        pos, L = mosaic_pair(length, sw, 2e-4, 8e-3, seed=seed + k)
        out.update({f"{c}|bs": np.array([0]), f"{c}|be": np.array([L]), f"{c}|bchain": np.array([k]),
                    f"{c}|snv_pos": pos, f"{c}|snv_chain": np.full(pos.size, k),
                    f"{c}|snv_alt": rng.integers(0, 4, pos.size).astype(np.int8),
                    f"{c}|het_pos": np.zeros(0, dtype=np.int64)})
    np.savez(path, **out)
    return str(path), [f"c{k + 1}" for k in range(n_chroms)]


def test_recall_high_on_clean_mosaic(tmp_path):
    x, chroms = mosaic_track(tmp_path / "x.npz")
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    assert res.called
    pw = power.planted(res.units, res.params, 20_000, 200, seed=7)
    assert list(pw.columns) == power.COLUMNS
    assert pw["chrom"].tolist() == chroms and (pw["n_planted"] == 200).all()
    det = pw["n_detectable"].sum()
    assert 0.3 * 600 < det < 0.7 * 600                      # about half the plantings join two states
    recall = (pw["recall"] * pw["n_detectable"]).sum() / det
    false = (pw["false_hit"] * (pw["n_planted"] - pw["n_detectable"])).sum() / (600 - det)
    assert recall >= 0.9
    assert false <= 0.02
    assert (pw["median_width"] > 0).all() and (pw["median_width"] < 3_000).all()
    # the caller's 1.5-LOD support interval: the caller measured 0.93-0.98 of junctions inside on clean mosaics
    found = pw["recall"] * pw["n_detectable"]
    cover = (pw["interval_coverage"] * found).sum() / found.sum()
    assert cover >= 0.9
    # junctions anywhere: some leave a stretch shorter than the minimum block, so recall_any is lower
    det_any = pw["n_detectable_any"].sum()
    recall_any = (pw["recall_any"] * pw["n_detectable_any"]).sum() / det_any
    assert 0.3 * 600 < det_any < 0.7 * 600
    assert 0.6 < recall_any < recall
    for r in ("recall", "recall_any", "interval_coverage"):
        assert (pw[f"{r}_lo"] <= pw[r]).all() and (pw[r] <= pw[f"{r}_hi"]).all()


def test_binomial_interval():
    """Exact (Clopper-Pearson) 95% interval of a recall: 9 of 10 gives 0.555-0.997; none or all found
    reach 0 or 1; no plantings, no interval."""
    lo, hi = power.binomial_interval(9, 10)
    assert round(lo, 3) == 0.555 and round(hi, 3) == 0.997
    assert power.binomial_interval(0, 20)[0] == 0.0 and power.binomial_interval(20, 20)[1] == 1.0
    assert all(np.isnan(power.binomial_interval(0, 0)))


def test_reproducible_and_grouping_free(tmp_path):
    """Same seed, same table; a chromosome gives the same rows alone or with the others."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000, seed=2)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    assert res.called
    a = power.planted(res.units, res.params, 20_000, 50, seed=3)
    b = power.planted(res.units, res.params, 20_000, 50, seed=3)
    one = power.planted([u for u in res.units if u.chrom == "c2"], res.params, 20_000, 50, seed=3)
    assert a.equals(b)
    assert one.iloc[0].to_dict() == a.iloc[1].to_dict()


def test_uncalled_pair_has_no_power(tmp_path):
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=1, length=1_500_000)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    pw = power.planted(res.units, dict(res.params, emission=None), 20_000, 10, seed=1)
    assert len(pw) == 0 and list(pw.columns) == power.COLUMNS


def test_a_switch_already_there_finds_nothing(tmp_path):
    """A planting that joins a unit to itself at one place changes nothing, so none of the chimera's
    switches is new: a junction 5 kb from one of the pair's own switches is not found."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=1)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    assert res.called
    units = [u for u in res.units if u.T > 0]
    model = C.segment_model(res.params["emission"], res.params["lod"])
    v, test = res.params["v"], res.params["ancestry"]
    called = [power._called(C.blocks(G.stretches(u.u, u.T, model), (u.u, u.T, u.starts, u.cum), 20_000, v), u.u, 20_000)
              for u in units]
    k = next(i for i, c in enumerate(called) if len(c[3]))
    edge = int(called[k][3][0][0])
    for ua in (edge - 5_000, edge + 5_000):
        differ, dist, w, info = power._junction(units, called, k, ua, k, ua, model, 20_000, v, test, power.drops())
        assert not differ and w is None and dist == np.inf and np.isnan(info["need"]) and "starts" not in info


def test_a_switch_within_the_minimum_block_is_the_planted_one():
    """Divergent sequence joined to a place whose first 14 kb are divergent too, a stretch too short for a block of its
    own there: the chimera switches 14 kb (0.7 minimum blocks) from the junction, and that stands for it."""
    rng, L = np.random.default_rng(4), 1_000_000
    d, i = (np.sort(rng.choice(L, int(r * L), replace=False)) for r in (5e-3, 5e-5))
    b = np.union1d(i[(i < 500_000) | (i >= 514_000)], 500_000 + d[d < 14_000])
    s, e = np.array([0]), np.array([L])
    units = [Unit("c1", k, s, e, iv_cum(s, e), L, u) for k, u in (("a", d), ("b", b))]
    model = C.segment_model(C.emission_model(np.log([5e-5, 5e-3]), np.array([0.01, 0.01]), 5e-4), 3.0)
    test = dict(share=0.99, mean=np.log(5e-5), var=0.1, length=5e5, length_older=5e5, v=5e-4, blocks=50)
    called = [power._called(C.blocks(G.stretches(x.u, L, model), (x.u, L, s, x.cum), 20_000, 5e-4), x.u, 20_000)
              for x in units]
    assert [len(c[0]) for c in called] == [1, 1]
    differ, dist, _, _ = power._junction(units, called, 0, 600_000, 1, 500_000, model, 20_000, 5e-4, test)
    assert differ and 13_000 < dist < 14_500


def gapped_track(path, length=3_000_000, seed=6):
    """One chromosome, one unit with two gaps in its callable sequence, identical and divergent stretches of
    100-400 kb at rates 2e-4 and 8e-3 (SNVs only where callable)."""
    rng = np.random.default_rng(seed)
    sw = np.cumsum(rng.integers(100_000, 400_000, 30))
    pos, L = mosaic_pair(length, sw[sw < length - 100_000].tolist(), 2e-4, 8e-3, seed=seed)
    bs, be = np.array([0, 1_000_000, 2_000_000]), np.array([900_000, 1_950_000, L])
    pos = pos[np.searchsorted(be, pos, side="right") < bs.size]
    pos = pos[pos >= bs[np.searchsorted(be, pos, side="right")]]
    np.savez(path, **{"c1|bs": bs, "c1|be": be, "c1|bchain": np.zeros(3, dtype=np.int64), "c1|snv_pos": pos,
                      "c1|snv_chain": np.zeros(pos.size, dtype=np.int64),
                      "c1|snv_alt": rng.integers(0, 4, pos.size).astype(np.int8),
                      "c1|het_pos": np.zeros(0, dtype=np.int64)})
    return str(path), ["c1"]


def test_switch_intervals_at_a_drop_are_the_callers(tmp_path):
    """The switch intervals of a called pair recomputed at another LOD drop, from its blocks and markers
    alone, are those the caller gives at that drop (gaps in the callable sequence included); the called
    intervals are kept as the core."""
    for x, chroms in (mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000, seed=2),
                      gapped_track(tmp_path / "g.npz")):
        a = call_pair("X|ref", x, None, chroms, lmin=20_000)
        b = call_pair("X|ref", x, None, chroms, lmin=20_000, support_lod=4.5)
        assert a.called and len(a.switches) > 5
        sw = power.switch_intervals(a.units, a.blocks, a.switches, 20_000, 4.5)
        assert sw[["start", "end", "width"]].equals(b.switches[["start", "end", "width"]])
        assert sw["core_start"].equals(a.switches["start"]) and sw["core_end"].equals(a.switches["end"])
        same = power.switch_intervals(a.units, a.blocks, a.switches, 20_000, K.SUPPORT_LOD)
        assert same[["start", "end"]].equals(a.switches[["start", "end"]])
        # one drop per side: the identical-side edge at the first, the divergent-side edge at the second
        two = power.switch_intervals(a.units, a.blocks, a.switches, 20_000, 4.5, K.SUPPORT_LOD)
        di = (a.switches["ori"] == "D>I").to_numpy()
        assert set(a.switches["ori"]) == {"D>I", "I>D"}
        assert (two["start"] == np.where(di, a.switches["start"], b.switches["start"])).all()
        assert (two["end"] == np.where(di, b.switches["end"], a.switches["end"])).all()
        assert (two["width"] == two["end"] - two["start"]).all() and two["core_start"].equals(a.switches["start"])


def test_drop_needed_by_each_found_junction(tmp_path):
    """Every planting is recorded; each found junction with its switch's interval at every LOD drop of the
    grid (nested, the core first) and the smallest drop at which it holds the junction: the core drop exactly
    for those inside the called interval, a wider one or none (inf) for the others. Plantings alternate
    between two halves, one to choose the drop and one to measure it."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000, seed=4)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    pw, jt = power.planted(res.units, res.params, 20_000, 80, seed=5, junctions=True)
    assert pw.equals(power.planted(res.units, res.params, 20_000, 80, seed=5))
    assert list(jt.columns) == power.JUNCTION_COLUMNS and len(jt) == 160
    grid = power.drops()
    assert grid[0] == K.SUPPORT_LOD and grid[-1] == K.SUPPORT_LOD_MAX and np.all(np.diff(grid) > 0)
    f = jt[jt["found"]]
    assert f["need"].isin(list(grid) + [np.inf]).all() and jt.loc[~jt["found"], "need"].isna().all()
    assert (f["need"] == np.maximum(f["need_identical"], f["need_divergent"])).all()
    assert jt.loc[~jt["found"], ["need_identical", "need_divergent"]].isna().all().all()
    assert set(jt["half"]) == {0, 1} and (jt["half"] == jt["k"] % 2).all()
    # chimera coordinates: the reference left of pos, the right part's reference shifted by pos - source
    assert (jt["source"] >= 0).all() and (jt["source"] != jt["pos"]).any()
    off = np.maximum(0, np.maximum(f["core_start"] - f["pos"], f["pos"] - f["core_end"] + 1))
    assert (off < 20_000).all()
    assert (jt["detectable"] == jt["identical_side"].isin(["left", "right"])).all()
    assert not (jt["found"] > jt["detectable"]).any()
    for i in range(len(grid)):
        a, b = power.at_drop(f, grid[i])
        assert ((a <= f["core_start"]) & (f["core_end"] <= b)).all()
        held = (a <= f["pos"]) & (f["pos"] < b)
        assert (held == (f["need"] <= grid[i])).all()
        right = (f["identical_side"] == "right").to_numpy()
        assert ((f["need_identical"] <= grid[i]) == np.where(right, f["pos"] < b, a <= f["pos"])).all()
        assert ((f["need_divergent"] <= grid[i]) == np.where(right, a <= f["pos"], f["pos"] < b)).all()
    a, b = power.at_drop(f, K.SUPPORT_LOD)
    assert (a == f["core_start"]).all() and (b == f["core_end"]).all()
    for c, g in f.groupby("chrom"):
        row = pw.set_index("chrom").loc[c]
        found = round(row.recall * row.n_detectable)
        assert len(g) == found > 10 and jt[jt["chrom"] == c]["detectable"].sum() == row.n_detectable
        assert (g["need"] == K.SUPPORT_LOD).sum() == round(row.interval_coverage * found)
    path = tmp_path / "j.tsv"
    jt.to_csv(path, sep="\t", index=False, na_rep="NA")
    back = power.read_junctions(str(path))
    assert back.equals(jt)


def needs(groups, half, chrom="c1"):
    """A junction table: for each (count, drop needed on the identical side, on the divergent side) so many
    found junctions, and as many plantings not found."""
    vi = [x for n, i, _ in groups for x in [i] * n]
    vd = [x for n, _, d in groups for x in [d] * n]
    n = len(vi)
    return pd.DataFrame({"chrom": chrom, "k": np.arange(2 * n) * 2 + half, "half": half,
                         "need": list(np.maximum(vi, vd)) + [np.nan] * n, "need_identical": vi + [np.nan] * n,
                         "need_divergent": vd + [np.nan] * n, "found": [True] * n + [False] * n})


INF = np.inf
# identical side: 9% missed at the core, 4% at drop 2, 1% from 3; divergent side: 1% missed at the core
LOPSIDED = [(534, 1.5, 1.5), (30, 2.0, 1.5), (18, 3.0, 1.5), (6, INF, 1.5), (6, 1.5, 2.0), (6, 1.5, INF)]


def test_calibration_chooses_the_smallest_drop_for_each_side():
    """Each edge of the interval gets its own drop: the smallest of the grid at which at most 2.5% of one
    half of the run's junctions lie beyond it (equal tails, 95% together); the other half measures the
    coverage at those drops, at the core, and the shares missed on each side. Pairs alike share them; a run
    with too few junctions is not calibrated and uses drop 3 on both sides."""
    a = pd.concat([needs(LOPSIDED, 0), needs(LOPSIDED, 1)])
    b = pd.concat([needs(LOPSIDED, 0), needs([(540, 1.5, 1.5), (30, 2.0, 1.5), (12, 3.0, 1.5), (6, INF, 1.5),
                                              (12, 1.5, 2.0)], 1)])
    cal, run = power.calibrate({"A|ref": a, "B|ref": b})
    assert (run["drop_identical"], run["drop_divergent"], run["calibration"]) == (3.0, K.SUPPORT_LOD, "run")
    assert (run["n_choose"], run["n_measure"]) == (1200, 1200)
    assert run["pairs_differ_p"] > K.CALIBRATION_DIFFER_P and run["reached"]
    held = (534 + 30 + 18) + (540 + 30 + 12)
    assert run["coverage"] == held / 1200 and run["coverage_core"] == (534 + 540) / 1200
    assert run["miss_identical"] == (6 + 6) / 1200 and run["miss_divergent"] == (12 + 12) / 1200
    assert run["coverage_lo"] < run["coverage"] < run["coverage_hi"]
    x = cal["A|ref"]
    assert (x["drop_identical"], x["drop_divergent"], x["calibration"], x["n_measure"]) == (3.0, 1.5, "run", 600)
    assert x["coverage"] == 582 / 600 and x["miss_identical"] == 6 / 600 and x["miss_divergent"] == 12 / 600
    small = {p: pd.concat([needs([(90, 1.5, 1.5), (6, 2.0, 1.5), (4, INF, 1.5)], h) for h in (0, 1)])
             for p in ("A|ref", "A|B")}
    cal, run = power.calibrate(small)
    assert (run["drop_identical"], run["drop_divergent"], run["calibration"], run["n_choose"]) == \
        (K.SUPPORT_LOD_FALLBACK, K.SUPPORT_LOD_FALLBACK, "not calibrated", 0)
    assert cal["A|B"]["coverage"] == 192 / 200 and cal["A|B"]["coverage_core"] == 180 / 200
    assert power.calibrate({})[1]["calibration"] == "not calibrated"
    # never within the grid on the identical side: the widest drop there, flagged; the other side still its own
    worse = pd.concat([needs([(560, 1.5, 1.5), (40, INF, 1.5)], h) for h in (0, 1)])
    cal, run = power.calibrate({"A|ref": worse})
    assert (run["drop_identical"], run["drop_divergent"]) == (K.SUPPORT_LOD_MAX, K.SUPPORT_LOD) and not run["reached"]
    assert cal["A|ref"]["drop_identical"] == K.SUPPORT_LOD_MAX


def test_misses_by_side_add_up():
    """Held-out misses are split by the side of the junction they lie on: beyond the interval's edge on the
    identical side, or on the divergent side; together they are the share not held."""
    t = needs(LOPSIDED, 1)
    m = power._measured(t[t["found"]], 2.0, K.SUPPORT_LOD)
    assert m["miss_identical"] == 24 / 600 and m["miss_divergent"] == 12 / 600
    assert abs(m["miss_identical"] + m["miss_divergent"] - (1 - m["coverage"])) < 1e-12
    empty = power._measured(t[t["found"]].iloc[:0], 2.0, 2.0)
    assert empty["n_measure"] == 0 and np.isnan(empty["miss_identical"]) and np.isnan(empty["coverage"])


def test_pairs_that_differ_get_their_own_drop():
    """Where the pairs differ on an edge (chi-square on the half that chooses), a pair with
    CALIBRATION_MIN_JUNCTIONS in each half takes its own drop on that edge only if it differs from the other
    pairs there; a pair with fewer takes the larger of the run's drop and its own; with fewer than
    CALIBRATION_MIN_OWN a 2.5% tail cannot be estimated and it keeps the run's, labeled so. Each pair's
    coverage is measured on its half 1, and the run's is that of the intervals as written, over all pairs."""
    both = (lambda g: pd.concat([needs(g, 0), needs(g, 1)]))  # noqa: E731
    tables = {"clean|ref": both([(990, 1.5, 1.5), (10, 2.0, 1.5)]),          # 1% beyond the core
              "mid|ref": both([(295, 1.5, 1.5), (5, 2.0, 1.5)]),             # 1.7% beyond the core
              "like|ref": both([(293, 1.5, 1.5), (7, 3.0, 1.5)]),            # beyond 2 as often as the run
              "noisy|ref": pd.concat([needs([(75, 1.5, 1.5), (23, 3.0, 1.5), (2, INF, 1.5)], 0),
                                      needs([(90, 1.5, 1.5), (10, 3.0, 1.5)], 1)]),
              "tiny|ref": both([(20, 1.5, 1.5), (10, 3.0, 1.5)])}
    cal, run = power.calibrate(tables)
    # run: 1,730 junctions in half 0, 42 beyond drop 2 on the identical side (2.4%), 0 on the divergent side
    assert (run["drop_identical"], run["drop_divergent"], run["calibration"]) == (2.0, K.SUPPORT_LOD, "run")
    assert run["pairs_differ_p_identical"] < 1e-6 and run["pairs_differ_p_divergent"] == 1.0
    assert run["pairs_differ_p"] == min(1.0, 2 * run["pairs_differ_p_identical"])
    side = (lambda x: (x["drop_identical"], x["drop_divergent"], x["calibration"]))  # noqa: E731
    assert side(cal["clean|ref"]) == (K.SUPPORT_LOD, K.SUPPORT_LOD, "pair")
    assert side(cal["mid|ref"]) == (K.SUPPORT_LOD, K.SUPPORT_LOD, "pair")
    assert side(cal["like|ref"]) == (2.0, K.SUPPORT_LOD, "run")                # does not differ: the run's
    assert side(cal["noisy|ref"]) == (3.0, K.SUPPORT_LOD, power.AT_LEAST_RUN)   # its own 3 is the larger
    assert side(cal["tiny|ref"]) == (2.0, K.SUPPORT_LOD, power.TOO_FEW)
    assert K.CALIBRATION_MIN_OWN == 40
    # each pair measured on its own half 1 (noisy: all 100 held at 3 there, 98 in half 0)
    assert cal["noisy|ref"]["coverage"] == 1.0 and cal["noisy|ref"]["n_measure"] == 100
    assert cal["tiny|ref"]["coverage"] == 20 / 30 and cal["like|ref"]["coverage"] == 293 / 300
    held = 990 + 295 + 293 + 100 + 20
    assert run["n_measure"] == 1730 and run["coverage"] == held / 1730
    assert run["miss_identical"] == (10 + 5 + 7 + 10) / 1730 and run["miss_divergent"] == 0
    assert (run["coverage_min"], run["coverage_max"]) == (20 / 30, 1.0)
    assert run["pairs_below"] == ["tiny|ref"] and not run["short_of_target"]
    # a pair alone, or pairs alike: the run's drops, labeled run
    cal, run = power.calibrate({"clean|ref": tables["clean|ref"], "mid|ref": tables["mid|ref"]})
    assert {side(x) for x in cal.values()} == {(K.SUPPORT_LOD, K.SUPPORT_LOD, "run")}
    assert run["pairs_differ_p"] > K.CALIBRATION_DIFFER_P


def test_pairs_differ_on_the_choosing_half_only():
    """Whether pairs differ is tested on half 0, the half that chooses the drops: half 1, which measures
    them, has no say."""
    alike0 = needs([(290, 1.5, 1.5), (10, 2.0, 1.5)], 0)
    a = pd.concat([alike0, needs([(290, 1.5, 1.5), (10, 2.0, 1.5)], 1)])
    b = pd.concat([alike0, needs([(200, 1.5, 1.5), (100, INF, 1.5)], 1)])       # differs only where it is measured
    cal, run = power.calibrate({"A|ref": a, "B|ref": b})
    assert run["pairs_differ_p"] == 1.0
    assert {x["calibration"] for x in cal.values()} == {"run"}
    assert cal["B|ref"]["coverage"] == 200 / 300
    assert run["short_of_target"] and run["pairs_below"] == ["B|ref"]


def test_shortfall_said_plainly():
    """Intervals that hold less than the target, or were not calibrated, are said so in one plain sentence
    (notes, so summary.md, and the log), in the header of the switches and crossovers ("short of the 95%
    target") and in the methods sentence; intervals that hold it are not flagged."""
    worse = pd.concat([needs([(560, 1.5, 1.5), (40, INF, 1.5)], h) for h in (0, 1)])
    cal, run = power.calibrate({"A|ref": worse})
    said = pipeline._shortfall(cal, run)
    assert said.startswith("Switch intervals hold 93.3%") and "short of the 95% target" in said
    assert "at the widest LOD drop allowed (7) on the identical side, so about 6.7% of the true positions lie " \
           "outside their intervals" in said
    assert "short of the 95% target" in pipeline._interval_header(cal, run)
    assert "short of the 95% target" in pipeline._methods(cal, run)
    good = pd.concat([needs([(590, 1.5, 1.5), (10, 2.0, 1.5)], h) for h in (0, 1)])
    cal, run = power.calibrate({"A|ref": good})
    assert pipeline._shortfall(cal, run) == "" and "short" not in pipeline._interval_header(cal, run)
    assert "held 98.3% (95% interval" in pipeline._methods(cal, run)
    small = pd.concat([needs([(90, 1.5, 1.5), (10, INF, 1.5)], h) for h in (0, 1)])
    cal, run = power.calibrate({"A|ref": small})
    assert pipeline._shortfall(cal, run).startswith("Switch intervals were not calibrated (fewer than 203")
    assert "short of the 95% target" in pipeline._shortfall(cal, run)
    # the whole holds the target, one pair does not: named
    alike0 = needs([(290, 1.5, 1.5), (10, 2.0, 1.5)], 0)
    a = pd.concat([alike0, needs([(300, 1.5, 1.5)], 1)] + [needs([(3000, 1.5, 1.5)], h) for h in (0, 1)])
    b = pd.concat([alike0, needs([(240, 1.5, 1.5), (60, INF, 1.5)], 1)])
    cal, run = power.calibrate({"A|ref": a, "B|ref": b})
    assert not run["short_of_target"] and run["pairs_below"] == ["B|ref"]
    said = pipeline._shortfall(cal, run)
    assert "but those of pair B|ref (80.0%) fall short of the 95% target" in said
    assert said.endswith("so about 20.0% of the true positions of B|ref lie outside its intervals; this matters only "
                         "if you use that pair's intervals one by one.")
    assert "below the target: pair B|ref (0.800)" in pipeline._interval_header(cal, run)


def test_rows_and_the_runs_recall_weighted_by_span():
    """A sequence planted at least POWER_ROW_MIN times gets a row of its own, the pair's others one row
    together; the run's row sums the counts and weights each sequence by its callable bases (times the share
    of its plantings that join two states): a capped sequence, planted below its share, counts by its span."""
    def c(chrom, n, det, found, inside=0, same=0, det_any=0, found_any=0):
        return dict(chrom=chrom, n=n, made=n, detectable=det, found=found, inside=inside, same=same,
                    detectable_any=det_any, found_any=found_any)

    counts = power._count_table([c("c1", 200, 100, 50, 40, 2, 90, 40), c("c2", 100, 50, 50, 45, 0, 40, 30),
                                 c("c3", 100, 50, 50, 50, 1, 50, 30)])
    jt = power._junction_table([(ch, k, k % 2, 1000 * k, 1000 * k, "left", True, True, 1.5, 1.5, 1.5, 0, w, "", "")
                                for k, (ch, w) in enumerate([("c1", 100), ("c1", 300), ("c2", 50)])])
    t = power.table(counts, jt, row_min=150)
    assert t["chrom"].tolist() == ["c1", power.OTHER] and t["scope"].tolist() == [power.SEQUENCE, power.OTHERS]
    other = t.iloc[1]
    assert (other["n_planted"], other["n_detectable"], other["recall"], other["n_planted_any"]) == (200, 100, 1.0, 200)
    assert other["false_hit"] == 1 / 100 and other["median_width"] == 50 and t.iloc[0]["median_width"] == 200
    # the run's row: each pair one group (its rounds were shared by callable length), weighing its callable
    # bases times detectable over planted, also where no planting could be made (made 0)
    span_a = {"c1": 1000, "c2": 100, "c3": 100}
    other = power._count_table([dict(c("c8", 200, 50, 20), made=200), dict(c("c9", 100, 0, 0), made=0)])
    row = power.run_row({"A|ref": (counts, jt, span_a), "B|ref": (other, jt.iloc[:0], {"c8": 600, "c9": 600})})
    assert (row["chrom"], row["scope"], row["n_planted"], row["n_detectable"]) == (power.ALL, power.RUN_SCOPE, 600, 250)
    assert row["n_planted_any"] == 700
    want = (1200 * 200 / 400 * 150 / 200 + 1200 * 50 / 300 * 20 / 50) / (1200 * 0.5 + 1200 * 50 / 300)   # 0.6625
    assert abs(row["recall"] - want) < 1e-12 and row["recall_lo"] < want < row["recall_hi"]
    # (pooled counts 0.68, detectable over made 0.633, span alone 0.575)
    assert row["median_width"] == 100 and row["interval_coverage"] == 135 / 170
    # a pair of one state shows no detectable planting and weighs nothing
    flat = power._count_table([c("c8", 200, 0, 0), c("c9", 100, 0, 0)])
    row = power.run_row({"A|ref": (counts, jt, span_a), "B|ref": (flat, jt.iloc[:0], {"c8": 600, "c9": 600})})
    assert row["recall"] == 150 / 200


def test_rounds_of_plantings_until_the_target_is_detectable():
    """A pair first plants twice the target (at most half of all plantings join two states), then enough to
    reach it with two standard deviations to spare, counting the uncertainty of the share seen, never past
    the ceiling; with none detectable, or a share too uncertain, the rest up to the ceiling; nothing more
    once the target or the ceiling is reached."""
    assert power.round_size(0, 0, 100, 10_000) == 200
    n = power.round_size(2000, 200, 1000, 100_000)
    f, sd = 0.1, np.sqrt(n * 0.1 * 0.9 * (1 + n / 2000))
    assert n * f - 2 * sd >= 800 > (n - 1) * f - 2 * np.sqrt((n - 1) * 0.09 * (1 + (n - 1) / 2000))
    assert power.round_size(9_900, 20, 100, 10_000) == 100
    assert power.round_size(200, 0, 100, 10_000) == 9_800 and power.round_size(200, 2, 100, 10_000) == 9_800
    assert power.round_size(500, 100, 100, 10_000) == 0 and power.round_size(10_000, 50, 100, 10_000) == 0
    assert power.round_size(0, 0) == 2 * K.POWER_DETECTABLE
    # the second round reaches the target in about 97.5% of runs: 2,000 pairs at a share of 0.1
    rng = np.random.default_rng(1)
    first = rng.binomial(2 * K.POWER_DETECTABLE, 0.1, 2000)
    more = [power.round_size(2 * K.POWER_DETECTABLE, int(d), K.POWER_DETECTABLE, 10**6) for d in first]
    short = [d + rng.binomial(m, 0.1) < K.POWER_DETECTABLE for d, m in zip(first, more)]
    assert 0.005 < np.mean(short) < 0.05


def test_a_chromosome_planted_fewer_times_gets_the_first_plantings(tmp_path):
    """Each chromosome draws from its own stream, so a smaller allotment is the start of a larger one, and
    a chromosome allotted none is not planted."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    many, jm = power.plant_counts(res.units, res.params, 20_000, {"c1": 30, "c2": 20}, seed=7)
    few, jf = power.plant_counts(res.units, res.params, 20_000, {"c1": 12}, seed=7)
    assert many["chrom"].tolist() == ["c1", "c2"] and few["chrom"].tolist() == ["c1"]
    assert many["n"].tolist() == [30, 20] and list(many.columns) == power.COUNT_COLUMNS
    assert jf.equals(jm[(jm["chrom"] == "c1") & (jm["k"] < 12)].reset_index(drop=True))
    # a later round goes on with the stream: plantings 12 to 29 are those after the first 12
    rest, jr = power.plant_counts(res.units, res.params, 20_000, {"c1": (12, 18)}, seed=7)
    assert jr.equals(jm[(jm["chrom"] == "c1") & (jm["k"] >= 12)].reset_index(drop=True))
    both = pd.concat([few, rest]).groupby("chrom").sum().reset_index()
    assert both.equals(many[many["chrom"] == "c1"].reset_index(drop=True).astype(both.dtypes))


def test_plantings_go_out_in_a_few_jobs_per_pair():
    """A pair's plantings ({sequence: (first, number)}) go out in at most k jobs of consecutive plantings,
    as equal as whole plantings allow, a sequence split between jobs where needed (each job goes on with
    the sequence's stream where the job before stopped), so its units are loaded once per job, not once per
    sequence, and the slowest job is not a long sequence's."""
    n = {f"s{i}": (7, v) for i, v in enumerate([400, 0, 3, 1, 2, 0, 390, 1, 1, 2])}
    parts = pipeline._chunks(n, 4)
    sizes = [sum(v for _, v in p.values()) for p in parts]
    assert len(parts) == 4 and max(sizes) - min(sizes) <= 1 and sum(sizes) == 800
    # every planting once, in order: each sequence's pieces follow one another
    flat = [(c, k0, v) for p in parts for c, (k0, v) in p.items()]
    assert [c for c in dict.fromkeys(c for c, _, _ in flat)] == [c for c, (_, v) in n.items() if v > 0]
    for c, (k0, v) in n.items():
        mine = [(a, b) for x, a, b in flat if x == c]
        if not v:
            assert mine == []
            continue
        assert sum(b for _, b in mine) == v and all(b > 0 for _, b in mine)
        assert [a for a, _ in mine] == list(k0 + np.cumsum([0] + [b for _, b in mine[:-1]]))
    assert pipeline._chunks({"a": (0, 5)}, 16) == [{"a": (0, 1)}, {"a": (1, 1)}, {"a": (2, 1)}, {"a": (3, 1)},
                                                   {"a": (4, 1)}]
    assert pipeline._chunks({"a": (3, 0)}, 4) == [] and pipeline._chunks({"a": (2, 5)}, 1) == [{"a": (2, 5)}]


def test_plantings_split_between_jobs_are_those_of_one_job(tmp_path):
    """The jobs of _chunks give, together, the counts and junction table of one job with every planting."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    whole = {"c1": (5, 30), "c2": (0, 20)}
    c1, j1 = power.plant_counts(res.units, res.params, 20_000, whole, seed=7)
    got = [power.plant_counts(res.units, res.params, 20_000, p, seed=7) for p in pipeline._chunks(whole, 3)]
    assert len(got) == 3
    jt = pd.concat([j for _, j in got], ignore_index=True)
    ct = pd.concat([c for c, _ in got]).groupby("chrom", sort=False).sum().reset_index()
    pd.testing.assert_frame_equal(jt, j1)
    pd.testing.assert_frame_equal(ct.astype(c1.dtypes), c1)


def test_plantings_anywhere_of_one_state_are_not_decoded(tmp_path, monkeypatch):
    """A planting anywhere that joins two places of one state can show no crossover and counts nowhere, so
    its chimera is not decoded: one decode per detectable_any, and the same counts as decoding them all."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    real, calls = power._junction, []

    def counted(*a, **kw):
        calls.append(len(a) > 10 and a[10] is not None or kw.get("grid") is not None)
        return real(*a, **kw)

    monkeypatch.setattr(power, "_junction", counted)
    ct, _ = power.plant_counts(res.units, res.params, 20_000, 60, 7)
    assert sum(not g for g in calls) == ct["detectable_any"].sum() < ct["n"].sum()
    every = power.plant_counts(res.units, res.params, 20_000, 60, 7, splice=False)[0]
    pd.testing.assert_frame_equal(ct, every)


def test_spliced_plantings_equal_the_whole(tmp_path):
    """plant_counts gives the same counts and junction table, to the last field, whether each chimera is
    decoded by splicing or whole."""
    x, chroms = mosaic_track(tmp_path / "x.npz", n_chroms=2, length=1_500_000)
    res = call_pair("X|ref", x, None, chroms, lmin=20_000)
    assert res.called
    a = power.plant_counts(res.units, res.params, 20_000, 60, 7, splice=True)
    b = power.plant_counts(res.units, res.params, 20_000, 60, 7, splice=False)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    assert a[1]["found"].sum() > 20


def test_own_drops_only_where_a_pair_differs():
    """On the edge where pairs differ, a large pair takes its own drop only if Fisher's test sets it apart
    from the others below 0.05 over the number of large pairs (mild: P 0.019 against 0.05 / 3, so the
    run's); a pair with 40-202 per half takes the larger of the run's drop and its own even when its own is
    smaller (small: 2, not its 1.5); and on the edge where pairs do not differ every pair takes the run's
    drop, even one whose own would differ (1.5 on the divergent side, not clean's 2 nor small's 2)."""
    both = (lambda g: pd.concat([needs(g, 0), needs(g, 1)]))  # noqa: E731
    tables = {"noisy|ref": both([(880, 1.5, 1.5), (20, 1.5, 2.0), (60, 2.0, 1.5), (40, 4.0, 1.5)]),
              "clean|ref": both([(970, 1.5, 1.5), (30, 1.5, 2.0)]),
              "mild|ref": both([(972, 1.5, 1.5), (20, 1.5, 2.0), (8, 3.0, 1.5)]),
              "small|ref": pd.concat([needs([(96, 1.5, 1.5), (4, 1.5, 2.0)], 0),
                                      needs([(93, 1.5, 1.5), (7, INF, 1.5)], 1)])}
    cal, run = power.calibrate(tables)
    assert (run["drop_identical"], run["drop_divergent"]) == (2.0, K.SUPPORT_LOD)
    assert run["pairs_differ_p_identical"] < 1e-6 and run["pairs_differ_p_divergent"] > K.CALIBRATION_DIFFER_P / 2
    side = (lambda x: (x["drop_identical"], x["drop_divergent"], x["calibration"]))  # noqa: E731
    assert side(cal["noisy|ref"]) == (4.0, K.SUPPORT_LOD, "pair")
    assert side(cal["clean|ref"]) == (K.SUPPORT_LOD, K.SUPPORT_LOD, "pair")
    assert 0.05 / 3 < power._differs_from_rest(power_found(tables), "mild|ref", "identical", 2.0) < 0.05
    assert side(cal["mild|ref"]) == (2.0, K.SUPPORT_LOD, "run")
    assert side(cal["small|ref"]) == (2.0, K.SUPPORT_LOD, power.AT_LEAST_RUN)
    # small holds 93 of 100 on its half 1: below 0.95, but its interval (0.86-0.97) is not, so it is not named
    assert cal["small|ref"]["coverage"] == 0.93 and cal["small|ref"]["coverage_hi"] > 0.95
    assert "small|ref" not in run["pairs_below"]


def power_found(tables):
    return {p: t[t["found"]] for p, t in tables.items()}


def test_short_of_the_target_by_the_interval_not_the_point():
    """Intervals that hold 94% of 300 held-out junctions (95% interval 0.906-0.963) at drops that reached
    their tails are not called short of the target; their pair is not named below it."""
    a = pd.concat([needs([(300, 1.5, 1.5)], 0), needs([(282, 1.5, 1.5), (18, INF, 1.5)], 1)])
    cal, run = power.calibrate({"A|ref": a})
    assert run["coverage"] == 0.94 and run["coverage_hi"] > 0.95 and run["reached"]
    assert not run["short_of_target"] and run["pairs_below"] == [] and pipeline._shortfall(cal, run) == ""


def test_the_limit_named_only_on_the_side_that_stopped_there():
    """A pair stopped at the widest drop on the identical side, whose divergent side reached its tail at
    exactly that drop, is said to fall short on the identical side only."""
    a = pd.concat([needs([(540, 1.5, 1.5), (40, INF, 1.5), (20, 1.5, K.SUPPORT_LOD_MAX)], h) for h in (0, 1)])
    cal, run = power.calibrate({"A|ref": a})
    assert (run["drop_identical"], run["drop_divergent"]) == (K.SUPPORT_LOD_MAX, K.SUPPORT_LOD_MAX)
    assert pipeline._limit_sides(cal) == ["identical"]
    assert "(7) on the identical side, so" in pipeline._shortfall(cal, run)


def test_methods_name_own_drops_only_when_some_pair_has_them():
    """The methods sentence says pairs got drops of their own only when some pair's drops differ from the
    run's: a pair kept at the run's drops for having too few junctions does not count."""
    both = (lambda g: pd.concat([needs(g, 0), needs(g, 1)]))  # noqa: E731
    tables = {"A|ref": both([(990, 1.5, 1.5), (10, 2.0, 1.5)]), "B|ref": both([(990, 1.5, 1.5), (10, 2.0, 1.5)]),
              "tiny|ref": both([(20, 1.5, 1.5), (10, 3.0, 1.5)])}
    cal, run = power.calibrate(tables)
    assert run["pairs_differ_p_identical"] < K.CALIBRATION_DIFFER_P / 2
    assert [cal[p]["calibration"] for p in tables] == ["run", "run", power.TOO_FEW]
    assert "drops of their own" not in pipeline._methods(cal, run)
    cal, run = power.calibrate({"noisy|ref": both([(900, 1.5, 1.5), (60, 2.0, 1.5), (40, 4.0, 1.5)]),
                                "clean|ref": both([(1000, 1.5, 1.5)])})
    assert "drops of their own" in pipeline._methods(cal, run)
