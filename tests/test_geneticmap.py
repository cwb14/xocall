import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xocall import model
from xocall.biology import geneticmap, landscape
from xocall.simulate.family import simulate_family

SIZE = 2_000_000
CHROMS = {"c1": SIZE, "c2": SIZE}
COLUMNS = ["chrom", "start", "end", "track", "crossovers", "meioses", "observed_bp", "cM", "covered", "basis"]
KINDS = {"cross": ("ab",), "parent1": ("p1",), "parent2": ("p2",)}


def _meta(cross, n_units, mpu=1.0, design="family", extra=None, chroms=None):
    unit = "crossovers/Mb" if design == "genomes" else "cM/Mb"
    return model.RunMeta(design=design, cross=cross, n_units=n_units, meioses_per_unit=mpu, rate_unit=unit,
                         chrom_sizes=dict(chroms or CHROMS), extra=extra or {})


def _row(c, s, e, unit, track, i, filt="PASS", design="family"):
    return (c, s, e, (s + e) // 2, e - s, design, unit, track, "a", "b", 5, 5, 10.0, filt, f"{unit}_{track}_{i}")


def _observe(truth, design="family"):
    """What a caller sees of the simulated crossovers: each one becomes the interval between its flanking
    informative markers (0-based half-open, both markers included), crossovers outside the outer markers are
    unseen and an even number in one marker gap shows as none. Returns (crossovers, observed span per chrom and
    track)."""
    markers = truth.attrs["markers"]
    rows, spans = [], {}
    for (c, track), g in truth.groupby(["chrom", "track"]):
        m = markers.loc[(markers["chrom"] == c) & markers["kind"].isin(KINDS[track]), "pos"].to_numpy(np.int64)
        spans[(c, track)] = (int(m[0]), int(m[-1]) + 1)
        for unit, h in g.groupby("unit"):
            gap = np.searchsorted(m, h["pos"].to_numpy(np.int64), side="left")
            gap = gap[(gap > 0) & (gap < m.size)]
            k, n = np.unique(gap, return_counts=True)
            for j in k[n % 2 == 1]:
                rows.append(_row(c, int(m[j - 1]), int(m[j]) + 1, unit, track, len(rows), design=design))
    return pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS), spans


def _exposure(spans, weight, tracks=None):
    ex = model.Exposure(CHROMS)
    for (c, t), (s, e) in spans.items():
        if tracks is None or t in tracks:
            ex.add(c, [s], [e], weight)
    return ex


def _length(gmap, track):
    m = gmap[gmap["track"] == track]
    total = 0.0
    for _, d in m.groupby("chrom"):
        assert (np.diff(d["cM"].to_numpy()) >= -1e-12).all()          # monotone along the chromosome
        assert d["start"].iloc[0] == 0 and d["end"].iloc[-1] == SIZE
        total += d["cM"].iloc[-1]
    return total


def _poisson_cM(gmap, track, n, morgans=1.0):
    """95% Poisson interval of the true map length over the observed bases (between the outer markers), as cM
    over n meioses."""
    mu = n * morgans * float(gmap.loc[gmap["track"] == track, "observed_bp"].sum()) / SIZE
    return 100 * stats.poisson.ppf(0.025, mu) / n, 100 * stats.poisson.ppf(0.975, mu) / n


def _increments_are_counts(gmap):
    """Per window: cM added = 100 x crossovers / observing meioses (0 where none observe)."""
    for _, d in gmap.groupby(["chrom", "track"]):
        inc = np.diff(np.r_[0.0, d["cM"].to_numpy()])
        want = np.where(d["covered"], 100 * d["crossovers"] / d["meioses"].where(d["covered"], 1), 0.0)
        assert inc == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("nu", [1.0, 10.0])
@pytest.mark.parametrize("n", [50, 100])
def test_map_length_within_poisson_interval_of_truth(nu, n):
    # backcross from xocall.simulate.family, two 100-cM chromosomes, seed 11 for every case
    _, truth = simulate_family("bc", n, CHROMS, marker_density=1e-4, depth=None, error=0.0, seed=11,
                               interference_nu=nu)
    xo, spans = _observe(truth)
    gmap = geneticmap.build(xo, _exposure(spans, n), _meta("bc", n))
    assert list(gmap.columns) == COLUMNS and set(gmap["basis"]) == {"meioses"}
    _increments_are_counts(gmap)                                        # direct count, no mapping function
    length = _length(gmap, "cross")
    lo, hi = _poisson_cM(gmap, "cross", n)
    assert lo <= length <= hi, (length, lo, hi)


def test_f2_map_is_per_meiosis():
    n = 100
    _, truth = simulate_family("f2", n, CHROMS, marker_density=1e-4, depth=None, error=0.0, seed=12)
    markers = truth.attrs["markers"]
    rows, spans = [], {}
    for c, g in truth.groupby("chrom"):                                 # both meioses of an F2 plant: one track
        m = markers.loc[markers["chrom"] == c, "pos"].to_numpy(np.int64)
        spans[(c, "cross")] = (int(m[0]), int(m[-1]) + 1)
        gap = np.searchsorted(m, g["pos"].to_numpy(np.int64), side="left")
        for j, (k, unit) in enumerate(zip(gap, g["unit"])):
            if 0 < k < m.size:
                rows.append(_row(c, int(m[k - 1]), int(m[k]) + 1, unit, "cross", j))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    gmap = geneticmap.build(xo, _exposure(spans, 2 * n), _meta("f2", n, mpu=2.0))   # two meioses per plant
    lo, hi = _poisson_cM(gmap, "cross", 2 * n)
    assert lo <= _length(gmap, "cross") <= hi
    assert _length(gmap, "cross") < 0.6 * 100 * len(xo) / n             # not per plant (that would be ~200 cM)


def test_ril_map_is_breakpoints_per_meiosis_equivalent():
    # lines selfed to F13 (nearly inbred): about two breakpoints per Morgan per line, so dividing by
    # meioses_per_unit = 2 gives back the meiotic map
    n = 300
    _, truth = simulate_family("ril", n, CHROMS, marker_density=1e-4, depth=None, error=0.0, seed=13,
                               ril_selfings=12)
    markers = truth.attrs["markers"]
    rows, spans = [], {}
    for c, g in truth.groupby("chrom"):
        m = markers.loc[markers["chrom"] == c, "pos"].to_numpy(np.int64)
        spans[(c, "cross")] = (int(m[0]), int(m[-1]) + 1)
        k = np.searchsorted(m, g["pos"].to_numpy(np.int64), side="left")
        for j, (kk, unit) in enumerate(zip(k, g["unit"])):
            rows.append(_row(c, int(m[kk - 1]), int(m[kk]) + 1, unit, "cross", j))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    gmap = geneticmap.build(xo, _exposure(spans, 2 * n), _meta("ril", n, mpu=2.0))
    lo, hi = _poisson_cM(gmap, "cross", 2 * n)
    assert lo <= _length(gmap, "cross") <= hi
    assert 100 * len(xo) / n > 1.6 * _length(gmap, "cross")             # read per line it would be ~2x too long


def test_f1_parents_get_their_own_map_and_own_exposure():
    n = 100
    _, truth = simulate_family("f1", n, CHROMS, marker_density=1e-4, depth=None, error=0.0, seed=14,
                               morgans=1.0)
    xo, spans = _observe(truth)
    summed = _exposure(spans, n)                                        # both parents' tracks in one exposure
    gmap = geneticmap.build(xo, summed, _meta("f1", n))
    assert set(gmap["track"]) == {"parent1", "parent2"}
    for t in ("parent1", "parent2"):
        lo, hi = _poisson_cM(gmap, t, n)
        assert lo <= _length(gmap, t) <= hi
    # parent 2 observed only from 1 Mb on c1: with its own exposure the first half is a gap, not zero cM
    p2 = model.Exposure(CHROMS)
    for c, (s, e) in ((c, se) for (c, t), se in spans.items() if t == "parent2"):
        p2.add(c, [max(s, 1_000_000) if c == "c1" else s], [e], n)
    own = {"parent1": _exposure(spans, n, tracks={"parent1"}), "parent2": p2}
    xo2 = xo[~((xo["track"] == "parent2") & (xo["chrom"] == "c1") & (xo["end"] <= 1_000_000))]
    g2 = geneticmap.build(xo2, summed, _meta("f1", n), window=100_000, track_exposure=own)
    d = g2[(g2["track"] == "parent2") & (g2["chrom"] == "c1")]
    assert not d.loc[d["end"] <= 1_000_000, "covered"].any()
    assert d.loc[d["end"] <= 1_000_000, "cM"].max() == 0
    cov = d[d["covered"]]
    assert cov["meioses"].to_numpy() == pytest.approx(n)                # its own n meioses, not half the sum
    assert d["cM"].iloc[-1] == pytest.approx(100 * cov["crossovers"].sum() / n)
    lo, hi = _poisson_cM(g2, "parent1", n)
    assert lo <= _length(g2, "parent1") <= hi
    _increments_are_counts(g2)


def test_no_crossover_vanishes():
    # crossovers inside a stretch with no exposure, spanning windows or flagged: the map's per-window counts
    # still add up to the PASS crossovers of each chromosome and track
    rng = np.random.default_rng(15)
    rows = []
    for i, p in enumerate(rng.integers(0, SIZE - 50_000, size=200)):
        w = int(rng.integers(100, 40_000))
        rows.append(_row("c1", int(p), int(p) + w, f"u{i % 40}", "cross", i, "PASS" if i % 10 else "low_lod"))
    rows.append(_row("c2", 500_000, 600_000, "u1", "cross", 999))      # entirely inside the gap of c2
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure(CHROMS)
    ex.add("c1", [0], [SIZE], 40)
    ex.add("c2", [0, 1_000_000], [400_000, SIZE], 40)                  # c2: no observation in [400 kb, 1 Mb)
    gmap = geneticmap.build(xo, ex, _meta("bc", 40), window=100_000)
    got = gmap.groupby("chrom")["crossovers"].sum()
    want = xo[xo["filter"] == "PASS"].groupby("chrom").size()
    assert got.to_dict() == pytest.approx(want.to_dict())
    gap = gmap[(gmap["chrom"] == "c2") & (gmap["start"] >= 400_000) & (gmap["end"] <= 1_000_000)]
    assert not gap["covered"].any() and gap["crossovers"].sum() == pytest.approx(1.0)


def test_map_matches_the_landscape():
    rng = np.random.default_rng(16)
    rows = [_row("c1", int(p), int(p) + 500, f"u{i % 80}", "cross", i)
            for i, p in enumerate(rng.integers(0, SIZE - 500, size=160))]
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [0, 700_000], [500_000, SIZE], 80)
    meta = _meta("bc", 80, chroms={"c1": SIZE})
    gmap = geneticmap.build(xo, ex, meta, window=200_000)
    land = landscape.compute(xo, ex, meta, window=200_000)
    rate = land["rate"].fillna(0) * gmap["observed_bp"].to_numpy() / 1e6          # per observed Mb
    assert gmap["cM"].iloc[-1] == pytest.approx(rate.sum())


def test_unnamed_parents_give_one_sex_averaged_map():
    rng = np.random.default_rng(10)
    n = 300
    rows = [_row("c1", int(p), int(p) + 500, f"u{i % n}", t, i)
            for t in ("A", "B") for i, p in enumerate(rng.integers(0, SIZE - 500, size=rng.poisson(n)))]
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [0], [SIZE], 2 * n)
    gmap = geneticmap.build(xo, ex, _meta("f1", n, chroms={"c1": SIZE}))
    assert set(gmap["track"]) == {"sex-averaged"}
    assert gmap["cM"].iloc[-1] == pytest.approx(100 * len(xo) / (2 * n))


def test_pool_map_is_molecule_based_and_background_corrected():
    rng = np.random.default_rng(12)
    rows = [_row("c1", int(p), int(p) + 40, f"r{i}", "pool", i, design="pool")
            for i, p in enumerate(rng.integers(0, SIZE - 40, size=200))]
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [0], [SIZE], 50)
    for bg in (0.0, 0.5):
        meta = _meta(None, 10_000, design="pool", extra={"control_fp_per_Mb": bg} if bg else {},
                     chroms={"c1": SIZE})
        gmap = geneticmap.build(xo, ex, meta, window=500_000)
        assert set(gmap["basis"]) == {"molecules"} and set(gmap["track"]) == {"pool"}
        land = landscape.compute(xo, ex, meta, window=500_000, background=bg)
        total = (land["rate"] * (land["end"] - land["start"]) / 1e6).sum()
        assert gmap["cM"].iloc[-1] == pytest.approx(total)
        assert gmap["cM"].iloc[-1] == pytest.approx(100 * max(200 - bg * 50 * SIZE / 1e6, 0) / 50)


def test_genomes_has_no_per_generation_map():
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [0], [SIZE], 1)
    with pytest.raises(ValueError):
        geneticmap.build(pd.DataFrame(columns=model.CROSSOVER_COLUMNS), ex,
                         _meta(None, 3, mpu=None, design="genomes", chroms={"c1": SIZE}))


def test_historical_map_ends_at_one():
    rng = np.random.default_rng(13)
    rows = [_row("c1", int(p) - 250, int(p) + 250, f"e{i}", "unresolved", i, design="genomes")
            for i, p in enumerate(rng.integers(250, SIZE - 250, size=300))]
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [0], [SIZE], 1)
    land = landscape.compute(xo, ex, _meta(None, 3, mpu=None, design="genomes", chroms={"c1": SIZE}),
                             window=100_000)
    hm = geneticmap.historical(land)
    assert list(hm.columns) == ["chrom", "pos", "events", "share"]
    assert hm["share"].iloc[0] == 0 and hm["share"].iloc[-1] == pytest.approx(1.0)
    assert hm["events"].iloc[-1] == pytest.approx(300)
    assert (np.diff(hm["share"]) >= 0).all()


def test_nothing_added_outside_the_outer_markers():
    # markers from 98 kb (inside the first 100-kb window) to 1,902 kb, 100 meioses, 1 crossover per Mb per
    # meiosis spread evenly between the markers: the map is the distance between the outer markers, the
    # unobserved 98 kb at each end add nothing
    n, first, last = 100, 98_000, 1_902_000
    rng = np.random.default_rng(17)
    pos = np.sort(rng.integers(first, last - 500, size=int(round(n * (last - first) / 1e6))))
    xo = pd.DataFrame([_row("c1", int(p), int(p) + 500, f"u{i % n}", "cross", i) for i, p in enumerate(pos)],
                      columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure({"c1": SIZE})
    ex.add("c1", [first], [last], n)
    gmap = geneticmap.build(xo, ex, _meta("bc", n, chroms={"c1": SIZE}), window=100_000)
    assert gmap["observed_bp"].sum() == last - first
    assert gmap["observed_bp"].iloc[0] == 2_000 and gmap["observed_bp"].iloc[-1] == 2_000
    assert gmap["cM"].iloc[-1] == pytest.approx(100 * len(xo) / n)        # exactly the crossovers per meiosis
    assert gmap["cM"].iloc[-1] == pytest.approx(100 * (last - first) / 1e6, rel=0.01)   # true 180.4 cM
    edge = gmap.iloc[0]
    assert edge["cM"] == pytest.approx(100 * edge["crossovers"] / n)       # 2 kb observed, not stretched to 100 kb


def _draft(n_scaf, n=20, size=400_000, seed=0, extra=None):
    rng = np.random.default_rng(seed)
    sizes = {f"s{i}": size for i in range(n_scaf)}
    ex = model.Exposure(sizes)
    rows = []
    for c in sizes:
        ex.add(c, [0 if c != "s1" else 100_000], [size], n)
        for i in range(int(rng.integers(0, 6))):
            s = int(rng.integers(0, size - 2_000))
            rows.append(_row(c, s, s + int(rng.integers(100, 2_000)), f"u{int(rng.integers(n))}", "cross", i))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    return xo, ex, _meta("bc", n, chroms=sizes, extra=extra), sizes


def test_map_of_a_draft_is_the_maps_of_its_scaffolds():
    xo, ex, meta, sizes = _draft(9, seed=2)
    whole = geneticmap.build(xo, ex, meta, window=50_000)
    parts = []
    for c, size in sizes.items():
        one = model.Exposure({c: size})
        for s, e, w in zip(*ex.segments(c)):
            if w > 0:
                one.add(c, [s], [e], w)
        parts.append(geneticmap.build(xo[xo["chrom"] == c], one, _meta("bc", 20, chroms={c: size}), window=50_000))
    pd.testing.assert_frame_equal(whole, pd.concat(parts, ignore_index=True))
    assert whole["chrom"].nunique() == len(sizes) and (whole["crossovers"].sum() == len(xo))


@pytest.mark.parametrize("finalized", [False, True])
def test_exposure_profile_is_what_the_exposure_gives(finalized):
    ex = model.Exposure({"c1": 1_000_000, "c2": 500_000})
    ex.add("c1", [100_000, 400_000], [600_000, 900_000], 3.0)
    ex.add("c1", [550_000], [700_000], 2.0)
    ex.add("c2", [0], [500_000], 1.0)
    ex.finalize()
    for c, size in ex.chrom_sizes.items():
        for window in (70_000, 250_000, 2_000_000):
            e = landscape.edges(size, window)
            expo, kx, ky = geneticmap.exposure_profile(ex, c, e, finalized=finalized)
            assert np.array_equal(expo, ex.in_windows(c, e))
            want = geneticmap.observed_knots(ex, c, size)
            assert np.array_equal(kx, want[0]) and np.array_equal(ky, want[1])


def test_cost_of_a_map_does_not_grow_with_scaffolds(monkeypatch):
    # the exposure is read once, not once per scaffold
    def finalizes(n_scaf):
        xo, ex, meta, _ = _draft(n_scaf, seed=1)
        calls = []
        orig = model.Exposure.finalize
        with monkeypatch.context() as mp:
            mp.setattr(model.Exposure, "finalize", lambda self: (calls.append(1), orig(self))[1])
            geneticmap.build(xo, ex, meta, window=50_000)
        return len(calls)

    assert finalizes(10) == finalizes(80) <= 2
