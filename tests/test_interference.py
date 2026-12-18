import numpy as np
import pandas as pd
import pytest

from xocall import model
from xocall.biology import _constants as K
from xocall.biology import interference, landscape
from xocall.simulate.family import _crossovers

SIZE = 3_000_000
SIZES = {"c1": SIZE, "c2": SIZE}


def _rows(c, gi, pos, track, prefix="u", design="family", half=200):
    rows = []
    for i, (g, p) in enumerate(zip(gi, pos)):
        s, e = max(0, int(p) - half), min(SIZE, int(p) + half)
        rows.append((c, s, e, (s + e) // 2, e - s, design, f"{prefix}{g}", track, "a", "b", 5, 5, 10.0, "PASS",
                     f"{c}_{track}_{i}"))
    return rows


def _bc(nu, n=400, morgans=1.5, seed=0, warp=None):
    """Backcross: n meioses on two chromosomes of `morgans` each from xocall.simulate.family (gamma chiasma
    model, each chiasma kept on the chromatid with probability 1/2). warp maps bp to bp to make the
    recombination rate uneven along the chromosome."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in SIZES:
        gi, pos = _crossovers(rng, n, SIZE, morgans, nu)
        rows += _rows(c, gi, warp(pos) if warp else pos, "cross")
    return pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)


def _f2(nu, n=300, morgans=1.2, seed=0):
    """F2: two meioses per plant, superimposed on one track."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in SIZES:
        for _ in range(2):
            gi, pos = _crossovers(rng, n, SIZE, morgans, nu)
            rows += _rows(c, gi, pos, "cross")
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    return xo.assign(xo_id=[f"x{i}" for i in range(len(xo))])


def _meta(cross, n_units, mpu=1.0, design="family"):
    return model.RunMeta(design=design, cross=cross, n_units=n_units, meioses_per_unit=mpu,
                         rate_unit="crossovers/Mb" if design == "genomes" else "cM/Mb", chrom_sizes=dict(SIZES))


def _fit_row(res, track=None):
    fit = res[res["kind"] == "fit"]
    if track is not None:
        fit = fit[fit["track"] == track]
    assert len(fit) == 1
    return fit.iloc[0]


@pytest.mark.parametrize("nu,seed", [(1.0, 1), (5.0, 2), (10.0, 3)])
def test_gamma_nu_recovered(nu, seed):
    # 400 backcross meioses, two 150-cM chromosomes
    r = _fit_row(interference.fit(_bc(nu, seed=seed), _meta("bc", 400), SIZES))
    assert r["method"] == "gamma" and r["n_chains"] == 800 and r["n_pairs"] >= K.MIN_INTERCO_PAIRS
    assert r["nu_lo"] <= nu <= r["nu_hi"]
    assert r["nu"] == pytest.approx(nu, rel=0.2)


def test_interval_coverage_over_seeds():
    # seeds 100-109 at each of nu 1, 5 and 10: a 95% interval covers the truth in at least 26 of 30 fits
    # (probability 0.98 for a calibrated interval) and in at least 8 of 10 at each shape
    cover = {}
    for nu in (1.0, 5.0, 10.0):
        hits = 0
        for seed in range(100, 110):
            r = _fit_row(interference.fit(_bc(nu, seed=seed), _meta("bc", 400), SIZES, null_draws=0))
            hits += r["nu_lo"] <= nu <= r["nu_hi"]
        cover[nu] = hits
    assert sum(cover.values()) >= 26 and min(cover.values()) >= 8, cover


def test_no_interference_and_strong_interference_told_apart():
    r1 = _fit_row(interference.fit(_bc(1.0, seed=4), _meta("bc", 400), SIZES))
    r10 = _fit_row(interference.fit(_bc(10.0, seed=5), _meta("bc", 400), SIZES))
    assert r1["nu_hi"] < r10["nu_lo"]


def test_uneven_rate_is_not_read_as_interference():
    # crossovers crowded toward the chromosome end (rate rising sixfold along it): on the run's own
    # genetic scale the shape is still the simulated one
    def warp(p):
        return (SIZE * np.sqrt(p / SIZE)).astype(np.int64)
    r = _fit_row(interference.fit(_bc(5.0, seed=6, warp=warp), _meta("bc", 400), SIZES))
    assert r["nu_lo"] <= 5.0 <= r["nu_hi"]


def test_coincidence_shows_interference():
    res = interference.fit(_bc(5.0, seed=7), _meta("bc", 400), SIZES)
    cc = res[res["kind"] == "coincidence"].sort_values("distance_cM")
    assert len(cc) > 3
    assert cc["coincidence"].iloc[0] < 0.3                     # double crossovers 5 cM apart are rare
    flat = interference.fit(_bc(1.0, seed=8), _meta("bc", 400), SIZES)
    cf = flat[flat["kind"] == "coincidence"].sort_values("distance_cM")
    near = cf[cf["distance_cM"] <= 30]
    assert near["observed"].sum() / near["expected"].sum() == pytest.approx(1.0, abs=0.2)


def test_f2_two_meioses_superimposed():
    # 300 F2 plants, two 120-cM chromosomes, nu 3, seeds 9-18: the interval (test inversion) covers the truth
    # in at least 8 of 10 (probability 0.99 for a calibrated 95% interval)
    fits = [_fit_row(interference.fit(_f2(3.0, seed=s), _meta("f2", 300, mpu=2.0), SIZES, null_draws=0))
            for s in range(9, 19)]
    assert all(r["method"] == "gamma, two meioses superimposed" and r["n_chains"] == 600 for r in fits)
    assert sum(r["nu_lo"] <= 3.0 <= r["nu_hi"] for r in fits) >= 8
    flat = _fit_row(interference.fit(_f2(1.0, seed=19), _meta("f2", 300, mpu=2.0), SIZES, null_draws=0))
    assert flat["nu_lo"] <= 1.0 <= flat["nu_hi"] and flat["nu_hi"] < fits[2]["nu_lo"]


def test_too_few_pairs_not_estimated():
    res = interference.fit(_bc(2.0, n=5, seed=11), _meta("bc", 5), SIZES)
    r = _fit_row(res)
    assert r["method"] == "not estimated"
    assert np.isnan(r["nu"]) and "pairs" in r["reason"]
    assert ":" not in r["reason"] and ";" not in r["reason"]
    assert (res["kind"] == "coincidence").sum() == 0


@pytest.mark.parametrize("design,cross", [("pool", None), ("genomes", None), ("family", "ril")])
def test_designs_without_whole_meioses_not_estimated(design, cross):
    res = interference.fit(_bc(2.0, seed=12).assign(design=design), _meta(cross, 400, design=design), SIZES)
    r = _fit_row(res)
    assert r["method"] == "not estimated" and len(r["reason"]) > 20
    assert ":" not in r["reason"] and ";" not in r["reason"]


def test_flagged_chains_left_out():
    xo = _bc(2.0, seed=13)
    first = xo["unit"].iloc[0]
    xo.loc[xo["unit"] == first, "filter"] = "outlier_count"
    n_flagged = xo.loc[xo["unit"] == first, "chrom"].nunique()   # chains of that unit that carry a crossover
    res = interference.fit(xo, _meta("bc", 400), SIZES, null_draws=0)
    assert n_flagged >= 1 and _fit_row(res)["n_chains"] == 800 - n_flagged


def test_left_out_offspring_do_not_count():
    """Offspring a family run left out of its rates (run.json left_out) add no chains, not even those without a
    crossover; a merged duplicate is not among the run's offspring to begin with."""
    xo = _bc(1.0, seed=3)
    meta = _meta("bc", 400)
    meta.extra["left_out"] = [dict(sample="u5", flags="outlier_count", reason=""),
                              dict(sample="u9", flags="mixed_sample", reason=""),
                              dict(sample="u9b", flags="duplicate", reason="")]
    xo.loc[(xo["unit"] == "u5"), "filter"] = "outlier_count"
    assert _fit_row(interference.fit(xo, meta, SIZES, null_draws=0))["n_chains"] == 2 * 398


def test_track_exposure_sets_the_genetic_scale():
    # parent 2 observed only on the second half of c1: its own exposure keeps its scale right
    rng = np.random.default_rng(14)
    rows = []
    for c in SIZES:
        for t in ("parent1", "parent2"):
            gi, pos = _crossovers(rng, 400, SIZE, 1.5, 5.0)
            if t == "parent2" and c == "c1":
                gi, pos = gi[pos >= SIZE // 2], pos[pos >= SIZE // 2]
            rows += _rows(c, gi, pos, t)
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    xo["xo_id"] = [f"x{i}" for i in range(len(xo))]
    p1, p2 = model.Exposure(SIZES), model.Exposure(SIZES)
    for c in SIZES:
        p1.add(c, [0], [SIZE], 400)
        p2.add(c, [SIZE // 2 if c == "c1" else 0], [SIZE], 400)
    summed = model.Exposure(SIZES)
    for c in SIZES:
        summed.add(c, [0], [SIZE], 400)
        summed.add(c, [SIZE // 2 if c == "c1" else 0], [SIZE], 400)
    res = interference.fit(xo, _meta("f1", 400), SIZES, exposure=summed,
                           track_exposure={"parent1": p1, "parent2": p2})
    for t in ("parent1", "parent2"):
        r = _fit_row(res, t)
        assert r["nu_lo"] <= 5.0 <= r["nu_hi"], (t, r["nu"], r["nu_lo"], r["nu_hi"])


def test_columns_and_calls():
    res = interference.fit(_bc(5.0, seed=15), _meta("bc", 400), SIZES)
    assert list(res.columns) == ["track", "n_chains", "n_pairs", "nu", "nu_lo", "nu_hi", "nu_no_interference",
                                 "nu_no_interference_lo", "nu_no_interference_hi", "median_interval_cM",
                                 "interference", "method", "reason", "kind", "distance_cM", "observed", "expected",
                                 "coincidence", "coincidence_lo", "coincidence_hi"]
    r = _fit_row(res)
    assert r["interference"] == "yes" and r["nu_no_interference_hi"] < r["nu_lo"]
    # 400-bp intervals at 1.5 M per 3 Mb; each width is read at its window's measured rate, which runs a
    # little high where crossovers happen to cluster
    assert r["median_interval_cM"] == pytest.approx(100 * 400 / SIZE * 1.5, rel=0.15)
    assert _fit_row(interference.fit(_bc(5.0, seed=15), _meta("bc", 400), SIZES, null_draws=0))[
        "interference"] == "not tested"


def test_scale_starts_at_the_first_observed_base():
    # c1 observed only from 1 Mb on: the chains' map length is that of the observed 2 Mb (100 cM), not
    # stretched over the unobserved first Mb, and no crossover sits before position 0
    xo = _bc(3.0, seed=16)
    xo = xo[~((xo["chrom"] == "c1") & (xo["start"] < 1_000_000))]
    ex = model.Exposure(SIZES)
    ex.add("c1", [1_000_000], [SIZE], 400)
    ex.add("c2", [0], [SIZE], 400)

    def source(c):
        return ex, 1.0

    chains, _ = interference._chains(xo, _meta("bc", 400), SIZES, {"c1": ["cross"], "c2": ["cross"]}, 1.0, source,
                                     100_000)
    c1 = chains[0]
    n_c1 = (xo["chrom"] == "c1").sum()
    assert c1["L"] == pytest.approx(n_c1 / 400)                         # crossovers per meiosis, observed part
    assert c1["L"] == pytest.approx(1.0, rel=0.1)
    assert min(x.min() for x in c1["pos"]) >= 0 and max(x.max() for x in c1["pos"]) <= c1["L"]


def test_scale_uses_the_maps_window():
    xo = _bc(3.0, seed=17)
    ex = model.Exposure(SIZES)
    for c in SIZES:
        ex.add(c, [0], [SIZE], 400)
    w = landscape.resolve_window(xo, ex, None)
    a = interference.fit(xo, _meta("bc", 400), SIZES, exposure=ex, null_draws=0)
    b = interference.fit(xo, _meta("bc", 400), SIZES, exposure=ex, window=w, null_draws=0)
    c = interference.fit(xo, _meta("bc", 400), SIZES, exposure=ex, window=w // 2, null_draws=0)
    assert _fit_row(a)["nu"] == _fit_row(b)["nu"] != _fit_row(c)["nu"]
