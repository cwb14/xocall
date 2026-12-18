import os

import numpy as np
import pandas as pd
import pytest

from xocall import model
from xocall.biology import _constants as K
from xocall.biology import interference
from xocall.report import pipeline
from xocall.simulate.family import _crossovers

SIZE = 3_000_000
SIZES = {"c1": SIZE, "c2": SIZE}
SLOW = os.environ.get("XOCALL_SLOW") == "1"            # XOCALL_SLOW=1 adds the 2,000-meiosis calibration cells
SEEDS = range(20)


def _sizes(n_chr):
    return {f"c{i + 1}": SIZE for i in range(n_chr)}


def _sparse_bc(nu, gap_cM, n=400, n_chr=2, morgans=1.5, seed=0):
    """Backcross from xocall.simulate.family with markers every gap_cM (the first half a gap in): a crossover is
    seen as the interval between its flanking markers (0-based half-open, both markers included), an even
    number in one marker gap is lost. Exposure runs from the first to the last marker."""
    rng = np.random.default_rng(seed)
    sizes = _sizes(n_chr)
    step = int(round(SIZE * gap_cM / 100 / morgans))
    m = np.arange(step // 2, SIZE, step)
    parts = []
    ex = model.Exposure(sizes)
    for c in sizes:
        gi, pos = _crossovers(rng, n, SIZE, morgans, nu)
        gap = np.searchsorted(m, pos, side="left")
        ok = (gap > 0) & (gap < m.size)
        k, cnt = np.unique(gi[ok].astype(np.int64) * (m.size + 1) + gap[ok], return_counts=True)
        g, j = np.divmod(k[cnt % 2 == 1], m.size + 1)
        s, e = m[j - 1], m[j] + 1
        parts.append(pd.DataFrame({"chrom": c, "start": s, "end": e, "mid": (s + e) // 2, "width": e - s,
                                   "design": "family", "unit": [f"u{x}" for x in g], "track": "cross",
                                   "left_state": "a", "right_state": "b", "support_left": 5, "support_right": 5,
                                   "lod": 10.0, "filter": "PASS"}))
        ex.add(c, [m[0]], [m[-1] + 1], n)
    xo = pd.concat(parts, ignore_index=True)
    xo["event_id"] = [f"x{i}" for i in range(len(xo))]
    return xo[model.CROSSOVER_COLUMNS], ex


def _meta(cross="bc", n=400, mpu=1.0, n_chr=2):
    return model.RunMeta(design="family", cross=cross, n_units=n, meioses_per_unit=mpu, rate_unit="cM/Mb",
                         chrom_sizes=_sizes(n_chr))


def _fit(xo, ex, meta=None, n_chr=2):
    res = interference.fit(xo, meta or _meta(n_chr=n_chr), _sizes(n_chr), exposure=ex)
    return res[res["kind"] == "fit"].iloc[0]


def _cell(nu, gap, n, n_chr):
    return [_fit(*_sparse_bc(nu, gap, n=n, n_chr=n_chr, seed=s), meta=_meta(n=n, n_chr=n_chr), n_chr=n_chr)
            for s in SEEDS]


CELLS = [pytest.param(n, n_chr, gap, marks=pytest.mark.skipif(n > 400 and not SLOW, reason="set XOCALL_SLOW=1"))
         for n, n_chr in ((400, 2), (2000, 10)) for gap in (2, 5, 10)]


@pytest.mark.parametrize("n,n_chr,gap", CELLS)
def test_no_interference_is_not_called(n, n_chr, gap):
    # true nu 1 (no interference), backcross of n meioses x n_chr chromosomes of 150 cM, markers every gap cM,
    # seeds 0-19: interference called 'yes' in at most 1 of 20
    rows = _cell(1.0, gap, n, n_chr)
    assert sum(r["interference"] == "yes" for r in rows) <= 1
    for r in rows:
        assert r["interference"] in ("yes", "not shown") and r["reason"] == ""
        assert r["median_interval_cM"] == pytest.approx(gap, rel=0.25)
        assert r["nu_no_interference_lo"] <= r["nu_no_interference"] <= r["nu_no_interference_hi"]


def test_interference_is_called():
    # true nu 3, 400 meioses x 2 chromosomes, markers every 5 cM, seeds 0-19: 'yes' in at least 18 of 20
    assert sum(r["interference"] == "yes" for r in _cell(3.0, 5, 400, 2)) >= 18


def test_too_sparse_markers_make_no_call(tmp_path):
    # markers every 20 cM: interference.tsv keeps the estimate and the null, makes no call, and summary.md says why
    xo, ex = _sparse_bc(1.0, 20, seed=40)
    os.makedirs(tmp_path / "work")
    model.write_crossovers(xo, str(tmp_path))
    ex.save(str(tmp_path / "work" / "exposure.npz"))
    model.write_meta(_meta(), str(tmp_path))
    run = pipeline.compute_run(str(tmp_path))
    pipeline.write_run(run)
    r = pd.read_csv(tmp_path / "interference.tsv", sep="\t", comment="#").iloc[0]
    assert r["median_interval_cM"] > K.MAX_INTERFERENCE_GAP_CM
    assert r["interference"] == "not estimated" and r["method"] == "gamma"
    assert np.isfinite(r["nu"]) and r["nu_no_interference_lo"] <= r["nu_no_interference"] <= r["nu_no_interference_hi"]
    assert r["reason"] == interference.sparse_reason(r["median_interval_cM"])
    assert f"({r['median_interval_cM']:.1f} cM) is wider than 10 cM" in r["reason"] and "too sparse" in r["reason"]
    assert ":" not in r["reason"] and ";" not in r["reason"]
    text = (tmp_path / "summary.md").read_text()
    assert f"No interference call for all meioses together. {r['reason']}" in text
    assert "too sparse to separate interference from resolution" in text
    assert "shows interference" not in text and "does not show interference" not in text
    assert "no call was made" in (tmp_path / "methods.md").read_text()


def test_null_matches_the_inflation_resolution_causes():
    # at nu 1 the estimate is pushed up by the lost double crossovers; the null reproduces that push
    fits = [_fit(*_sparse_bc(1.0, 10, seed=s)) for s in range(20, 24)]
    est, null = np.mean([r["nu"] for r in fits]), np.mean([r["nu_no_interference"] for r in fits])
    assert est > 1.3                                                     # the push is real
    assert null == pytest.approx(est, rel=0.05)


def test_grid_estimator_matches_the_exact_fit():
    xo, ex = _sparse_bc(3.0, 1, seed=30)

    def source(c):
        return ex, 1.0

    chains, _ = interference._chains(xo, _meta(), SIZES, {"c1": ["cross"], "c2": ["cross"]}, 1.0, source, None)
    sets = [{"first": np.array([p[0] for p in ch["pos"]]), "rf": np.zeros(len(ch["pos"]), dtype=np.int64),
             "gaps": np.concatenate([np.diff(p) for p in ch["pos"]]),
             "rg": np.zeros(sum(len(p) - 1 for p in ch["pos"]), dtype=np.int64),
             "last": np.array([ch["L"] - p[-1] for p in ch["pos"]]), "rl": np.zeros(len(ch["pos"]), dtype=np.int64),
             "L": ch["L"], "n0": np.array([ch["n_zero"]])} for ch in chains]
    grid = interference._grid_estimates(sets, 1, max(ch["L"] for ch in chains))[0]
    assert grid == pytest.approx(interference._fit_gamma(chains)[0], rel=0.01)


def test_f2_gets_the_same_null():
    rng = np.random.default_rng(31)
    rows = []
    for c in SIZES:
        for _ in range(2):
            gi, pos = _crossovers(rng, 300, SIZE, 1.2, 1.0)
            for g, p in zip(gi, pos):
                s, e = max(0, int(p) - 200), min(SIZE, int(p) + 200)
                rows.append((c, s, e, (s + e) // 2, e - s, "family", f"u{g}", "cross", "0", "1", 5, 5, 10.0,
                             "PASS", f"x{len(rows)}"))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    r = interference.fit(xo, _meta("f2", 300, 2.0), SIZES).iloc[0]
    assert r["method"] == "gamma, two meioses superimposed"
    assert r["nu_no_interference_lo"] <= 1.0 <= r["nu_no_interference_hi"]
    assert r["interference"] == "not shown"


# ---------------------------------------------------------------- a draft of many scaffolds: work per scaffold

def _draft(n_scaf, n_units=40, size=400_000, morgans=1.0, nu=3.0, seed=0):
    """Backcross over n_scaf equal scaffolds: (crossovers, exposure, meta, sizes, window)."""
    rng = np.random.default_rng(seed)
    sizes = {f"s{i}": size for i in range(n_scaf)}
    ex = model.Exposure(sizes)
    rows = []
    for c in sizes:
        ex.add(c, [0], [size], n_units)
        gi, pos = _crossovers(rng, n_units, size, morgans, nu)
        for i, (g, p) in enumerate(zip(gi, pos)):
            s, e = max(0, int(p) - 300), min(size, int(p) + 300)
            rows.append((c, s, e, (s + e) // 2, e - s, "family", f"u{g}", "cross", "a", "b", 5, 5, 10.0, "PASS",
                         f"{c}_{i}"))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    meta = model.RunMeta(design="family", cross="bc", n_units=n_units, meioses_per_unit=1.0, rate_unit="cM/Mb",
                         chrom_sizes=dict(sizes))
    return xo, ex, meta, sizes, 50_000


def _count_calls(monkeypatch, owner, name, counts):
    orig = getattr(owner, name)

    def wrapped(*a, **k):
        counts[name] = counts.get(name, 0) + 1
        return orig(*a, **k)

    monkeypatch.setattr(owner, name, wrapped)


def _work(monkeypatch, n_scaf):
    """Calls that read the exposure or cut the crossover table, made by one fit and one map of a draft."""
    from xocall.biology import geneticmap
    xo, ex, meta, sizes, window = _draft(n_scaf)
    counts: dict = {}
    with monkeypatch.context() as mp:
        for owner, name in ((model.Exposure, "finalize"), (pd.DataFrame, "groupby"), (pd.Series, "groupby"),
                            (pd.DataFrame, "__getitem__")):
            _count_calls(mp, owner, name, counts)
        geneticmap.build(xo, ex, meta, window=window)
        res = interference.fit(xo, meta, sizes, exposure=ex, window=window, null_draws=4)
    assert res.loc[res["kind"] == "fit", "n_pairs"].iloc[0] >= K.MIN_INTERCO_PAIRS
    return counts


def test_cost_per_scaffold_does_not_come_back(monkeypatch):
    # the exposure is read, and the crossover table cut, a fixed number of times however many scaffolds there are
    # (they were once read and cut again for every scaffold, which took a minute on 2,000 of them)
    few, many = _work(monkeypatch, 12), _work(monkeypatch, 60)
    assert many["finalize"] == few["finalize"] <= 4
    assert many["groupby"] == few["groupby"] <= 6
    assert many["__getitem__"] <= few["__getitem__"] + 10


class _Counting:
    """A generator that counts the calls made on it."""

    def __init__(self, seed):
        self.rng, self.calls = np.random.default_rng(seed), 0

    def __getattr__(self, name):
        f = getattr(self.rng, name)

        def call(*a, **k):
            self.calls += 1
            return f(*a, **k)

        return call


def test_marker_grids_are_drawn_together_not_one_set_at_a_time():
    widths = np.random.default_rng(1).lognormal(-5, 1, 300)
    calls = []
    for n_sets in (3, 30):
        rng = _Counting(2)
        interference._seen(0.5, 1.0, 5, n_sets, False, widths, rng)
        calls.append(rng.calls)
    assert calls[0] == calls[1]


def _seen_one_set_at_a_time(L, nu, n, n_sets, superposed, widths, rng):
    """The marker grids of interference._seen built and applied one data set after the other."""
    widths = widths[widths > 0]
    p = 1.0 / widths
    p /= p.sum()
    mean_gap = float(np.sum(p * widths))
    k = max(1, int(round(L / mean_gap)))
    grids = []
    for _ in range(n_sets):
        g = rng.choice(widths, size=k, p=p)
        g *= L / g.sum()
        d = -0.5 * np.log1p(-2 * np.minimum(g, interference._MAX_SHARE))
        grids.append((np.r_[0.0, np.cumsum(g)], np.r_[0.0, np.cumsum(d)], float(d.sum())))
    lt = np.array([x[2] for x in grids])
    x = interference._chain_matrix(float(lt.max()), nu, n * n_sets, superposed, rng)
    x[x >= np.repeat(lt, n)[:, None]] = np.inf
    fin = np.isfinite(x)
    tile = np.full(x.shape, -1, dtype=np.int64)
    mids, offset = [], 0
    for r, (edges, true, _) in enumerate(grids):
        rows = slice(r * n, (r + 1) * n)
        tile[rows] = np.where(fin[rows], np.searchsorted(true, x[rows], side="right") - 1 + offset, -1)
        mids.append((np.maximum(edges[:-1], 0.0) + np.minimum(edges[1:], L)) / 2)
        offset += edges.size - 1
    mids = np.concatenate(mids)
    rr, cc = np.nonzero(fin)
    key, cnt = np.unique(rr * offset + tile[rr, cc], return_counts=True)
    keep = key[cnt % 2 == 1]
    row, t = keep // offset, keep % offset
    out = np.full(x.shape, np.inf)
    out[row, np.arange(keep.size) - np.searchsorted(row, row)] = mids[t]
    return out


@pytest.mark.parametrize("L,nu,n,superposed", [(0.0, 1.0, 4, False), (0.3, 1.0, 10, False), (1.2, 4.0, 6, True),
                                              (2.5, 0.7, 3, False)])
def test_seen_gives_the_numbers_of_the_one_set_at_a_time_version(L, nu, n, superposed):
    # same seed, same data sets, and the generator is left in the same state for the next chromosome
    widths = np.random.default_rng(5).lognormal(-5, 1.2, 500)
    a, b = np.random.default_rng(9), np.random.default_rng(9)
    assert np.array_equal(interference._seen(L, nu, n, 25, superposed, widths, a),
                          _seen_one_set_at_a_time(L, nu, n, 25, superposed, widths, b))
    assert a.random() == b.random()


def test_marker_gaps_are_the_draws_of_rng_choice():
    rng = np.random.default_rng(3)
    widths = rng.lognormal(-5, 2.5, 4000)                         # probabilities 1 / w spread over many decades
    law = interference._gap_law(widths)
    p = 1.0 / widths
    p /= p.sum()
    a, b = np.random.default_rng(4), np.random.default_rng(4)
    assert np.array_equal(interference._draw_gaps(law, a, (300, 40)), b.choice(widths, size=(300, 40), p=p))
    assert a.random() == b.random()


def test_tile_of_is_searchsorted_row_by_row():
    rng = np.random.default_rng(6)
    bounds = np.cumsum(rng.random((7, 12)), axis=1)
    rows = rng.integers(0, 7, 400)
    values = rng.random(400) * bounds[:, -1].max() * 1.1
    want = [np.searchsorted(bounds[r], v, side="right") - 1 for r, v in zip(rows, values)]
    assert interference._tile_of(bounds, rows, values).tolist() == want


def test_each_distinct_length_is_evaluated_once(monkeypatch):
    m = interference._Model(2.0, 40)
    seen = []
    orig = m._p_none
    monkeypatch.setattr(m, "_p_none", lambda L: (seen.append(L.size), orig(L))[1])
    L = np.r_[np.zeros(500), np.full(300, 0.4), 0.9]
    got = m.p_none(L)
    assert seen == [3] and got.shape == L.shape
    assert got == pytest.approx([orig(np.array([x]))[0] for x in L], rel=0, abs=0)


def test_chains_of_a_draft_are_those_of_each_scaffold_alone():
    xo, ex, meta, sizes, window = _draft(6, seed=3)

    def source(c):
        return ex, 1.0

    members = {c: ["cross"] for c in sizes}
    whole, used = interference._chains(xo, meta, sizes, members, 1.0, source, window)
    for ch in whole:
        one, _ = interference._chains(xo, meta, sizes, {ch["chrom"]: ["cross"]}, 1.0, source, window)
        assert one[0]["L"] == ch["L"] and one[0]["n"] == ch["n"] and one[0]["n_zero"] == ch["n_zero"]
        assert np.array_equal(one[0]["widths"], ch["widths"])
        assert len(one[0]["pos"]) == len(ch["pos"]) and all(map(np.array_equal, one[0]["pos"], ch["pos"]))
