"""Sequence that fits neither parent in the pool door: the model of read stretches and of the markers under them
(pool/foreign.py), and simulated pools with the artifacts of real reads: a collapsed copy, stretches where the
individual carries the other parent's allele, read ends from another place of the genome, a hotspot, segregation
distortion."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.special import betaln

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.pool import call, foreign, qc
from xocall.simulate.genome import mutate, random_genome, write_fasta
from xocall.simulate.pool import simulate_pool

FIT = foreign.Fit(a=1.0, b=150.0, foreign=0.02, fa=3.0, fb=1.0, ends=0.002, ea=3.0, eb=1.0)
PRIOR = call.ErrorPrior(0.006, 1.0, 165.0, FIT)


def _run(*argv):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(["pool", *argv])


# ---------------------------------------------------------------- reads

def _share(u):
    """Share of contradicting loci of a foreign part, from a beta variable from 0 to 1."""
    return K.FOREIGN_MIN_SHARE + (0.5 - K.FOREIGN_MIN_SHARE) * u


def _pairs(rng, n, fit):
    """Blocks of n loci each from the mixture of `fit`, as rows (k, n, count)."""
    bad = rng.random(n.size) < fit.foreign
    k = rng.binomial(n, np.where(bad, _share(rng.beta(fit.fa, fit.fb, n.size)), rng.beta(fit.a, fit.b, n.size)))
    return qc.count_pairs(k, n), bad, k


def test_fit_blocks_recovers_mixture():
    """The fit returns the share of foreign blocks it was made with, its classes are right for 99% of the blocks,
    and blocks without foreign ones get none."""
    rng = np.random.default_rng(1)
    n = rng.integers(20, 300, 20_000)
    pairs, bad, k = _pairs(rng, n, FIT)
    f = foreign.fit_blocks(pairs)
    assert f.foreign == pytest.approx(0.02, rel=0.2) and f.a / (f.a + f.b) == pytest.approx(1 / 151, rel=0.1)
    assert ((foreign.log_odds(k, n, f) > 0) == bad).mean() > 0.995
    clean, _, _ = _pairs(rng, n, FIT._replace(foreign=0.0))
    assert foreign.fit_blocks(clean).foreign < 1e-3
    assert foreign.fit_blocks(clean[:0]) == foreign.Fit() and not foreign.misfit(10, 20, foreign.Fit())


def test_noisy_reads_are_not_foreign():
    """Reads of the parents alone, with miscall rates as uneven as noisy nanopore reads have them (mean 4%, sd 1% to 3%,
    half of the samples with a third of their reads twice as bad), do not look foreign: 12 samples of 2,000 to 8,000
    blocks, at most 1% set aside in each."""
    rng = np.random.default_rng(11)
    most = 0.0
    for i in range(12):
        n = rng.integers(5, 150, 2000 * 2 ** (i % 3))
        mean, sd = (0.04, rng.uniform(0.01, 0.03)) if i % 2 else (0.03, rng.uniform(0.01, 0.02))
        size = mean * (1 - mean) / sd ** 2 - 1
        e = rng.beta(mean * size, (1 - mean) * size, n.size)
        if not i % 2:
            e = np.where(rng.random(n.size) < 1 / 3, 2 * e, e)
        pairs = qc.count_pairs(rng.binomial(n, e), n)
        most = max(most, float(pairs[foreign.log_odds(pairs[:, 0], pairs[:, 1], foreign.fit_blocks(pairs)) > 0, 2].sum()
                               / n.size))
    assert most <= 0.01, most


def test_foreign_end_is_the_sum_over_junctions():
    """foreign_end equals the sum over junctions, ends and parents of the two beta-binomial integrals, taken
    numerically (the foreign one on its grid of shares)."""
    al = np.array([0, 0, 1, 0, 0, 1, 1, 0, 1])
    n, w = al.size, np.arange(1.0, al.size)
    w /= w.sum()
    c = np.r_[0, np.cumsum(np.where(al == 0, 1, -1))]

    def mass(k, m, a, b, share=lambda u: u):
        return integrate.quad(lambda u: share(u) ** k * (1 - share(u)) ** (m - k) * stats.beta.pdf(u, a, b), 0, 1)[0]

    want = 0.0
    for g in range(n - 1):
        for end, rest in ((al[:g + 1], al[g + 1:]), (al[g + 1:], al[:g + 1])):
            for h in (0, 1):
                for k in (end.sum(), end.size - end.sum()):
                    want += w[g] / 8 * mass(k, end.size, 3, 2, _share) * mass((rest != h).sum(), rest.size, 2.0, 60.0)
    got = foreign.foreign_end(c, n, w, 2.0, 60.0, 0.03, foreign.LOG_Y, foreign.LOG_1Y, foreign.log_weights(3.0, 2.0))
    assert math.exp(got) == pytest.approx(want, rel=1e-3)


def _read(*parts, step=100):
    al = np.concatenate([np.asarray(p, dtype=np.int8) for p in parts])
    return np.arange(al.size) * step + 1000, al


def _mosaic(rng, n, share, third=0.1):
    a = (rng.random(n) < share).astype(np.int8)
    a[rng.random(n) < third] = call.THIRD
    return a


def test_read_parts_that_fit_neither_parent():
    """A clean switch is a crossover. The same read with a mosaic for its second half is set aside with the reason
    fits_neither, wherever the mosaic leans, and so is a read that is a mosaic throughout. Without a fitted foreign
    share nothing is set aside."""
    rng = np.random.default_rng(2)
    r = call.call_read(*_read([0] * 60, [1] * 60), PRIOR, 1e-7, 1e-3)
    assert r["kind"] == "crossover" and r["short_side"] == pytest.approx(6000, abs=200)
    for share in (0.5, 0.65, 0.8):
        r = call.call_read(*_read([0] * 60, _mosaic(rng, 60, share)), PRIOR, 1e-7, 1e-3)
        assert (r["kind"], r["reason"]) in {("complex", "fits_neither"), ("complex", "multiple_switches")}, share
        assert r["informative_span"] is None
    assert call.call_read(*_read(_mosaic(rng, 80, 0.2)), PRIOR, 1e-7, 1e-3)["reason"] in ("fits_neither",
                                                                                          "multiple_switches")
    r = call.call_read(*_read([0] * 60, _mosaic(rng, 60, 0.8)), PRIOR._replace(fit=foreign.Fit()), 1e-7, 1e-3)
    assert r["reason"] != "fits_neither"


def test_short_clean_end_may_be_foreign():
    """A switch with few loci on its short side may be a foreign end that looks clean by chance: it needs more loci
    the rarer crossovers are, and with many loci the foreign end is ruled out."""
    post = lambda n, rho, p=PRIOR: call.call_read(*_read([0] * 60, [1] * n, step=800), p, rho, 1e-3)["posterior"]
    alone = PRIOR._replace(fit=FIT._replace(ends=0.0))
    assert post(5, 1e-8, alone) > 0.95 > post(5, 1e-8)
    assert post(5, 1e-8) < post(5, 1e-6) and post(5, 1e-8) < post(10, 1e-8) < post(40, 1e-8)
    assert post(40, 1e-8) > 0.95


def test_fit_ends():
    """Among reads of two parts, the share with a foreign end is recovered; true switches (both parts clean) are not
    counted as foreign ends."""
    rng = np.random.default_rng(3)
    n = rng.integers(15, 80, (4000, 2))
    k = rng.binomial(n, rng.beta(FIT.a, FIT.b, n.shape))
    m = 400
    k[:m, 0] = rng.binomial(n[:m, 0], _share(rng.beta(FIT.ea, FIT.eb, m)))
    f = foreign.fit_ends(np.c_[k, n], 100_000, FIT)
    assert f.ends == pytest.approx(m / 100_000, rel=0.15) and 1.8 < f.ea / f.eb < 4.5
    assert foreign.fit_ends(np.c_[k, n][m:], 100_000, FIT._replace(ends=0.0)).ends < 1e-5
    assert foreign.fit_ends(np.zeros((0, 4)), 10, FIT) == FIT


# ---------------------------------------------------------------- markers

def _counts(rng, length=20_000_000, step=200, depth=40, read=15_000, share=lambda x: 0.5 + 0 * x):
    """Counts at evenly spaced markers of one chromosome from reads drawn as intervals of either haplotype; share:
    the share of haplotype 2 among the reads centered at x. Returns (positions, counts)."""
    pos = np.arange(step // 2, length, step)
    s = np.sort(rng.integers(0, length - read, depth * length // read))
    h2 = rng.random(s.size) < share(s + read / 2)
    cover = lambda q: np.searchsorted(s[q], pos, side="right") - np.searchsorted(s[q] + read, pos, side="right")
    n1, n2 = cover(~h2), cover(h2)
    zero = np.zeros(pos.size, np.int64)
    return pos, dict(reads=n1 + n2, neither=rng.binomial(n1 + n2, 0.01), n1=n1, n2=n2, x1=zero.copy(), x2=zero.copy(),
                     on2=n2.copy(), depth=n1 + n2)


def _odds(pos, c, tolerance=0.005):
    sides = qc.side_shares(pos, np.zeros(pos.size, np.int64), c["n1"] + c["n2"], c["on2"])
    return foreign.marker_odds(c, [(pos, slice(0, pos.size))], sides, tolerance)


@pytest.mark.parametrize("depth", [10, 40])
def test_segregation_distortion_keeps_markers(depth):
    """70:30 at one locus, decaying over 10 Mb: at most 1% of the markers are dropped."""
    rng = np.random.default_rng(4)
    pos, c = _counts(rng, depth=depth, share=lambda x: 0.5 + 0.2 * np.exp(-abs(x - 8e6) / 1e7))
    m = _odds(pos, c)
    assert (m.odds > 0).mean() <= 0.01, (m.odds > 0).mean()


def test_failing_markers_by_reason():
    """In a pool of 40x each kind of failing stretch is dropped for its own reason, and 99.5% of the good markers are
    kept: reads that fit neither parent, one haplotype's reads showing the other allele, one haplotype's reads
    switching, and four times the depth. A hotspot where reads of both haplotypes switch alike is no reason."""
    rng = np.random.default_rng(5)
    pos, c = _counts(rng)
    at = {k: slice(i, i + 40) for k, i in (("neither", 10_000), ("balance", 20_000), ("switch", 30_000),
                                           ("depth", 40_000), ("hotspot", 50_000))}
    c["neither"][at["neither"]] = rng.binomial(c["reads"][at["neither"]], 0.5)
    c["on2"][at["balance"]] += c["n1"][at["balance"]]
    for x, k in (("x1", "n1"), ("x2", "n2")):
        c[x][at["hotspot"]] = c[k][at["hotspot"]] // 2
    c["x1"][at["switch"]] = c["n1"][at["switch"]] // 2
    c["on2"][at["switch"]] += c["x1"][at["switch"]]
    c["depth"][at["depth"]] *= 4
    m = _odds(pos, c)
    bad = m.odds > 0
    named = np.array(foreign.PARTS)[np.argmax([m.parts[p] for p in foreign.PARTS], axis=0)]
    for k in ("neither", "balance", "switch", "depth"):
        assert bad[at[k]].mean() > 0.95 and (named[at[k]] == k).mean() > 0.8, k
    assert bad[at["hotspot"]].mean() < 0.05
    rest = np.ones(pos.size, bool)
    for k in at.values():
        rest[k] = False
    assert bad[rest].mean() < 0.005


def test_one_read_never_condemns_a_marker():
    rng = np.random.default_rng(6)
    pos, c = _counts(rng, depth=3)
    c["neither"] = np.minimum(c["reads"], rng.random(pos.size) < 0.02).astype(np.int64)
    c["x1"] = np.minimum(c["n1"], rng.random(pos.size) < 0.02).astype(np.int64)
    m = _odds(pos, c)
    assert (m.parts["neither"] <= 0).all() and (m.parts["switch"] <= 0).all()


def test_parent_reads_weighed():
    """Parents given as reads: a marker with four times the parent's ordinary depth, or with a tenth of the parent's
    reads on another base, fails; the pool itself shows nothing there."""
    rng = np.random.default_rng(7)
    pos, c = _counts(rng)
    d = rng.poisson(40, pos.size)
    other = rng.binomial(d, 0.003)
    d[1000:1040] *= 4
    other[2000:2040] = 6
    sides = qc.side_shares(pos, np.zeros(pos.size, np.int64), c["n1"] + c["n2"], c["on2"])
    m = foreign.marker_odds(c, [(pos, slice(0, pos.size))], sides, 0.005, [(d, other)])
    bad = m.odds > 0
    assert bad[1000:1040].all() and bad[2000:2040].all() and bad.mean() < 0.01


def test_depth_of_collapsed_copies():
    """Two to eight copies in one are seen by their depth, each number as likely as the others."""
    d, mu, size = np.array([40, 80, 120, 320, 20]), np.full(5, 40.0), 50.0
    got = foreign._depth_part(d, mu, size)
    nb = lambda c: stats.nbinom.pmf(d, size, size / (size + c * 40))
    odds = np.mean([nb(c) for c in range(2, K.DEPTH_COPIES + 1)], axis=0) / nb(1)
    assert np.allclose(got, np.log((1 + odds) / 2)) and (got[1:4] > 1).all() and (got[[0, 4]] < 0).all()


def test_fill_short_islands():
    pos = np.array([0, 100, 500, 900, 1000, 9000, 20_000])
    bad = np.array([True, False, False, True, False, False, True])
    assert foreign.fill(pos, bad).tolist() == [False, True, True, False, False, False, False]


# ---------------------------------------------------------------- whole runs

def _pool(tmp, n_reads, read_len=10_000, size=600_000, co=0.0, seed=72, div=0.005, args=(), **kw):
    p = simulate_pool(random_genome({"c": size}, seed=71), hap_div=div, n_reads=n_reads, read_len=read_len, error=0.01,
                      co_rate_per_bp=co, chimera_frac=0.0, seed=seed, outdir=str(tmp), **kw)
    out = str(tmp / "out")
    assert _run("-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", p["hap1"], "--parent2", p["hap2"],
                "-o", out, "-t", "4", *args) == 0
    dropped = pd.read_csv(os.path.join(out, "details", "markers_dropped.bed.gz"), sep="\t", skiprows=1, header=None)[1].to_numpy() \
        if model.read_meta(out).extra["markers_dropped"] else np.zeros(0, np.int64)
    sites = pd.read_csv(os.path.join(out, "work", "markers.tsv.gz"), sep="\t")["pos"].to_numpy()
    return p, out, model.read_crossovers(out), model.read_meta(out), dropped, sites


def _within(pos, stretches):
    return np.any([(pos >= a) & (pos < b) for _, a, b, *_ in stretches], axis=0)


def test_collapsed_copies(tmp_path):
    """No crossover, six collapsed copies of 8 kb at 40x: their markers are dropped (80% of them, and at most 1% of the
    others), they are in nocall.bed with their reason, and no read there is called."""
    st = tuple(("c", a, a + 8000, o) for a, o in zip(range(60_000, 600_000, 90_000), (0.5, 0.6, 0.7) * 2))
    p, out, xo, meta, dropped, sites = _pool(tmp_path, 2400, collapsed=st)
    inside = _within(sites, st)
    gone = np.isin(sites, dropped)
    assert gone[inside].mean() > 0.8 and gone[~inside].mean() < 0.01
    assert meta.extra["markers_dropped_reasons"]["reads_fit_neither_parent"] > 0.5 * inside.sum()
    # (a conversion tract at a read end just over 2 kb long is the simulator's own and may pass)
    truth = pd.read_csv(p["truth"], sep="\t")
    assert set(xo["unit"]) <= set(truth["read"])
    nc = pd.read_csv(os.path.join(out, "details", "nocall.bed"), sep="\t", header=None)
    nc = nc[nc[3].str.startswith("markers_fail")]
    masked = [(np.minimum(nc[2], b) - np.maximum(nc[1], a)).clip(lower=0).sum() for _, a, b, _ in st]
    assert min(masked) > 0.5 * 8000 and sum(masked) > 0.8 * 8000 * len(st)      # one marker kept splits a stretch


def test_other_allele_stretches_at_low_depth(tmp_path):
    """Stretches of 6 kb where haplotype 1 carries haplotype 2's alleles, at 10x: one marker alone shows little, and
    still most of their markers are dropped, and at most 1% of the others. Where no more than one or two reads enter
    a stretch nothing can show it, so a few calls may be left."""
    st = tuple(("c", a, a + 6000) for a in range(60_000, 600_000, 90_000))
    _, _, xo, meta, dropped, sites = _pool(tmp_path, 600, one_hap_segments=st)
    inside, gone = _within(sites, st), np.isin(sites, dropped)
    assert gone[inside].mean() > 0.6 and gone[~inside].mean() < 0.01
    assert (xo["filter"] == "PASS").sum() <= 2


def test_foreign_read_ends(tmp_path):
    """One read in 50 ends in 3 kb of mosaic (no crossover): those reads are set aside or left undecided, none is
    called, no marker is dropped, and the interval of the rate includes 0."""
    p, out, xo, meta, dropped, _ = _pool(tmp_path, 2400, div=0.01, foreign_ends=(0.02, 3000, 0.7))
    truth = pd.read_csv(p["truth"], sep="\t")
    ends = set(truth["read"][(truth["kind"] == "foreign_end") & truth["read"].str.startswith("pool")])
    assert len(ends) > 30 and not set(xo["unit"]) & ends and dropped.size == 0
    cx = pd.read_csv(os.path.join(out, "details", "complex_reads.tsv"), sep="\t", comment="#")
    aside = set(cx["read"][cx["reason"].isin(["fits_neither", "multiple_switches"])])
    assert len(ends & aside) > 0.6 * len(ends)
    assert meta.extra["cm_per_mb_lower"] == 0 and 0.002 < meta.extra["foreign_end_share"]["pollen"] < 0.04
    assert any("without a control" in n for n in meta.notes)


def test_hotspots_not_masked(tmp_path):
    """Crossovers at one place in 20 of 40 reads (within 2 kb) and in 3 of 40: the reads agree with one parent on either
    side, so no marker is dropped. Both places carry more than HOTSPOT_MAX_CM, so the reads called there stay in the
    table with the filter recurrent_switch (a rule on sites, not on markers)."""
    strong = tuple(("c", 200_000 + 200 * i, 0.05) for i in range(10))
    weak = tuple(("c", 400_000 + 500 * i, 0.025) for i in range(3))
    p, out, xo, meta, dropped, _ = _pool(tmp_path, 2400, artifact_sites=strong + weak)
    assert dropped.size == 0
    truth = pd.read_csv(p["truth"], sep="\t")
    for x, y in ((200_000, 202_000), (400_000, 401_500)):
        t = truth[(truth["kind"] == "artifact") & (truth["pos"] >= x) & (truth["pos"] < y)]
        f = xo.set_index("unit")["filter"].reindex(t["read"].unique()).dropna()
        assert len(f) >= 2 and (f == "recurrent_switch").all()


def test_one_allele_share():
    """The share of markers at which a pool shows one allele only is recovered at any depth, also when all of them lack the
    same parent's allele, and a pool that shows both everywhere has none, also under segregation distortion."""
    rng = np.random.default_rng(12)
    block = np.arange(20_000) // 2000
    for depth in (2, 5, 40):
        n = rng.poisson(depth, 20_000)
        for miss, s in ((0.0, 0.5), (0.0, 0.3), (0.25, 0.5), (0.5, 0.5)):
            for side in (0.98, 0.02):
                p = np.where(rng.random(20_000) < miss, side, 0.02 + 0.96 * s)
                assert qc.one_allele_share(n, rng.binomial(n, p), block, 0.02) == pytest.approx(miss, abs=0.05), (depth, miss)
    assert qc.one_allele_share(np.zeros(3, int), np.zeros(3, int), np.zeros(3, int), 0.01) == 0


def test_stop_needs_the_markers_too(tmp_path, monkeypatch):
    """Where a large share of the reads fits neither parent but the markers show both alleles, the parents are right: the
    run goes on, says so, and gives a rate."""
    fit = foreign.fit_blocks
    monkeypatch.setattr(foreign, "fit_blocks", lambda pairs: fit(pairs)._replace(foreign=0.3))
    _, _, xo, meta, _, _ = _pool(tmp_path, 400, size=300_000, co=1e-5)
    said = [n for n in meta.notes if "30% of the read stretches of pollen fit neither" in n]
    assert len(said) == 1 and "the parents are not the cause" in said[0]
    assert len(xo) > 5 and meta.extra["cm_per_mb"] > 0


def test_wrong_reference_for_one_parent(tmp_path):
    """One parent alone, and the reference genome is a third line: the reads of the other parent fit neither, and the
    run stops and says so. With the reference being the other parent it runs, with a warning."""
    g = random_genome({"c": 300_000}, seed=73)
    p = simulate_pool(g, hap_div=0.01, n_reads=600, read_len=10_000, error=0.01, co_rate_per_bp=0.0, chimera_frac=0.0,
                      seed=74, outdir=str(tmp_path / "sim"))
    third = str(tmp_path / "third.fa")                    # a line with differences of its own from both parents
    rng = np.random.default_rng(75)
    write_fasta({"c": mutate(g["c"], np.sort(rng.choice(300_000, 1500, replace=False)), rng)}, third)
    with pytest.raises(SystemExit, match="only if the reference genome is that parent"):
        _run("-r", third, "--pool", p["pool"], "--parent1", p["hap1"], "-o", str(tmp_path / "bad"), "-t", "2")
    assert _run("-r", p["hap2"], "--pool", p["pool"], "--parent1", p["hap1"], "-o", str(tmp_path / "good"), "-t",
                "2") == 0
    assert any("only if the reference genome is that parent" in n for n in model.read_meta(str(tmp_path / "good")).notes)
