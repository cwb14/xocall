"""Pairs of haplotypes: line vs reference, line vs line through reference coordinates, the two haplotypes
of one diploid sample, and the refusal when SNV rates are not bimodal."""
import logging

import numpy as np
import pandas as pd
import pytest

from xocall.genomes import _constants as K

from xocall.genomes import pairs
from xocall.genomes.pairs import call_pair
from xocall.simulate.genomes import mosaic_pair


def track(bs, be, chain, pos, alt, chrom="chr1"):
    return {f"{chrom}|bs": np.array(bs), f"{chrom}|be": np.array(be), f"{chrom}|bchain": np.array(chain),
            f"{chrom}|snv_pos": np.array(pos), f"{chrom}|snv_alt": np.array(alt),
            f"{chrom}|snv_chain": np.full(len(pos), chain[0])}


def save(path, chroms):
    """chroms: {chrom: (length, snv_pos, snv_alt, het_pos)} -> one-unit-per-chromosome track npz."""
    out = {}
    for k, (c, (L, sp, sa, hp)) in enumerate(chroms.items()):
        out.update({f"{c}|bs": np.array([0]), f"{c}|be": np.array([L]), f"{c}|bchain": np.array([k]),
                    f"{c}|snv_pos": np.asarray(sp, dtype=np.int64), f"{c}|snv_chain": np.full(len(sp), k),
                    f"{c}|snv_alt": np.asarray(sa, dtype=np.int8), f"{c}|het_pos": np.asarray(hp, dtype=np.int64)})
    np.savez(path, **out)
    return str(path)


def hits(sw, truth, pad=5000):
    """Per truth position: number of switch intervals within `pad` bp of it."""
    return [int(((sw.start - pad <= t) & (t < sw.end + pad)).sum()) for t in truth]


def test_pair_vs_ref_recovers_switches(tmp_path):
    truth = [400_000, 900_000, 1_500_000]
    pos, L = mosaic_pair(2_000_000, truth, 2e-4, 8e-3, seed=3)
    alt = np.random.default_rng(0).integers(0, 4, pos.size)
    x = save(tmp_path / "x.npz", {"chrA": (L, pos, alt, [])})
    res = call_pair("X_ref", x, None, ["chrA", "chrB"], lmin=20_000)
    assert res.called and res.reason == ""
    assert list(res.blocks.columns) == pairs.BLOCK_COLUMNS
    assert list(res.switches.columns) == pairs.SWITCH_COLUMNS
    assert hits(res.switches, truth) == [1, 1, 1] and len(res.switches) == 3
    assert res.blocks.state.tolist() == ["D", "I", "D", "I"]
    assert res.blocks.start.iloc[0] == 0 and res.blocks.end.iloc[-1] == L
    assert res.switches.ori.tolist() == ["D>I", "I>D", "D>I"]
    p = res.params
    assert p["bimodal"] and 2e-4 < p["v"] < 8e-3 and p["lmin"] == 20_000 and p["lod"] == 3.0
    assert 1.5e-4 < p["lam"][0] < 2.7e-4 and p["lam"][1] > p["v"]
    assert p["callable_bp"] == L and p["markers"] == pos.size
    assert len(res.units) == 1 and res.units[0].chrom == "chrA" and res.units[0].T == L


def test_within_sample_uses_het(tmp_path):
    """A run of homozygosity between two heterozygous stretches, in 2 Mb."""
    truth = [500_000, 1_200_000]
    het, L = mosaic_pair(2_000_000, truth, 1e-4, 4e-3, seed=5)
    rng = np.random.default_rng(1)
    hom = np.unique(rng.integers(0, L, 6_000))         # homozygous differences everywhere: no switch
    x = save(tmp_path / "s.npz", {"chr1": (L, hom, rng.integers(0, 4, hom.size), het)})
    res = call_pair("S_within", x, None, ["chr1"], lmin=20_000, within=True)
    assert res.called
    assert hits(res.switches, truth) == [1] * len(truth) and len(res.switches) == len(truth)
    assert res.blocks.state.tolist() == ["D", "I", "D"]        # heterozygous, run of homozygosity, ...
    assert res.params["markers"] == het.size
    vs_ref = call_pair("S_ref", x, None, ["chr1"], lmin=20_000)
    assert not vs_ref.called or len(vs_ref.switches) == 0


def test_line_vs_line_through_reference():
    # X: 0-100 chain 1, 200-300 chain 2. Y: 50-250 chain 7.
    x = track([0, 200], [100, 300], [1, 2], [10, 60, 70, 210], [0, 1, 2, 3])
    y = track([50], [250], [7], [60, 70, 240], [1, 3, 0])
    u = pairs.intersect_tracks(x, y, "chr1")
    # pieces: 50-100 (1,7), 200-250 (2,7)
    keys = {k: (s.tolist(), e.tolist(), p.tolist()) for k, s, e, p in u}
    assert keys["1:7"] == ([50], [100], [70])  # 60 same alt dropped, 70 differs, 10 outside
    assert keys["2:7"] == ([200], [250], [210, 240])  # 210 only X, 240 only Y


def test_units_vs_ref():
    x = track([0, 200], [100, 300], [1, 1], [10, 210], [0, 1])
    u = pairs.units_vs_ref(x, "chr1")
    assert len(u) == 1 and u[0][3].tolist() == [10, 210]


def test_line_vs_line_call(tmp_path):
    """X alternates between founders F1 and F2, Y carries F1 throughout: both differ from the reference
    everywhere (no switch against the reference), but X vs Y switches where X changes founder."""
    rng = np.random.default_rng(4)
    L, brks = 2_000_000, [1_000_000]
    f1 = np.unique(rng.integers(0, L, int(4e-3 * L)))
    f2 = np.unique(rng.integers(0, L, int(4e-3 * L)))
    a1, a2 = rng.integers(0, 4, f1.size), rng.integers(0, 4, f2.size)
    px, py = np.unique(rng.integers(0, L, 400)), np.unique(rng.integers(0, L, 400))     # private SNVs

    def line(parts, priv):
        pos = np.concatenate([p for p, _ in parts] + [priv])
        alt = np.concatenate([a for _, a in parts] + [rng.integers(0, 4, priv.size)])
        pos, i = np.unique(pos, return_index=True)
        return pos, alt[i]
    seg = np.searchsorted(brks, f1, side="right") % 2 == 0       # F1 positions where X carries F1
    seg2 = np.searchsorted(brks, f2, side="right") % 2 == 1      # F2 positions where X carries F2
    xs, xa = line([(f1[seg], a1[seg]), (f2[seg2], a2[seg2])], px)
    ys, ya = line([(f1, a1)], py)
    x = save(tmp_path / "x.npz", {"chr1": (L, xs, xa, [])})
    y = save(tmp_path / "y.npz", {"chr1": (L, ys, ya, [])})
    res = call_pair("X_Y", x, y, ["chr1"], lmin=20_000)
    assert res.called
    assert hits(res.switches, brks) == [1] * len(brks) and len(res.switches) == len(brks)
    assert res.blocks.state.tolist() == ["I", "D"]
    assert res.units[0].key == "0:0"
    assert not call_pair("X_ref", x, None, ["chr1"], lmin=20_000).called    # unimodal against the reference


def test_not_bimodal_returns_reason(tmp_path):
    pos, L = mosaic_pair(2_000_000, [], 5e-3, 5e-3, seed=7)
    x = save(tmp_path / "x.npz", {"chr1": (L, pos, np.zeros(pos.size), [])})
    res = call_pair("X_ref", x, None, ["chr1"], lmin=20_000)
    assert res.called is False and res.reason.startswith("no mosaic of identical and divergent stretches found")
    assert isinstance(res.blocks, pd.DataFrame) and len(res.blocks) == 0
    assert list(res.switches.columns) == pairs.SWITCH_COLUMNS and len(res.switches) == 0
    assert res.params["bimodal"] is False and res.params["callable_bp"] == L
    # identical lines: no difference at all
    same = call_pair("X_X", x, x, ["chr1"], lmin=20_000)
    assert same.called is False and "no SNV" in same.reason and same.params["markers"] == 0
    # too little callable sequence: the message names the pair and its callable Mb
    pos, L = mosaic_pair(400_000, [200_000], 2e-4, 8e-3, seed=3)
    short = call_pair("S_ref", save(tmp_path / "s.npz", {"chr1": (L, pos, np.zeros(pos.size), [])}), None,
                      ["chr1"], lmin=20_000)
    assert short.called is False and short.reason.startswith("not bimodal")
    assert "fewer than the 50" in short.reason and "pair S_ref" in short.reason and "0.40 Mb callable" in short.reason


L10 = 10_000_000


@pytest.mark.parametrize("rate", [2e-5, 5e-5, 1e-4, 2e-4, 1e-3, 1e-2])
def test_single_rate_is_refused(tmp_path, rate):
    """One SNV rate along a 10-Mb unit (near-identical lines, or two lines with no shared ancestry): no
    mosaic, whatever the rate."""
    pos, L = mosaic_pair(L10, [], rate, rate, seed=3)
    res = call_pair("one_ref", save(tmp_path / "x.npz", {"chr1": (L, pos, np.zeros(pos.size), [])}), None,
                    ["chr1"], lmin=20_000)
    assert res.called is False and res.reason.startswith("no mosaic of identical and divergent stretches found")
    assert len(res.blocks) == 0 and len(res.switches) == 0


def test_smooth_rate_gradient_is_refused(tmp_path):
    """A five-fold rise of the SNV rate along the unit (a diversity gradient, no identical blocks)."""
    rng = np.random.default_rng(7)
    x = np.arange(L10)
    pos = np.flatnonzero(rng.random(L10) < 2e-4 * (1 + 4 * x / L10))
    res = call_pair("grad_ref", save(tmp_path / "g.npz", {"chr1": (L10, pos, np.zeros(pos.size), [])}), None,
                    ["chr1"], lmin=20_000)
    assert res.called is False and res.reason.startswith("no mosaic of identical and divergent stretches found")


@pytest.mark.parametrize("lam_i,lam_d", [(1e-6, 5e-3), (1e-5, 1e-3), (1e-4, 1e-2)])
def test_mosaic_is_called(tmp_path, lam_i, lam_d):
    truth = list(range(1_000_000, L10, 1_000_000))
    pos, L = mosaic_pair(L10, truth, lam_i, lam_d, seed=5)
    res = call_pair("mos_ref", save(tmp_path / "m.npz", {"chr1": (L, pos, np.zeros(pos.size), [])}), None,
                    ["chr1"], lmin=20_000)
    assert res.called
    p = res.params
    v = p["v"]
    assert lam_i < v < lam_d and p["rate_i"] < v < p["rate_d"] and p["lam"] == [p["rate_i"], p["rate_d"]]
    assert abs(p["rate_d"] - lam_d) / lam_d < 0.2
    em = p["emission"]
    assert len(em["rates"]) == 2 * p["classes"] and p["classes"] == K.EMISSION_CLASSES[0] and em["class_switch"] == 1 / K.WINDOW_BP
    assert len(res.switches) == len(truth) and all(h == 1 for h in hits(res.switches, truth))


def test_em_cap_warns_once_and_only_for_called_pairs(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(K, "MIXTURE_MAX_ITER", 1)
    pos, L = mosaic_pair(L10, list(range(1_000_000, L10, 1_000_000)), 1e-4, 1e-2, seed=5)
    one, _ = mosaic_pair(L10, [], 1e-3, 1e-3, seed=3)
    with caplog.at_level(logging.WARNING, logger="xocall"):
        called = call_pair("mos_ref", save(tmp_path / "m.npz", {"chr1": (L, pos, np.zeros(pos.size), [])}), None,
                           ["chr1"], lmin=20_000)
        refused = call_pair("one_ref", save(tmp_path / "o.npz", {"chr1": (L10, one, np.zeros(one.size), [])}), None,
                            ["chr1"], lmin=20_000)
    moving = [r.getMessage() for r in caplog.records if "still moving" in r.getMessage()]
    assert called.called and not refused.called and called.params["em_converged"] is False
    assert len(moving) == 1 and moving[0].startswith("[mos_ref]")


def test_class_count_does_not_change_the_pair_call(tmp_path, monkeypatch):
    """Switches off the window grid put windows across junctions; such windows widen the window mixture's
    identical component until, with 5 classes, its top class reaches the divergent rate. Each state's rate
    classes are therefore fitted on windows inside its blocks: 3 and 5 classes find the same 12 switches."""
    rng = np.random.default_rng(3)
    truth = [int(x) for x in np.cumsum(rng.integers(100_000, 1_900_000, 12)) if x < L10 - 100_000]
    pos, L = mosaic_pair(L10, truth, 1e-6, 5e-3, seed=3)
    path = save(tmp_path / "k.npz", {"chr1": (L, pos, np.zeros(pos.size), [])})
    for k in (3, 5):
        monkeypatch.setattr(K, "EMISSION_CLASSES", (k,))
        res = call_pair("k_ref", path, None, ["chr1"], lmin=20_000)
        assert res.called and len(res.params["emission"]["rates"]) == 2 * k
        assert len(res.switches) == len(truth) == 12 and all(h == 1 for h in hits(res.switches, truth))


def _founder_line(L, seed, founders=3, dmean=8e-3, ri=2e-4):
    """A line that is a mosaic of unrelated founders (tracts of 500 kb on average) against one of them: identical to it
    in that founder's tracts, elsewhere divergent by a coalescence time drawn anew every 300 kb on average (exponential).
    Returns SNV positions and the places where the line enters or leaves the reference's founder."""
    rng = np.random.default_rng(seed)

    def cuts(mean):
        at = np.cumsum(rng.exponential(mean, int(3 * L / mean) + 10)).astype(int)
        return np.r_[0, at[at < L]]
    tract, age = cuts(500_000), cuts(300_000)
    who, t = rng.integers(0, founders, tract.size), rng.exponential(1, (age.size, founders))
    edge = np.union1d(tract, age)
    f = who[np.searchsorted(tract, edge, side="right") - 1]
    rate = np.where(f == 0, ri, ri + dmean * t[np.searchsorted(age, edge, side="right") - 1, f])
    size = np.diff(np.r_[edge, L])
    n = rng.poisson(rate * size)
    pos = np.repeat(edge, n) + (rng.random(n.sum()) * np.repeat(size, n)).astype(int)
    ident = f == 0
    return np.unique(pos).astype(np.int64), edge[1:][ident[1:] != ident[:-1]]


def test_switches_between_two_divergent_rates_are_flagged():
    """A line of three unrelated founders: where the divergence from the reference's founder is young the caller cuts a
    block of few SNVs out of divergent sequence. Most such switches are flagged, the real ones pass, and the share
    said to be real is near the true one. The number of rate classes is raised until the calls settle."""
    L, real, n, told, lost, flagged, false = 60_000_000, 0, 0, 0.0, 0, 0, 0
    for seed in (1, 3):
        pos, truth = _founder_line(L, seed)
        res = pairs._call_units("F_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
        assert res.called and res.params["classes"] in K.EMISSION_CLASSES
        sw, ok = res.switches, res.switches["filter"] == "PASS"
        assert (ok == (sw["prob"] >= 0.5)).all()
        assert res.params["flagged"] == (~ok).sum() and np.isclose(res.params["precision"], sw.prob[ok].mean())
        assert 0 < res.params["precision_lo"] < res.params["precision"] < res.params["precision_hi"] <= 1
        near = np.array([np.abs(truth - (a + b) / 2).min() < 20_000 for a, b in zip(sw.start, sw.end)])
        real, n, told = real + (near & ok).sum(), n + ok.sum(), told + sw.prob[ok].sum()
        lost, flagged, false = lost + (near & ~ok).sum(), flagged + (~ok).sum(), false + (~near).sum()
        ident = res.blocks[res.blocks.state == "I"]
        assert ((ident["filter"] == "PASS") == (ident["prob"] >= 0.5)).all()
    assert real / n > (real + lost) / (n + flagged) + 0.08 and abs(told - real) / n < 0.12
    assert flagged - lost >= 0.5 * false and lost < 0.1 * (real + lost)


def test_one_divergent_rate_flags_nothing():
    pos, truth = mosaic_pair(20_000_000, list(range(400_000, 20_000_000, 400_000)), 2e-4, 8e-3, seed=3)
    res = pairs._call_units("M_ref", [_one_unit(20_000_000, pos)], 20_000, 3.0, False)
    assert res.params["flagged"] == 0 and res.params["precision"] > 0.98 and (res.switches["filter"] == "PASS").all()
    assert len(res.switches) == 49 and res.params["classes"] == K.EMISSION_CLASSES[0]


def test_class_number_is_the_first_that_changes_little(monkeypatch):
    """The share of passing switches gone or new, the larger of the two, decides; the last number is taken with a
    warning when none settles."""
    a = [np.array([[100_000, 0], [300_000, 1], [500_000, 0]])]
    b = [np.array([[110_000, 0], [300_000, 0], [500_000, 0], [700_000, 1]])]
    assert pairs._changed(a, a, 20_000) == 0 and pairs._changed(a, b, 20_000) == 0.5
    assert pairs._changed(a, [np.zeros((0, 2), dtype=int)], 20_000) == 1
    pos, _ = mosaic_pair(10_000_000, list(range(500_000, 10_000_000, 500_000)), 2e-4, 8e-3, seed=3)
    for change, want, settled in (([0.2, 0.01], 5, True), ([0.2, 0.2, 0.2], 9, False)):
        left = list(change)
        monkeypatch.setattr(pairs, "_changed", lambda *x: left.pop(0))
        u = _one_unit(10_000_000, pos)
        fit = pairs._decode([(u.u, u.T, u.starts, u.cum)], np.log([2e-4, 8e-3]), np.array([0.1, 0.1]),
                            np.array([0.5, 0.5]), 20_000, 3.0, None)
        assert fit["classes"] == want and fit["settled"] == settled and not left


def _one_unit(L, pos):
    """One fully callable unit of length L with SNVs at pos."""
    from xocall.intervals import iv_cum
    s, e = np.array([0]), np.array([L])
    return pairs.Unit("chr1", "0", s, e, iv_cum(s, e), L, np.asarray(pos, dtype=np.int64))


def _block_rate_genome(L, blk, sd, mean, seed):
    """Divergent everywhere: SNV rate log-normal (SD sd log10) between blocks of blk bp, no identical part.
    Each block gets Poisson(rate x blk) SNVs at uniform positions."""
    rng = np.random.default_rng(seed)
    rates = [mean * 10 ** rng.normal(0, sd) for _ in range(L // blk)]
    pos = []
    for k, r in enumerate(rates):
        n = rng.poisson(r * blk)
        pos.append(rng.integers(k * blk, (k + 1) * blk, n))
    return np.unique(np.concatenate(pos)).astype(np.int64)


def test_divergent_everywhere_with_block_rates_is_refused(tmp_path):
    """100 Mb divergent everywhere with the rate varying (SD 0.5 log10) between 200-kb blocks: ten windows
    share each rate, so the windows are not independent observations, and the pair is not a mosaic."""
    L = 100_000_000
    pos = _block_rate_genome(L, 200_000, 0.5, 5e-3, seed=70_006)
    res = call_pair("blk_ref", save(tmp_path / "b.npz", {"chr1": (L, pos, np.zeros(pos.size), [])}), None, ["chr1"],
                    lmin=20_000)
    p = res.params
    assert not res.called and "LOD 3 needed" in res.reason
    assert 5 < p["tau"] < 20 and abs(p["n_eff"] - p["n_windows"] / p["tau"]) < 1e-6


def test_mosaic_decision_needs_lod_3():
    """20 Mb divergent everywhere, rate varying (SD 0.5 log10) between 100-kb blocks, drawn so that a few
    high-rate blocks form a second component: two components beat one at the effective number of windows,
    but not by LOD 3, the evidence asked of every block. The refusal gives the LOD and that number."""
    L = 20_000_000
    pos = _block_rate_genome(L, 100_000, 0.5, 1e-3, seed=70_106)
    res = pairs._call_units("blk20_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    p = res.params
    assert 0 < p["mosaic_lod"] < K.MOSAIC_MIN_LOD == 3.0
    assert abs(p["mosaic_lod"] - (p["bic_one_eff"] - p["bic_two_eff"]) / (2 * np.log(10))) < 1e-9
    assert not res.called and res.reason.startswith("no mosaic of identical and divergent stretches found")
    assert f"better than one by only LOD {np.floor(p['mosaic_lod'] * 10) / 10:.1f} (LOD 3 needed)" in res.reason
    assert f"1000 windows of 20000 callable bp count as {p['n_eff']:.0f} independent ones" in res.reason
    assert res.reason.count("divergent stretches") == 1 and "small genome" not in res.reason


def test_one_class_with_megabase_rate_blocks_is_refused():
    """100 Mb divergent everywhere, rate varying (SD 0.5 log10) between 1-Mb blocks: two classes split the
    blocks into low and high ones, but within each class the rate still changes block by block, so the
    5,000 windows count as about one per block and one class is the better account."""
    L = 100_000_000
    res = pairs._call_units("mb_ref", [_one_unit(L, _block_rate_genome(L, 1_000_000, 0.5, 2e-3, seed=11))], 20_000,
                            3.0, False)
    p = res.params
    assert not res.called and 50 < p["n_eff"] < 250 and p["mosaic_lod"] < 0
    assert "one class of SNV rate fits as well as two" in res.reason and "LOD 3 needed" in res.reason
    assert f"count as {p['n_eff']:.0f} independent ones" in res.reason


@pytest.mark.parametrize("L,truth,first,second", [
    (20_000_000, [8_000_000], 6e-3, 1e-4),                                   # one switch
    (100_000_000, [63_000_000], 5e-3, 1e-6),                                 # one, almost no SNV on one side
    (100_000_000, [40_000_000, 50_000_000], 1e-4, 6e-3),                     # one 10-Mb divergent segment
    (100_000_000, [40_000_000, 50_000_000], 6e-3, 1e-4),                     # one 10-Mb identical segment
    (100_000_000, [30_000_000, 32_000_000], 1e-5, 4e-3),                     # one 2-Mb heterozygous segment
    (20_000_000, [k * 20_000_000 // 6 for k in range(1, 6)], 6e-3, 1e-4)])   # six blocks
def test_mosaic_with_few_blocks_is_called(L, truth, first, second):
    """One switch, or one segment of the other state, is a mosaic: each state keeps its own rate, so the
    windows are independent given the state, however long the stretches are. first, second: SNV rates of
    alternate blocks."""
    pos, _ = mosaic_pair(L, truth, second, first, seed=9)
    res = pairs._call_units("few_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    assert res.called and res.params["n_eff"] > res.params["n_windows"] / 2
    assert hits(res.switches, truth) == [1] * len(truth) and len(res.switches) == len(truth)


def _cut_units(L, pos, bp):
    """The same sequence as contiguous units of bp on one chromosome (a contig-level assembly)."""
    from xocall.intervals import iv_cum
    out = []
    for k, a in enumerate(range(0, L, bp)):
        s, e = np.array([a]), np.array([min(L, a + bp)])
        u = pos[(pos >= a) & (pos < e[0])] - a
        out.append(pairs.Unit("chr1", str(k), s, e, iv_cum(s, e), int(e[0] - a), u))
    return out


def test_short_units_do_not_change_the_mosaic_decision():
    """Units of 100 kb, as a contig-level assembly gives: a genome divergent everywhere, its rate varying
    between 1-Mb blocks, is refused, and a mosaic is called with the switches that lie inside a unit."""
    L = 20_000_000
    for seed in range(4):
        pos = _block_rate_genome(L, 1_000_000, 0.5, 2e-3, seed=seed)
        assert not pairs._call_units("cut_ref", _cut_units(L, pos, 100_000), 20_000, 3.0, False).called
    truth = [2_050_000, 5_150_000, 9_250_000, 12_050_000, 17_350_000]
    pos, _ = mosaic_pair(L, truth, 1e-4, 6e-3, seed=2)
    res = pairs._call_units("mos_ref", _cut_units(L, pos, 100_000), 20_000, 3.0, False)
    assert res.called and hits(res.switches, truth) == [1] * 5 and len(res.switches) == 5


def _reference_pieces(L, pos, bp):
    """One sequence of L bp on a reference in pieces of bp: every piece is a reference sequence of its own."""
    return [x._replace(chrom=f"ctg{k}", starts=x.starts * 0, ends=x.ends - x.starts, cum=x.cum)
            for k, x in enumerate(_cut_units(L, pos, bp))]


def test_short_reference_pieces_cannot_tell():
    """20 Mb divergent everywhere with 1-Mb rate blocks, on a reference in 100-kb pieces: the rate is alike
    through every piece, so how far it stays alike cannot be seen. Taken as seen, the dependence leaves
    enough windows to call a mosaic; at the strongest dependence the pieces allow nothing is left. The same
    sequence in one piece is refused for what it is."""
    L = 20_000_000
    pos = _block_rate_genome(L, 1_000_000, 0.5, 2e-3, seed=5)
    res = pairs._call_units("ctg_ref", _reference_pieces(L, pos, 100_000), 20_000, 3.0, False)
    p = res.params
    assert p["mosaic_lod"] >= 3 and p["ashman_d"] >= 2             # what the pieces show would be a call
    assert not res.called and p["tau_max"] > 100 * p["tau"] and p["mosaic_lod_min"] < 3
    assert "cannot tell" in res.reason and "too short" in res.reason and "longer, scaffolded reference" in res.reason
    assert "100 kb" in res.reason
    whole = pairs._call_units("chr_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    assert not whole.called and "cannot tell" not in whole.reason


@pytest.mark.parametrize("bp", [100_000, 250_000, 500_000])
def test_mosaic_on_short_reference_pieces_is_called(bp):
    """With one rate per state nothing is left to depend on, also not beyond the pieces: the pair is called."""
    L = 20_000_000
    truth = [k * 700_000 + 30_000 for k in range(1, 28)]
    pos, _ = mosaic_pair(L, truth, 1e-4, 6e-3, seed=5)
    res = pairs._call_units("ctg_ref", _reference_pieces(L, pos, bp), 20_000, 3.0, False)
    assert res.called and res.params["mosaic_lod_min"] >= 3


@pytest.mark.parametrize("truth,chroms,n", [
    ([8_000_000], 1, 2), ([6_000_000, 12_000_000, 17_000_000], 1, 4),
    ([4_000_000, 8_000_000, 12_000_000, 16_000_000], 1, 5),
    ([10_000_000], 2, 2)])                                         # one chromosome of each state, no switch
def test_few_stretches_are_noted(truth, chroms, n, caplog):
    """A pair that fewer than five stretches explain carries a note, and the log shows it: one class of
    divergence whose rate changed at so few places would look the same."""
    L = 20_000_000
    pos, _ = mosaic_pair(L, truth, 1e-4, 6e-3, seed=9)
    units = [_one_unit(L, pos)] if chroms == 1 else _reference_pieces(L, pos, L // chroms)
    with caplog.at_level("INFO", logger="xocall"):
        res = pairs._call_units("few_ref", units, 20_000, 3.0, False)
    assert res.called and res.params["stretches"] == n
    places = "one place" if n == 2 else f"{n - 1} places"
    want = f"called on {n} stretches only: a change in SNV rate at {places} would look the same" if n < 5 else ""
    assert res.note == want
    assert (want in caplog.text) if want else ("would look the same" not in caplog.text)


def test_stretches_join_over_units_of_one_chromosome():
    """One switch in 20 Mb given as 1-Mb units of one chromosome is two stretches, not twenty."""
    L = 20_000_000
    pos, _ = mosaic_pair(L, [8_300_000], 1e-4, 6e-3, seed=9)
    res = pairs._call_units("few_ref", _cut_units(L, pos, 1_000_000), 20_000, 3.0, False)
    assert res.called and len(res.blocks) > 10 and res.params["stretches"] == 2 and res.note


def test_support_lod_changes_the_intervals_only():
    """A wider LOD drop widens the switch intervals and leaves blocks and their number as they are."""
    L = 20_000_000
    truth = [k * 700_000 + 30_000 for k in range(1, 28)]
    pos, _ = mosaic_pair(L, truth, 1e-4, 6e-3, seed=5)
    a, b, c = (pairs._call_units("x_ref", [_one_unit(L, pos)], 20_000, 3.0, False, **kw)
               for kw in ({}, dict(support_lod=K.SUPPORT_LOD), dict(support_lod=4.5)))
    pd.testing.assert_frame_equal(a.switches, b.switches)
    pd.testing.assert_frame_equal(a.blocks, c.blocks)
    assert c.params["support_lod"] == 4.5 and len(a.switches) == len(c.switches) == len(truth)
    assert (c.switches.start <= a.switches.start).all() and (c.switches.end >= a.switches.end).all()
    assert c.switches.width.median() > a.switches.width.median()


@pytest.mark.parametrize("fold", [4, 7])
def test_two_levels_of_divergence_cannot_tell(fold):
    """Two flat levels of divergence (introgressed segments, a low-diversity pericentromere) are two classes of
    rate, but the lower one lies too close below the other to be called identical. The message gives the
    contrast, what is needed and what else looks like this; asked for, the calls are still made."""
    L = 20_000_000
    truth = [k * 1_700_000 for k in range(1, 12)]
    pos, _ = mosaic_pair(L, truth, 1.5e-3, 1.5e-3 * fold, seed=4)
    res = pairs._call_units("two_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    p = res.params
    assert p["mosaic_lod"] >= 3 and not res.called and p["cannot_tell"]
    assert p["fold_lo"] < p["fold"] < p["fold_hi"] < 10 and abs(p["fold"] - fold) < 0.1 * fold
    assert f"{p['fold']:.1f}-fold" in res.reason and "at least 10-fold" in res.reason
    assert "cannot tell" in res.reason and "centromeres" in res.reason and "introgressed" in res.reason
    assert "too short" not in res.reason
    yes = pairs._call_units("two_ref", [_one_unit(L, pos)], 20_000, 3.0, False, call_uncertain=True)
    assert yes.called and hits(yes.switches, truth) == [1] * len(truth) and yes.reason == res.reason.split(" (pair ")[0]


@pytest.mark.parametrize("lam_i,lam_d", [(1e-4, 1.5e-3), (1e-4, 6e-3), (1e-6, 5e-3)])
def test_contrast_of_identical_sequence_is_enough(lam_i, lam_d):
    """Fifteen-fold and more, also where the identical side has almost no SNV."""
    L = 20_000_000
    pos, _ = mosaic_pair(L, [k * 1_700_000 for k in range(1, 12)], lam_i, lam_d, seed=4)
    res = pairs._call_units("far_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    assert res.called and res.params["fold_lo"] > 10 and not res.params["cannot_tell"]


def test_thin_contrast_is_decided_by_its_interval():
    """Twelve-fold with only 100 kb identical (about ten SNVs): the pair is called where the low end of the
    interval reaches 10, not where the estimate does, so most are left open rather than decided by noise."""
    L, between = 2_000_000, 0
    for seed in range(10):
        pos, _ = mosaic_pair(L, [900_000, 1_000_000], 1e-4, 1.2e-3, seed=seed)
        res = pairs._call_units("thin_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
        p = res.params
        if not p["mosaic_lod"] >= 3 or p["rate_i"] is None:
            continue
        assert res.called == (p["fold_lo"] >= 10)
        if not res.called:
            assert p["cannot_tell"] and "at least 10-fold" in res.reason
        between += p["fold_lo"] < 10 < p["fold"]
    assert between >= 3


def test_both_doubts_are_named():
    """Two levels of divergence on a reference in short pieces whose rate also varies: both reasons are given."""
    L = 20_000_000
    rng = np.random.default_rng(6)
    rate = np.repeat(np.where(np.arange(40) % 2, 8e-3, 2e-3), 25) * 10 ** np.repeat(rng.normal(0, 0.1, 200), 5)
    pos = np.unique(np.repeat(np.arange(1000), n := rng.poisson(rate * 20_000)) * 20_000
                    + rng.integers(0, 20_000, n.sum()))
    res = pairs._call_units("both_ref", _reference_pieces(L, pos, 100_000), 20_000, 3.0, False)
    assert res.params["mosaic_lod"] >= 3 and res.params["cannot_tell"] and not res.called
    assert "at least 10-fold" in res.reason and "too short" in res.reason
    assert f"by only LOD {np.floor(res.params['mosaic_lod_min'] * 10) / 10:.1f} if neighboring" in res.reason


def test_valley_and_convergence_of_the_mixture_used(tmp_path, monkeypatch, caplog):
    """params["v"] is the valley of the refitted mixture that decoding used (v_first: the first fit's), and
    a class-model fit stopped by its iteration cap is recorded and logged."""
    from xocall.genomes import caller as C
    truth = list(range(1_000_000, L10, 1_000_000))
    pos, L = mosaic_pair(L10, truth, 1e-4, 1e-2, seed=5)
    path = save(tmp_path / "m.npz", {"chr1": (L, pos, np.zeros(pos.size), [])})
    p = call_pair("mos_ref", path, None, ["chr1"], lmin=20_000).params
    ln10 = np.log(10)
    r = C._window_crossing(np.array(p["state_means"]) * ln10, (np.array(p["state_sds"]) * ln10) ** 2,
                           np.array(p["state_weights"]), K.WINDOW_BP)
    assert abs(p["v"] - r / K.WINDOW_BP) < 1e-15 and p["v_first"] is not None and p["converged"] is True
    fit = C.fit_class_model
    monkeypatch.setattr(C, "fit_class_model", lambda *a, **k: fit(*a, **{**k, "iters": 1}))
    with caplog.at_level(logging.WARNING, logger="xocall"):
        res = call_pair("mos_ref", path, None, ["chr1"], lmin=20_000)
    assert res.params["converged"] is False
    assert any("class-model fit" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("het", [[], [700_000], [100_000, 600_000, 1_100_000]])
def test_an_inbred_line_is_not_called_and_says_why(tmp_path, het):
    """The two copies of a line read from one copy differ at none to three sites: its within-sample pair is
    not called, the reason says it reads as an inbred line, and nothing stops."""
    rng = np.random.default_rng(3)
    L = 1_200_000
    hom = np.unique(rng.integers(0, L, 3_000))
    x = save(tmp_path / "s.npz", {"chr1": (L, hom, rng.integers(0, 4, hom.size), np.array(het, dtype=np.int64))})
    res = call_pair("S|S", x, None, ["chr1"], lmin=20_000, within=True)
    assert not res.called and "as in an inbred line" in res.reason and "(pair S|S: 1.20 Mb callable)" in res.reason


def test_a_refit_that_empties_a_class_is_not_called(monkeypatch):
    """When the windows left to refit the classes on (those without a switch) leave one class empty, or no
    window is left, the pair is not called and says so."""
    from xocall.genomes import caller as C
    pos, L = mosaic_pair(2_000_000, [500_000, 1_200_000], 2e-4, 8e-3, seed=4)
    units = [_one_unit(L, pos)]
    assert pairs._call_units("A|B", units, 20_000, 3.0, False).called
    n = np.r_[np.zeros(97, dtype=np.int64), 1, 0, 2]
    monkeypatch.setattr(C, "_inside_windows", lambda *a: (n, n * 0, np.arange(n.size) * 20_000))
    res = pairs._call_units("A|B", units, 20_000, 3.0, False)
    assert not res.called and "one of the two classes of SNV rate is left empty" in res.reason
    monkeypatch.setattr(C, "_inside_windows", lambda *a: (n[:0], n[:0], n[:0]))
    res = pairs._call_units("A|B", units, 20_000, 3.0, False)
    assert not res.called and "no window of 20000 callable bp lies inside a block" in res.reason


def _clusters(L, n, size, rate, seed, background=0.0):
    """n clusters of SNVs of size bp at rate, spread over [0, L), on a uniform background."""
    rng = np.random.default_rng(seed)
    at = np.sort(rng.choice(L // (4 * size), n, replace=False)) * 4 * size
    pos = [a + rng.integers(0, size, rng.poisson(rate * size)) for a in at]
    return np.unique(np.concatenate([*pos, rng.integers(0, L, rng.poisson(background * L))])).astype(np.int64)


def test_clustered_heterozygous_sites_are_not_two_haplotypes():
    """An inbred line whose reads from collapsed duplicates leave heterozygous sites in clusters of 2 to 6 kb, some in
    runs long enough for a block: refused, and the reason says why. The two haplotypes of an outbred plant, which
    differ over long stretches, are called at the same number of sites per heterozygous bp."""
    L = 40_000_000
    runs = [a + _clusters(60_000, 1, 15_000, 2e-2, a) for a in range(1_000_000, L, 4_000_000)]
    pos = np.unique(np.concatenate([_clusters(L, 800, 4_000, 2e-2, 1, 2e-6), *runs]))
    res = pairs._call_units("S|S", [_one_unit(L, pos)], 20_000, 3.0, True)
    assert not res.called and res.params["cause"] == K.CLUSTERS and res.params["divergent_in_blocks"] < 0.5
    assert "clusters of heterozygous sites" in res.reason and "duplicated sequence" in res.reason
    pos, _ = mosaic_pair(L, list(range(1_000_000, L, 1_000_000)), 2e-6, 2e-2, seed=1)
    res = pairs._call_units("F|F", [_one_unit(L, pos)], 20_000, 3.0, True)
    assert res.called and len(res.switches) == 39 and res.params["divergent_in_blocks"] > 0.99


@pytest.mark.parametrize("rate,background,mean,share", [(1.5e-3, 2e-5, 2_000_000, 0.4), (1e-3, 2e-5, 1_000_000, 0.7)])
def test_a_plant_heterozygous_at_few_sites_is_called(rate, background, mean, share):
    """A partly inbred plant (40% heterozygous in stretches of about 2 Mb) and an outbred one, of a population with little
    variation: called, whatever the reference differs by."""
    rng, at, pos = np.random.default_rng(8), 0, []
    while at < 100_000_000:
        size = int(rng.exponential(mean)) + 1
        r = rate if rng.random() < share else background
        pos.append(at + rng.integers(0, size, rng.poisson(r * size)))
        at += size
    res = pairs._call_units("S|S", [_one_unit(at, np.unique(np.concatenate(pos)))], 20_000, 3.0, True)
    assert res.called and not res.params["cannot_tell"] and res.params["flagged"] <= 0.1 * len(res.switches)


def test_short_stretches_do_not_lower_the_contrast():
    """Stretches of 30 to 50 kb at 40-fold contrast: most 20-kb windows lie across a switch, but the contrast is
    measured inside the blocks. The pair is called at a contrast near the true one."""
    for seed in range(3):
        edge = np.cumsum(np.random.default_rng(seed).uniform(30_000, 50_000, 200)).astype(int)
        pos, L = mosaic_pair(int(edge[-1]), edge[:-1].tolist(), 2e-4, 8e-3, seed=seed)
        res = pairs._call_units("short_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
        assert res.called and 25 < res.params["fold"] < 60
        assert len(res.switches) >= 0.95 * (edge.size - 1)


def _doubt(fold, lo, hi, n50, n=12, rate_d=8e-3, at_least=False):
    return pairs._contrast_doubt(dict(fold=fold, fold_lo=lo, fold_hi=hi, fold_at_least=at_least),
                                 dict(identical_n50=n50, divergent_n50=300_000), n, rate_d, 20_000, 3.0)


def test_a_contrast_in_doubt_names_its_cause():
    """Rates too close, stretches too short, too few SNVs, or too little sequence are told apart."""
    why, cause = _doubt(6, 4, 8, 300_000)
    assert cause == K.LOW_CONTRAST and "centromeres" in why
    why, cause = _doubt(14, 8, 25, 25_000)
    assert cause == K.SHORT_STRETCHES and "half of the identical sequence lies in stretches under 25 kb" in why
    assert "centromeres" not in why and "only 12 windows" in why
    why, cause = _doubt(14, 8, 25, 300_000, rate_d=2e-4)
    assert cause == K.FEW_SNVS and "about 4 SNVs per 20000 callable bp" in why
    assert _doubt(8, 8, np.nan, 300_000, at_least=True)[1] == K.FEW_SNVS
    why, cause = _doubt(14, 8, 25, 300_000)
    assert "Only 12 windows" in why and "centromeres" not in why
    for args in ((6, 4, 8, 300_000), (14, 8, 25, 25_000)):
        assert "at least 10-fold" in _doubt(*args)[0]


def test_long_runs_of_few_snvs_are_counted_without_a_call():
    """One class of divergence with three stretches ten-fold and more below it (200, 120 and 60 kb; the first over the
    edge of two units): no mosaic, and the two of 100 kb or more are counted."""
    L = 40_000_000
    rng = np.random.default_rng(4)
    keep = np.ones(L // 1000, dtype=bool)
    for a, size in ((19_900, 200), (30_000, 120), (35_000, 60)):
        keep[a:a + size] = False
    pos = np.unique(rng.integers(0, L, rng.poisson(5e-3 * L)))
    pos = pos[keep[pos // 1000]]
    for units in ([_one_unit(L, pos)], _cut_units(L, pos, 20_000_000)):
        res = pairs._call_units("far_ref", units, 20_000, 3.0, False)
        low = res.params["low_runs"]
        assert low["n"] == 2 and low["longest"] == 200_000 and low["bp"] == 320_000
    pos = np.unique(rng.integers(0, L, 400))                            # too few SNVs to say
    assert pairs.low_runs([_one_unit(L, pos)])["n"] is None


def test_too_few_snvs_are_named():
    """Two lines that differ at 2 SNVs per minimum block cannot show which blocks are identical."""
    L = 20_000_000
    pos = np.unique(np.random.default_rng(1).integers(0, L, int(1e-4 * L)))
    res = pairs._call_units("near_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
    assert not res.called and res.params["cause"] == K.FEW_SNVS and "about 2 SNVs per 20000 callable bp" in res.reason


def test_stretches_at_the_minimum_block_are_named():
    """Stretches of 15 to 25 kb at a 20-kb minimum block: every window holds some of both states. Refused, for that
    reason."""
    for seed in range(4):
        edge = np.cumsum(np.random.default_rng(seed).uniform(15_000, 25_000, 400)).astype(int)
        for lam_d in (2e-3, 2e-2):
            pos, L = mosaic_pair(int(edge[-1]), edge[:-1].tolist(), lam_d / 40, lam_d, seed=seed)
            res = pairs._call_units("tiny_ref", [_one_unit(L, pos)], 20_000, 3.0, False)
            assert not res.called and res.params["cause"] == K.SHORT_STRETCHES, res.reason
            assert "Its stretches are short (half of the" in res.reason


def test_two_levels_of_divergence_are_not_put_down_to_short_stretches():
    """Divergent everywhere, at two levels four-fold apart that change every 100 kb or more: refused for the contrast,
    not for the length of its stretches."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        rate = 4e-3 * np.where(np.repeat(rng.random(800) < 0.4, 5), 1 / 4, 1) * 10 ** rng.normal(0, 0.2, 4000)
        pos = np.concatenate([np.sort(rng.choice(20_000, rng.poisson(r * 2e4), replace=False)) + i * 20_000
                              for i, r in enumerate(rate)]).astype(np.int64)
        res = pairs._call_units("tiny_ref", [_one_unit(80_000_000, pos)], 20_000, 3.0, False)
        assert not res.called and res.params["cause"] == K.LOW_CONTRAST, res.reason
        assert "short" not in res.reason
