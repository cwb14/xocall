"""Two-state caller on synthetic units: planted identical/divergent mosaics, short blocks, switch
intervals, and the window-rate valley with its bimodality decision."""
import numpy as np
import pytest
from scipy.special import gammaln, ndtri

from xocall.genomes import _constants as K
from xocall.genomes import caller as C
from xocall.genomes import segment as G
from xocall.intervals import iv_cum
from xocall.simulate.genomes import mosaic_pair


def simulate(segments, lam_i=2e-5, lam_d=5e-3, seed=1):
    """segments: list of (length, label). Sorted SNV positions and total length."""
    rng = np.random.default_rng(seed)
    pos = []
    cur = 0
    for ln, lab in segments:
        rate = lam_d if lab else lam_i
        n = rng.poisson(rate * ln)
        pos.append(cur + rng.integers(0, ln, size=n))
        cur += ln
    return np.unique(np.concatenate(pos)).astype(np.int64), cur


def decode(u, T, emission, lmin, lod=3.0, starts=None, cum=None):
    """Blocks and switches of one unit (one callable interval from 0 unless starts and cum are given)."""
    starts, cum = (np.array([0]), np.array([0, T])) if starts is None else (starts, cum)
    model = C.segment_model(emission, lod)
    path = G.stretches(u, T, model)
    r = np.asarray(emission["rates"]).reshape(2, -1)
    v = np.sqrt(r[0].max() * r[1].min())                                      # between the classes of the two states
    st = C.describe_blocks(path, C.blocks(path, (u, T, starts, cum), lmin, v), u, T, starts, cum, model, lmin)
    return st, C.switches_from_blocks(st, u, starts, cum)


def call(u, T, lmin=30000):
    return decode(u, T, _emission(-4.7, 0.1, -2.3, 0.1), lmin)


def test_planted_switch():
    u, T = simulate([(500_000, 1), (800_000, 0), (300_000, 1)])
    st, sw = call(u, T)
    assert [b["lab"] for b in st] == [1, 0, 1]
    assert len(sw) == 2
    assert sw[0]["start"] - 5000 < 500_000 < sw[0]["end"] + 5000
    assert sw[1]["start"] - 5000 < 1_300_000 < sw[1]["end"] + 5000
    assert sw[0]["ori"] == "D>I" and sw[1]["ori"] == "I>D"


def test_uniform_no_switch():
    u, T = simulate([(2_000_000, 1)], seed=3)
    st, sw = call(u, T)
    assert len(sw) == 0
    u, T = simulate([(2_000_000, 0)], seed=4)
    st, sw = call(u, T)
    assert len(sw) == 0


def test_short_block_removed():
    u, T = simulate([(500_000, 1), (5_000, 0), (500_000, 1)], seed=5)
    st, sw = call(u, T, lmin=30000)
    assert len(sw) == 0


def test_interval_covers_truth_often():
    """The switch interval is the junction's 1.5-LOD support interval: it holds the planted junction (first
    base of the new state) in at least 90% of 100 clean switches (95% expected; binomial SE 2%)."""
    inside = 0
    for k in range(50):
        u, T = simulate([(200_000, 1), (200_000, 0), (200_000, 1)], seed=100 + k)
        st, sw = call(u, T)
        assert len(sw) == 2
        inside += sum(w["start"] <= t < w["end"] for w, t in zip(sw, (200_000, 400_000)))
    assert inside >= 90


def test_callable_mapping():
    starts = np.array([100, 500], dtype=np.int64)
    ends = np.array([200, 600], dtype=np.int64)
    cum = iv_cum(starts, ends)
    assert C.to_callable(np.array([150, 500]), starts, cum).tolist() == [50, 100]
    assert C.to_ref(np.array([50, 100, 199]), starts, cum).tolist() == [150, 500, 599]


def test_valley_two_modes():
    units = []
    for k in range(40):
        u, T = simulate([(400_000, 1), (400_000, 0)] * 2, lam_i=5e-5, lam_d=7e-3, seed=k)
        units.append((u, T))
    v, info = C.valley(units, K.WINDOW_BP)
    assert 5e-5 < v < 7e-3  # inside the gap between the two rates
    assert info["bimodal"]


def test_valley_bimodal():
    units = [mosaic_pair(1_000_000, [250_000, 500_000, 750_000], 2e-4, 8e-3, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] is True
    assert 2e-4 < v < 8e-3
    lo, hi = info["means"]
    assert abs(lo - np.log10(2e-4)) < 0.15 and abs(hi - np.log10(8e-3)) < 0.15
    assert abs(sum(info["weights"]) - 1) < 1e-9 and len(info["sds"]) == 2


def test_valley_unimodal_refuses():
    units = [mosaic_pair(1_000_000, [], 5e-3, 5e-3, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] is False


def test_valley_identical_windows_refuses():
    u = np.arange(0, 2_000_000, 20_000, dtype=np.int64) + 5     # exactly one SNV in every window
    v, info = C.valley([(u, 2_000_000)], K.WINDOW_BP)
    assert info["bimodal"] is False and np.isnan(v) and "same SNV rate" in info["reason"]


def test_valley_too_few_windows_refuses():
    units = [mosaic_pair(200_000, [100_000], 2e-4, 8e-3, seed=1)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] is False and np.isnan(v)
    assert "window" in info["reason"]


def test_valley_is_where_a_window_looks_like_either_state():
    """v is the SNV count per window of W callable bases at which the two components' weighted predictive
    (Poisson-log-normal) probabilities are equal, per bp. With switches on window edges both states have a
    single rate and v is the two-rate Poisson boundary (lam_d - lam_i) / ln(lam_d / lam_i) (measured 5%
    below it: the divergent component keeps a small spread). Windows that straddle switches widen the
    divergent component; the crossing is then checked against an independent integration."""
    lam_i, lam_d = 2e-4, 8e-3
    units = [mosaic_pair(1_000_000, [240_000, 500_000, 760_000], lam_i, lam_d, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] and abs(v - (lam_d - lam_i) / np.log(lam_d / lam_i)) / v < 0.1
    units = [mosaic_pair(1_000_000, [250_000, 500_000, 750_000], lam_i, lam_d, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    W = K.WINDOW_BP
    mu, sd = np.array(info["means"]) * np.log(10), np.array(info["sds"]) * np.log(10)
    w = np.array(info["weights"])
    r = np.linspace(-15, 0, 300_001)

    def pred(n, k):
        lam = W * np.exp(r)
        f = np.exp(n * np.log(lam) - lam - gammaln(n + 1) - (r - mu[k]) ** 2 / (2 * sd[k] ** 2)) / (sd[k] * np.sqrt(2 * np.pi))
        return w[k] * f.sum() * (r[1] - r[0])
    lo, hi = int(np.floor(v * W)), int(np.ceil(v * W))
    assert pred(lo, 0) > pred(lo, 1) and pred(hi, 1) > pred(hi, 0)


def test_valley_does_not_hinge_on_the_sd_bound(monkeypatch):
    """Both components of a single-rate mosaic fit at their SD bound; the valley must not move with it."""
    units = [mosaic_pair(1_000_000, [250_000, 500_000, 750_000], 2e-4, 8e-3, seed=s) for s in range(10)]
    vs = []
    for sd in (0.003, 0.01, 0.03):
        monkeypatch.setattr(K, "MIXTURE_MIN_SD", sd)
        vs.append(C.valley(units, K.WINDOW_BP)[0])
    assert (max(vs) - min(vs)) / min(vs) < 0.01


def test_valley_converged_values():
    """Same windows as test_valley_bimodal, fitted as counts to convergence from the two-means start. The
    identical component has a single rate, so its SD sits at MIXTURE_MIN_SD."""
    units = [mosaic_pair(1_000_000, [250_000, 500_000, 750_000], 2e-4, 8e-3, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert abs(v - V_CONVERGED) / v < 1e-6
    assert np.allclose(info["means"], [-3.7053719157456086, -2.120174324487087], atol=1e-6)
    assert np.allclose(info["sds"], [K.MIXTURE_MIN_SD / np.log(10), 0.0656346361609556], atol=1e-6)
    assert np.allclose(info["weights"], [0.48, 0.52], atol=1e-6)
    assert info["converged"] and info["ashman_d"] > 30 and info["n_windows"] == info["n_windows_all"] == 500


V_CONVERGED = 1.376669577223686e-3
V_STOPPING = 7.834413589570656e-4


def test_valley_does_not_depend_on_em_stopping(monkeypatch):
    """Windows straddling 50-kb blocks; the identical component runs to its SD bound, where EM steps alone
    (stopped at 1e-6, no quasi-Newton finish) leave the valley 1.3% off. The valley must equal the fully
    converged one to four significant digits."""
    units = [mosaic_pair(2_000_000, list(range(50_000, 2_000_000, 50_000)), 3e-4, 3e-3, seed=s) for s in range(20)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] and info["converged"]
    monkeypatch.setattr(K, "MIXTURE_TOL", 1e-14)
    monkeypatch.setattr(K, "MIXTURE_MAX_ITER", 100_000)
    v_full, _ = C.valley(units, K.WINDOW_BP)
    assert abs(v - v_full) / v_full < 1e-4
    assert abs(v_full - V_STOPPING) / v_full < 1e-5


def test_window_counts_keep_empty_windows():
    """Windows with no SNV are data: a mosaic whose identical rate leaves most of its windows empty still
    has its identical component fitted near the planted rate."""
    units = [mosaic_pair(2_000_000, [500_000, 1_000_000, 1_500_000], 1e-5, 5e-3, seed=s) for s in range(10)]
    v, info = C.valley(units, K.WINDOW_BP)
    assert info["bimodal"] and info["n_windows_snv"] < info["n_windows"]
    assert abs(info["means"][0] - np.log10(1e-5)) < 0.2 and abs(info["means"][1] - np.log10(5e-3)) < 0.05


def _gapped_unit(pieces, lam, seed):
    """Callable pieces [(start, end, rate)] of one unit with gaps between them, SNVs at each piece's rate.
    Returns (u, T, starts, cum)."""
    rng = np.random.default_rng(seed)
    starts = np.array([a for a, _, _ in pieces], dtype=np.int64)
    ends = np.array([b for _, b, _ in pieces], dtype=np.int64)
    pos = np.concatenate([np.sort(rng.choice(np.arange(a, b), rng.poisson(r * (b - a)), replace=False))
                          for a, b, r in pieces]).astype(np.int64)
    cum = iv_cum(starts, ends)
    return np.unique(C.to_callable(pos, starts, cum)), int(cum[-1]), starts, cum


def _blocks_of(pieces, seed=4, lmin=20_000):
    u, T, starts, cum = _gapped_unit(pieces, None, seed)
    return decode(u, T, _emission(-5.0, 0.1, -2.3, 0.1), lmin, starts=starts, cum=cum)[0]


def test_min_block_counts_callable_bases():
    """The minimum block is counted in callable bases: gaps in the callable sequence add nothing to it, wherever
    they lie. extent (which the recombination clock uses) adds the gaps to what a block holds beyond it."""
    D, I = 5e-3, 1e-5
    # a 6-kb SNV-free island between 40-kb gaps inside a divergent stretch: no identical block
    assert [b["lab"] for b in _blocks_of([(0, 500_000, D), (540_000, 546_000, I), (586_000, 1_086_000, D)])] == [1]
    # three SNV-free islands of 3 kb over 70 kb: 9 kb are not 20 kb; of 8 kb they are
    for size, want in ((3_000, [1]), (8_000, [1, 0, 1])):
        at = [500_000, 533_500, 567_000]
        st = _blocks_of([(0, 500_000, D), *((a, a + size, I) for a in at), (567_000 + size, 1_070_000, D)])
        assert [b["lab"] for b in st] == want
    b = st[1]
    assert b["T"] < 26_000 and b["span"] > 70_000 and b["lod"] >= 6
    assert abs(b["extent"] - (20_000 + (b["T"] - 20_000) * b["span"] / b["T"])) <= 1
    # a divergent stretch is measured on the reference: 16 kb compared over 70 kb are a block, 16 kb in one piece are not
    at = [500_000, 527_000, 554_000, 566_000]
    st = _blocks_of([(0, 480_000, I), *((a, a + 4_000, D) for a in at), (590_000, 1_070_000, I)])
    assert [b["lab"] for b in st] == [0, 1, 0] and st[1]["T"] < 20_000 and st[1]["extent"] == 20_000
    assert [b["lab"] for b in _blocks_of([(0, 480_000, I), (480_000, 496_000, D), (496_000, 1_070_000, I)])] == [0]


def test_mosaic_pair_starts_divergent():
    u, T = mosaic_pair(400_000, [200_000], 1e-5, 1e-2, seed=2)
    assert T == 400_000 and u.dtype == np.int64 and np.all(np.diff(u) > 0)
    assert (u < 200_000).sum() > 10 * (u >= 200_000).sum()


def _emission(mu_i, sd_i, mu_d, sd_d, n=None, v=None):
    """Class emission model from log10 rate components; v: the valley (halfway between their means)."""
    ln10 = np.log(10)
    return C.emission_model(np.array([mu_i, mu_d]) * ln10, (np.array([sd_i, sd_d]) * ln10) ** 2,
                            10 ** ((mu_i + mu_d) / 2) if v is None else v, K.WINDOW_BP, n)


def _hetero_unit(seed=3):
    """I blocks at 1e-5 and D blocks at 6e-3, 3e-3, 1.5e-3 and 6e-3 SNVs/bp (200 kb each)."""
    r = np.random.default_rng(seed)
    rates = [6e-3, 1e-5, 3e-3, 1e-5, 1.5e-3, 1e-5, 6e-3]
    u = np.concatenate([k * 200_000 + np.flatnonzero(r.random(200_000) < x) for k, x in enumerate(rates)])
    return u.astype(np.int64), 200_000 * len(rates)


def _class_call(u, T, em, lmin=20_000):
    return decode(u, T, em, lmin)


def test_class_model_calls_a_low_rate_divergent_block():
    """A divergent block at 1.5e-3 SNVs/bp, inside the divergent component's spread (log10 mean -2.5, SD
    0.3), is divergent, and every switch interval lies within 2 kb of its planted junction."""
    u, T = _hetero_unit()
    st, sw = _class_call(u, T, _emission(-5.0, 0.3, -2.5, 0.3))
    assert [b["lab"] for b in st] == [1, 0, 1, 0, 1, 0, 1]
    for w, t in zip(sw, range(200_000, T, 200_000)):
        assert w["start"] - 2000 <= t < w["end"] + 2000


def test_class_count_does_not_change_the_calls():
    """3, 4 and 5 classes per state give the same blocks, with switch intervals that overlap."""
    u, T = _hetero_unit(seed=8)
    calls = [_class_call(u, T, _emission(-5.0, 0.3, -2.5, 0.3, n=k)) for k in (3, 4, 5)]
    labs = [[b["lab"] for b in st] for st, _ in calls]
    assert labs[0] == labs[1] == labs[2]
    for a, b in zip(calls[0][1], calls[2][1]):
        assert a["start"] < b["end"] and b["start"] < a["end"]


def test_emission_model_classes():
    em = _emission(-4.0, 0.2, -2.0, 0.4, n=5, v=1e-3)
    r, w, s = (np.asarray(em[k]) for k in ("rates", "weights", "state"))
    assert r.size == 10 and (s == np.repeat([0, 1], 5)).all() and em["class_switch"] == 1 / K.WINDOW_BP
    np.testing.assert_allclose([w[:5].sum(), w[5:].sum()], 1.0)
    np.testing.assert_allclose(np.log10(r[[2, 7]]), [-4.0, -2.0])
    assert r[4] > r[0] and r[9] / r[5] > r[4] / r[0]


def test_no_class_lies_on_the_other_states_side_of_the_valley():
    """A wide identical component (windows across switches widen it) has a node among the divergent rates. It is
    put at the valley; with it left there the identical state explains divergent stretches."""
    em = _emission(-4.0, 0.76, -2.7, 0.04, v=1.25e-3)
    free = _emission(-4.0, 0.76, -2.7, 0.04, v=1.0)
    r = np.asarray(em["rates"])
    assert max(free["rates"][:3]) > 1.8e-3 and r[:3].max() == 1.25e-3 and r[3:].min() >= 1.25e-3
    u, T = simulate([(150_000, 1), (90_000, 0), (80_000, 1), (60_000, 0), (400_000, 1)], 1e-4, 2e-3, seed=2)
    assert [b["lab"] for b in decode(u, T, em, 20_000)[0]] == [1, 0, 1, 0, 1]
    free["rates"][3:] = em["rates"][3:]
    assert len(decode(u, T, free, 20_000)[0]) < 5


def test_a_long_identical_stretch_among_short_ones_stays():
    """A 470-kb stretch at 1e-4 whose surroundings change state every 3 to 15 kb: the short stretches have no
    block of their own, and whatever state their place is given, the long one is an identical block."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        side = [[(int(x), k % 2) for k, x in enumerate(rng.integers(3_000, 15_000, 41))] for _ in range(2)]
        a = sum(x for x, _ in side[0])
        u, T = simulate([*side[0], (470_000, 0), *((x, 1 - k) for x, k in side[1])], 1e-4, 8e-3, seed=seed)
        st = decode(u, T, _emission(-3.9, 0.4, -2.15, 0.3), 20_000)[0]
        over = [b for b in st if b["s"] < a + 400_000 and b["e"] > a + 70_000]
        assert [b["lab"] for b in over] == [0] and all(b["lod"] >= 3 for b in st)


def test_long_stretches_at_low_divergence_are_kept():
    """200-kb stretches at 5e-4 against 1e-5 (a divergent 20 kb holds ten SNVs): every switch is found."""
    for seed in range(5):
        u, T = simulate([(200_000, k % 2) for k in range(10)], 1e-5, 5e-4, seed=seed)
        st, sw = decode(u, T, _emission(-5.0, 0.1, -3.3, 0.1), 20_000)
        assert len(sw) == 9 and min(b["lod"] for b in st) > 10
        assert max(abs(b["s"] - 200_000 * k) for k, b in enumerate(st)) < 20_000


def _places(n_win, seq=0, start=0, step=K.WINDOW_BP):
    """Chromosome code and reference midpoint of n_win consecutive windows, one every step reference bases."""
    return np.full(n_win, seq), start + step * np.arange(n_win) + step // 2


def _ancestry_blocks(rng, rate, older, mean_older=150_000, v=2e-3, m=2e-4):
    """SNVs, callable bases, length beyond the 20-kb minimum, cut, for recent blocks at the rates given (mean length
    400 kb) and older ones at rates spread evenly between m and v."""
    r = np.r_[rate, rng.uniform(m, v, older)]
    extra = np.r_[rng.exponential(400_000, len(rate)), rng.exponential(mean_older, older)]
    size = extra + 20_000
    return rng.poisson(r * size), size, extra, np.zeros(len(r), dtype=bool)


def _p_recent(x, m=2e-4, sd=0.5, v=2e-3):
    return C.p_recent(*x, C.fit_ancestry(*x, np.log(m), sd ** 2, v))


def test_blocks_of_older_ancestry_are_told_from_the_peak():
    """40 recent blocks at 2e-4 and 40 older ones at rates spread from there up to the boundary: the recent ones keep a
    high chance, those well above the peak get a low one, and the mean chance of the blocks kept is the share of
    recent ones among them, within 10 points. Order does not matter."""
    rng = np.random.default_rng(21)
    kept, real, told = [], [], []
    for _ in range(10):
        x = _ancestry_blocks(rng, np.full(40, 2e-4), 40)
        p = _p_recent(x)
        assert (p[:40] >= 0.5).mean() > 0.85 and (p[40:] >= 0.5).mean() < 0.3
        o = rng.permutation(80)
        np.testing.assert_allclose(_p_recent(tuple(a[o] for a in x)), p[o], atol=1e-3)
        k = p >= 0.5
        kept.append(k.sum()), real.append(k[:40].sum()), told.append(p[k].sum())
    assert abs(sum(real) - sum(told)) / sum(kept) < 0.1


def test_the_range_of_the_real_share():
    """The range holds the fitted share, is narrow for a clean peak, wider with fewer blocks of mixed ancestry, and a
    random search of the same parameters within the same likelihood finds nothing outside it."""
    def ends(x, v=2e-3, m=2e-4, sd=0.3):
        test = C.fit_ancestry(*x, np.log(m), sd ** 2, v)
        p = C.p_recent(*x, test)
        w = (p >= 0.5).astype(int)
        return C.real_range(*x, np.log(m), sd ** 2, test, w), float(p[p >= 0.5].mean()), test, w
    rng = np.random.default_rng(5)
    (lo, hi), p, _, _ = ends(_ancestry_blocks(rng, np.full(80, 2e-4), 0))
    assert 0.9 < lo <= p <= hi <= 1
    x = _ancestry_blocks(rng, np.full(12, 2e-4), 12)
    (lo2, hi2), p, test, w = ends(x)
    assert lo2 <= p <= hi2 and hi2 - lo2 > hi - lo
    n, T, extra, cut = (np.asarray(a, dtype=float) for a in x)
    size = max(extra.sum() / max((1 - cut).sum(), 1), 1.0)
    best = C._ancestry_ll(n, T, extra, 1 - cut, np.log(2e-4), 0.09, size, test)[0]
    for _ in range(2000):
        z = rng.normal(size=5) * rng.choice([0.1, 0.5, 1.0])
        t = dict(test, share=1 / (1 + (1 / test["share"] - 1) * np.exp(z[0])), mean=min(test["mean"] + z[1], np.log(1.9e-3)),
                 var=max(test["var"] * np.exp(z[2]), K.MIXTURE_MIN_SD ** 2), length=test["length"] * np.exp(z[3]))
        t["length_older"] = min(test["length_older"] * np.exp(z[4]), t["length"])
        if C._ancestry_ll(n, T, extra, 1 - cut, np.log(2e-4), 0.09, size, t)[0] >= best - K.RANGE_LOD * np.log(10):
            assert lo2 - 0.02 <= np.average(C.p_recent(*x, t), weights=w) <= hi2 + 0.02


@pytest.mark.parametrize("rates", [[2e-4], [1e-4, 4e-4], [1e-4, 3e-4, 6e-4]])
def test_recent_ancestry_of_several_ages_is_not_flagged(rates):
    """Recent ancestry of one, two or three ages (up to six-fold apart) makes a broad peak, not a spread up to the
    boundary: nearly every block is kept, whether a pair has 60 blocks or 6."""
    rng = np.random.default_rng(22)
    for n in (60, 6):
        kept = [(_p_recent(_ancestry_blocks(rng, rng.choice(rates, n), 0)) >= 0.5).mean() for _ in range(10)]
        assert np.mean(kept) > 0.95


def test_one_identical_block_is_judged_by_the_windows():
    """With a single identical block the peak is that of the window mixture: at its rate the block is kept."""
    for n in (0, 60, 100):
        assert _p_recent((np.array([n]), np.array([300_000]), np.array([280_000]), np.array([True])))[0] > 0.5


def test_a_block_that_looks_like_the_other_state_is_doubtful():
    """Three short identical stretches among divergent ones add up to an identical block whose whole rate lies above the
    boundary: its chance is 0."""
    st = np.array([(0, 100, 1), (100, 112, 0), (112, 120, 1), (120, 132, 0), (132, 200, 1)], dtype=np.int64) * [1_000, 1_000, 1]
    cur = np.array([(0, 100, 1), (100, 132, 0), (132, 200, 1)], dtype=np.int64) * [1_000, 1_000, 1]
    u = np.r_[np.arange(0, 100_000, 200), np.linspace(112_000, 119_999, 100).astype(int),
              np.arange(132_000, 200_000, 200)]
    test = dict(share=0.9, mean=np.log(1e-4), var=0.1, length=1e5, length_older=1e5, v=2e-3, blocks=20)
    np.testing.assert_array_equal(C.own_counts(st, cur, u), ([500, 0, 340], [100_000, 24_000, 68_000]))
    assert C.block_doubts(st, cur, u, 20_000, 2e-3, test).tolist() == [1.0, 0.0, 1.0]
    u = u[(u < 112_000) | (u >= 120_000)]
    p = C.block_doubts(st, cur, u, 20_000, 2e-3, test)
    assert p[0] == p[2] == 1 and p[1] > 0.5


def test_autocorr_time_counts_blocks_of_shared_rate():
    """Windows that share one value over blocks of B windows have an integrated autocorrelation time near B
    (1 + 2 sum_t (1 - t/B) = B); independent windows have about 1. 30,000 windows on two chromosomes hold
    1,200 blocks at B = 25, enough for a 5% standard error."""
    (c1, p1), (c2, p2) = _places(20_000, 0), _places(10_000, 1)
    for B in (1, 5, 10, 25):
        rng = np.random.default_rng(B)
        y = np.r_[np.repeat(rng.normal(size=20_000 // B), B), np.repeat(rng.normal(size=10_000 // B), B)]
        tau, _ = C.autocorr_time(y, np.r_[c1, c2], np.r_[p1, p2])
        assert 1.0 <= tau < 1.3 if B == 1 else 0.8 * B < tau < 1.2 * B


def test_autocorr_time_lags_are_reference_distances():
    """The lag of two windows is their distance on the reference: the order of the windows does not matter,
    neighbors in different units count, and where only part of the sequence is callable tau still counts
    windows (a 1-Mb block with 3 in 10 of its 20-kb windows callable holds 15 of them)."""
    rng = np.random.default_rng(1)
    c, p = _places(20_000)
    y = np.repeat(rng.normal(size=400), 50)
    whole = C.autocorr_time(y, c, p)[0]
    assert 40 < whole < 60
    o = rng.permutation(y.size)
    assert abs(C.autocorr_time(y[o], c[o], p[o])[0] - whole) < 1e-6
    k = np.sort(rng.choice(y.size, 6_000, replace=False))
    assert 12 < C.autocorr_time(y[k], c[k], p[k])[0] < 18


def test_autocorr_time_of_whole_sequence_offsets():
    """Sequences that differ in level and are constant inside (one value per chromosome of 100 windows) count
    once each: tau is 100. Nothing is assumed beyond the end of a sequence."""
    y = np.repeat(np.random.default_rng(2).normal(size=500), 100)
    tau, _ = C.autocorr_time(y, np.arange(y.size) // 100, _places(y.size)[1])
    assert abs(tau - 100) < 1


def _residual_tau(rate, seed):
    """Mixture fit of windows with the given true rates (per bp), and tau of its within-state residuals."""
    n = np.random.default_rng(seed).poisson(np.asarray(rate) * K.WINDOW_BP)
    _, (_, mu, s2, w, _) = C._fit_counts(n.astype(float), np.full(n.size, float(K.WINDOW_BP)))
    y = C.state_residuals(n, mu, s2, w)
    return y, C.autocorr_time(y, *_places(n.size))[0]


def test_state_residuals_leave_only_dependence_the_states_do_not_explain():
    """The two states explain their own blocks: two long stretches of one rate each leave independent
    residuals even where the identical one has almost no SNV, with no step between the stretches. A rate
    that varies within a state over blocks of 20 windows stays visible as dependence."""
    for lam_i in (1e-6, 1e-4):
        y, tau = _residual_tau(np.repeat([lam_i, 5e-3], 2_500), seed=3)
        assert tau < 1.5 and abs(y[:2_500].mean() - y[2_500:].mean()) < 0.03
    vary = 5e-3 * 10 ** np.repeat(np.random.default_rng(5).normal(0, 0.2, 125), 20)
    _, tau = _residual_tau(np.r_[np.full(2_500, 1e-4), vary], seed=4)
    assert 7 < tau < 20          # half of the windows carry blocks of 20, the other half are independent


def test_valley_decides_on_effective_windows():
    """The one- versus two-component decision counts N_eff = N / tau independent windows: both
    log-likelihoods are scaled by N_eff / N and the BIC penalty uses N_eff."""
    rng = np.random.default_rng(2)
    u = np.flatnonzero(rng.random(4_000_000) < np.repeat(1e-3 * 10 ** rng.normal(0, 0.5, 20), 200_000))
    v, info = C.valley([(u.astype(np.int64), 4_000_000)])
    N, tau, ne = info["n_windows"], info["tau"], info["n_eff"]
    assert tau > 3 and abs(ne - N / tau) < 1e-9
    f = ne / N
    assert abs(info["bic_one_eff"] - (f * (info["bic_one"] - 2 * np.log(N)) + 2 * np.log(ne))) < 1e-6
    assert abs(info["bic_two_eff"] - (f * (info["bic_two"] - 5 * np.log(N)) + 5 * np.log(ne))) < 1e-6
    assert abs(info["mosaic_lod"] - (info["bic_one_eff"] - info["bic_two_eff"]) / (2 * np.log(10))) < 1e-9


def test_worst_autocorr_time():
    """The strongest dependence that sequences of S windows allow: offsets of whole sequences may be shared
    with every other sequence (all N windows one draw); without dependence inside, none is assumed beyond; one
    sequence has no other to share with."""
    rng = np.random.default_rng(12)
    seq = np.repeat(np.arange(200), 5)
    y = np.repeat(rng.normal(0, 1, 200), 5)
    tau, size = C.worst_autocorr_time(y - y.mean(), seq)
    assert size == 5 and 900 < tau <= 1000
    flat = [C.worst_autocorr_time(rng.normal(0, 1, 1000), seq)[0] for _ in range(50)]
    assert np.median(flat) < 25 and max(flat) < 120               # sampling error of the correlation, times N
    one = rng.normal(0, 1, 1000)
    assert C.worst_autocorr_time(one - one.mean(), np.zeros(1000, dtype=int)) == (1.0, 1000.0)


def test_worst_autocorr_time_is_at_most_the_window_count():
    """Two sequences with an offset of their own among thousands of one-window sequences near zero: their mean
    product exceeds the mean square, but N windows cannot count as less than one."""
    y = np.r_[np.ones(100), -np.ones(100), np.full(2000, 0.01)]
    seq = np.r_[np.zeros(100), np.ones(100), np.arange(2, 2002)].astype(int)
    assert C.worst_autocorr_time(y, seq)[0] == y.size


def test_class_contrast():
    """Fold between the typical rates of the two classes, with a 95% interval that holds the true one when the
    rates vary within the classes, and that widens with the dependence between windows."""
    W, N, hold = K.WINDOW_BP, 400, []
    mu, sd = np.log([2e-4, 4e-3]), np.array([0.3, 0.4])
    for seed in range(40):
        rng = np.random.default_rng(seed)
        k = rng.integers(0, 2, N)
        n = rng.poisson(W * np.exp(rng.normal(mu[k], sd[k])))
        m, s2, w = C._fit_counts(n.astype(float), np.full(N, float(W)))[1][1:4]
        fold, lo, hi = C.class_contrast(n, m, s2, w, 1.0, W)
        assert lo < fold < hi
        hold.append(lo <= 20 <= hi)
    assert sum(hold) >= 35                                                    # 38 expected, 35 or more in 97%
    # four times fewer independent windows: about twice as wide
    _, lo4, hi4 = C.class_contrast(n, m, s2, w, 4.0, W)
    assert 1.8 * np.log(hi / lo) < np.log(hi4 / lo4) < 2.2 * np.log(hi / lo)
    z = ndtri((1 + K.CONTRAST_CONFIDENCE) / 2)
    snv = (C._class_table(int(n.max()), m, s2, w, W)[1][n] * n[:, None]).sum(axis=0)
    by_hand = 2 * z * np.sqrt((s2 / (N * w) + 1 / snv).sum())                  # spread between windows and counting noise
    assert 0.95 * by_hand < np.log(hi / lo) < 1.1 * by_hand
    n = np.r_[np.zeros(50, dtype=int), rng.poisson(100, 50)]                  # no SNV in the identical class
    f = C._fit_counts(n.astype(float), np.full(100, float(W)))[1]
    none = C.class_contrast(n, *f[1:4], 1.0, W)
    assert none[1] > 100 and np.isnan(none[2])                                # a least contrast, no greatest


def test_contrast_interval_when_most_identical_windows_are_empty():
    """An identical class at 0.6 SNVs per window, its rate varying: its median trades against its spread, and the interval
    must hold the true 9-fold contrast, which an interval at the fitted spread (the low end near the fitted contrast) does not."""
    W, hold = K.WINDOW_BP, []
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        k = rng.random(600) < 0.2
        n = rng.poisson(W * np.where(k, 2.7e-4, 3e-5) * np.exp(rng.normal(0, 0.4, 600)))
        m, s2, w = C._fit_counts(n.astype(float), np.full(600, float(W)))[1][1:4]
        fold, lo, hi = C.class_contrast(n, m, s2, w, 1.0, W)
        hold.append((lo <= 9, np.isnan(hi) or hi >= 9))
    assert sum(a for a, _ in hold) >= 36 and sum(a and b for a, b in hold) >= 35


def test_contrast_of_an_identical_class_without_snvs_is_a_floor():
    """Identity without SNVs: the identical class's median is not measured, so the contrast is reported as
    the least it can be, the divergent median over the upper 95% Poisson limit of the identical rate, with
    no high end; the pair is called as before. A measured identical rate keeps its interval."""
    rng = np.random.default_rng(3)
    edge = np.cumsum(rng.uniform(200_000, 1_000_000, 40)).astype(int)
    u, T = mosaic_pair(int(edge[-1]), edge[:-1].tolist(), 0.0, 4e-3, seed=3)

    def seen(u, T):
        _, info = C.valley([(u, T)], K.WINDOW_BP)
        assert info["bimodal"]
        n = C.window_rates([(u, T)], K.WINDOW_BP)
        fit = np.log(10) * np.array(info["means"]), (np.log(10) * np.array(info["sds"])) ** 2, np.array(info["weights"])
        return C.contrast((n, np.zeros(n.size, dtype=int), np.arange(n.size) * K.WINDOW_BP), *fit), n, fit
    got, n, fit = seen(u, T)
    assert got["fold_at_least"] and np.isnan(got["fold_hi"]) and got["enough"]
    assert K.MIN_FOLD <= got["fold"] == got["fold_lo"] <= C.contrast_floor(n, *fit)
    # the bound itself: 50 empty windows of 20 kb, 0 SNVs, upper 97.5% Poisson limit 3.689 over 1 Mb
    n = np.r_[np.zeros(50, dtype=int), np.full(50, 100)]
    least = C.contrast_floor(n, np.log([1e-9, 5e-3]), np.array([0.01, 0.01]), np.array([0.5, 0.5]))
    assert np.isclose(least, 5e-3 / (3.68888 / (50 * K.WINDOW_BP)), rtol=1e-4)
    assert C.contrast_floor(n, np.log([1e-5, 5e-3]), np.array([0.01, 0.01]), np.array([0.5, 0.5])) is None
    u, T = mosaic_pair(int(edge[-1]), edge[:-1].tolist(), 1e-4, 4e-3, seed=3)
    got = seen(u, T)[0]
    assert not got["fold_at_least"] and got["fold_lo"] < got["fold"] < got["fold_hi"]


def test_class_contrast_is_not_set_by_windows_across_switches():
    """Short identical blocks at 60-fold contrast: every block has windows that hold some of both rates. They
    raise the mean rate of the identical class several-fold, and must not lower the contrast below 30."""
    rng = np.random.default_rng(1)
    edge = np.cumsum(rng.uniform(60_000, 200_000, 160)).astype(int)
    u, T = mosaic_pair(int(edge[-1]), edge[:-1].tolist(), 1e-4, 6e-3, seed=1)
    _, info = C.valley([(u, T)], K.WINDOW_BP)
    assert info["bimodal"] and info["fold"] > 30


def test_valley_counts_dependence_across_units():
    """A divergent genome whose rate varies between 1-Mb blocks, given whole or cut into 100-kb units of one
    chromosome, is decided on the same number of independent windows. Units of unknown order (no
    chromosome given) are taken as separate sequences."""
    rng = np.random.default_rng(6)
    L, ub = 40_000_000, 100_000
    pos = np.unique(np.concatenate([rng.integers(a, a + 1_000_000, rng.poisson(1e6 * 2e-3 * 10 ** rng.normal(0, 0.5)))
                                    for a in range(0, L, 1_000_000)]))
    cut = [(pos[(pos >= a) & (pos < a + ub)] - a, ub, np.array([a]), np.array([0, ub])) for a in range(0, L, ub)]
    _, whole = C.valley([(pos, L, np.array([0]), np.array([0, L]))], chroms=["c"])
    _, parts = C.valley(cut, chroms=["c"] * len(cut))
    _, loose = C.valley(cut)
    assert whole["tau"] > 20 and abs(parts["tau"] - whole["tau"]) < 1e-6
    assert abs(parts["mosaic_lod"] - whole["mosaic_lod"]) < 1e-6
    assert loose["tau"] <= 5                # no more than the windows of one unit


@pytest.mark.parametrize("snvs", [[700_000], [100_000, 600_000, 1_100_000], [100_000, 100_500, 101_000]])
def test_a_class_left_empty_is_no_fit_of_two(snvs):
    """A line whose two copies differ at one to three sites (an inbred line read from one copy, its few
    differences read errors): the best two-class fit gives the second class less than one window, so the
    pair is not a mosaic and says why; the fit stays finite and quiet (no division by an empty class)."""
    L = 1_160_000
    v, info = C.valley([(np.array(snvs, dtype=np.int64), L)], K.WINDOW_BP)
    assert info["bimodal"] is False and np.isnan(v) and info["too_few_snvs"]
    assert f"{len(snvs)} SNV{'s' if len(snvs) > 1 else ''} in 58 windows" in info["reason"]
    assert "empty" in info["reason"]
    n = np.zeros(58)
    n[[x // K.WINDOW_BP for x in snvs]] += 1
    rows, wt = np.unique(n, return_counts=True)
    fit = C._count_em(rows, np.full(rows.size, float(K.WINDOW_BP)), wt.astype(float), [np.log(0.5 / K.WINDOW_BP),
                      np.log(1.5 / K.WINDOW_BP)], [1e-4, 1e-4], [1 - 1 / 58, 1 / 58])
    assert np.isfinite(fit[0]) and all(np.isfinite(a).all() for a in fit[1:4])


def test_window_crossing_of_an_empty_class_is_none():
    assert C._window_crossing(np.array([np.nan, -5.0]), np.array([0.1, 0.1]), np.array([1.0, 0.0]), 20_000) is None
    assert C._window_crossing(np.array([-9.0, -5.0]), np.array([0.1, 0.1]), np.array([1.0, 0.0]), 20_000) is None
