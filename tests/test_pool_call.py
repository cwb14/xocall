import math

import numpy as np
import pytest
from scipy import stats

from xocall.pool import _constants as K
from xocall.pool import call, power

RHO = 5e-8                    # 5 cM/Mb: a realistic crossover rate per bp and meiosis (1e-3 per 20-kb read)
END = RHO * K.MIN_SIDE_BP     # terminal switches per read end from crossovers alone at that rate
ODDS = K.POSTERIOR_ODDS / (1 + K.POSTERIOR_ODDS)


def _pos(n, step=200, start=1000):
    return start + step * np.arange(n, dtype=np.int64)


def _w(err):
    return math.log10((1 - err) / err)


def _reads(n, rate, err, spacing=200, length=20_000, tract_frac=0.0, seed=1, regular=False):
    """Simulated reads (markers at a Poisson density, or every `spacing` bp if regular; alleles 0/1): one
    haplotype, a crossover with chance `rate` at a position uniform along the read, or (crossover-free
    reads, share tract_frac) a conversion tract of 50 bp to 2 kb running off one read end; miscalls at
    rate err."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if regular:
            pos = 10_000 + np.arange(int(rng.integers(spacing)), length, spacing, dtype=np.int64)
        else:
            pos = 10_000 + np.sort(rng.choice(length, size=rng.poisson(length / spacing), replace=False))
        pos = pos.astype(np.int64)
        k = pos.size
        state = np.full(k, rng.integers(2), dtype=np.int8)
        x, tract = None, False
        if rng.random() < rate:
            x = 10_000 + int(rng.integers(1, length))
            state[pos >= x] ^= 1
        elif rng.random() < tract_frac:
            t = int(rng.integers(50, 2001))
            state[(pos < 10_000 + t) if rng.random() < 0.5 else (pos >= 10_000 + length - t)] ^= 1
            tract = True
        al = state ^ (rng.random(k) < err).astype(np.int8)
        out.append(dict(pos=pos, al=al, x=x, tract=tract, ev=call.evidence(*call.collapse(pos, al), err)))
    return out


def _fit(reads):
    ok = [r for r in reads if r["ev"]["terms"] is not None]
    return call.fit_rates(np.array([r["ev"]["terms"] for r in ok]), np.array([r["ev"]["span"] for r in ok]))


def _in_window(r):
    w = r["ev"]["window"]
    return r["x"] is not None and w is not None and w[0] <= r["x"] < w[1]


def _garwood(k, level=0.95):
    a = (1 - level) / 2
    lo = stats.chi2.ppf(a, 2 * k) / 2 if k > 0 else 0.0
    return lo, stats.chi2.ppf(1 - a, 2 * k + 2) / 2


@pytest.fixture(scope="module")
def realistic():
    """Two samples of 20,000 reads of 20 kb (markers every 200 bp on average) at 1e-3 crossovers per read,
    with a conversion tract at a read end in 2% of the crossover-free reads; miscall rate 0.02 and 0.005."""
    out = {}
    for err, seed in ((0.02, 11), (0.005, 12)):
        reads = _reads(20_000, 1e-3, err, tract_frac=0.02, seed=seed)
        rho, q, it = _fit(reads)
        out[err] = dict(reads=reads, rho=rho, q=q, it=it,
                        calls=[call.decide(r["ev"], rho, q) for r in reads])
    return out


def test_bar_does_not_follow_the_fitted_rate():
    """Which reads are called, and where, is the same at every fitted rate; the posterior is the one at that rate. The
    bar is even odds at CALL_RATE_CM: a read called with posterior p at that rate has p >= 1/2."""
    reads = _reads(400, 0.5, 0.03, spacing=700, seed=3)
    at = {rho: [call.decide(r["ev"], rho, 1e-3) for r in reads] for rho in (0.0, 1e-8 * K.CALL_RATE_CM, 1e-5)}
    keys = [[(c["kind"], c["interval"], c["mid"]) for c in v] for v in at.values()]
    assert keys[0] == keys[1] == keys[2] and 50 < sum(k[0] == "crossover" for k in keys[0]) < 200
    assert all((c["kind"] == "crossover") == (c["posterior"] >= 0.5 - 1e-6) for c in at[1e-8 * K.CALL_RATE_CM])
    assert all(c["posterior"] == 0 for c in at[0.0])
    assert sum(c["posterior"] for c in at[1e-5]) > sum(c["posterior"] for c in at[1e-8 * K.CALL_RATE_CM])


def test_parental_read():
    pos = _pos(100)
    al = np.ones(100, dtype=np.int8)
    al[50] = 0                                   # one miscall in the middle
    r = call.call_read(pos, al, 0.02, RHO, END)
    assert r["kind"] == "parental" and r["state"] == "parent2"
    assert r["n_switches"] == 0 and r["interval"] is None
    assert r["hap_lod"] == pytest.approx(-98 * _w(0.02))      # 99 agree, 1 disagrees
    assert r["posterior"] < 1e-6 and r["lod"] < 0
    # the window open to a crossover: the span of the loci less MIN_SIDE_BP at each end (0-based half-open)
    assert r["informative_span"] == (pos[0] + K.MIN_SIDE_BP, pos[-1] + 1 - K.MIN_SIDE_BP)
    assert r["span"] == pos[-1] + 1 - pos[0] - 2 * K.MIN_SIDE_BP


def test_single_switch_crossover():
    pos = _pos(100)
    al = np.r_[np.zeros(50), np.ones(50)].astype(np.int8)
    al[[13, 75]] ^= 1                             # one miscall on each side
    r = call.call_read(pos, al, 0.02, RHO, END)
    assert r["kind"] == "crossover" and r["posterior"] >= ODDS
    assert (r["left_state"], r["right_state"]) == ("parent1", "parent2")
    # all the posterior of the switch lies between the two flanking loci: the interval is that gap
    assert r["interval"] == (pos[49] + 1, pos[50])
    assert r["interval"][0] <= r["mid"] <= r["interval"][1]
    assert (r["support_left"], r["support_right"]) == (50, 50)
    assert r["lod"] > 40                                          # about 96 - 2 = 94 loci of evidence
    r2 = call.call_read(pos, (1 - al).astype(np.int8), 0.02, RHO, END)
    assert (r2["left_state"], r2["right_state"]) == ("parent2", "parent1")
    # with a miscall next to the switch at miscall rate 0.1, the gaps on either side of the first right-hand
    # locus each hold about 9% of the posterior: the 95% interval spans three gaps
    al[50] ^= 1
    r3 = call.call_read(pos, al, 0.1, RHO, END)
    assert r3["kind"] == "crossover" and r3["interval"] == (pos[49] + 1, pos[52])
    assert r3["interval"][0] <= r3["mid"] <= r3["interval"][1]


def test_two_switches_complex():
    pos = _pos(45)
    al = np.r_[np.zeros(15), np.ones(15), np.zeros(15)].astype(np.int8)
    r = call.call_read(pos, al, 0.02, RHO, END)
    assert r["kind"] == "complex" and r["reason"] == "multiple_switches"
    assert r["n_switches"] == 2 and r["interval"] is None and r["informative_span"] is None


def test_complex_rule_integrated():
    """The two-switch (complex) rule weighs blocks integrated over the read's own miscall rate. A middle
    block of 4 loci has LOD 4 x log10(0.98 / 0.02) = 6.8 at the mean rate 0.02, but the read also has 20
    scattered miscalls, so its own rate is near 0.2: integrated over Beta(0.5, 24.5) the block has LOD
    2.7 < 3 and the read is not complex. In a clean read the same block stands either way."""
    noisy = np.zeros(100, np.int8)
    noisy[list(range(2, 40, 4)) + list(range(62, 100, 4))] = 1
    noisy[48:52] = 1
    clean = np.zeros(100, np.int8)
    clean[48:52] = 1
    prior = call.ErrorPrior(0.02, 0.5, 24.5)
    switches = lambda al, err: int(np.count_nonzero(np.diff(call.haplotype_path(al, err))))
    assert switches(noisy, 0.02) == 2 and switches(noisy, prior) == 0
    assert switches(clean, 0.02) == 2 and switches(clean, prior) == 2
    pos = np.arange(100) * 200
    assert call.evidence(*call.collapse(pos, noisy), 0.02)["complex"]
    assert not call.evidence(*call.collapse(pos, noisy), prior)["complex"]


def test_low_support_uninformative():
    r = call.call_read(_pos(2), np.array([1, 1], dtype=np.int8), 0.05, RHO, END)   # 2 x 1.28 < 3
    assert r["kind"] == "uninformative" and r["reason"] == "low_support"
    assert r["informative_span"] is None and abs(r["hap_lod"]) < K.MIN_LOD
    r = call.call_read(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8), 0.05, RHO, END)
    assert r["kind"] == "uninformative" and r["reason"] == "no_markers"
    # one locus of the other haplotype at a read end is too little to call a crossover
    al = np.ones(100, dtype=np.int8)
    al[-1] = 0
    r = call.call_read(_pos(100), al, 0.02, RHO, END)
    assert r["kind"] == "parental" and r["state"] == "parent2"
    # a switch within MIN_SIDE_BP of the last locus is not callable, however clear (R3): 8 loci = 1.6 kb
    al = np.ones(100, dtype=np.int8)
    al[92:] = 0
    r = call.call_read(_pos(100), al, 0.02, RHO, END)
    assert r["kind"] == "parental" and r["posterior"] < 1e-3
    # the same switch 2.4 kb from the end is called
    al = np.ones(100, dtype=np.int8)
    al[88:] = 0
    assert call.call_read(_pos(100), al, 0.02, RHO, END)["kind"] == "crossover"


def test_error_rate_fit():
    rng = np.random.default_rng(3)
    err = 0.03
    items = []
    for k in range(2000):
        n = 50
        state = np.full(n, rng.integers(2), dtype=np.int8)
        if k % 10 == 0:                                       # 10% crossover reads
            state[rng.integers(5, 45):] ^= 1
        flip = (rng.random(n) < err).astype(np.int8)
        items.append((f"r{k}", _pos(n), state ^ flip, False))
    # reads with a supplementary alignment (chimeras) are not used
    items += [(f"s{k}", _pos(50), rng.integers(0, 2, 50).astype(np.int8), True) for k in range(200)]
    est = call.fit_error(iter(items))
    assert abs(est - err) < 0.003
    # the whole-read minority share would be inflated by the crossover reads; the fit is not
    used = [a for _, _, a, s in items if not s]
    naive = sum(min(a.sum(), a.size - a.sum()) for a in used) / sum(a.size for a in used)
    assert naive > err + 0.01
    assert math.isnan(call.fit_error(iter([])))
    assert call.fit_error([("r", _pos(10), np.zeros(10, dtype=np.int8), False)]) == K.MIN_ERROR


def test_close_markers_collapse():
    # 20 loci of parent 1, then three parent-2 markers within 8 bp at the read end: one locus, not three
    pos = np.r_[_pos(20), _pos(20)[-1] + np.array([300, 304, 308])]
    al = np.r_[np.zeros(20), np.ones(3)].astype(np.int8)
    r = call.call_read(pos, al, 0.02, RHO, END)
    assert r["kind"] == "parental" and r["n_markers"] == 23 and r["n_loci"] == 21
    # a two-marker locus whose markers disagree carries no information
    ls, le, la = call.collapse(np.array([100, 105, 400]), np.array([0, 1, 1], dtype=np.int8))
    assert ls.tolist() == [400] and le.tolist() == [400] and la.tolist() == [1]
    ls, le, la = call.collapse(np.array([100, 105, 109, 400]), np.array([1, 1, 0, 0], dtype=np.int8))
    assert ls.tolist() == [100, 400] and le.tolist() == [109, 400] and la.tolist() == [1, 0]


def test_phase_sets_called_separately():
    pos = _pos(100)
    al = np.r_[np.zeros(50), np.ones(50)].astype(np.int8)
    ps = np.r_[np.full(50, 101), np.full(50, 5001)]
    r = call.call_read_sets(pos, al, ps, 0.02, RHO, END)       # phases of different sets are not comparable
    assert r["kind"] == "parental" and len(r["spans"]) == 2
    assert r["states"] == {101: "parent1", 5001: "parent2"}
    r = call.call_read_sets(pos, al, np.zeros(100, dtype=np.int64), 0.02, RHO, END)
    assert r["kind"] == "crossover" and r["interval"] == (pos[49] + 1, pos[50])
    assert r["spans"] == [(pos[0] + K.MIN_SIDE_BP, pos[-1] + 1 - K.MIN_SIDE_BP)]
    assert r["posterior_sum"] == pytest.approx(r["posterior"])


def test_false_share_realistic_rate(realistic):
    """R1 (i): at 1e-3 crossovers per read, few called reads are false, and samples.tsv's
    expected_false_calls (sum of 1 - posterior over called reads) matches the false calls. A call is false
    when the read has no switch in its window (no crossover there; terminal tracts included)."""
    for err, s in realistic.items():
        called = [(r, c) for r, c in zip(s["reads"], s["calls"]) if c["kind"] == "crossover"]
        false = sum(not _in_window(r) for r, _ in called)
        expected = sum(1 - c["posterior"] for _, c in called)
        assert len(called) >= 10, err
        assert false / len(called) <= 0.1, (err, false, len(called))
        # both counts are below 1 here, so a factor of 2 cannot be judged: the false count must lie in the
        # 95% Poisson range of the expected count (factor 2 is tested where counts are large, below)
        assert false <= stats.poisson.ppf(0.975, max(expected, 1e-9)), (err, false, expected)


def test_expected_false_calls_calibrated():
    """R1 (i), counts large enough for a factor of 2: weak reads (10-kb reads, a marker every 800 bp, miscall
    rate 0.1, 0.3 crossovers per read) give many posteriors just above 20:1 at the fitted rate."""
    reads = _reads(25_000, 0.3, 0.1, spacing=800, length=10_000, seed=5)
    rho, q, _ = _fit(reads)
    called = [(r, c) for r in reads for c in [call.decide(r["ev"], rho, q)] if c["posterior"] >= ODDS]
    false = sum(not _in_window(r) for r, _ in called)
    expected = sum(1 - c["posterior"] for _, c in called)
    assert expected >= 10
    assert false / 2 <= expected <= 2 * false, (false, expected)


def test_end_tracts_not_called(realistic):
    """R3: conversion tracts at read ends (50 bp to 2 kb) give no crossover calls beyond the false share
    bound of R1. Without the terminal-switch term (end_rate 0) a tract almost as long as MIN_SIDE_BP is
    better explained by a switch at the window edge than by none, and many are called."""
    for err, s in realistic.items():
        tracts = [r for r in s["reads"] if r["tract"]]
        assert len(tracts) > 300
        called = sum(c["kind"] == "crossover" for c in s["calls"])
        from_tracts = sum(c["kind"] == "crossover" for r, c in zip(s["reads"], s["calls"]) if r["tract"])
        assert from_tracts <= 0.1 * called, (err, from_tracts, called)
        leak = sum(call.decide(r["ev"], s["rho"], 0.0)["kind"] == "crossover" for r in tracts)
        assert leak > called, (err, leak, called)


def test_em_recovers_rate(realistic):
    """R1 (iii): rho fitted by EM holds the planted rate within its 95% Poisson interval at 1e-3, 1e-2 and
    1e-1 crossovers per 20-kb read; a sample without crossovers or tracts gets exactly 0."""
    samples = {1e-3: realistic[0.02]["reads"], 1e-2: _reads(6000, 1e-2, 0.02, seed=21),
               1e-1: _reads(2000, 1e-1, 0.02, seed=22)}
    for rate, reads in samples.items():
        rho, q, it = _fit(reads)
        assert 0 < it < K.EM_MAX_ITER
        total = sum(r["ev"]["span"] for r in reads if r["ev"]["terms"] is not None)
        lo, hi = _garwood(rho * total)
        assert lo <= rate / 20_000 * total <= hi, (rate, rho * 20_000, lo, hi)
    rho, q, it = _fit(_reads(1500, 0.0, 0.02, seed=23))
    assert rho == 0.0 and it < K.EM_MAX_ITER
    rho, q, it = call.fit_rates(np.zeros((0, call.N_TERMS)), np.zeros(0))
    assert math.isnan(rho) and it == 0


def test_credible_interval_coverage():
    """R2: the 95% credible interval holds the true switch in >= 93% of called crossover reads. About 1,400
    of 2,000 reads are called; at a true coverage of 0.95 the observed share falls below 0.93 with
    probability about 1e-4 (binomial)."""
    reads = _reads(2000, 1.0, 0.02, spacing=500, seed=31)
    calls = [(r, call.decide(r["ev"], RHO, END)) for r in reads]
    hit = [c["interval"][0] <= r["x"] <= c["interval"][1] for r, c in calls if c["kind"] == "crossover"]
    assert len(hit) > 1000
    assert np.mean(hit) >= 0.93
    widths = [c["interval"][1] - c["interval"][0] for _, c in calls if c["kind"] == "crossover"]
    assert np.median(widths) < 1500                       # a few gaps of 500 bp, not the whole read


def test_recall_rises_with_markers_per_side():
    """R1 (ii): recall at a realistic prior (RHO) is reported, not held to a set value; it rises with the
    number of marker loci on the shorter side of the crossover."""
    reads = _reads(3000, 1.0, 0.02, spacing=500, seed=41)
    side, hit = [], []
    for r in reads:
        ls, _, _ = call.collapse(r["pos"], r["al"])
        side.append(min(int((ls < r["x"]).sum()), int((ls >= r["x"]).sum())))
        c = call.decide(r["ev"], RHO, END)
        hit.append(c["kind"] == "crossover" and c["interval"][0] <= r["x"] <= c["interval"][1])
    side, hit = np.array(side), np.array(hit)
    bins = [(0, 4), (4, 6), (6, 10), (10, 1000)]            # 4 loci of 500 bp = MIN_SIDE_BP
    recall = [hit[(side >= a) & (side < b)].mean() for a, b in bins]
    assert all(b > a for a, b in zip(recall, recall[1:])), recall
    assert recall[0] < 0.05                                   # inside MIN_SIDE_BP: not callable


def test_rate_limits():
    """The upper limit of the rate fitted to all reads is the exact Poisson limit when every read is certain (3.7
    over the summed span without a crossover), larger when reads are too weak to tell, the same however the
    reads are split into blocks or samples, and nan without any window."""
    n, span = 400, 15_000.0
    upper = lambda samples, count: call.rate_limits(samples, count)[1]

    def blocks(lbf, parts=1):                          # terms of reads with the given log Bayes factors
        t = np.full((len(lbf), call.N_TERMS), -np.inf)
        t[:, 0], t[:, 3] = 0.0, lbf
        return lambda: zip(np.array_split(t, parts), np.array_split(np.full(len(lbf), span), parts))

    for k in (0, 1, 5, 100):
        lbf = np.r_[np.full(k, 60.0), np.full(n * 100 - k, -60.0)]          # 40,000 reads: rate x window is small
        want = stats.chi2.ppf(0.975, 2 * (k + 1)) / 2 / (n * 100 * span)
        assert np.isclose(upper([(blocks(lbf), 0.0)], k), want, rtol=5e-3), k
        assert np.isclose(upper([(blocks(lbf, 7), 0.0)], k), want, rtol=5e-3)
    half = np.r_[np.full(n * 50, -60.0), np.zeros(n * 50)]       # half the reads say nothing: twice the limit
    assert np.isclose(upper([(blocks(half), 0.0)], 0), 2 * 3.69 / (n * 100 * span), rtol=5e-3)
    # the likelihood is the one the fit maximizes, so the limit sits right above the fit also where windows are long
    # against the rate (here one read in six crosses over)
    lbf = np.r_[np.full(100, 60.0), np.full(500, -60.0)]
    rho, _, _ = call.fit_rates(lambda: blocks(lbf)())
    assert np.isclose(rho * 600 * span, 100, rtol=1e-3)
    assert np.isclose(upper([(blocks(lbf), 0.0)], 100) * 600 * span, stats.chi2.ppf(0.975, 202) / 2, rtol=5e-3)
    both = [(blocks(half[:n * 50]), 0.0), (blocks(half[n * 50:]), 0.0)]
    assert np.isclose(upper(both, 0), upper([(blocks(half), 0.0)], 0))
    assert np.isnan(upper([(lambda: [(np.zeros((1, 6)), np.zeros(1))], 0.0)], 0))


def test_fit_of_zero_hides_no_callable_crossover():
    """With one true crossover read among 600, the fitted rate is 0 only where that read is too weak to be
    called at any sensible rate. The likelihood rises from rate 0 as soon as one read's odds at one crossover
    per run exceed 1, and a called read has 20: only reads with odds of 20 to 21 there can be lost."""
    err = 0.02
    plain = [r["ev"] for r in _reads(3000, 0.0, err, spacing=500, tract_frac=0.02, seed=51) if r["ev"]["span"]]
    cross = [r["ev"] for r in _reads(400, 1.0, err, spacing=500, seed=52) if r["ev"]["span"] and _in_window(r)]
    rng = np.random.default_rng(53)
    zero = fitted = floor = 0
    for x in cross:
        evs = [plain[i] for i in rng.integers(len(plain), size=599)] + [x]
        t, span = np.array([e["terms"] for e in evs]), np.array([e["span"] for e in evs], float)
        rho, q, _ = call.fit_rates(t, span)
        zero += rho == 0
        fitted += call.decide(x, rho, q)["kind"] == "crossover"
        floor += call.decide(x, max(rho, 1 / span.sum()), q)["kind"] == "crossover"
    assert floor >= 0.8 * len(cross) and floor - fitted <= 0.01 * len(cross) and 0 < zero <= len(cross) - fitted


def test_planted_power():
    rng = np.random.default_rng(8)
    err = 0.02
    sites = np.arange(100, 400_000, 200, dtype=np.int64)
    records = []
    for _ in range(300):
        start = int(rng.integers(0, 380_000))
        end = start + 20_000
        mpos = sites[(sites >= start) & (sites < end)]
        al = (int(rng.integers(2)) ^ (rng.random(mpos.size) < err)).astype(np.int8)
        ps = np.zeros(mpos.size, dtype=np.int64)
        res = call.call_read_sets(mpos, al, ps, err, RHO, END)
        if res["kind"] == "parental":
            records.append(dict(chrom="c1", start=start, end=end, pos=mpos, allele=al, ps=ps,
                                states=res["states"]))
    df = power.planted(records, err, 200, 1, END)
    assert list(df.columns) == power.COLUMNS and df["chrom"].tolist() == ["c1", "all"]
    row = df.iloc[0]
    assert row.chrom == "c1" and row.n_planted == 200
    assert 60 < row.n_detectable < 140
    assert row.false_hit <= 0.02
    assert 0 < row.median_width <= 400
    # splicing reproduces real crossover reads: the same recall as reads simulated with a crossover
    # anywhere in their informative span (markers every 200 bp, 20-kb reads), within binomial error
    direct = [c["kind"] == "crossover" and c["interval"][0] <= r["x"] <= c["interval"][1]
              for r in _reads(1500, 1.0, err, spacing=200, seed=42, regular=True) if _in_window(r)
              for c in [call.decide(r["ev"], RHO, END)]]
    p = np.mean(direct)
    se = math.sqrt(p * (1 - p) / row.n_detectable + p * (1 - p) / len(direct))
    assert abs(row.recall - p) <= 3 * se, (row.recall, p)


def _counts(made, detectable, hits, same=0, false=0, widths=()):
    """A power.plant() result with hits' intervals of the given widths (by default 100 bp)."""
    widths = list(widths) or [100] * hits
    rows = [(500, 1, 1, 400, 400 + w, 400, 1) for w in widths] + [(500, 1, 0, -1, -1, -1, 1)] * (detectable - hits)
    rows += [(500, 0, 0, -1, -1, -1, 0)] * (made - detectable)
    return dict(made=made, detectable=detectable, hits=hits, same=same, false=false,
                rows=np.array(rows, dtype=np.int64).reshape(-1, 7))


def test_power_table():
    """The per-stretch counts add up to one power.tsv row per sequence, each recall with its exact
    (Clopper-Pearson) 95% interval, and a last row 'all' (scope 'run') with the summed counts and the
    recall weighted by informative read span. A sequence that is itself called 'all' keeps its own row,
    told apart by its scope. planted_table lists the plantings."""
    one = _counts(3, 2, 1, same=1, widths=[400])
    two = _counts(5, 4, 3, same=1, false=1, widths=[200, 600, 800])
    three = _counts(2, 2, 2, widths=[100, 300])
    per = {"c1": power.add(power.add(None, one), two), "c2": None, "all": three}
    df = power.table(per, {"c1": 3e6, "c2": 0, "all": 1e6})
    assert list(df.columns) == power.COLUMNS and df["chrom"].tolist() == ["c1", "c2", "all", "all"]
    assert df["scope"].tolist() == ["sequence"] * 3 + ["run"]
    r = df.iloc[0]
    assert (r.n_planted, r.n_detectable, r.recall, r.median_width, r.false_hit) == (8, 6, 4 / 6, 500.0, 0.5)
    assert np.isclose(r.recall_lo, stats.beta.ppf(0.025, 4, 3)) and np.isclose(r.recall_hi, stats.beta.ppf(0.975, 5, 2))
    assert df.iloc[1].n_planted == 0 and np.isnan(df.iloc[1].recall) and np.isnan(df.iloc[1].recall_lo)
    assert df.iloc[2].recall == 1 and df.iloc[2].recall_hi == 1 and np.isclose(df.iloc[2].recall_lo, 0.025 ** 0.5)
    a = df.iloc[3]
    assert (a.n_planted, a.n_detectable, a.median_width, a.false_hit) == (10, 8, 350.0, 0.5)
    assert np.isclose(a.recall, 0.75 * 4 / 6 + 0.25) and a.recall_lo < a.recall < a.recall_hi
    # one sequence: the overall row is that sequence's row
    df = power.table({"c1": per["c1"]}, {"c1": 3e6})
    assert np.allclose(df.iloc[0, 1:8].astype(float), df.iloc[1, 1:8].astype(float), rtol=1e-9)
    assert len(power.table({}, {})) == 0
    pt = power.planted_table({"a": per, "b": {"c1": one}})
    assert pt["sample"].tolist() == ["a"] * 10 + ["b"] * 3 and (pt["called"] == pt["detectable"]).all()
    pt = pt[pt["sample"] == "a"]
    assert list(pt.columns) == power.PLANTED_COLUMNS and pt["chrom"].tolist() == ["c1"] * 8 + ["all"] * 2
    assert pt["detectable"].sum() == 8 and pt["found"].sum() == 6 and (pt["detectable"] | ~pt["found"]).all()
    assert (pt["start"].isna() == ~pt["found"]).all() and sorted((pt["end"] - pt["start"]).dropna()) == [
        100, 200, 300, 400, 600, 800]


def test_planting_allocation():
    """PLANTED_TOTAL plantings are shared among the sequences in proportion to their informative read span,
    never more than PLANTED_PER_CHROM each and none where no read is informative; the shares add up to
    the total (or to the cap times the sequences, when that is less). Up to 4 sequences all get the cap.
    Shares are rounded at random, so small sequences are sampled in proportion to their spans, not left out."""
    cap, total = K.PLANTED_PER_CHROM, K.PLANTED_TOTAL
    assert total == 4 * cap
    rng = np.random.default_rng(5)
    for n in (1, 2, 4):
        span = {f"s{i}": float(x) for i, x in enumerate(rng.uniform(1e6, 3e8, n))}
        assert set(power.allocate(span, rng).values()) == {cap}
    span = {"big": 9e9, **{f"s{i}": 1e6 * (1 + i % 7) for i in range(300)}, "empty": 0.0}
    al = power.allocate(span, rng)
    assert sum(al.values()) == total and al["big"] == cap and al["empty"] == 0 and max(al.values()) <= cap
    e = power.expected(span)
    assert np.isclose(e["s6"], 7 * e["s0"]) and all(abs(al[c] - e[c]) < 1 for c in span)
    assert power.allocate({"a": 0.0, "b": 0.0}, rng) == {"a": 0, "b": 0} and power.allocate({}, rng) == {}
    # 2,000 scaffolds of span 2 and 3,000 of span 1: 1.14 and 0.57 plantings expected each
    span = {f"s{i}": 2.0 if i < 2000 else 1.0 for i in range(5000)}
    got = np.array([list(power.allocate(span, rng).values()) for _ in range(40)])
    assert (got.sum(axis=1) == total).all()
    short = got[:, 2000:]
    assert abs(short.sum(axis=1).mean() - total * 3 / 7) < 20 and (short.sum(axis=0) > 0).all()
    # stretches of one sequence, at random too, keep the sum
    assert power.spread([200 * x / 7 for x in (1, 2, 4)], rng).sum() == 200


def _overall_coverage(span, recall, reps, seed, detectable=0.5):
    """Share of simulated plantings whose overall interval holds the span-weighted recall, and the mean
    estimate less that recall."""
    rng = np.random.default_rng(seed)
    span, recall = np.asarray(span, float), np.asarray(recall, float)
    names = [f"s{i}" for i in range(span.size)]
    sp = dict(zip(names, span))
    target = span @ recall / span.sum()
    held, est = 0, []
    for _ in range(reps):
        n = np.array(list(power.allocate(sp, rng).values()))
        det = rng.binomial(n, detectable)
        hits = rng.binomial(det, recall)
        r, lo, hi = power.overall({c: dict(hits=h, detectable=d) for c, h, d in zip(names, hits, det)}, sp)
        assert lo <= r <= hi
        held += lo <= target <= hi
        est.append(r)
    return held / reps, np.mean(est) - target


@pytest.mark.parametrize("span, recall, reps", [
    ([300] * 19 + [15], [0.9] * 19 + [0.3], 600),                    # a small chromosome with a low recall
    ([30] * 10 + [300] * 10, [0.5] * 10 + [0.9] * 10, 600),          # small and large chromosomes
    ([2] * 2000 + [1] * 3000, [0.9] * 2000 + [0.5] * 3000, 150),     # scaffolds of two sizes
    ([1], [0.85], 600), ([1] * 1900, [0.9, 0.3] * 950, 200),
    ([1] * 20, [0.99] * 20, 600),                                    # most sequences find all theirs
])
def test_overall_recall_holds_span_weighted_recall(span, recall, reps):
    """The overall recall means one thing whatever the number of sequences: the sequences' recalls weighted
    by informative read span. Its estimate is unbiased and its 95% interval holds that value in at least 95%
    of simulated runs, less the simulation's own error (3 standard errors)."""
    held, bias = _overall_coverage(span, recall, reps, seed=31)
    assert held >= 0.95 - 3 * math.sqrt(0.95 * 0.05 / reps), held
    assert abs(bias) < 0.005


def test_overall_recall_unknown_sequence():
    """A sequence with informative reads but no detectable planting could have any recall: the interval
    allows it 0 to 1, and with nothing detectable at all there is no recall."""
    span = {"a": 3.0, "b": 1.0}
    r, lo, hi = power.overall({"a": dict(hits=90, detectable=100), "b": None}, span)
    e_lo, e_hi = stats.beta.ppf(0.025, 90, 11), stats.beta.ppf(0.975, 91, 10)
    assert np.allclose([r, lo, hi], [0.9, 0.75 * e_lo, 0.75 * e_hi + 0.25])
    assert np.isnan(power.overall({"a": None, "b": None}, span)).all() and np.isnan(power.overall({}, {})).all()


def test_overall_recall_small_sequences_without_detectable_plantings():
    """Among sequences below the cap, one that was due 5 or more plantings and has none detectable is allowed any
    recall in the interval; one that was due about one tells nothing by itself, and the interval stays as it is."""
    def run(n):                                              # every fifth sequence has nothing detectable
        span = {f"s{i}": 1.0 for i in range(n)}
        det = max(1, K.PLANTED_TOTAL // n // 2)
        per = {c: None if i % 5 == 0 else dict(hits=det * (i % 10 != 1), detectable=det) for i, c in enumerate(span)}
        k, m = (sum(r[x] for r in per.values() if r) for x in ("hits", "detectable"))
        return power.overall(per, span), (k / m, *power._interval(k, m))

    (r, lo, hi), (p, e_lo, e_hi) = run(400)                  # 10 plantings due in each
    assert np.allclose([r, lo, hi], [p, 0.8 * e_lo, 0.8 * e_hi + 0.2])
    got, exact = run(4000)                                   # 1 due in each
    assert np.allclose(got, exact)


def test_plantings_spread_evenly_over_the_informative_span():
    """Every base of the reads' informative span is as likely as any other to get a planted crossover, and
    none falls outside it: long reads get more than short ones, read ends none. Two stacks of reads, 10 kb and
    30 kb long: windows of about 6 and 26 kb."""
    rng = np.random.default_rng(6)
    starts = np.r_[np.zeros(200, np.int64), np.full(200, 100_000)]
    ends = starts + np.r_[np.full(200, 10_000), np.full(200, 30_000)]

    def read(i):
        m = np.arange(starts[i], ends[i], 100)
        h = i % 2
        return m, np.full(m.size, h, np.int8), np.zeros(m.size, np.int64), {0: ("parent1", "parent2")[h]}

    r = power.plant(starts, ends, read, 0.01, 1000, rng, END)
    x = r["rows"][:, 0]
    M = K.MIN_SIDE_BP
    short, long_ = x < 50_000, x >= 50_000
    w = np.array([9_901 - 2 * M, 29_901 - 2 * M])              # first to last marker, less 2 kb at each end
    assert r["made"] == x.size == 1000
    assert x[short].min() >= M and x[short].max() < 9_901 - M
    assert x[long_].min() >= 100_000 + M and x[long_].max() < 129_901 - M
    assert stats.binomtest(int(short.sum()), 1000, w[0] / w.sum()).pvalue > 1e-3
    assert stats.kstest((x[long_] - 100_000 - M) / w[1], "uniform").pvalue > 1e-3


@pytest.mark.parametrize("share", [0.2, 0.05, 0.02])
def test_plant_where_few_reads_are_parental(share):
    """Draws of reads that are not parental do not use up the attempts: all 200 plantings are made where 2%
    of 4,000 reads are parental."""
    sites = np.arange(100, 2_000_000, 200, dtype=np.int64)
    rng = np.random.default_rng(int(1000 * share))
    starts = np.sort(rng.integers(0, 1_980_000, 4000))
    ends = starts + 20_000
    parental = rng.random(4000) < share

    def read(i):
        if not parental[i]:
            return None
        m = sites[(sites >= starts[i]) & (sites < ends[i])]
        return m, np.full(m.size, i % 2, np.int8), np.zeros(m.size, np.int64), {0: ("parent1", "parent2")[i % 2]}

    assert power.plant(starts, ends, read, 0.01, 200, np.random.default_rng(9), END)["made"] == 200


def test_plant_draws_called_reads_only():
    """plant() draws both reads of a splice among the reads read() returns (the parental reads); reads it
    returns None for are passed over and not counted, so the stretch's reads need not be called first."""
    rng = np.random.default_rng(3)
    err = 0.01
    sites = np.arange(100, 400_000, 200, dtype=np.int64)
    starts = np.sort(rng.integers(0, 380_000, 400))
    ends = starts + 20_000
    parental = rng.random(400) < 0.5
    used, asked = set(), []

    def read(i):
        asked.append(i)
        if not parental[i]:
            return None
        used.add(i)
        m = sites[(sites >= starts[i]) & (sites < ends[i])]
        h = i % 2
        return m, np.full(m.size, h, np.int8), np.zeros(m.size, np.int64), {0: ("parent1", "parent2")[h]}

    r = power.plant(starts, ends, read, err, 100, np.random.default_rng(4), END)
    assert r["made"] == 100 and r["detectable"] + r["same"] == 100 and r["detectable"] > 20
    assert used and all(parental[i] for i in used) and any(not parental[i] for i in asked)


def _var_reads(n, rate, errs, spacing, length=20_000, seed=1):
    """As _reads, with a miscall rate of its own for each read (errs) and end tracts in 2% of the
    crossover-free reads; evidence is computed later (_with_prior)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pos = 10_000 + np.sort(rng.choice(length, size=rng.poisson(length / spacing), replace=False)).astype(np.int64)
        state = np.full(pos.size, rng.integers(2), dtype=np.int8)
        x = None
        if rng.random() < rate:
            x = 10_000 + int(rng.integers(1, length))
            state[pos >= x] ^= 1
        elif rng.random() < 0.02:
            t = int(rng.integers(50, 2001))
            state[(pos < 10_000 + t) if rng.random() < 0.5 else (pos >= 10_000 + length - t)] ^= 1
        al = state ^ (rng.random(pos.size) < errs[i]).astype(np.int8)
        out.append(dict(pos=pos, al=al, x=x, loci=call.collapse(pos, al)))
    return out


def _calibration(reads, err):
    """Fit rho and end_rate at miscall rates err (an ErrorPrior or one rate) and take the reads whose posterior odds at
    these rates are 20:1 or better: (false ones, all, expected false ones)."""
    for r in reads:
        r["ev"] = call.evidence(*r["loci"], err)
    rho, q, _ = _fit(reads)
    called = [(r, c) for r in reads for c in [call.decide(r["ev"], rho, q)] if c["posterior"] >= ODDS]
    return sum(not _in_window(r) for r, _ in called), len(called), sum(1 - c["posterior"] for _, c in called)


def _prior(reads):
    kn = np.array([call.triplet_counts(r["loci"][2]) for r in reads])
    return call.fit_error_prior(kn[:, 0], kn[:, 1])


def _bound(expected):
    """Upper end of the 95% Poisson range of twice the expected false calls."""
    return stats.poisson.ppf(0.975, 2 * max(expected, 1e-9))


def test_error_spread_fit():
    """The beta fitted to per-read triplet counts recovers the spread of the miscall rate between reads;
    with one rate for all reads it finds none (a point mass, error_sd 0)."""
    rng = np.random.default_rng(13)
    for errs, sd in ((rng.beta(0.5, 24.5, 20_000), 0.0275), (np.full(20_000, 0.02), 0.0)):
        kn = np.array([call.triplet_counts((rng.random(60) < e).astype(np.int8)) for e in errs])
        p = call.fit_error_prior(kn[:, 0], kn[:, 1])
        assert p.mean == pytest.approx(0.02, rel=0.1)
        assert p.sd == pytest.approx(sd, abs=0.004)
        assert (p.a > 0) == (sd > 0)
    assert call.fit_error_prior(np.zeros(0), np.zeros(0)) is None


def test_calibration_read_error_spread():
    """Per-read miscall rate from Beta(0.5, 9.5) (mean 0.05), markers every 1 kb, 0.1 crossovers per read:
    one plugged-in rate gives far more false calls than expected (31 against 2.5 here); integrating over
    each read's rate keeps them within the 95% Poisson range of 2 x expected_false_calls."""
    errs = np.random.default_rng(400).beta(0.5, 9.5, 8000)
    reads = _var_reads(8000, 0.1, errs, 1000, seed=401)
    prior = _prior(reads)
    assert prior.sd > 0.04
    false, called, expected = _calibration(reads, prior)
    assert called > 300 and false <= _bound(expected), (false, called, expected)
    false1, _, expected1 = _calibration(reads, prior.mean)
    assert false1 > _bound(expected1), (false1, expected1)


def test_calibration_weak_spread():
    """The weak setting: markers every 800 bp, per-read miscall rate from Beta(0.5, 9.5) (mean 0.05). One
    plugged-in rate gives far more false calls than expected; integrating over each read's rate keeps
    them within the 95% Poisson range of 2 x expected_false_calls."""
    errs = np.random.default_rng(200).beta(0.5, 9.5, 8000)
    reads = _var_reads(8000, 0.1, errs, 800, seed=201)
    prior = _prior(reads)
    false, called, expected = _calibration(reads, prior)
    assert called > 300 and false <= _bound(expected), (false, called, expected)
    false1, _, expected1 = _calibration(reads, prior.mean)
    assert false1 > _bound(expected1), (false1, expected1)


def test_calibration_read_error_mixture():
    """90% good reads (miscall rate 0.025) and 10% bad ones (0.275), markers every 800 bp: one plugged-in
    rate gives far more false calls than expected (29 against 1.5 here); integrating over each read's rate
    keeps them within the 95% Poisson range of 2 x expected_false_calls."""
    rng = np.random.default_rng(300)
    errs = np.where(rng.random(8000) < 0.9, 0.025, 0.275)
    reads = _var_reads(8000, 0.1, errs, 800, seed=301)
    prior = _prior(reads)
    false, called, expected = _calibration(reads, prior)
    assert called > 300 and false <= _bound(expected), (false, called, expected)
    false1, _, expected1 = _calibration(reads, prior.mean)
    assert false1 > _bound(expected1), (false1, expected1)


@pytest.mark.parametrize("crossovers, p, n", [(0.5, 0.6, 1000), (4, 0.3, 200), (30, 0.6, 200), (400, 0.9, 1000)])
def test_rate_from_calls(crossovers, p, n):
    """The rate divides the calls by the chance of being called, estimated from n plantings: its interval holds the
    true rate in at least 95% of simulated runs (less 3 standard errors), from few calls to many, and the mean estimate
    is the true rate."""
    rng, span, reps = np.random.default_rng(int(crossovers * 10)), 5e8, 1500
    true = crossovers / span / p
    held, est = 0, []
    for _ in range(reps):
        k, h = rng.poisson(crossovers), rng.binomial(n, p)
        v = power.rate(int(k), span, power.Rate(h / n, *power._interval(h, n)))
        assert v.lo <= v.value <= v.hi
        held += v.lo <= true <= v.hi
        est.append(v.value)
    assert held / reps >= 0.95 - 3 * math.sqrt(0.95 * 0.05 / reps)
    assert abs(np.mean(est) / true - 1) < 4 * np.std(est) / true / math.sqrt(reps) + 0.02


def test_false_calls_expected_from_the_plantings(monkeypatch):
    """The planted crossovers tell how many reads without one are called, from 1 / odds of those called. Tested at a bar
    of 100 cM/Mb, where reads of few markers give enough false calls to count: within their 99.9% Poisson range."""
    monkeypatch.setattr(K, "CALL_RATE_CM", 100.0)
    expect = []
    for err, spacing, seed in ((0.03, 1500, 1), (0.05, 1200, 3)):
        reads = _reads(12_000, 0.0, err, spacing=spacing, seed=seed)
        calls = [call.decide(r["ev"], 0.0, END) for r in reads]

        def read(i):
            if calls[i]["kind"] == "parental":
                return reads[i]["pos"], reads[i]["al"], np.zeros(reads[i]["pos"].size, np.int64), {0: calls[i]["state"]}

        made = power.plant(np.full(3000, 10_000), np.full(3000, 30_000), read, err, 1000, np.random.default_rng(1), END)
        n = power.false_calls({"c": made, "none": None}, {"c": sum(c["span"] for c in calls), "none": 0})
        expect.append(n)
        assert n > 5
        assert 1e-3 < stats.poisson.cdf(sum(c["kind"] == "crossover" for c in calls), n) < 1 - 1e-3
    assert power.false_calls({"c": None}, {"c": 1e6}) == 0


def test_false_calls_expected_lower_the_lower_limit_only():
    """With 2 calls and 1.2 expected without any crossover the interval starts at 0; with 20 it starts a little lower."""
    one = power.Rate(1.0, 1.0, 1.0)
    for k, low in ((2, 0.0), (20, 20 * (12.2165 - 1.2) / 20)):
        a, b = power.rate(k, 1e6, one), power.rate(k, 1e6, one, 1.2)
        assert (b.value, b.hi) == (a.value, a.hi) and b.lo == pytest.approx(1e-6 * low, rel=1e-3) and b.lo < a.lo


def test_rate_interval_covers_the_uncertain_chance():
    """With many calls the interval is that of the chance: a rate of 1,000 calls at a chance of 0.5 (0.3 to 0.7) reaches from
    5/7 to 5/3 of itself, and a little further for the count."""
    v = power.rate(1000, 1e8, power.Rate(0.5, 0.3, 0.7))
    assert 5 / 3 < v.hi / v.value < 1.02 * 5 / 3 and 0.98 * 5 / 7 < v.lo / v.value < 5 / 7


def test_rate_limits_and_differences():
    """No call: 0 up to 3.69 over the span at the smallest chance; no planting called: no rate. The difference of two
    rates is not below 0, and with a control that shows nothing it is the pool's own rate."""
    one = power.Rate(1.0, 1.0, 1.0)
    assert power.rate(0, 1e6, one) == pytest.approx((0, 0, 3.689e-6), rel=1e-3)
    assert power.rate(0, 1e6, power.Rate(0.5, 0.4, 0.6)).hi == pytest.approx(3.689e-6 / 0.4, rel=1e-3)
    assert power.rate(10, 1e6, one) == pytest.approx((1e-5, 4.795e-6, 1.839e-5), rel=1e-3)
    assert power.rate(3, 1e6, power.Rate(0.0, 0.0, 0.1)) is None and power.rate(0, 0, one) is None
    assert power.rate(3, 1e6, power.Rate(np.nan, np.nan, np.nan)) is None
    a, zero = power.rate(10, 1e6, one), power.rate(0, 1e9, one)
    assert power.minus(a, zero) == pytest.approx(a, rel=1e-2)
    assert power.minus(zero, a)[:2] == (0, 0)
    made = dict(made=10, detectable=8, hits=3, called=4, same=0, false=0, rows=np.zeros((0, 6), np.int64))
    assert power.chance({"c": made}, {"c": 1e6}).value == 0.5 and power.overall({"c": made}, {"c": 1e6})[0] == 3 / 8
