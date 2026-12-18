import numpy as np
import pytest
from scipy import stats

from xocall.pool import _constants as K
from xocall.pool import call, qc

RHO = 5e-8                    # 5 cM/Mb per bp and meiosis
END = RHO * K.MIN_SIDE_BP


def _csr(reads):
    """Allele-cache layout (off, idx, allele) from a list of (marker indices, alleles)."""
    off = np.r_[0, np.cumsum([len(i) for i, _ in reads])].astype(np.int64)
    idx = np.concatenate([np.asarray(i, np.int64) for i, _ in reads])
    al = np.concatenate([np.asarray(a, np.int8) for _, a in reads])
    return off, idx, al


def _region(n_reads, length, region, rng, spacing=200):
    """Markers (Poisson, `spacing` bp apart on average) on a region, and reads of `length` bp starting
    uniformly so that they lie within it."""
    sites = np.sort(rng.choice(region, size=region // spacing, replace=False)).astype(np.int64)
    starts = rng.integers(0, region - length, n_reads)
    return sites, starts


def test_marker_counts_runs_and_crossovers():
    """A bad marker shows the other allele in every read; single bad markers and runs of three are both
    found, and crossover reads add no disagreement at good markers."""
    rng = np.random.default_rng(2)
    n_markers, err = 200, 0.02
    bad = np.zeros(n_markers, bool)
    bad[[20, 100, 101, 102, 150]] = True                     # one single, one run of three, one single
    reads, use = [], []
    for r in range(300):
        s = int(rng.integers(0, n_markers - 40))
        i = np.arange(s, s + 40)
        h = np.full(40, rng.integers(2), np.int8)
        if r % 5 == 0:                                        # a crossover in 20% of the reads
            h[int(rng.integers(5, 35)):] ^= 1
        a = h ^ (rng.random(40) < err) ^ bad[i]
        reads.append((i, a.astype(np.int8)))
        use.append(True)
    off, idx, al = _csr(reads)
    ps = np.zeros(n_markers, np.int64)
    lo, tested, dis = qc.marker_counts(off, idx, al, ps, np.array(use))
    t = np.zeros(n_markers, np.int64)
    x = np.zeros(n_markers, np.int64)
    t[lo:lo + tested.size] = tested
    x[lo:lo + dis.size] = dis
    assert (x[bad] >= 0.9 * t[bad]).all() and (t[bad] > 20).all()
    good = ~bad & (t > 0)
    share = x[good].sum() / t[good].sum()
    assert share < 2 * err                                    # only miscalls: crossovers add nothing
    q = err * (1 - err) / ((1 - err) ** 2 + err ** 2)
    drop, p = qc.bad_markers(t, x, t * q)
    assert drop[bad].all() and not drop[~bad].any()
    # reads not in `use` and markers not kept are ignored
    lo2, t2, _ = qc.marker_counts(off, idx, al, ps, np.zeros(len(reads), bool))
    assert t2.size == 0
    keep = ~bad
    lo3, t3, x3 = qc.marker_counts(off, idx, al, ps, np.array(use), keep)
    full = np.zeros(n_markers, np.int64)
    full[lo3:lo3 + t3.size] = t3
    assert (full[bad] == 0).all()


def test_bad_markers_bonferroni():
    """One-sided binomial test against MARKER_ERROR_FOLD times the expected rate, Bonferroni over the
    markers tested."""
    tested = np.array([100, 100, 100, 0])
    dis = np.array([2, 10, 40, 0])
    drop, p = qc.bad_markers(tested, dis, 0.02 * tested)
    assert p[0] == pytest.approx(stats.binom.sf(1, 100, K.MARKER_ERROR_FOLD * 0.02))
    assert p[3] == 1.0                                        # untested
    assert drop.tolist() == [False, p[1] < K.MARKER_ALPHA / 3, True, False]


def test_bad_markers_tolerance():
    """At a depth where any excess is significant, the disagreement check still keeps a marker no worse
    than MARKER_ERROR_FOLD times the modeled rate (1.5-fold here), and drops one at 3-fold and a marker
    wrong in every read."""
    tested = np.full(4, 100_000)
    dis = np.array([1000, 1500, 3000, 90_000])
    drop, p = qc.bad_markers(tested, dis, 0.01 * tested)
    assert stats.binom.sf(1499, 100_000, 0.01) < 1e-40          # 1.5-fold: far beyond chance at this depth
    assert drop.tolist() == [False, False, True, True] and p[1] > 0.5


def test_triplet_counts_match_per_read():
    """The vectorized counts (all reads of a stretch at once) equal the per-read counts on collapsed loci,
    phase sets apart."""
    rng = np.random.default_rng(4)
    pos = np.sort(rng.choice(100_000, 2000, replace=False)).astype(np.int64)
    pos[50:60] = pos[49] + np.arange(1, 11)                   # a cluster: markers closer than LOCUS_GAP_BP
    pos = np.sort(pos)
    ps = np.where(pos < 50_000, 0, 1).astype(np.int64)
    reads = []
    for _ in range(200):
        s = int(rng.integers(0, 1900))
        i = np.arange(s, s + int(rng.integers(3, 100)))
        i = i[i < pos.size]
        reads.append((i, (rng.random(i.size) < 0.1).astype(np.int8)))
    off, idx, al = _csr(reads)
    use = np.ones(len(reads), bool)
    use[::7] = False
    k, n = qc.triplet_counts(off, idx, al, pos, ps, use)
    for r, (i, a) in enumerate(reads):
        if not use[r]:
            assert k[r] == n[r] == 0
            continue
        kk = nn = 0
        for v in np.unique(ps[i]):
            sel = ps[i] == v
            _, _, la = call.collapse(pos[i][sel], a[sel])
            x, y = call.triplet_counts(la)
            kk += x
            nn += y
        assert (k[r], n[r]) == (kk, nn)
    pairs = qc.count_pairs(k, n)
    assert pairs[:, 2].sum() == int((n > 0).sum())
    assert (qc.merge_pairs([pairs, pairs])[:, 2] == 2 * pairs[:, 2]).all()


def test_site_test_values():
    """One-sided exact binomial p-value against the most one site can carry: rho x width + 2 cM, at most
    1/2."""
    p, share = qc.site_test([3, 2, 1, 40, 20], [3, 2, 1, 1000, 1000], [1000, 1000, 1000, 2000, 2000], RHO)
    assert share == pytest.approx(0.02 + RHO * np.array([1000, 1000, 1000, 2000, 2000]))
    assert p[:3] == pytest.approx(share[:3] ** np.array([3, 2, 1]))
    assert p[3] < 1e-4 < 0.5 < p[4]
    assert qc.site_test([5], [10], [1e9], 1.0)[1] == pytest.approx([0.5])
    # Bonferroni over every site; a site needs two or more switching reads to be flagged
    flag, m = qc.site_flags([1, 2, 3], [1e-9, 0.03, 1e-3])
    assert m == 3 and flag.tolist() == [False, False, True]


def test_clusters_touching():
    """Intervals that touch (the reads differ only in which side of one marker the switch lies) form one
    site whose reads all count: a phase error at 5x whose spanning reads split 2 + 2 because two of them
    misread the marker next to it is one site of 4 of 4, flagged; intervals with a switch position
    between them stay apart."""
    s = np.array([1_067_354, 1_067_500, 1_068_662, 1_068_662])
    e = np.array([1_068_661, 1_068_661, 1_070_140, 1_069_900])
    cid, a, b, k, holds = qc.clusters(s, e)
    assert cid.tolist() == [0, 0, 0, 0] and k.tolist() == [4] and holds.all()
    assert (a[0], b[0]) == (1_067_500, 1_068_661)               # where the most intervals overlap
    cid, a, b, k, _ = qc.clusters(np.array([100, 202]), np.array([200, 300]))
    assert cid.tolist() == [0, 1] and k.tolist() == [1, 1]
    kk, n, p, flag = _sites(list(zip(s, e)), [(1_050_000, 1_080_000)] * 4, RHO, extra_tests=12)
    assert (kk.tolist(), n.tolist(), flag.tolist()) == ([4], [4], [True])


def test_spanning_counts():
    rng = np.random.default_rng(6)
    u = rng.integers(0, 1000, 500)
    v = u + rng.integers(1, 300, 500)
    a = rng.integers(0, 1000, 200)
    b = a + rng.integers(0, 100, 200)
    want = [int(((u <= x) & (v > y)).sum()) for x, y in zip(a, b)]
    assert qc.spanning(u, v, a, b).tolist() == want


def test_phase_set_breaks():
    pos = np.array([10, 20, 30, 40, 50, 60])
    ps = np.array([0, 0, 0, 0, 7, 7])
    out = qc.phase_set_breaks(pos, ps, [30, 55])
    assert out.tolist() == [0, 0, 31, 31, 51, 61]             # new sets named by their first marker (1-based)
    assert qc.phase_set_breaks(pos, ps, []).tolist() == ps.tolist()


def _sites(intervals, windows, rho, extra_tests=0):
    """k, n, p-values and flags of the clusters of `intervals` (switch positions) among `windows`, with
    extra_tests more sites counted in the Bonferroni correction (a larger run)."""
    s, e = np.array([x for x, _ in intervals]), np.array([y for _, y in intervals])
    cid, a, b, k, _ = qc.clusters(s, e)
    width = np.bincount(cid, weights=e - s) / np.bincount(cid)
    n = np.maximum(qc.spanning([w[0] for w in windows], [w[1] for w in windows], a, b), k)
    p, _ = qc.site_test(k, n, width, rho)
    return k, n, p, (k >= 2) & (p < K.SITE_ALPHA / (k.size + extra_tests))


def test_phase_error_flagged_at_5x():
    """At 5x a phase error is spanned by a few reads that all switch there. Against the most one site can
    carry (0.02 + rho x width, here 0.02), 4 of 4 (p = 1.7e-7), 3 of 3 (8.3e-6) and 4 of 5 (8.3e-7) are
    flagged. 2 of 2 has p = 4.2e-4: flagged when fewer than 120 sites are tested (0.05 / 4.2e-4), not
    in a run testing more. 1 of 1 is never flagged: one read cannot tell a phase error from a crossover."""
    win = [(1000, 30_000), (5000, 34_000), (8000, 37_000), (12_000, 41_000)]
    iv = [(19_801, 20_000), (19_850, 20_400), (19_700, 20_000), (19_801, 20_100)]
    for m, want_n in ((4, 4), (3, 3), (2, 2)):
        k, n, p, flag = _sites(iv[:m], win[:m], RHO)
        assert (k.tolist(), n.tolist(), flag.tolist()) == ([m], [want_n], [True]), (m, p)
        assert p[0] == pytest.approx((0.02 + RHO * np.mean([e - s for s, e in iv[:m]])) ** m)
    k, n, p, flag = _sites(iv, win + [(15_000, 44_000)], RHO)
    assert (k.tolist(), n.tolist(), flag.tolist()) == ([4], [5], [True])
    k, n, p, flag = _sites(iv[:2], win[:2], RHO, extra_tests=150)
    assert flag.tolist() == [False] and p[0] > K.SITE_ALPHA / 151
    k, n, p, flag = _sites(iv[:1], win[:1], RHO)
    assert flag.tolist() == [False]


def test_artifact_share_flagged():
    """A share of 20% of the spanning reads switching at one site (an artifact, not a phase flip) is
    flagged at 200x; the share-above-one-half rule could never see it."""
    rng = np.random.default_rng(31)
    u = rng.integers(0, 40_000, 400)
    win = [(int(x), int(x) + 16_000) for x in u]
    span = [w for w in win if w[0] <= 29_900 and w[1] > 30_050]
    hit = [w for w in span if rng.random() < 0.2]
    iv = [(29_900, 30_050)] * len(hit)
    k, n, p, flag = _sites(iv, win, RHO)
    assert k[0] == len(hit) and n[0] == len(span) and 0.15 < k[0] / n[0] < 0.25
    assert flag.tolist() == [True] and p[0] < 1e-10


def test_hotspot_2cm_rarely_flagged():
    """A hotspot of exactly 2 cM (2% of the reads spanning it cross over in it) at 2,000x, with every
    hotspot crossover's interval covering the whole hotspot (the most power to flag it), and background
    crossovers at rho in marker-gap intervals: flagged in fewer than 5% of 200 replicates."""
    flagged = 0
    for rep in range(200):
        rng = np.random.default_rng([41, rep])
        u = rng.integers(0, 84_000, 11_500)
        v = u + 16_000
        span = (u <= 50_000) & (v > 52_000)
        hot = span & (rng.random(u.size) < 0.02)
        bg = rng.random(u.size) < RHO * 16_000
        x = u + rng.integers(0, 16_000, u.size)
        gap0 = x // 200 * 200
        iv = [(50_000, 52_000)] * int(hot.sum()) + list(zip(gap0[bg & ~hot], gap0[bg & ~hot] + 200))
        k, n, p, flag = _sites(iv, list(zip(u, v)), RHO)
        flagged += bool(flag.any())
    assert flagged < 10, flagged


def test_hotspot_keeps_pass():
    """A crossover hotspot of 300x the background (2 kb wide) at 2,000x depth: about 2.5% of the reads
    spanning its deepest point switch there, within what a 2-cM hotspot and the background can carry, so
    no read is flagged; neither marker check drops a marker near it (crossover reads never count against
    a marker, and they shift no marker's allele balance against its neighbors)."""
    rng = np.random.default_rng(12)
    region, length, err = 100_000, 20_000, 0.02
    sites, starts = _region(10_000, length, region, rng)
    hot = (50_000, 52_000)
    reads, xo, wins = [], [], []
    for s in starts:
        sel = np.flatnonzero((sites >= s) & (sites < s + length))
        h = np.full(sel.size, rng.integers(2), np.int8)
        x = None
        if hot[0] >= s and hot[1] <= s + length and rng.random() < 300 * RHO * (hot[1] - hot[0]):
            x = int(rng.integers(*hot))
        elif rng.random() < RHO * length:
            x = int(s + rng.integers(1, length))
        if x is not None:
            h[sites[sel] >= x] ^= 1
        a = (h ^ (rng.random(sel.size) < err)).astype(np.int8)
        reads.append((sel, a))
    evs = [call.evidence(*call.collapse(sites[i], a), err) for i, a in reads]
    ok = [e for e in evs if e["terms"] is not None]
    rho, q, _ = call.fit_rates(np.array([e["terms"] for e in ok]), np.array([e["span"] for e in ok]))
    for e in ok:
        wins.append(e["window"])
    for e in evs:
        c = call.decide(e, rho, q)
        if c["kind"] == "crossover":
            xo.append(c["interval"])
    k, n, p, flag = _sites(xo, wins, rho)
    j = int(np.argmax(k))
    assert len(xo) > 50 and k[j] >= 15 and n[j] > 1000        # the hotspot: many switching reads at one site,
    assert k[j] / n[j] < 0.05                                 # a small share of the reads spanning it
    assert not flag.any()
    off, idx, al = _csr(reads)
    lo, t, x = qc.marker_counts(off, idx, al, np.zeros(sites.size, np.int64), np.ones(len(reads), bool))
    qe = err * (1 - err) / ((1 - err) ** 2 + err ** 2)
    drop, _ = qc.bad_markers(t, x, t * qe)
    assert not drop.any()
    n, k2 = qc.allele_counts(off, idx, al, sites.size, np.ones(len(reads), bool))
    [(bal, _, _)] = qc.allele_balance([(sites, np.zeros(sites.size, np.int64), n, k2)])
    assert not bal.any()


# ---------------------------------------------------------------- allele balance

def _balance_counts(pos, share, depth, err, rng):
    """Per-marker reads and a2 reads: depth reads per marker (Poisson), a2 at the marker's share among
    gametes, then miscalled at err."""
    n = rng.poisson(depth, pos.size)
    q = share * (1 - err) + (1 - share) * err
    return n, rng.binomial(n, q)


def test_allele_balance_one_haplotype_clusters():
    """Clusters of markers wrong in one haplotype (6 kb and 40 kb, markers every ~1 kb): the reads of
    both haplotypes show a2 there, so the a2 share is ~0.99 against ~0.5 on both sides. Every marker of
    both clusters is dropped, at 200x and at 30x, and no good marker. At a genome-scale Bonferroni count
    (10^6 markers) they are still all dropped at 200x; at 30x only some are (see ALLELE_BALANCE_ALPHA: about
    40 reads per marker are needed there), which is not asserted."""
    for depth in (200, 30):
        rng = np.random.default_rng(depth)
        pos = np.sort(rng.choice(500_000, 500, replace=False))
        bad = ((pos >= 100_000) & (pos < 106_000)) | ((pos >= 200_000) & (pos < 240_000))
        n, k2 = _balance_counts(pos, np.where(bad, 1.0, 0.5), depth, 0.0075, rng)
        [(drop, p, ex)] = qc.allele_balance([(pos, np.zeros(pos.size, np.int64), n, k2)], err=0.0075)
        assert drop[bad].all() and not drop[~bad].any(), (depth, int(drop[bad].sum()), int(drop[~bad].sum()))
        assert np.nanmax(p[~bad]) <= 1 and (ex[bad] < 0.75 * n[bad]).all()
        if depth == 200:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(K, "ALLELE_BALANCE_ALPHA", 0.05 * pos.size / 1e6)
                [(drop, _, _)] = qc.allele_balance([(pos, np.zeros(pos.size, np.int64), n, k2)], err=0.0075)
            assert drop[bad].all() and not drop[~bad].any()


def _tables(rng):
    """Two-by-two tables (k of n reads show a2 at the marker, kk of nn on one side): every combination of
    extreme values, and random ones."""
    rows = []
    for n in (1, 2, 5, 30, 200, 2000):
        for nn in (1, 3, n, 10 * n, 1000 * n):
            for k in sorted({0, 1, n // 2, n - 1, n}):
                for kk in sorted({0, 1, nn // 2, nn - 1, nn}):
                    rows.append((k, n, kk, nn))
    for _ in range(2000):
        n, nn = int(rng.integers(1, 3000)), int(rng.integers(1, 300_000))
        rows.append((int(rng.binomial(n, rng.random())), n, int(rng.binomial(nn, rng.random())), nn))
    return [np.array(x) for x in zip(*rows)]


def test_balance_exact_and_screen():
    """The exact test of the allele balance, without a tolerance, is the two-sided hypergeometric test
    (twice the smaller tail; scipy's values); with a tolerance its p-value only grows; and the screen's
    bound never exceeds the exact p-value at the same tolerance, on extreme and random tables: a marker
    the screen passes over could never have been dropped by the exact test. With a tolerance the bound
    is tighter (larger) than without."""
    k, n, kk, nn = _tables(np.random.default_rng(71))
    p0 = qc.balance_p(k, n, kk, nn)
    ref = np.minimum(1.0, 2 * np.minimum(stats.hypergeom.cdf(k, n + nn, k + kk, n),
                                         stats.hypergeom.sf(k - 1, n + nn, k + kk, n)))
    big = ref > 1e-200
    assert np.allclose(p0[big], ref[big], rtol=1e-7) and (p0[~big] < 1e-190).all()
    slack = qc._SLACK                        # rounding of log-gamma sums, which the screen allows for
    bound = qc.balance_bound(k, n, kk, nn)
    assert (bound <= p0 * slack).all()
    for up, down in ((0.005, 0.005), (0.02, 0.01), (0.1, 0.3)):
        pt = qc.balance_p(k, n, kk, nn, up, down)
        bt = qc.balance_bound(k, n, kk, nn, up, down)
        assert (pt * slack >= p0).all() and (bt <= pt * slack).all() and (bt * slack >= bound).all()
    # at tens of millions of reads, where bound and p-value are equal, rounding can lift the bound above it
    t = [np.array([x]) for x in (3, 3, 12_000_000, 40_000_000)]
    assert qc.balance_bound(*t) <= qc.balance_p(*t) * slack
    assert qc._screen(qc.balance_bound(*t), qc.balance_p(*t)[0]).tolist() == [0]     # a threshold at its p-value
    assert np.isnan(qc.balance_p([3], [5], [0], [0])).all() and np.isnan(qc.balance_bound([3], [5], [0], [0])).all()


def test_allele_balance_screen_counts():
    """Speed guard, counted in exact tests rather than seconds: on 100,000 markers in one phase set at 50x
    with 20 markers wrong in one haplotype, the screen sends to the exact test only the markers that could
    be dropped (at most the bad ones plus 0.1% of the rest per side and pass, instead of every marker),
    and the markers dropped are exactly those of the exact test run on every marker."""
    rng = np.random.default_rng(72)
    N = 100_000
    pos = np.sort(rng.choice(N * 100, N, replace=False)).astype(np.int64)
    bad = np.zeros(N, bool)
    bad[rng.choice(N, 20, replace=False)] = True
    n, k2 = _balance_counts(pos, np.where(bad, 1.0, 0.5), 50, 0.01, rng)
    chrom = [(pos, np.zeros(N, np.int64), n, k2)]
    sizes = []
    exact = qc.balance_p

    def counting(*a, **kw):
        sizes.append(np.size(a[0]))
        return exact(*a, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qc, "balance_p", counting)
        [(drop, _, _)] = qc.allele_balance(chrom, err=0.01)
        passes = len(sizes) // 2                              # one call per side and pass
        assert drop[bad].all() and not drop[~bad].any()
        assert 0 < sum(sizes) <= 2 * passes * (bad.sum() + N // 1000), (sum(sizes), passes)
        mp.setattr(qc, "balance_bound", lambda k, n, kk, nn, up=0, down=0: np.where(np.asarray(nn) > 0, 0.0, np.nan))
        sizes.clear()
        [(every, _, _)] = qc.allele_balance(chrom, err=0.01)
        assert sum(sizes) >= 2 * N and (every == drop).all()


def test_allele_balance_tolerance():
    """At very high depth (10,000 reads per marker) a small allele bias is significant. A marker whose a2
    share is within the miscall rate of its neighbors' is no worse than MARKER_ERROR_FOLD (2) times the
    modeled miscall rate in the reads of either haplotype, so it is kept (a shift of 0.6 x err, z = 5.4);
    a marker shifted by three times that, and a marker wrong in one haplotype, are still dropped. Without
    the tolerance (err = 0) the small shifts are dropped too."""
    rng = np.random.default_rng(73)
    N, depth, err = 600, 10_000, 0.05
    pos = np.arange(N, dtype=np.int64) * 1000
    small = np.arange(20, N, 100)
    large, onehap = small + 30, small + 60
    share = np.full(N, 0.5)
    share[small] += 0.6 * err
    share[large] += 3 * err
    share[onehap] = 1.0
    n = rng.poisson(depth, N)
    k2 = rng.binomial(n, share * (1 - err) + (1 - share) * err)
    chrom = [(pos, np.zeros(N, np.int64), n, k2)]
    [(drop, _, _)] = qc.allele_balance(chrom, err=err)
    assert drop[large].all() and drop[onehap].all() and not drop[small].any()
    assert drop.sum() == large.size + onehap.size
    [(drop0, _, _)] = qc.allele_balance(chrom)
    assert drop0[small].all() and drop0[large].all() and drop0[onehap].all()


def test_allele_balance_keeps_distortion():
    """Segregation distortion of 60:40 over 1 Mb (a step at both ends, harsher than the gradual change
    recombination makes) keeps at least 95% of its markers, at 200x and at 2,000x: at the edges a marker
    still agrees with the side inside the region. Markers in other phase sets are not compared."""
    for depth in (200, 2000):
        rng = np.random.default_rng(depth + 1)
        pos = np.sort(rng.choice(3_000_000, 3000, replace=False))
        inside = (pos >= 1_000_000) & (pos < 2_000_000)
        n, k2 = _balance_counts(pos, np.where(inside, 0.6, 0.5), depth, 0.0075, rng)
        [(drop, _, _)] = qc.allele_balance([(pos, np.zeros(pos.size, np.int64), n, k2)])
        assert (~drop[inside]).mean() >= 0.95 and (~drop).mean() >= 0.95, (depth, int(drop.sum()))
    # a phased VCF: haplotype labels flip between phase sets (0.6 in one, 0.4 in the next): no marker lost
    ps = np.where(pos < 1_500_000, 1, 1_500_001)
    k2 = np.where(ps == 1, k2, n - k2)
    [(drop, _, _)] = qc.allele_balance([(pos, ps, n, k2)])
    assert (~drop).mean() >= 0.95


def test_allele_counts_layout():
    reads = [([0, 1, 2], [0, 1, 1]), ([1, 2, 3], [1, 1, 0]), ([2, 3], [0, 0])]
    off, idx, al = _csr(reads)
    n, k2 = qc.allele_counts(off, idx, al, 5, np.array([True, True, True]))
    assert n.tolist() == [1, 2, 3, 2, 0] and k2.tolist() == [0, 2, 2, 0, 0]
    n, k2 = qc.allele_counts(off, idx, al, 5, np.array([True, False, True]), keep=np.array([1, 1, 0, 1, 1], bool))
    assert n.tolist() == [1, 1, 0, 1, 0] and k2.tolist() == [0, 1, 0, 0, 0]
