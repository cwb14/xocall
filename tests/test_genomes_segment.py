"""Blocks of a unit (xocall.genomes.segment), against every possible answer written out."""
import itertools
import math

import numpy as np
from scipy.linalg import expm

from xocall.genomes import caller as C
from xocall.genomes import segment as G

W = 20_000


def _model(rng, cost):
    mu = np.log(10.0 ** np.array([rng.uniform(-5, -3.5), rng.uniform(-3, -2)]))
    em = C.emission_model(mu, rng.uniform(0.01, 0.8, 2), math.exp(mu.mean()), W)
    return C.segment_model(em, cost / math.log(10))


def _span(pos, T, s, e, state, m):
    """Log-likelihood of one stretch, written out: every path of classes, matrix exponentials for the gaps."""
    lam, w = m.lam[state], np.exp(m.logw[state])
    k = lam.size
    Q = np.tile(w, (k, 1)) / W
    np.fill_diagonal(Q, 0)
    gen = Q - np.diag(Q.sum(axis=1) + lam)
    one = np.ones(k)
    inside = [int(x) for x in pos if s <= x < e]
    left = max([int(x) for x in pos if x < s], default=0)
    right = min([int(x) for x in pos if x >= e], default=T)
    if not inside:
        return math.log(w @ expm(gen * (right - left)) @ one)
    a = w @ expm(gen * (inside[0] - left)) if state == 0 or s == 0 else w
    z = expm(gen * (right - inside[-1])) @ one if state == 0 or e == T else one
    P = [expm(gen * (y - x)) for x, y in zip(inside, inside[1:])]
    best = 0.0
    for c in itertools.product(range(k), repeat=len(inside)):
        v = a[c[0]] * lam[c[0]] * z[c[-1]]
        for p, x, y in zip(P, c, c[1:]):
            v *= p[x, y] * lam[y]
        best = max(best, v)
    return math.log(best)


def _all_paths(pos, T):
    """Every way to cut [0, T) into stretches: a state for each SNV, and an I stretch or none in each gap between two
    D SNVs or a D SNV and the edge."""
    n = len(pos)
    for lab in itertools.product((0, 1), repeat=n):
        gaps = [i for i in range(n + 1) if (i == 0 or lab[i - 1]) and (i == n or lab[i])]
        for empty in itertools.product((0, 1), repeat=len(gaps)):
            cut = {i for i, x in zip(gaps, empty) if x}
            d, at = [], None                         # D stretches
            for i in range(n):
                if not lab[i]:
                    continue
                if i and lab[i - 1] and i not in cut:
                    d[-1][1] = pos[i] + 1
                else:
                    d.append([0 if i == 0 and 0 not in cut else pos[i], pos[i] + 1])
            if n and lab[-1] and n not in cut:
                d[-1][1] = T
            st, at = [], 0
            for s, e in d:
                st += [(at, s, 0)] * int(s > at) + [(s, e, 1)]
                at = e
            yield st + [(at, T, 0)] * int(at < T)


def _small(rng):
    T = int(rng.integers(50, 8000))
    n = int(rng.integers(0, 6))
    pos = rng.integers(0, T, n) if rng.random() < 0.5 else \
        np.clip(rng.choice([0.1, 0.5, 0.85], n) * T + rng.normal(0, 0.03 * T, n), 0, T - 1).astype(int)
    return np.unique(pos).astype(np.int64), T


def test_best_path_is_the_best_of_all():
    """On small random units the path scores as much as the best of all paths, each scored by its definition."""
    rng = np.random.default_rng(11)
    several = 0
    for _ in range(60):
        pos, T = _small(rng)
        m = _model(rng, rng.uniform(0, 3))
        seen = {}

        def score(st):
            for b in st:
                if b not in seen:
                    seen[b] = _span(pos, T, *b, m)
            return sum(seen[b] for b in st) - m.cost * (len(st) - 1)
        best = max(score([tuple(map(int, b)) for b in st]) for st in _all_paths(pos, T))
        got = [tuple(b) for b in G.stretches(pos, T, m).tolist()]
        assert abs(score(got) - best) < 1e-8
        several += len(got) > 1
    assert several > 15


def _all_blocks(st, lmin):
    """(bases given another state than that of their stretch, number of blocks, blocks) of every allowed cut."""
    n, T = len(st), st[-1][1]
    for k in range(n):
        for cuts in itertools.combinations(range(1, n), k):
            at = (0, *cuts, n)
            for first in ((0, 1) if k == 0 else (st[cuts[0] - 1][2],)):
                bl = [(st[i][0], st[j - 1][1], first ^ (x & 1)) for x, (i, j) in enumerate(zip(at, at[1:]))]
                own = [sum(e - s for s, e, z in st[i:j] if z == bl[x][2]) for x, (i, j) in enumerate(zip(at, at[1:]))]
                if k and (min(own) < lmin or
                          any(st[i - 1][2] != bl[x][2] for x, i in enumerate(cuts))):
                    continue
                wrong = sum(e - s for x, (i, j) in enumerate(zip(at, at[1:])) for s, e, z in st[i:j] if z != bl[x][2])
                assert bl[-1][1] == T
                yield wrong, len(bl), bl


def test_blocks_are_the_best_of_all():
    """Of all cuts at switches into blocks with at least the minimum of their own state, the one with the fewest bases
    given another state than that of their stretch, and of equals the fewest blocks. Compared on random stretches."""
    rng = np.random.default_rng(12)
    for _ in range(400):
        n = int(rng.integers(1, 11))
        at = np.r_[0, np.cumsum(rng.integers(1, 40, n))]
        s0 = int(rng.integers(0, 2))
        st = np.array([(at[i], at[i + 1], (s0 + i) % 2) for i in range(n)], dtype=np.int64)
        lmin = int(rng.integers(1, 60))
        bl = [tuple(b) for b in G.blocks(st, lmin).tolist()]
        every = list(_all_blocks([tuple(x) for x in st.tolist()], lmin))
        assert min(e[:2] for e in every) in [e[:2] for e in every if e[2] == bl]


def test_of_equal_blocks_the_fewest_are_taken():
    """One block or two give 5 bases another state each: one block."""
    st = np.array([(0, 4, 0), (4, 9, 1), (9, 10, 0), (10, 15, 1), (15, 18, 0), (18, 19, 1)], dtype=np.int64)
    every = list(_all_blocks([tuple(x) for x in st.tolist()], 5))
    least = min(e[0] for e in every)
    assert {e[1] for e in every if e[0] == least} == {1, 2}
    assert len(G.blocks(st, 5)) == 1


def test_divergent_minimum_is_on_the_reference_and_in_snvs():
    """A divergent stretch of 17 kb compared, spread over 32 kb of the reference, is a block when it holds as many SNVs
    as a minimum block at the boundary rate would; a few SNVs on both sides of a 40-kb gap are not. An identical
    stretch is measured by what was compared."""
    st = np.array([(0, 500_000, 0), (500_000, 517_000, 1), (517_000, 900_000, 0)], dtype=np.int64)
    ref = np.array([520_000, 32_000, 400_000])
    assert len(G.blocks(st, 20_000, ref, np.array([50, 326, 40]), 20)) == 3
    assert len(G.blocks(st, 20_000, ref, np.array([50, 19, 40]), 20)) == 1
    assert len(G.blocks(st, 20_000, np.array([520_000, 19_000, 400_000]), np.array([50, 326, 40]), 20)) == 1
    st[:, 2] = 1 - st[:, 2]
    assert len(G.blocks(st, 20_000, ref, np.array([2_000, 2, 2_000]), 20)) == 1


def test_block_lod_is_the_evidence_in_powers_of_ten():
    """One rate per state: an identical block of 100 kb without SNVs in sequence at 1e-3 has odds of e^(100,000 x
    (1e-3 - 1e-5)), LOD 43.0 by hand."""
    m = C.segment_model(dict(rates=[1e-5, 1e-3], weights=[1.0, 1.0], state=[0, 1], class_switch=1 / W), 3.0)
    pos = np.r_[np.arange(0, 100_000, 1_000), 99_999, np.arange(200_000, 300_000, 1_000)]
    st = G.stretches(pos, 300_000, m)
    bl = G.blocks(st, 20_000)
    assert [b[2] for b in bl.tolist()] == [1, 0, 1]
    assert abs(G.block_lods(pos, 300_000, st, bl, m)[1] - 100_000 * (1e-3 - 1e-5) / math.log(10)) < 0.05


def _mosaic(rng):
    T, pos, p, lab = int(rng.integers(2, 300_000)), [], 0, int(rng.integers(0, 2))
    size, rate = 10 ** rng.uniform(3, 5), (10 ** rng.uniform(-6, -4), 10 ** rng.uniform(-3.3, -2))
    while p < T:
        e = min(T, p + int(rng.exponential(size)) + 1)
        pos.append(p + rng.integers(0, e - p, rng.poisson(rate[lab] * (e - p))))
        p, lab = e, 1 - lab
    return np.unique(np.concatenate(pos)).astype(np.int64), T


def test_splice_is_the_path_of_the_chimera():
    """Two units joined at any place, their edges included: the path from their tables is that of the whole."""
    rng = np.random.default_rng(13)
    for _ in range(60):
        m = _model(rng, rng.uniform(0, 7))
        units = [_mosaic(rng) for _ in range(3)]
        tables = [G.scores(p, T, m) for p, T in units]
        for _ in range(30):
            a, b = rng.integers(0, 3, 2)
            (pa, Ta), (pb, Tb) = units[a], units[b]
            ua = int(rng.choice([1, Ta, rng.integers(1, Ta + 1)]))
            ub = int(rng.choice([0, Tb - 1, rng.integers(0, Tb)]))
            pos = np.r_[pa[pa < ua], pb[pb >= ub] - ub + ua]
            assert np.array_equal(G.stretches(pos, ua + Tb - ub, m), G.splice(tables[a], ua, tables[b], ub, m))


def test_every_block_has_its_lod():
    """The LOD of each block against leaving it out is at least that asked for each switch it adds."""
    rng = np.random.default_rng(14)
    several = 0
    for _ in range(150):
        lod = rng.uniform(0, 4)
        m = _model(rng, lod * math.log(10))
        pos, T = _mosaic(rng)
        st = G.stretches(pos, T, m)
        bl = G.blocks(st, int(10 ** rng.uniform(1, 4.5)))
        ends = np.full(len(bl), 2)
        ends[0] -= 1
        ends[-1] -= 1
        assert (G.block_lods(pos, T, st, bl, m) >= ends * lod - 1e-8).all()
        assert (bl[1:, 0] == bl[:-1, 1]).all() and bl[0, 0] == 0 and bl[-1, 1] == T
        several += len(bl) > 2
    assert several > 30


def test_short_cluster_is_not_stretched_to_a_block():
    """A cluster of 60 SNVs in 1.5 kb of identical sequence is strong evidence for a divergent stretch of 1.5 kb and
    for nothing longer: no block of 20 kb. The same for an SNV-free 10 kb in divergent sequence. Both at 60 kb are
    blocks."""
    rng = np.random.default_rng(15)
    m = C.segment_model(C.emission_model(np.log([1.5e-4, 7e-3]), np.array([0.5, 0.4]), 1e-3, W), 3.0)
    for size, d, n_blocks in ((1_500, 1, 1), (10_000, 0, 1), (60_000, 1, 3), (60_000, 0, 3)):
        a, z = 1_000_000, 1_000_000 + size
        pos = np.flatnonzero(rng.random(2_000_000) < (1.5e-4 if d else 7e-3))
        pos = pos[(pos < a) | (pos >= z)]
        if d:
            pos = np.union1d(pos, np.linspace(a, z - 1, max(60, int(7e-3 * size))).astype(int))
        st = G.stretches(pos, 2_000_000, m)
        assert len(st) == 3 and len(G.blocks(st, 20_000)) == n_blocks
