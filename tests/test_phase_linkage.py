import dataclasses

import numpy as np
import pytest

from xocall.family import _constants as fc
from xocall.family import decode, markers, observe, phase
from xocall.simulate.family import simulate_family


def _moved_in(tmp_path, cross, n, parents, seed, run, at, k=4):
    """c1 with a stretch of non-segregating sites (run, or a list of them) and k neighboring markers of c2 put at
    positions `at` inside it: once the stretch's own markers leave, the moved markers are alone there and linked
    to each other."""
    runs = [run] if np.isscalar(run[0]) else list(run)
    vcf, truth = simulate_family(cross, n, {"c1": 1_500_000, "c2": 1_000_000}, 1e-3, 20.0, 0.005, seed=seed,
                                 parents_in_vcf=parents, ref_is_parent1=parents, locus_depth_cv=0.3,
                                 runs={"c1": [(a, b, "fixed") for a, b in runs]}, out=str(tmp_path / f"i{seed}.vcf.gz"))
    roles = truth.attrs["roles"]
    o1, o2 = (observe.read_vcf_chrom(vcf, c, list(roles)) for c in ("c1", "c2"))
    src = np.nonzero(o2.pos > 400_000)[0][:k]
    order = np.argsort(np.r_[o1.pos, at], kind="stable")

    def both(a, b):
        return np.concatenate([a, b])[order]
    o = dataclasses.replace(o1, pos=both(o1.pos, at), ref=both(o1.ref, o2.ref[src]), alt=both(o1.alt, o2.alt[src]),
                            ad_ref=both(o1.ad_ref, o2.ad_ref[src]), ad_alt=both(o1.ad_alt, o2.ad_alt[src]))
    return markers.classify(o, roles, cross, 150, "dna")


@pytest.mark.parametrize("cross,n,parents,seed", [("f2", 30, False, 2), ("f1", 40, True, 1)])
def test_a_block_linked_to_neither_side_leaves_the_track(tmp_path, cross, n, parents, seed):
    # four markers from another chromosome, alone in a 300 kb stretch whose own sites do not segregate: they are
    # linked to each other, so they vouch for each other's phase, and half the family would seem to switch into
    # them and back. Linked to neither side, they leave the track; the two sides are joined across the stretch
    run, at = (600_000, 900_000), np.array([700_000, 733_333, 766_666, 800_000])
    m = _moved_in(tmp_path, cross, n, parents, seed, run, at)
    tracks = phase.phase_chrom(m, cross)
    moved = np.isin(m.pos, at)
    assert moved.sum() == 4 and (m.reason[moved] == "unlinked").all()
    for t in tracks:
        assert not moved[t.idx].any()
        assert (t.segment == 0).all()                    # linked across the stretch: one segment
        assert all(j[2] > -fc.LOD_MIN for j in t.joints)
        pos = m.pos[t.idx]
        assert (pos < run[0]).sum() > 200 and (pos >= run[1]).sum() > 200


@pytest.mark.parametrize("cross,seed", [("f2", 1), ("bc", 1), ("f2", 2)])
def test_a_joint_worse_than_no_linkage_is_a_boundary(tmp_path, cross, seed):
    # with inbred parents the phase is given, and a stretch from elsewhere (c2, put 200 kb past the end of c1) fits
    # it as well as any: only linkage tells that the offspring switch across the gap far more than its length
    # allows. Such a joint is no joint: the two sides are separate segments
    vcf, truth = simulate_family(cross, 30, {"c1": 1_000_000, "c2": 500_000}, 1e-3, 20.0, 0.005, seed=seed,
                                 out=str(tmp_path / f"e{seed}.vcf.gz"))
    roles = truth.attrs["roles"]
    o1, o2 = (observe.read_vcf_chrom(vcf, c, list(roles)) for c in ("c1", "c2"))
    shift = 1_200_000
    o = dataclasses.replace(o1, pos=np.r_[o1.pos, o2.pos + shift], ref=np.r_[o1.ref, o2.ref],
                            alt=np.r_[o1.alt, o2.alt], ad_ref=np.r_[o1.ad_ref, o2.ad_ref],
                            ad_alt=np.r_[o1.ad_alt, o2.ad_alt])
    m = markers.classify(o, roles, cross, 150, "dna")
    (t,) = phase.phase_chrom(m, cross)
    assert m.fit["phase_known"] and t.idx.size > 0.95 * m.pos.size
    far = m.pos[t.idx] >= shift
    assert set(t.segment[~far]) == {0} and set(t.segment[far]) == {1}
    assert all(j[2] > -fc.LOD_MIN for j in t.joints)


@pytest.mark.parametrize("seed", [0, 1])
def test_only_scattered_markers_linked_to_no_side_leave_between_two_boundaries(seed):
    # a track in three segments: 0-0.3 Mb, 0.3-0.8 Mb, 0.8-1.1 Mb. The middle one leaves when it is four markers with
    # the pattern of another chromosome. It stays when they continue the left side, and when it is as dense as the
    # rest, whatever its pattern: that is sequence, from wherever it came
    n, r = 40, 1.0 / 3e6
    rng = np.random.default_rng(seed)
    home, foreign = rng.permutation(n) % 2, rng.permutation(n) % 2
    few, many = np.arange(400_000, 800_000, 100_000), np.arange(310_000, 790_000, 10_000)
    sides = np.arange(30) * 10_000
    for middle, pattern, leaves in ((few, foreign, True), (few, home, False), (many, foreign, False)):
        pos = np.r_[sides, middle, sides + 800_000]
        m = _plain(np.r_[np.tile(home, (30, 1)), np.tile(pattern, (middle.size, 1)), np.tile(home, (30, 1))], pos)
        _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
        t = ["A", np.arange(pos.size), np.zeros(pos.size, dtype=np.int8), np.array([middle[0], 800_000]), []]
        order = phase._Order(np.full(pos.size, "", dtype=object))
        assert phase._drop_scattered(m, t, em, r, 2, order) == leaves
        gone = np.isin(pos, middle) & leaves
        assert (order.barred == np.where(gone, "unlinked", "")).all() and t[1].tolist() == np.nonzero(~gone)[0].tolist()
        assert len(t[3]) == (1 if leaves else 2)


def _piece(m, idx, ph, em, r):
    lik, _, lpos = phase._track_lik(m, idx, ph, em, 2)
    own = np.unique(m.locus[idx])
    post = decode.posterior_batch(lik[own], lpos[own], r).astype(np.float64)
    at = phase._locus_pos(m)
    return {"idx": idx, "phase": ph.astype(np.int8), "left": post[0], "right": post[-1], "lo": int(at[idx[0]]),
            "hi": int(at[idx[-1]])}


def _plain(s, pos):
    """Markers that show the haplotypes s (markers, offspring; 0 or 1) without error."""
    x = np.where(s == 0, 1.0, -1.0).astype(np.float32)
    n = np.full(s.shape, 10, dtype=np.int32)
    return markers.Markers(chrom="c1", pos=pos.astype(np.int64), cls=np.full(pos.size, "ab", dtype=object), x=x, n=n,
                           k=np.where(x > 0, n, 0).astype(np.int32), locus=np.arange(pos.size, dtype=np.int64),
                           dropped={}, samples=[f"o{i}" for i in range(s.shape[1])],
                           allele=np.ones(pos.size, np.int8), reason=np.full(pos.size, "", dtype=object), fit={})


@pytest.mark.parametrize("seed", [0, 1])
def test_a_wide_gap_is_opened_where_no_linkage_fits_better(seed):
    # 40 offspring, 30 markers on either side of 0.15 Mb without any. 13 offspring have another haplotype behind the gap
    # than before it: one phase fits far better than its mirror image, but for a gap that holds 2 crossovers no
    # linkage fits better still. With 3 such offspring the two sides are linked
    n, r = 40, 1.0 / 3e6
    pos = np.r_[np.arange(30) * 10_000, np.arange(30) * 10_000 + 440_000]
    for switched, cuts in ((13, [440_000]), (3, [])):
        rng = np.random.default_rng(seed)
        s = np.tile(rng.integers(0, 2, n), (60, 1))
        s[30:, rng.permutation(n)[:switched]] ^= 1
        m = _plain(s, pos)
        _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
        t = ["A", np.arange(60), np.zeros(60, dtype=np.int8), np.zeros(0, dtype=np.int64), []]
        assert phase._open_wide_gaps(m, t, em, r, 2).tolist() == cuts


@pytest.mark.parametrize("n,seed", [(16, 6), (16, 8), (20, 6)])
def test_a_stretch_that_the_kept_pieces_missed_is_not_lost(tmp_path, monkeypatch, n, seed):
    # three pieces as the linkage search can leave them: parent 1 over the whole chromosome; a long piece of parent 2
    # that holds a few of parent 1's markers over 0.4-0.95 Mb, where it has none of its own; and the markers of
    # parent 2 over 0.4-0.95 Mb. The third piece overlaps both long ones but holds most of the markers there: that
    # stretch of parent 2 is served by it, and holds as many of them as the rest of the chromosome (3 reads per
    # offspring and marker: a stretch left without decoded states is not regrown from its ends)
    vcf, truth = simulate_family("f1", n, {"c1": 1_500_000}, 1e-3, 3.0, 0.005, seed=seed, parents_in_vcf=False,
                                 locus_depth_cv=0.3, out=str(tmp_path / "s.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    inside = (m.pos >= 400_000) & (m.pos < 950_000)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero(kind == "p2")[0]
    stray = p1[inside[p1]][::10]
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    a = np.setdiff1d(p1, stray)
    b1 = np.sort(np.r_[p2[~inside[p2]], stray])
    b2 = p2[inside[p2]]
    pieces = [_piece(m, i, hap[i], em, r) for i in (a, b1, b2)]
    monkeypatch.setattr(phase, "_pieces", lambda *args: [dict(p) for p in pieces])
    tracks = phase.phase_chrom(m, "f1")
    held_in = max(np.isin(b2, t.idx).mean() for t in tracks)
    held_out = max(np.isin(p2[~inside[p2]], t.idx).mean() for t in tracks)
    assert held_out > 0.3 and held_in > 0.85 * held_out
    for t in tracks:                                     # and each track holds one parent's markers
        share = (kind[t.idx] == "p1").mean()
        assert max(share, 1.0 - share) > 0.98


def test_short_pieces_are_left_whole(tmp_path):
    # at low depth the linkage search leaves many short pieces side by side; which of them holds a marker more over
    # a stretch is chance, so none is cut back (REGION_SHARE_P). A long piece that holds one marker where two others
    # hold ten or more each is cut there
    vcf, truth = simulate_family("f1", 40, {"c1": 1_500_000}, 1e-3, 3.0, 0.005, seed=4, parents_in_vcf=False,
                                 locus_depth_cv=0.3, out=str(tmp_path / "p.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero(kind == "p2")[0]
    short = [_piece(m, i, hap[i], em, r) for side in (p1, p2) for i in np.array_split(side, side.size // 3)]
    got = phase._by_region(m, short, 2, em, r, 2)
    assert len(got) == len(short) and all(np.array_equal(g["idx"], s["idx"]) for g, s in zip(got, short))
    # a long piece of parent 2 that holds every 20th marker of parent 1 between 0.5 and 1 Mb, where pieces of both
    # parents hold all theirs
    inside = (m.pos >= 500_000) & (m.pos < 1_000_000)
    long_ = np.sort(np.r_[p2[~inside[p2]], p1[inside[p1]][::20]])
    pieces = [_piece(m, i, hap[i], em, r) for i in (p1, long_, p2[inside[p2]])]
    got = phase._by_region(m, pieces, 2, em, r, 2)
    assert len(got) == 4                                 # the long piece in two, without the markers of parent 1
    assert all(not (np.isin(g["idx"], p1).any() and np.isin(g["idx"], p2).any()) for g in got)
    assert np.isin(p2, np.concatenate([g["idx"] for g in got])).all()       # and without losing any of its own


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_the_pieces_of_one_parent_count_together(tmp_path, seed):
    # the linkage search can leave a parent's markers in several pieces that lie over each other. Over 0.5-1 Mb
    # parent 1 is in two such pieces and parent 2 in five, each with fewer markers than either of parent 1's; a few
    # markers from elsewhere are there too. Together parent 2's pieces are the second haplotype: none is cut
    vcf, truth = simulate_family("f1", 40, {"c1": 1_500_000}, 2e-3, 10.0, 0.005, seed=seed, parents_in_vcf=False,
                                 out=str(tmp_path / f"t{seed}.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    inside = (m.pos >= 500_000) & (m.pos < 1_000_000)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero((kind == "p2") & inside)[0]
    pieces = [_piece(m, i, hap[i], em, r) for i in [p1[j::2] for j in range(2)] + [p2[j::5] for j in range(5)]]
    got = phase._by_region(m, pieces, 2, em, r, 2)
    assert len(got) == len(pieces) and all(g["idx"].size == q["idx"].size for g, q in zip(got, pieces))


def test_two_pieces_not_shown_to_differ_do_not_push_each_other_out(tmp_path, monkeypatch):
    # parent 1 is in two pieces that lie over each other at 0.7-0.9 Mb, where the offspring cannot tell whether they
    # are linked; parent 2 holds its slot. Each of the two also has one marker where the other is strong, so neither
    # serves its whole span. Where they meet neither stands out against the other, but both are parent 1's
    vcf, truth = simulate_family("f1", 40, {"c1": 1_500_000}, 2e-3, 10.0, 0.005, seed=7, parents_in_vcf=False,
                                 out=str(tmp_path / "d.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero(kind == "p2")[0]
    both = p1[(m.pos[p1] >= 700_000) & (m.pos[p1] < 900_000)]
    left = np.r_[p1[m.pos[p1] < 700_000][1:], both[::2], p1[-1]]
    right = np.r_[p1[0], both[1::2], p1[m.pos[p1] >= 900_000][:-1]]
    pieces = [_piece(m, i, hap[i], em, r) for i in (p2, left, right)]
    monkeypatch.setattr(phase, "_haplotypes", lambda m_, pcs, count, *a: (
        count, np.tile(np.arange(3)[:, None], (1, count.shape[1])), {(0, 1), (0, 2)}))
    got = np.concatenate([g["idx"] for g in phase._by_region(m, pieces, 2, em, r, 2)])
    assert np.isin(both, got).all() and np.isin(p2, got).all()


def test_neighboring_pieces_of_one_parent_do_not_compete(tmp_path):
    # parent 1 is in two pieces that meet, the first reaching 5 markers into a window that the second holds dozens of.
    # They lie side by side, not over each other, so the first keeps its 5
    vcf, truth = simulate_family("f1", 40, {"c1": 1_500_000}, 2e-3, 10.0, 0.005, seed=7, parents_in_vcf=False,
                                 out=str(tmp_path / "n.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero(kind == "p2")[0]
    window = m.pos[min(p1[0], p2[0])] + 20 * phase._reach(40, r)
    cut = int(np.searchsorted(m.pos[p1], window)) + 5
    pieces = [_piece(m, i, hap[i], em, r) for i in (p2, p1[:cut], p1[cut:])]
    got = phase._by_region(m, pieces, 2, em, r, 2)
    assert [g["idx"].size for g in got] == [g["idx"].size for g in pieces]


def test_haplotypes_that_look_alike_at_one_place_stay_two(monkeypatch):
    # in a small family the two parents' patterns coincide somewhere: here in window 1 of 3 (16 offspring). Pieces
    # 0 and 1 are shown to be different in the other windows, so they are not one haplotype in window 1 either, not
    # even through piece 2, which has markers in window 1 only and looks like both. Piece 3 is linked to piece 0
    # wherever both have markers, mirrored, and counts with it
    n = 16
    half = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    other = np.tile([0, 1], n // 2)
    pattern = {0: [half, half, half], 1: [other, half, other], 2: [None, half, None], 3: [1 - half, None, 1 - half]}

    def states(m, pc, centers, em, r, k):
        s = np.stack([pattern[pc["id"]][w] for w in centers])
        return np.where(s[:, :, None] == np.arange(2), 0.99, 0.01)
    monkeypatch.setattr(phase, "_at_windows", states)
    count = np.array([[50, 50, 50], [40, 40, 40], [0, 9, 0], [7, 0, 7]])
    total, which, unlike = phase._haplotypes(None, [{"id": i} for i in range(4)], count, np.arange(3), None, 1e-8, 2)
    assert (0, 1) in unlike and which[0, 1] != which[1, 1]
    assert (which[3, [0, 2]] == which[0, [0, 2]]).all() and (total[0, [0, 2]] == 57).all()
    assert total[1].tolist() == [40, total[1, 1], 40] and {total[0, 1], total[1, 1]} in ({50, 49}, {59, 40})


@pytest.mark.parametrize("seed", [4, 5])
def test_pieces_that_share_a_locus_are_both_kept(tmp_path, monkeypatch, seed):
    # the markers of one locus sit on the same reads, and the linkage search can put them in two pieces of the same
    # parent that meet there. The smaller piece then overlaps the larger at that locus only: it gives the locus up
    # and serves the rest of its stretch, instead of being let go with all its markers (the pieces are taken as
    # they are, as where neither holds clearly fewer markers than the other around the locus)
    monkeypatch.setattr(phase, "_by_region", lambda m, pieces, *a: pieces)
    vcf, truth = simulate_family("f1", 20, {"c1": 1_500_000}, 1e-3, 10.0, 0.005, seed=seed, parents_in_vcf=False,
                                 out=str(tmp_path / "l.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    mk = truth.attrs["markers"].set_index("pos").loc[m.pos]
    kind, hap = mk["kind"].to_numpy(), mk["hap"].to_numpy()
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    _, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    p1, p2 = np.nonzero(kind == "p1")[0], np.nonzero(kind == "p2")[0]
    loci, first, count = np.unique(m.locus[p2], return_index=True, return_counts=True)
    shared = [f for f, c in zip(first, count) if c >= 2 and m.pos[p2[f]] > 450_000]
    cut = shared[0] + 1                                  # the locus's first marker in one piece, the rest in the other
    pieces = [_piece(m, i, hap[i], em, r) for i in (p1, p2[:cut], p2[cut:])]
    assert pieces[1]["hi"] == pieces[2]["lo"] and pieces[1]["idx"].size < pieces[2]["idx"].size
    got = phase._chain(m, pieces, 2, em, r, 2)
    held = max(np.isin(p2, g[0]).mean() for g in got)
    assert held > 0.99
    assert all(not (np.isin(g[0], p1).any() and np.isin(g[0], p2).any()) for g in got)


@pytest.mark.parametrize("cross,n,parents,seed", [("f2", 30, False, 2), ("bc", 30, True, 1)])
def test_a_marker_alone_at_the_edge_of_a_stretch_leaves_it_alone(tmp_path, cross, n, parents, seed):
    # a stretch of the chromosome between two runs of sites that do not segregate, with one marker from elsewhere
    # in each run: once the runs' own markers leave, each moved marker sits alone at an edge of the stretch, and
    # the stretch with them is linked to neither side. The moved markers leave; the stretch stays
    runs, at = [(500_000, 600_000), (900_000, 1_000_000)], np.array([550_000, 950_000])
    m = _moved_in(tmp_path, cross, n, parents, seed, runs, at, k=2)
    tracks = phase.phase_chrom(m, cross)
    moved = np.isin(m.pos, at)
    inside = (m.pos >= 600_000) & (m.pos < 900_000) & (m.reason != "not_segregating")
    held = np.zeros(m.pos.size, dtype=bool)
    for t in tracks:
        held[t.idx] = True
    assert moved.sum() == 2 and not held[moved].any()
    assert held[inside].mean() > 0.9
