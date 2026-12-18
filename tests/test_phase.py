import dataclasses

import numpy as np
import pytest
from scipy.stats import binom

from xocall import hmm
from xocall.family import _constants as fc
from xocall.family import decode, markers, observe, phase
from xocall.simulate.family import simulate_family

SIZES = {"c1": 2_000_000, "c2": 1_500_000}


def _run(vcf, truth, cross, chroms=SIZES, drop=()):
    roles = {s: r for s, r in truth.attrs["roles"].items() if s not in drop}
    ms, tracks = {}, {}
    for c in chroms:
        obs = observe.read_vcf_chrom(vcf, c, list(roles))
        ms[c] = markers.classify(obs, roles, cross, 150)
        tracks[c] = phase.phase_chrom(ms[c], cross)
    return roles, ms, tracks


def _truth(truth, chrom, pos):
    mk = truth.attrs["markers"]
    return mk[mk["chrom"] == chrom].set_index("pos").loc[pos]


def _consistency(phase_inferred, hap_true):
    """Share of markers whose phase agrees with the truth, up to swapping the two haplotype labels."""
    eq = (np.asarray(phase_inferred) == np.asarray(hap_true)).mean()
    return max(eq, 1 - eq)


def test_f1_with_parents_phase_accuracy(tmp_path):
    vcf, truth = simulate_family("f1", 30, SIZES, 5e-4, 15.0, 0.005, seed=21, out=str(tmp_path / "f.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1")
    for c in SIZES:
        assert [t.name for t in tracks[c]] == ["parent1", "parent2"]
        kept = 0
        for t in tracks[c]:
            tr = _truth(truth, c, ms[c].pos[t.idx])
            assert (tr["kind"] == {"parent1": "p1", "parent2": "p2"}[t.name]).mean() > 0.995
            assert _consistency(t.phase, tr["hap"]) >= 0.99
            assert t.chrom == c and t.idx.size == t.phase.size and set(np.unique(t.phase)) <= {0, 1}
            assert (np.diff(t.idx) > 0).all()
            kept += t.idx.size
        assert kept > 0.9 * ms[c].pos.size
        assert (ms[c].reason[np.concatenate([t.idx for t in tracks[c]])] == "").all()
        assert ms[c].fit["phase_error"] < 0.02


def test_f1_without_parents_separates_two_tracks(tmp_path):
    vcf, truth = simulate_family("f1", 16, SIZES, 1e-3, 15.0, 0.01, seed=22, parents_in_vcf=False, missing=0.2,
                                 out=str(tmp_path / "u.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1")
    for c in SIZES:
        assert [t.name for t in tracks[c]] == ["A", "B"]
        owners = []
        for t in tracks[c]:
            tr = _truth(truth, c, ms[c].pos[t.idx])
            share = (tr["kind"] == "p1").mean()
            assert max(share, 1 - share) >= 0.98               # each track is one true parent
            owners.append(share > 0.5)
            own = tr["kind"] == ("p1" if share > 0.5 else "p2")
            assert _consistency(t.phase[own.to_numpy()], tr["hap"][own]) >= 0.98
        assert owners[0] != owners[1]
        kept = sum(t.idx.size for t in tracks[c])
        assert kept > 0.5 * ms[c].pos.size                     # with 16 sibs and 20% missing many markers are undecided
        assert set(ms[c].reason) <= {"", "phase_ambiguous", "phase_mismatch", "unlinked", "segregation_not_shown"}


def test_f2_neither_parent_is_reference(tmp_path):
    vcf, truth = simulate_family("f2", 40, SIZES, 5e-4, 10.0, 0.005, seed=23, ref_is_parent1=False,
                                 out=str(tmp_path / "f2.vcf.gz"))
    # parents in the VCF: polarity comes from them, exactly
    roles, ms, tracks = _run(vcf, truth, "f2")
    for c in SIZES:
        (t,) = tracks[c]
        assert t.name == "cross" and (t.phase == 0).all() and t.idx.size > 0.95 * ms[c].pos.size
        tr = _truth(truth, c, ms[c].pos[t.idx])
        assert (ms[c].allele[t.idx] == tr["alt_is_seg"]).all()
    # no parents: which allele belongs together is found from the offspring, up to swapping the parents
    roles, ms, tracks = _run(vcf, truth, "f2", drop=("P1", "P2"))
    for c in SIZES:
        (t,) = tracks[c]
        tr = _truth(truth, c, ms[c].pos[t.idx])
        assert (ms[c].allele == 1).all()                       # k counts ALT
        assert _consistency(t.phase, 1 - tr["alt_is_seg"].to_numpy().astype(int)) >= 0.99
        assert t.idx.size > 0.9 * ms[c].pos.size


def test_gametes_without_parents(tmp_path):
    vcf, truth = simulate_family("gametes", 40, SIZES, 5e-4, 3.0, 0.005, seed=24, parents_in_vcf=False,
                                 ref_is_parent1=False, out=str(tmp_path / "g.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "gametes")
    assert set(roles.values()) == {"gametes"}
    for c in SIZES:
        (t,) = tracks[c]
        tr = _truth(truth, c, ms[c].pos[t.idx])
        assert t.name == "cross"
        assert _consistency(t.phase, 1 - tr["alt_is_seg"].to_numpy().astype(int)) >= 0.99
        assert t.idx.size > 0.9 * ms[c].pos.size


def test_single_cell_gametes_without_parents(tmp_path):
    # 300 gametes at 0.1x: a marker is seen in about one gamete in ten, and each read is nearly decisive
    vcf, truth = simulate_family("gametes", 300, {"c1": 1_000_000}, 1e-3, 0.1, 0.005, seed=32, parents_in_vcf=False,
                                 ref_is_parent1=False, out=str(tmp_path / "sc.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "gametes", chroms=["c1"])
    (t,) = tracks["c1"]
    tr = _truth(truth, "c1", ms["c1"].pos[t.idx])
    assert _consistency(t.phase, 1 - tr["alt_is_seg"].to_numpy().astype(int)) >= 0.99
    assert t.idx.size > 0.9 * ms["c1"].pos.size


def test_tracks_do_not_exchange_parents_where_patterns_nearly_collide(tmp_path):
    # in this family the two parents' haplotypes are inherited by the same offspring but 3 of 24 near 0.66 Mb
    # of c1: a haplotype followed through that point alone runs on along the other parent
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 15.0, 0.005, seed=29, parents_in_vcf=False,
                                 relatives={"relative2": 0.3}, out=str(tmp_path / "x.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
    assert [t.name for t in tracks["c1"]] == ["A", "B"]
    for t in tracks["c1"]:
        pos = ms["c1"].pos[t.idx]
        is_p1 = (_truth(truth, "c1", pos)["kind"] == "p1").to_numpy()
        assert max(is_p1.mean(), 1 - is_p1.mean()) >= 0.98
        left, right = is_p1[pos < 600_000], is_p1[pos > 720_000]
        assert left.size > 100 and right.size > 100 and (left.mean() > 0.5) == (right.mean() > 0.5)


def test_no_track_when_the_data_cannot_link_markers(tmp_path):
    # 20 F1 sibs at 0.3x, parents unknown: no pair of markers is linked beyond chance; nothing is made up
    vcf, truth = simulate_family("f1", 20, {"c1": 1_000_000}, 1e-3, 0.3, 0.005, seed=33, parents_in_vcf=False,
                                 out=str(tmp_path / "thin.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
    m = ms["c1"]
    assert tracks["c1"] == []
    assert (m.reason != "").all() and set(m.reason) <= {"phase_ambiguous", "phase_mismatch", "unlinked"}
    # the note says in plain words what is missing and what would do
    reach = phase.linkage_reach(m)
    note = m.fit["phase_note"]
    assert reach["lod"] < fc.LOD_MIN and reach["offspring"] == 20 and reach["offspring_needed"] > 20
    assert reach["note"] in note and str(reach["offspring_needed"]) in note
    assert "offspring are needed" in note and "reads" in note and "parent1" in note


def test_low_depth_without_parents_large_family_or_a_note(tmp_path):
    # half a read per offspring and site, parents unknown. 200 sibs carry it; 40 do not, and say so
    out = {}
    for n in (200, 40):
        vcf, truth = simulate_family("f1", n, {"c1": 400_000}, 1e-3, 0.5, 0.005, seed=34, parents_in_vcf=False,
                                     out=str(tmp_path / f"skim{n}.vcf.gz"))
        roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
        out[n] = (ms["c1"], tracks["c1"])
    m, tl = out[200]
    assert [t.name for t in tl] == ["A", "B"] and "phase_note" not in m.fit
    assert sum(t.idx.size for t in tl) > 0.9 * len(truth.attrs["markers"])
    for t in tl:
        assert (t.segment == 0).all()
        tr = _truth(truth, "c1", m.pos[t.idx])
        share = (tr["kind"] == "p1").mean()
        assert max(share, 1 - share) >= 0.99
        own = (tr["kind"] == ("p1" if share > 0.5 else "p2")).to_numpy()
        assert _consistency(t.phase[own], tr["hap"][own]) >= 0.99
    m, tl = out[40]
    assert tl == [] and "offspring are needed" in m.fit["phase_note"]
    assert phase.linkage_reach(m)["offspring_needed"] > 40


def _desert_run(tmp_path, morgans, n, parents, seed, size=3_000_000, density=3e-4):
    """One chromosome of one Morgan with a stretch without markers in the middle that is `morgans` long.
    Returns the tracks and the number of wrong joints: segments that mix the two parents or two phases,
    and (parents given) tracks that hold the other parent's markers."""
    a, b = int(size * (0.5 - morgans / 2)), int(size * (0.5 + morgans / 2))
    vcf, truth = simulate_family("f1", n, {"c1": size}, density, 5.0, 0.005, seed=seed, parents_in_vcf=parents,
                                 out=str(tmp_path / "d.vcf.gz"), **({"deserts": {"c1": [(a, b)]}} if morgans else {}))
    roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
    m, wrong = ms["c1"], 0
    for t in tracks["c1"]:
        tr = _truth(truth, "c1", m.pos[t.idx])
        is_p1, hap = (tr["kind"] == "p1").to_numpy(), tr["hap"].to_numpy()
        assert (np.diff(t.segment) >= 0).all() and t.segment[0] == 0 and t.segment.size == t.idx.size
        for seg in np.unique(t.segment):
            sel = t.segment == seg
            share = is_p1[sel].mean()
            mine = sel & (is_p1 == (share >= 0.5))
            wrong += min(share, 1 - share) > 0.02 or _consistency(t.phase[mine], hap[mine]) < 0.98
        if parents:
            wrong += (is_p1 == (t.name == "parent1")).mean() < 0.98
        for left, right, lod, margin in t.joints:          # every joint that was made shows its support
            assert left < right and lod >= 0 and (lod >= fc.LOD_MIN or margin >= fc.LOD_MIN)
    return m, tracks["c1"], (a, b), wrong


@pytest.mark.parametrize("morgans,n,parents", [(0.4, 20, False), (0.7, 20, False), (0.7, 40, False), (0.7, 20, True)])
def test_no_joint_across_a_marker_desert_without_support(tmp_path, morgans, n, parents):
    for seed in range(8):
        m, tl, (a, b), wrong = _desert_run(tmp_path, morgans, n, parents, seed)
        assert wrong == 0
        assert [t.name for t in tl] == (["parent1", "parent2"] if parents else ["A", "B"])
        for t in tl:
            pos = m.pos[t.idx]
            assert (pos < a).sum() > 40 and (pos >= b).sum() > 40            # both arms are phased
            if t.segment.max() > 0:                       # and when they are not joined, the boundary is the desert
                assert set(t.segment[pos < a]) == {0} and set(t.segment[pos >= b]) == {1}


@pytest.mark.parametrize("n,parents", [(20, False), (20, True)])
def test_dense_chromosome_is_one_segment(tmp_path, n, parents):
    for seed in range(4):
        m, tl, _, wrong = _desert_run(tmp_path, 0.0, n, parents, seed, size=1_500_000, density=1e-3)
        assert wrong == 0 and len(tl) == 2
        for t in tl:
            assert (t.segment == 0).all()
        assert sum(t.idx.size for t in tl) > 0.9 * m.pos.size


def test_short_desert_is_bridged_by_a_large_family(tmp_path):
    # 0.2 Morgan without markers and 100 sibs: 80 of 100 offspring agree across it, the joint is made
    for seed in range(2):
        m, tl, (a, b), wrong = _desert_run(tmp_path, 0.2, 100, False, seed, size=2_000_000)
        assert wrong == 0 and len(tl) == 2
        for t in tl:
            assert (t.segment == 0).all()


def _recount(m, t, cross, gap_left, gap_right):
    """Supports of a joint across the gap between positions gap_left and gap_right, counted from scratch: the
    likelihood of all evidence of the track's segment with the two sides linked, against the two sides apart
    (no linkage) and against the right side mirrored, by plain forward sums over the loci."""
    k = 3 if cross == "f2" else 2
    _, em = phase._emissions(m, m.fit["phase_error"], k)
    sel = t.segment == t.segment[np.searchsorted(m.pos[t.idx], gap_left)]
    lik, _, lpos = phase._track_lik(m, t.idx[sel], t.phase[sel], em, k)
    own = np.unique(m.locus[t.idx[sel]])
    lik, lpos = lik[own].astype(np.float64), lpos[own]
    r = fc.MORGANS_PER_CHROM / (int(m.pos[-1] - m.pos[0]) + 1)
    p = hmm.haldane_switch(np.diff(lpos), r)
    on = m.pos[t.idx[sel]] == gap_right
    g = int(np.searchsorted(own, m.locus[t.idx[sel]][on][0])) - 1          # the gap ends at the locus of gap_right

    def loglik(lk, pp):
        out = 0.0
        for i in range(lk.shape[1]):
            q = np.full(2, 0.5)
            for j in range(lk.shape[0]):
                if j:
                    q = np.array([q[0] * (1 - pp[j - 1]) + q[1] * pp[j - 1], q[1] * (1 - pp[j - 1]) + q[0] * pp[j - 1]])
                q = q * lk[j, i]
                out += np.log10(q.sum())
                q = q / q.sum()
        return out

    joined = loglik(lik, p)
    apart = loglik(lik[:g + 1], p[:g]) + loglik(lik[g + 1:], p[g + 1:])
    mirrored = lik.copy()
    mirrored[g + 1:] = mirrored[g + 1:, :, ::-1]
    return joined - apart, joined - loglik(mirrored, p)


@pytest.mark.parametrize("morgans,n", [(0.2, 100), (0.3, 40), (0.2, 20)])
def test_every_bridged_desert_is_a_recorded_joint(tmp_path, morgans, n):
    # a gap wider than the reach of linkage is a joint however it was bridged, with both supports recounted
    bridged = 0
    for seed in range(2):
        m, tl, (a, b), wrong = _desert_run(tmp_path, morgans, n, False, seed, size=1_500_000)
        assert wrong == 0
        for t in tl:
            pos = m.pos[t.idx]
            lo, hi = pos[pos < a].max(), pos[pos >= b].min()
            if t.segment[pos < a][-1] != t.segment[pos >= b][0]:
                continue                                           # not bridged: two segments
            bridged += 1
            at = [j for j in t.joints if j[0] == lo and j[1] == hi]
            assert len(at) == 1
            lod, margin = _recount(m, t, "f1", lo, hi)
            assert abs(at[0][2] - lod) < 0.05 and abs(at[0][3] - margin) < 0.05
            assert at[0][3] >= fc.LOD_MIN                          # what phase across the gap rests on
    assert bridged > 0


def test_markers_from_elsewhere_rarely_enter_a_track(tmp_path):
    # 2% of the markers of c1 are taken from c2, so they are unlinked to everything around them. Admission to the
    # linkage search lets such a marker through with chance below VECTOR_COLLISION_P (link_shown); the fit to the
    # decoded track and the segregation check keep nearly all of them out
    vcf, truth = simulate_family("f1", 20, {"c1": 1_000_000, "c2": 1_000_000}, 1e-3, 3.0, 0.005, seed=3,
                                 parents_in_vcf=False, morgans=0.5, locus_depth_cv=0.3,
                                 out=str(tmp_path / "mis.vcf.gz"))
    roles = truth.attrs["roles"]
    o1, o2 = (observe.read_vcf_chrom(vcf, c, list(roles)) for c in ("c1", "c2"))
    rng = np.random.default_rng(102)
    k = int(0.02 * o1.pos.size)
    pick = np.sort(rng.choice(o2.pos.size, k, replace=False))
    moved = rng.choice(np.setdiff1d(np.arange(o1.pos.max()), o1.pos), k, replace=False)
    order = np.argsort(np.r_[o1.pos, moved], kind="stable")

    def both(a, b):
        return np.concatenate([a, b])[order]
    o = dataclasses.replace(o1, pos=both(o1.pos, moved), ref=both(o1.ref, o2.ref[pick]), alt=both(o1.alt, o2.alt[pick]),
                            ad_ref=both(o1.ad_ref, o2.ad_ref[pick]), ad_alt=both(o1.ad_alt, o2.ad_alt[pick]))
    m = markers.classify(o, roles, "f1", 150, "dna")
    tracks = phase.phase_chrom(m, "f1")
    held = np.concatenate([t.idx for t in tracks])
    mk = truth.attrs["markers"]
    good = mk.loc[(mk["chrom"] == "c1") & mk["kind"].isin(["p1", "p2", "ab"]), "pos"].to_numpy()
    assert k == 20 and [t.name for t in tracks] == ["A", "B"]
    assert np.isin(m.pos[held], moved).sum() <= 1
    assert np.isin(good, m.pos[held]).mean() > 0.5


def test_a_bridge_whose_markers_left_is_decided_again(tmp_path):
    # 40 sibs at 3x: a piece grows across a 300 kb run of non-segregating sites on the run's own markers, which
    # the segregation check later removes. The gap they leave is wider than linkage reaches, so its phase is
    # decided again from the offspring: no joint ends in its mirror image
    runs = {"c1": [(300_000, 303_000, "fixed"), (800_000, 830_000, "fixed"), (1_400_000, 1_700_000, "fixed"),
                   (2_000_000, 2_003_000, "duplicate"), (2_300_000, 2_330_000, "duplicate"),
                   (2_500_000, 2_800_000, "duplicate")]}
    vcf, truth = simulate_family("f1", 40, {"c1": 3_000_000}, 1e-3, 3.0, 0.005, seed=2, parents_in_vcf=False,
                                 runs=runs, morgans=3.0, locus_depth_cv=0.3, out=str(tmp_path / "b.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150, "dna")
    tracks = phase.phase_chrom(m, "f1")
    assert [t.name for t in tracks] == ["A", "B"]
    gaps = [j for t in tracks for j in t.joints if j[1] - j[0] > 200_000]
    assert len(gaps) >= 2 and all(j[3] >= fc.LOD_MIN for j in gaps)
    for t in tracks:
        tr = _truth(truth, "c1", m.pos[t.idx])
        own = (tr["kind"] == tr["kind"].mode()[0]).to_numpy()
        for seg in np.unique(t.segment):
            sel = own & (t.segment == seg)
            assert _consistency(t.phase[sel], tr["hap"][sel]) >= 0.99


def test_phase_given_by_the_parents_yields_to_a_clear_mirror_image():
    # a backcross: phase is known. A marker whose mirror image fits LOD_MIN better is dropped; one that leans the
    # other way on weak evidence stays in the phase given
    rng = np.random.default_rng(12)
    n, m_ = 30, 60
    state = (rng.random(n) < 0.5).astype(int)
    x = np.tile(np.where(state == 1, 0.999, -0.999), (m_, 1)).astype(np.float32)
    x[20] = -0.9 * np.sign(x[20])                               # clear in sum, plain in no offspring
    x[40, :3] = -0.5 * np.sign(x[40, :3])                       # weak: three offspring lean the other way
    x[40, 3:] = 0.0
    nr = np.full((m_, n), 10, np.int32)
    kr = np.where(state == 1, 5, 0)[None, :].repeat(m_, axis=0).astype(np.int32)
    mk = markers.Markers(chrom="c1", pos=np.arange(m_, dtype=np.int64) * 1000 + 500, cls=np.full(m_, "ab", dtype=object),
                         x=x, n=nr, k=kr, locus=np.arange(m_), dropped={}, samples=[f"o{i}" for i in range(n)],
                         allele=np.ones(m_, np.int8), reason=np.full(m_, "", dtype=object),
                         fit={"phase_known": True, "het_dispersion": 0.0, "gt_only": False})
    t = phase.phase_chrom(mk, "bc")
    held = np.concatenate([tr.idx for tr in t])
    assert 20 not in held and mk.reason[20] == "phase_mismatch"
    assert 40 in held


def _toy_markers(x, pos, locus):
    x = np.asarray(x, dtype=np.float32)
    n = (np.abs(x) > 0).astype(np.int32) * 10
    return markers.Markers(chrom="c1", pos=np.asarray(pos, np.int64), cls=np.full(len(pos), "ab", dtype=object), x=x,
                           n=n, k=np.where(x > 0, n, 0).astype(np.int32), locus=np.asarray(locus, np.int64), dropped={},
                           samples=[f"o{i}" for i in range(x.shape[1])], allele=np.ones(len(pos), np.int8),
                           reason=np.full(len(pos), "", dtype=object), fit={"phase_known": True})


def test_markers_on_the_same_reads_count_once():
    rng = np.random.default_rng(5)
    state = np.where(rng.random(30) < 0.5, 0.98, -0.98)
    pos = np.array([1000, 5000, 5040, 5080, 9000])
    x = np.tile(state, (5, 1))
    x[2, 0] = -x[2, 0]                                   # one read pair of offspring 0 is wrong at the locus 5000-5080
    x[3, 0] = -x[3, 0]
    m = _toy_markers(x, pos, [0, 1, 1, 1, 2])
    xs, em = phase._emissions(m, fc.ERROR_PRIOR, 2)
    idx, ph = np.arange(5), np.zeros(5, dtype=np.int8)
    r = 1e-8
    v = phase._decoded(m, idx, ph, em, r, 2)
    # the estimate at a marker leaves out its whole locus: at 5000 offspring 0 is judged by the neighbors at
    # 1000 and 9000 alone, not by the two other markers on the same reads that contradict them
    assert np.allclose(v[1], v[2], atol=1e-6) and np.allclose(v[1], v[3], atol=1e-6)
    assert np.sign(v[1, 0]) == np.sign(state[0]) and abs(v[1, 0]) > 0.99
    other = x.copy()
    other[1:4, :10] *= -1                                # whatever the reads at the locus say
    m2 = _toy_markers(other, pos, [0, 1, 1, 1, 2])
    v2 = phase._decoded(m2, idx, ph, phase._emissions(m2, fc.ERROR_PRIOR, 2)[1], r, 2)
    assert np.allclose(v[1:4], v2[1:4], atol=1e-6) and not np.allclose(v[0], v2[0], atol=1e-3)
    # walking along the chromosome, the three markers of the locus move the state once, not three times:
    # the same walk with the locus thinned to one marker ends in the same state
    hard = np.where(np.abs(m.x) >= phase._PLAIN, np.sign(m.x), 0).astype(np.int8)
    bound = phase.mismatch_bound(30, fc.ERROR_PRIOR)
    args = (np.zeros(5, dtype=bool), phase.link_shown(bound))
    x3 = np.tile(state, (5, 1))                          # three identical markers on the same reads ...
    m3 = _toy_markers(x3, pos, [0, 1, 1, 1, 2])
    xs3, em3 = phase._emissions(m3, fc.ERROR_PRIOR, 2)
    got3, q3 = phase._extend(np.arange(5), m3.pos, m3.locus, args[0], args[1], xs3, hard * 0 + np.sign(x3).astype(np.int8),
                             em3, r, fc.LOD_MIN, bound, phase._PLAIN)
    m1 = _toy_markers(x3[[0, 1, 4]], pos[[0, 1, 4]], [0, 1, 2])          # ... or one
    xs1, em1 = phase._emissions(m1, fc.ERROR_PRIOR, 2)
    got1, q1 = phase._extend(np.arange(3), m1.pos, m1.locus, args[0][:3], args[1], xs1, np.sign(x3[[0, 1, 4]]).astype(np.int8),
                             em1, r, fc.LOD_MIN, bound, phase._PLAIN)
    assert (got3 == 0).all() and (got1 == 0).all() and np.allclose(q3, q1, atol=1e-9)


def test_parents_are_named_per_segment(tmp_path):
    # a relative of parent 1, and tracks that come in two segments each (0.7 Morgan without markers)
    size = 3_000_000
    a, b = int(size * 0.15), int(size * 0.85)
    vcf, truth = simulate_family("f1", 24, {"c1": size}, 1e-3, 15.0, 0.005, seed=28, parents_in_vcf=False,
                                 relatives={"relative1": 0.5}, deserts={"c1": [(a, b)]}, out=str(tmp_path / "rs.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
    rel = {"c1": observe.read_vcf_chrom(vcf, "c1", [s for s, r in roles.items() if r.startswith("relative")])}
    m = ms["c1"]
    assert [int(t.segment.max()) for t in tracks["c1"]] == [1, 1]
    by_segment = phase.assign_parents_segments(tracks, ms, rel, roles)
    assert set(by_segment) == {("c1", g, s) for g in "AB" for s in (0, 1)}
    for t in tracks["c1"]:
        for seg in (0, 1):
            share_p1 = (_truth(truth, "c1", m.pos[t.idx[t.segment == seg]])["kind"] == "p1").mean()
            assert max(share_p1, 1 - share_p1) > 0.98
            assert by_segment[("c1", t.name, seg)] == ("parent1" if share_p1 > 0.5 else "parent2")
    # the name of a whole track is what all its segments share
    names = phase.assign_parents(tracks, ms, rel, roles)
    for g in "AB":
        both = {by_segment[("c1", g, 0)], by_segment[("c1", g, 1)]}
        assert names[("c1", g)] == (both.pop() if len(both) == 1 else "unresolved")
    assert phase.assign_parents_segments(tracks, ms, {}, roles) == {k: "unresolved" for k in by_segment}


def test_low_coverage_f2_with_parents_keeps_markers(tmp_path):
    vcf, truth = simulate_family("f2", 60, SIZES, 1e-3, 0.5, 0.005, seed=25, out=str(tmp_path / "lc.vcf.gz"),
                                 parent_depth=20.0)
    roles, ms, tracks = _run(vcf, truth, "f2", chroms=["c1"])
    (t,) = tracks["c1"]
    assert t.idx.size > 0.9 * (truth.attrs["markers"]["chrom"] == "c1").sum()


def test_misjoin_keeps_both_sides(tmp_path):
    # half of the offspring switch haplotype at one point (as at a misjoined contig): phase is still found on
    # both sides, and the switch is left in the data for the caller to flag
    vcf, truth = simulate_family("f1", 40, {"c1": 2_000_000}, 1e-3, 15.0, 0.005, seed=26,
                                 out=str(tmp_path / "mj.vcf.gz"),
                                 decoys={"shared_break": 1, "shared_break_frac": 0.5})
    roles, ms, tracks = _run(vcf, truth, "f1", chroms=["c1"])
    brk = int(truth.attrs["shared_breaks"]["pos"].iloc[0])
    m, mk = ms["c1"], truth.attrs["markers"]
    assert [t.name for t in tracks["c1"]] == ["parent1", "parent2"]
    for t in tracks["c1"]:
        pos = m.pos[t.idx]
        hap = _truth(truth, "c1", pos)["hap"].to_numpy()
        own = mk["kind"] == {"parent1": "p1", "parent2": "p2"}[t.name]
        for left in (True, False):
            planted = int((own & ((mk["pos"] < brk) == left)).sum())
            side = (pos < brk) == left
            if planted >= 100:
                assert side.sum() > 0.9 * planted
                assert _consistency(t.phase[side], hap[side]) >= 0.99


def test_a_copy_that_leaves_too_few_offspring_is_named(tmp_path):
    # one sib too few and a second sample of one of them: counted once, the family is too small, and the exit says why
    need = phase.min_family_size(fc.ERROR_PRIOR)
    vcf, truth = simulate_family("f1", need - 1, {"c1": 1_000_000}, 1e-3, 15.0, 0.005, seed=5, parents_in_vcf=False,
                                 decoys={"duplicate_sample": True}, out=str(tmp_path / "s.vcf.gz"))
    roles = truth.attrs["roles"]
    (copy, orig), = truth.attrs["duplicates"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150)
    assert phase.phase_chrom(m, "f1")
    with pytest.raises(SystemExit) as e:
        phase.phase_chrom(m, "f1", once={copy: orig})
    msg = str(e.value)
    assert f"{need - 1} offspring ({need} samples" in msg and copy in msg and orig in msg and "twice" in msg


def test_refuses_small_family_without_parents(tmp_path):
    vcf, truth = simulate_family("f1", 6, {"c1": 1_000_000}, 5e-4, 15.0, 0.005, seed=27, parents_in_vcf=False,
                                 out=str(tmp_path / "s.vcf.gz"))
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, "f1", 150)
    need = phase.min_family_size(fc.ERROR_PRIOR)
    with pytest.raises(SystemExit) as e:
        phase.phase_chrom(m, "f1")
    msg = str(e.value)
    assert str(need) in msg and "6" in msg and "parent" in msg and "offspring" in msg


def test_min_family_size_follows_the_collision_bound():
    for err in (0.001, 0.01, 0.05):
        n = phase.min_family_size(err)

        def collide(k):
            return 2 * binom.cdf(binom.ppf(fc.MISMATCH_QUANTILE, k, err), k, 0.5)
        assert collide(n) < fc.VECTOR_COLLISION_P <= collide(n - 1)
    assert phase.min_family_size(0.001) < phase.min_family_size(0.01) < phase.min_family_size(0.05)
    assert phase.min_family_size(0.01) <= 16
    # two offspring are the fewest with which two linked markers can be told from their mirror image at LOD_MIN
    per = np.log10((1 + (1 - 2 * fc.ERROR_PRIOR) ** 2) / (1 - (1 - 2 * fc.ERROR_PRIOR) ** 2))
    assert fc.MIN_PHASE_OFFSPRING == int(np.ceil(fc.LOD_MIN / per)) >= 2
    # a marker of unknown parent is shown to be linked to a haplotype state by its plain offspring alone only
    # where an unrelated marker (agreeing with each plain state by chance 1/2) agrees that well, in one phase or
    # the other, with chance below VECTOR_COLLISION_P
    rng = np.random.default_rng(8)
    for n_off in (16, 20, 40, 100):
        bound = phase.mismatch_bound(n_off, fc.ERROR_PRIOR)
        shown = phase.link_shown(bound)
        for t, j in zip(*np.nonzero(shown)):
            miss = rng.binomial(t, 0.5, size=20_000)
            assert ((miss <= j) | (t - miss <= j)).mean() < fc.VECTOR_COLLISION_P
        assert shown[8, 0] and not shown[7, 0] and shown[12, 1] and not shown[11, 1]


def _relative_run(tmp_path, relatives, seed):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 15.0, 0.005, seed=seed, parents_in_vcf=False,
                                 relatives=relatives, out=str(tmp_path / f"r{seed}.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1")
    rel = {c: observe.read_vcf_chrom(vcf, c, [s for s, r in roles.items() if r.startswith("relative")])
           for c in SIZES}
    return truth, roles, ms, tracks, rel


def test_assign_parents_with_relative(tmp_path):
    # the relative carries one haplotype of parent 1; alleles of the other haplotypes are common in the population
    truth, roles, ms, tracks, rel = _relative_run(tmp_path, {"relative1": 0.5}, 28)
    names = phase.assign_parents(tracks, ms, rel, roles)
    assert set(names) == {(c, g) for c in SIZES for g in "AB"}
    for c in SIZES:
        for t in tracks[c]:
            share_p1 = (_truth(truth, c, ms[c].pos[t.idx])["kind"] == "p1").mean()
            assert names[(c, t.name)] == ("parent1" if share_p1 > 0.5 else "parent2")
    # a relative of parent 2 gives the same names
    truth, roles, ms, tracks, rel = _relative_run(tmp_path, {"relative2": 0.3}, 29)
    names = phase.assign_parents(tracks, ms, rel, roles)
    for c in SIZES:
        for t in tracks[c]:
            share_p1 = (_truth(truth, c, ms[c].pos[t.idx])["kind"] == "p1").mean()
            assert names[(c, t.name)] == ("parent1" if share_p1 > 0.5 else "parent2")


def test_assign_parents_no_relative_unresolved(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 15.0, 0.005, seed=30, parents_in_vcf=False,
                                 out=str(tmp_path / "n.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "f1")
    names = phase.assign_parents(tracks, ms, {}, roles)
    assert names == {(c, g): "unresolved" for c in SIZES for g in "AB"}


def test_assign_parents_unrelated_plant_names_nothing(tmp_path):
    # a plant from the same population that is related to neither parent, wrongly given as a relative
    for seed in (31, 32, 33):
        vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 15.0, 0.005, seed=seed, parents_in_vcf=False,
                                     relatives={"unrelated": 0.4}, out=str(tmp_path / f"x{seed}.vcf.gz"))
        roles = dict(truth.attrs["roles"])
        (name,) = [s for s, r in roles.items() if r == "unrelated"]
        roles[name] = "relative1"
        ms, tracks, rel = {}, {}, {}
        for c in SIZES:
            obs = observe.read_vcf_chrom(vcf, c, [s for s in roles if s != name])
            ms[c] = markers.classify(obs, {s: r for s, r in roles.items() if s != name}, "f1", 150)
            tracks[c] = phase.phase_chrom(ms[c], "f1")
            rel[c] = observe.read_vcf_chrom(vcf, c, [name])
        names = phase.assign_parents(tracks, ms, rel, roles)
        assert set(names.values()) == {"unresolved"}


def test_decode_states_two_state_and_f2():
    rng = np.random.default_rng(3)
    pos = np.sort(rng.choice(1_000_000, 400, replace=False))
    true = (pos > 300_000).astype(int) ^ (pos > 700_000).astype(int)
    ll = np.zeros((400, 2))
    obs = np.where(rng.random(400) < 0.03, 1 - true, true)
    ll[np.arange(400), obs] = np.log(0.97)
    ll[np.arange(400), 1 - obs] = np.log(0.03)
    got = decode.decode_states(ll, pos, 2e-6, "bc")
    assert got.shape == (400,) and (got == true).mean() > 0.99
    post = decode.posterior_states(ll, pos, 2e-6, "bc")
    assert post.shape == (400, 2) and np.allclose(post.sum(axis=1), 1)
    assert ((post[:, 1] > 0.5) == true).mean() > 0.99
    # F2: three dosage columns in, dosage 0/1/2 out, through the two-meiosis chain
    dose = (pos > 200_000).astype(int) + (pos > 600_000).astype(int)
    l3 = np.full((400, 3), np.log(0.05))
    l3[np.arange(400), dose] = np.log(0.9)
    got = decode.decode_states(l3, pos, 2e-6, "f2")
    assert set(np.unique(got)) == {0, 1, 2} and (got == dose).all()
    post = decode.posterior_states(l3, pos, 2e-6, "f2")
    assert post.shape == (400, 3) and (post.argmax(axis=1) == dose).mean() > 0.99
    assert decode.decode_states(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), 1e-6, "bc").size == 0
    with pytest.raises(ValueError):
        decode.decode_states(np.zeros((5, 3)), np.arange(5), 1e-6, "bc")
    assert hmm.F2_DOSAGE.tolist() == [0, 1, 1, 2]


def test_batch_decoding_matches_the_shared_hmm():
    rng = np.random.default_rng(4)
    pos = np.sort(rng.choice(500_000, 60, replace=False))
    lik = rng.random((60, 3, 2)) + 0.05
    post = decode.posterior_batch(lik, pos, 3e-6)
    head, tail = decode.messages_batch(lik, pos, 3e-6)
    p = hmm.haldane_switch(np.diff(pos), 3e-6)
    for i in range(3):
        want = decode.posterior_states(np.log(lik[:, i]), pos, 3e-6, "bc")
        assert np.allclose(post[:, i], want, atol=1e-5)
        # joining a track's own left and right parts gives its posterior back
        t = 30
        move = np.array([[1 - p[t], p[t]], [p[t], 1 - p[t]]])
        joint = head[t, i][:, None] * move * tail[t + 1, i][None, :]
        assert np.allclose(joint.sum(axis=1) / joint.sum(), want[t], atol=1e-5)
    # F2: three dosage states
    lik3 = rng.random((60, 2, 3)) + 0.05
    post3 = decode.posterior_batch(lik3, pos, 3e-6)
    for i in range(2):
        assert np.allclose(post3[:, i], decode.posterior_states(np.log(lik3[:, i]), pos, 3e-6, "f2"), atol=1e-5)


def test_single_offspring_with_inbred_parents(tmp_path):
    vcf, truth = simulate_family("bc", 1, {"c1": 2_000_000}, 5e-4, 15.0, 0.005, seed=34,
                                 out=str(tmp_path / "one.vcf.gz"))
    roles, ms, tracks = _run(vcf, truth, "bc", chroms=["c1"])
    (t,) = tracks["c1"]
    assert t.name == "cross" and t.idx.size > 0.9 * ms["c1"].pos.size and (t.phase == 0).all()


# stretches that do not segregate, at the density of the other markers: parents homozygous for different
# alleles ('fixed': every offspring heterozygous) and collapsed duplicates (every sample heterozygous, twice the
# depth), 3 kb, 30 kb and 300 kb long
RUNS = {"c1": [(100_000, 103_000, "fixed"), (250_000, 280_000, "fixed"), (400_000, 700_000, "fixed"),
               (800_000, 803_000, "duplicate"), (950_000, 980_000, "duplicate"), (1_100_000, 1_400_000, "duplicate")]}
RNA = {"gene_bp": 5000, "level_sd": 1.0, "skew": 0.1}


def _runs_in_tracks(tmp_path, cross, n, depth, tech, parents, seed=71):
    kw = {"expression": RNA} if tech == "rna" else {"locus_depth_cv": 0.3}
    vcf, truth = simulate_family(cross, n, {"c1": 1_600_000}, 1e-3, depth, 0.005, seed=seed, parents_in_vcf=parents,
                                 runs=RUNS, morgans=1.0, out=str(tmp_path / f"r{n}{depth}{tech}.vcf.gz"), **kw)
    roles = truth.attrs["roles"]
    m = markers.classify(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, cross, 150, tech)
    tracks = phase.phase_chrom(m, cross)
    mk = truth.attrs["markers"]
    kind = mk.set_index("pos").loc[m.pos, "kind"].to_numpy()
    held = np.concatenate([t.idx for t in tracks]) if tracks else np.zeros(0, dtype=np.int64)
    planted = mk["kind"].isin(["fixed", "paralog"]).to_numpy()
    good = ~planted
    return tracks, int(np.isin(kind[held], ["fixed", "paralog"]).sum()), \
        np.isin(mk["pos"][good], m.pos[held]).mean(), int(planted.sum())


@pytest.mark.parametrize("n,depth,tech", [(16, 20.0, "dna"), (20, 3.0, "rna"), (40, 3.0, "dna"), (20, 20.0, "rna")])
def test_at_most_one_percent_of_runs_that_do_not_segregate_enter_a_track(tmp_path, n, depth, tech):
    # a marker must show segregation by its own reads; no stretch of non-segregating sites makes an island
    tracks, wrong, kept, planted = _runs_in_tracks(tmp_path, "f1", n, depth, tech, False)
    assert planted > 500 and [t.name for t in tracks] == ["A", "B"]
    # at 3 reads a planted site can stay when the rest of its run has left the track: its own reads cannot refute it,
    # and it is pooled with real markers instead
    assert wrong <= (0 if depth >= 10 else 0.01 * planted)
    # at 3 reads per offspring and marker most markers of unknown parent cannot show linkage on their own
    assert kept > (0.6 if depth >= 10 else 0.25)


@pytest.mark.parametrize("cross,parents,depth", [("f2", False, 10.0), ("f2", True, 20.0), ("bc", True, 10.0),
                                                 ("f2", True, 10.0)])
def test_runs_that_do_not_segregate_in_inbred_designs(tmp_path, cross, parents, depth):
    # in an F2 or a backcross every offspring heterozygous over a stretch is an artifact too. Where the parents
    # vouch for a site, the offspring must refute it; at 10 reads a few of the planted sites cannot be told
    # either way by their own reads (and stay with the parents' word)
    tracks, wrong, kept, planted = _runs_in_tracks(tmp_path, cross, 30, depth, "dna", parents)
    assert kept > 0.9 and wrong <= (0 if depth >= 20 or not parents else 0.01 * planted)
