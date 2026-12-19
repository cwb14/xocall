import numpy as np
import pytest

from xocall.family import _constants as fc
from xocall.family import markers, observe
from xocall.family.observe import Obs
from xocall.simulate.family import simulate_family

SIZES = {"c1": 1_500_000, "c2": 1_000_000}


def _obs(ad_ref, ad_alt, pos=None, samples=None, chrom="c1"):
    ad_ref, ad_alt = np.asarray(ad_ref, dtype=np.int32), np.asarray(ad_alt, dtype=np.int32)
    m, n = ad_ref.shape
    return Obs(chrom=chrom, pos=np.arange(m, dtype=np.int64) * 1000 if pos is None else np.asarray(pos, np.int64),
               ref=np.array(["A"] * m), alt=np.array(["G"] * m), ad_ref=ad_ref, ad_alt=ad_alt,
               samples=samples or [f"o{i}" for i in range(n)])


def _load(vcf, truth, chrom, cross, drop=()):
    roles = {s: r for s, r in truth.attrs["roles"].items() if s not in drop}
    obs = observe.read_vcf_chrom(vcf, chrom, list(roles))
    return obs, roles, markers.classify(obs, roles, cross, 150)


def _truth_at(truth, chrom, pos):
    mk = truth.attrs["markers"]
    mk = mk[mk["chrom"] == chrom].set_index("pos")
    return mk.loc[pos]


def test_classes_with_parents(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=11, out=str(tmp_path / "f.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1")
    t = _truth_at(truth, "c1", m.pos)
    known = m.cls != "u"                                      # 'u': a parent too shallow at the site to decide
    assert set(m.cls) <= {"p1", "p2", "u"} and known.mean() > 0.95
    assert (m.cls[known] == t["kind"].to_numpy()[known]).mean() > 0.995
    assert m.pos.size > 0.9 * (truth.attrs["markers"]["chrom"] == "c1").sum()
    assert m.samples == [s for s, r in roles.items() if r == "offspring"]
    assert m.x.shape == (m.pos.size, 24) and m.x.dtype == np.float32
    assert m.n.dtype == np.int32 and m.k.dtype == np.int32 and (m.k <= m.n).all()
    assert np.abs(m.x).max() <= 1.0
    # k counts the allele private to the heterozygous parent: ALT here, in the offspring columns
    col = [obs.samples.index(s) for s in m.samples]
    row = np.searchsorted(obs.pos, m.pos)
    assert (m.allele == 1).all() and (m.k == obs.ad_alt[row][:, col]).all()
    assert (m.n == (obs.ad_ref + obs.ad_alt)[row][:, col]).all()
    assert (obs.pos[m.src] == m.pos).all()


def test_inbred_classes_and_polarity(tmp_path):
    vcf, truth = simulate_family("f2", 20, SIZES, 1e-3, 15.0, 0.005, seed=12, out=str(tmp_path / "f2.vcf.gz"),
                                 ref_is_parent1=False)
    obs, roles, m = _load(vcf, truth, "c1", "f2")
    t = _truth_at(truth, "c1", m.pos)
    assert set(m.cls) == {"ab"}
    assert (m.allele == t["alt_is_seg"].to_numpy()).all()        # k counts the allele of parent 2
    assert m.pos.size > 0.95 * (truth.attrs["markers"]["chrom"] == "c1").sum()
    frac = m.k.sum() / m.n.sum()
    assert 0.45 < frac < 0.55


def test_signed_evidence_testcross_values():
    rng = np.random.default_rng(0)
    n = 40
    carrier = rng.random(n) < 0.5
    ad_ref = np.where(carrier, 6, 12)[None, :].repeat(30, axis=0)
    ad_alt = np.where(carrier, 6, 0)[None, :].repeat(30, axis=0)
    carrier[:5] = [True, False, False, False, False]
    ad_ref[:, :5] = [5, 10, 3, 9, 0]
    ad_alt[:, :5] = [5, 0, 0, 1, 0]
    m = markers.classify(_obs(ad_ref, ad_alt), {f"o{i}": "offspring" for i in range(n)}, "f1", 150)
    assert (m.cls == "u").all() and m.pos.size == 30
    x = m.x[0]
    assert x[0] == 1.0                      # allele seen in 5 of 10 reads
    assert x[1] == -1.0                     # absent at depth 10
    assert -1.0 < x[2] < -0.5               # absent at depth 3: a heterozygote hides it 1 time in 8
    assert -1.0 < x[3] < 0.0                # one read in ten: more likely an error than a heterozygote
    assert x[4] == 0.0                      # no reads
    assert m.fit["absent_depth"] == 5       # 0.5 ** 5 < 0.05
    assert m.n[0, :5].tolist() == [10, 10, 3, 10, 0] and m.k[0, :5].tolist() == [5, 0, 0, 1, 0]


def test_signed_evidence_dosage_values():
    n = 12
    ad_ref = np.array([[8, 4, 0, 1, 0, 0] * 2] * 10)
    ad_alt = np.array([[0, 4, 8, 0, 1, 0] * 2] * 10)
    m = markers.classify(_obs(ad_ref, ad_alt), {f"o{i}": "offspring" for i in range(n)}, "f2", 150)
    assert (m.cls == "ab").all()
    # P(hom ALT) - P(hom REF) under 1:2:1 and 1% read error. 8 reads of one allele: the heterozygote keeps
    # 0.5 * 0.5**8 against 0.25 * 0.99**8; one read: (0.25 * 0.99 - 0.25 * 0.01) / (0.25 + 0.5 * 0.5)
    hom8 = 0.25 * 0.99 ** 8 / (0.25 * 0.99 ** 8 + 0.5 * 0.5 ** 8 + 0.25 * 0.01 ** 8)
    assert np.allclose(m.x[0, :6], [-hom8, 0.0, hom8, -0.49, 0.49, 0.0], atol=1e-4)
    # a heterozygote with unequal counts is still a heterozygote: no evidence for either homozygote
    assert abs(float(markers._class_evidence(np.array([[3]]), np.array([[8]]), 0.0, "f2", False, False)[0, 0])) < 0.01
    # two classes only (inbred lines, gametes): one read is nearly decisive
    ad_ref = np.array([[8, 0, 1, 0, 0, 2] * 2] * 10)
    ad_alt = np.array([[0, 8, 0, 1, 0, 0] * 2] * 10)
    m = markers.classify(_obs(ad_ref, ad_alt), {f"o{i}": "offspring" for i in range(n)}, "dh", 150)
    assert np.allclose(m.x[0, :6], [-1, 1, -0.98, 0.98, 0.0, -0.9998], atol=1e-4)


CROSS_KW = {"f1": dict(decoys={"intercross": 150}), "f2": {}, "bc": {}, "ril": {}, "dh": {}, "gametes": {}}


@pytest.mark.parametrize("cross", ["f1", "f2", "bc", "ril", "gametes"])
def test_infer_cross(tmp_path, cross):
    vcf, truth = simulate_family(cross, 24, SIZES, 5e-4, 12.0, 0.005, seed=13, out=str(tmp_path / "x.vcf.gz"),
                                 **CROSS_KW[cross])
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES]
    got, reason = markers.infer_cross(obs, roles)
    assert got == cross
    assert reason and "\n" not in reason


@pytest.mark.parametrize("cross", ["f1", "f2", "ril"])
def test_infer_cross_without_parents(tmp_path, cross):
    vcf, truth = simulate_family(cross, 24, SIZES, 5e-4, 12.0, 0.005, seed=14, out=str(tmp_path / "x.vcf.gz"),
                                 parents_in_vcf=False, ref_is_parent1=False, **CROSS_KW[cross])
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES]
    assert markers.infer_cross(obs, roles)[0] == cross


def _named(tmp_path, cross, depth, parents, selfings=5, seed=1, artifacts=0.0, mix=0.0):
    """What infer_cross names for 40 inbred lines: the cross, or None with the message when it asks. artifacts:
    share of sites at which a random 5-25% of the lines show about equal counts of the two alleles. mix: share of
    the reads of the first line that come from the second (a sample mixed with another)."""
    vcf, truth = simulate_family(cross, 40, {"c1": 1_500_000}, 1e-3, depth, 0.005, seed=seed, parents_in_vcf=parents,
                                 ref_is_parent1=parents, ril_selfings=selfings, out=str(tmp_path / "l.vcf.gz"),
                                 **({"parent_depth": 20.0} if parents and depth < 5 else {}))
    roles = truth.attrs["roles"]
    obs = observe.read_vcf_chrom(vcf, "c1", list(roles))
    if artifacts:
        rng = np.random.default_rng(seed + 7)
        off = [i for i, s in enumerate(obs.samples) if roles[s] == "offspring"]
        for i in rng.choice(obs.pos.size, int(artifacts * obs.pos.size), replace=False):
            share = rng.uniform(0.05, 0.25)
            for j in [j for j in off if rng.random() < share]:
                tot = obs.ad_ref[i, j] + obs.ad_alt[i, j]
                obs.ad_alt[i, j] = tot // 2
                obs.ad_ref[i, j] = tot - tot // 2
    if mix:
        rng = np.random.default_rng(seed + 11)
        one, two = [i for i, s in enumerate(obs.samples) if roles[s] == "offspring"][:2]
        for ad in (obs.ad_ref, obs.ad_alt):
            ad[:, one] = rng.binomial(ad[:, one], 1.0 - mix) + rng.binomial(ad[:, two], mix)
    try:
        return markers.infer_cross([obs], roles)[0], ""
    except SystemExit as e:
        return None, str(e)


@pytest.mark.parametrize("parents", [True, False])
def test_inbred_lines_are_named_only_on_evidence(tmp_path, parents):
    # crossovers per meiosis differ about 2-fold between inbred lines and doubled haploids: never guessed.
    # F6 and F8 lines at 12x: 3% and 0.8% of the genotypes are heterozygous, in stretches along each line
    for selfings in (5, 7):
        assert _named(tmp_path, "ril", 12.0, parents, selfings)[0] == "ril"
    # at one read or less per line and site no genotype shows as heterozygous: the answer is a question,
    # never 'dh'
    for depth in (0.5, 1.0):
        got, msg = _named(tmp_path, "ril", depth, parents)
        assert got is None and "--cross" in msg and "ril or dh" in msg
    # doubled haploids, at any depth: no heterozygotes is no evidence; the message says what to set and why
    for depth in (0.5, 1.0, 12.0):
        got, msg = _named(tmp_path, "dh", depth, parents)
        assert got is None and "--cross" in msg and "dh" in msg
        if depth >= 1.0:                                 # below that the design itself may not be readable
            assert "ril or dh" in msg and "meioses" in msg and "2-fold" in msg
            assert "Small sets of inbred lines (about 16 or fewer) usually need this" in msg


@pytest.mark.parametrize("artifacts", [0.001, 0.005, 0.02])
@pytest.mark.parametrize("parents", [True, False])
def test_doubled_haploids_with_artifacts_are_not_named_inbred_lines(tmp_path, artifacts, parents):
    # 0.1%, 0.5% and 2% of the sites look heterozygous in a few lines each (paralogs, mapping artifacts): that is a
    # property of sites, not of lines, and never names 'ril'
    for seed in (301, 302, 303):
        got, msg = _named(tmp_path, "dh", 12.0, parents, seed=seed, artifacts=artifacts)
        assert got is None and "ril or dh" in msg


@pytest.mark.parametrize("mix", [0.2, 0.3])
def test_one_mixed_line_does_not_make_inbred_lines(tmp_path, mix):
    # a doubled haploid mixed with another line's reads looks heterozygous wherever the two lines differ, in long
    # stretches: one line, not a property of the lines. The question names what is wrong in plain words
    for seed in (511, 512):
        got, msg = _named(tmp_path, "dh", 12.0, False, seed=seed, mix=mix)
        assert got is None and "ril or dh" in msg
        assert f"{fc.HET_FIT_MAX_DEPTH + 1} reads" not in msg


def test_het_runs_counts_lines_not_sites():
    # the same three sites heterozygous in every line: no evidence; stretches within lines: evidence
    rng = np.random.default_rng(3)
    m, n = 400, 30
    hom = rng.integers(0, 2, size=(m, n)).astype(bool)
    r = np.where(hom, 20, 0)
    a = np.where(hom, 0, 20)
    grp = np.zeros(m, dtype=int)
    r2, a2 = r.copy(), a.copy()
    r2[[50, 51, 52]], a2[[50, 51, 52]] = 10, 10
    assert markers.het_runs(r2, a2, grp, 0.0, False)[2] == 1.0
    r3, a3 = r.copy(), a.copy()
    for line, start in ((0, 10), (5, 200), (9, 300)):
        r3[start:start + 15, line], a3[start:start + 15, line] = 10, 10
    r3[[50, 51, 52]], a3[[50, 51, 52]] = 10, 10
    x, mu, p, _ = markers.het_runs(r3, a3, grp, 0.0, False)
    assert x >= 25 and p < 1e-3
    # the line that contributes most pairs is left out: one line alone (a mixed sample) is no evidence
    r4, a4 = r.copy(), a.copy()
    r4[10:300, 0], a4[10:300, 0] = 10, 10
    assert markers.het_runs(r4, a4, grp, 0.0, False)[2] == 1.0


def test_f2_without_parents_is_never_named_f1(tmp_path):
    # linked sites are one observation: a block in which the sampled plants happen to lack a homozygous class
    # looks 1:1 at every site, and never makes an F2 an F1 family
    wrong = []
    for seed in range(300, 320):
        vcf, truth = simulate_family("f2", 24, {"c1": 1_500_000}, 1e-3, 12.0, 0.005, seed=seed, parents_in_vcf=False,
                                     ref_is_parent1=False, out=str(tmp_path / f"f{seed}.vcf.gz"))
        roles = truth.attrs["roles"]
        try:
            got = markers.infer_cross([observe.read_vcf_chrom(vcf, "c1", list(roles))], roles)[0]
        except SystemExit as e:
            assert "--cross (" in str(e) and "f2" in str(e)
            continue
        if got != "f2":
            wrong.append((seed, got))
    assert wrong == []


def test_infer_cross_refuses_when_designs_look_alike(tmp_path):
    # a backcross without parents looks like an F1 family in which only one parent is heterozygous
    vcf, truth = simulate_family("bc", 24, SIZES, 5e-4, 12.0, 0.005, seed=15, out=str(tmp_path / "x.vcf.gz"),
                                 parents_in_vcf=False)
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES]
    with pytest.raises(SystemExit) as e:
        markers.infer_cross(obs, roles)
    msg = str(e.value)
    assert "--cross" in msg and "bc" in msg and "f1" in msg


@pytest.mark.parametrize("cross", ["f2", "bc"])
def test_infer_cross_parent_that_looks_heterozygous(tmp_path, cross):
    # collapsed repeats: 400 sites at which every sample, the inbred parents too, shows both alleles. A third of the
    # sites where the parents differ then look heterozygous in a parent; the offspring at the other sites decide
    vcf, truth = simulate_family(cross, 24, SIZES, 5e-4, 12.0, 0.005, seed=21, out=str(tmp_path / "x.vcf.gz"),
                                 decoys={"paralog": 400})
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES]
    got, reason = markers.infer_cross(obs, roles)
    assert got == cross and "looks heterozygous" in reason


def test_infer_cross_outbred_parents_with_collapsed_repeats(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 5e-4, 12.0, 0.005, seed=22, out=str(tmp_path / "x.vcf.gz"),
                                 decoys={"paralog": 400, "intercross": 150})
    roles = truth.attrs["roles"]
    assert markers.infer_cross([observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES], roles)[0] == "f1"


def _reads(rng, g, depth, error=0.005):
    """Read counts (ref, alt) of genotypes g (0, 1, 2 copies of the alternative allele) at Poisson depths."""
    d = rng.poisson(depth, g.shape)
    alt = rng.binomial(d, np.array([error, 0.5, 1 - error])[g])
    return d - alt, alt


def _outcross(rng, m, n, fixed=0.0):
    """Genotypes (parent 1, parent 2, n offspring) of two outbred parents at m sites: the parents fixed for different
    alleles at a share `fixed` of them, else one parent, either with equal chance, heterozygous."""
    kind = rng.choice(3, size=m, p=[fixed, (1 - fixed) / 2, (1 - fixed) / 2])
    z = rng.integers(0, 2, m)
    p1 = np.where(kind == 1, 1, 2 * z)
    p2 = np.where(kind == 2, 1, np.where(kind == 0, 2 - 2 * z, 2 * z))
    kids = [rng.binomial(1, np.repeat(p[:, None] / 2, n, axis=1)) for p in (p1, p2)]
    return np.column_stack([p1, p2, kids[0] + kids[1]])


@pytest.mark.parametrize("parent_depth", [6, 10])
def test_infer_cross_outbred_parents_whose_reads_missed_an_allele(parent_depth):
    # 20,000 sites, one parent heterozygous at each. At hundreds of them its reads show one allele only, so that both
    # parents look homozygous and different, and the offspring there look like an F2 (1:2:1 pooled over both parents)
    rng = np.random.default_rng(7)
    n = 24
    ref, alt = _reads(rng, _outcross(rng, 20_000, n), np.r_[parent_depth, parent_depth, [3] * n])
    samples = ["P1", "P2"] + [f"o{i}" for i in range(n)]
    roles = dict(zip(samples, ["parent1", "parent2"] + ["offspring"] * n))
    got, reason = markers.infer_cross([_obs(ref, alt, samples=samples)], roles)
    assert got == "f1" and "outbred" in reason


def test_infer_cross_outbred_parents_from_genotype_calls():
    # calls made from three reads: a heterozygote is often called homozygous, in the parents and in the offspring,
    # and a call does not say how many reads it had
    rng = np.random.default_rng(8)
    n = 24
    ref, alt = _reads(rng, _outcross(rng, 20_000, n, fixed=0.1), 3)
    g = np.where(alt == 0, 0, np.where(ref == 0, 2, 1))
    seen = ref + alt > 0
    samples = ["P1", "P2"] + [f"o{i}" for i in range(n)]
    roles = dict(zip(samples, ["parent1", "parent2"] + ["offspring"] * n))
    obs = _obs(np.where(seen, 2 - g, 0), np.where(seen, g, 0), samples=samples)
    obs.gt_only = True
    assert markers.infer_cross([obs], roles)[0] == "f1"


def test_misread_odds_of_heterozygotes():
    odds = markers._misread_odds(np.array([1, 5, 12, 40, 5]), 0.0)
    assert np.isinf(odds[0]) and odds[1] == odds[4]         # one read never shows a heterozygote
    assert odds[1] >= 2 / 2 ** 5 / (1 - 2 / 2 ** 5) and odds[2] < 0.01
    assert odds[3] == pytest.approx(2 * 760_099 / 2 ** 40, rel=1e-4)       # at most 5 of 40 reads on one allele
    assert (markers._misread_odds(np.array([5, 12]), 0.2) > odds[1:3]).all()     # uneven reads hide more of them


def test_infer_cross_f2_without_parents_among_collapsed_repeats():
    # 40 F2 plants at 10x; at a fifth of the sites every plant shows both alleles at twice the depth. These sites are
    # surely heterozygous in all plants: they segregate in no cross and speak against none
    rng = np.random.default_rng(9)
    n = 40
    ref, alt = _reads(rng, rng.choice(3, size=(4000, n), p=(0.25, 0.5, 0.25)), 10)
    ref2, alt2 = _reads(rng, np.ones((1000, n), dtype=np.int64), 20)
    order = rng.permutation(5000)
    obs = _obs(np.concatenate([ref, ref2])[order], np.concatenate([alt, alt2])[order])
    assert markers.infer_cross([obs], {f"o{i}": "offspring" for i in range(n)})[0] == "f2"


def test_pooled_shares_converge_at_low_depth():
    rng = np.random.default_rng(10)
    g = rng.choice(3, size=300_000, p=(0.25, 0.5, 0.25))
    ref, alt = _reads(rng, g, 0.2)
    ll = np.stack(markers.geno_loglik(ref, alt, 0.0), axis=-1)
    assert np.allclose(markers._pooled_shares(ll[ref + alt > 0]), (0.25, 0.5, 0.25), atol=0.04)


def test_infer_cross_backcross_without_parents_is_not_an_outcross():
    # 12 plants at 4x: some 1:1 sites look 1:2:1. Counted at face value they would show two heterozygous parents
    wrong = []
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        n, obs = 12, []
        for c in range(5):
            turns = rng.random((1600, n)) < 1 / 1600
            turns[0] = rng.random(n) < 0.5
            g = np.cumsum(turns, axis=0) % 2
            flip = rng.random(1600) < 0.5                    # the recurrent parent carries either allele
            ref, alt = _reads(rng, np.where(flip[:, None], g, 2 - g), 4)
            obs.append(_obs(ref, alt, chrom=f"c{c}"))
        try:
            wrong.append((seed, markers.infer_cross(obs, {f"o{i}": "offspring" for i in range(n)})[0]))
        except SystemExit as e:
            assert "bc" in str(e)
    assert len(wrong) <= 1, wrong


def test_planted_classes_follow_depth():
    rng = np.random.default_rng(1)
    zero = np.zeros((2000, 24), dtype=np.int64)
    deep = np.diag(markers.planted_classes(rng.poisson(12, zero.shape), zero, 0.0, False))
    thin = np.diag(markers.planted_classes(rng.poisson(0.8, zero.shape), zero, 0.0, False))
    assert (deep > 0.85).all()                 # 1:1, 1:2:1 and two homozygous classes are all recognized
    assert thin[0] < 0.05 and thin[1] < 0.05   # one read per plant: a 1:2:1 site looks like one heterozygous genotype
    assert (np.diag(markers.planted_classes(np.full(zero.shape, 2), zero, 0.0, True)) > 0.85).all()


def test_infer_cross_names_no_design_from_an_unrepresentative_remainder():
    # 150 F2 plants at 0.8 reads per site, no parent, and 400 collapsed repeats in which every plant shows the second
    # allele in a fifth of its reads. The repeats are the only sites that surely "segregate" (as if 1:1): they must
    # not pass for the family, neither as a design (two heterozygous parents) nor as a hint (bc or f1)
    rng = np.random.default_rng(5)
    n = 150
    g = rng.choice(3, size=(3000, n), p=(0.25, 0.5, 0.25))
    depth = rng.poisson(0.8, g.shape)
    alt = rng.binomial(depth, np.array([0.01, 0.5, 0.99])[g])
    rep_depth = rng.poisson(1.6, (400, n))
    rep_alt = rng.binomial(rep_depth, 0.2)
    order = rng.permutation(3400)
    obs = _obs(np.concatenate([depth - alt, rep_depth - rep_alt])[order], np.concatenate([alt, rep_alt])[order])
    with pytest.raises(SystemExit) as e:
        markers.infer_cross([obs], {f"o{i}": "offspring" for i in range(n)})
    assert "--cross (f1 or f2 or bc or ril or dh)" in str(e.value) and "stands for" in str(e.value)


def test_infer_cross_single_offspring_with_parents(tmp_path):
    vcf, truth = simulate_family("f2", 1, {"c1": 3_000_000, "c2": 3_000_000, "c3": 3_000_000}, 5e-4, 15.0, 0.005,
                                 seed=16, out=str(tmp_path / "x.vcf.gz"), morgans=1.5)
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in ("c1", "c2", "c3")]
    try:
        got = markers.infer_cross(obs, roles)[0]
    except SystemExit as e:                  # one plant can fall between two designs: then it must say so
        assert "--cross" in str(e)
    else:
        assert got == "f2"


def test_paralog_and_intercross_dropped(tmp_path):
    for parents in (True, False):
        vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=17, parents_in_vcf=parents,
                                     out=str(tmp_path / f"d{parents}.vcf.gz"),
                                     decoys={"paralog": 60, "intercross": 80})
        mk = truth.attrs["markers"]
        mk = mk[mk["chrom"] == "c1"]
        bad = mk[mk["kind"].isin(["paralog", "intercross"])]
        obs, roles, m = _load(vcf, truth, "c1", "f1")
        assert len(bad) > 40
        # an intercross marker passes when, by chance, at most one offspring is homozygous for the allele
        assert np.isin(bad["pos"], m.pos).mean() < (0.03 if parents else 0.1)
        assert m.dropped["all_heterozygous"] >= 0.9 * (bad["kind"] == "paralog").sum()
        assert m.dropped["intercross"] >= 0.8 * (bad["kind"] == "intercross").sum()
        good = mk[mk["kind"].isin(["p1", "p2"])]
        assert np.isin(good["pos"], m.pos).mean() > 0.9
        # every site of the input is either a marker or has a reason
        assert m.pos.size + m.drop_pos.size == obs.pos.size
        assert sum(m.dropped.values()) == m.drop_pos.size == m.drop_reason.size
        assert set(m.drop_reason) <= set(m.dropped)


def test_one_parent_resolves_both_by_exclusion(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=18, out=str(tmp_path / "o.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1", drop=("P2",))
    t = _truth_at(truth, "c1", m.pos)
    known = m.cls != "u"
    assert known.mean() > 0.95
    assert (m.cls[known] == t["kind"].to_numpy()[known]).mean() > 0.995
    assert {"p1", "p2"} <= set(m.cls)


def test_no_parents_gives_class_u_and_segregating_allele(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=19, parents_in_vcf=False,
                                 ref_is_parent1=False, out=str(tmp_path / "u.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1")
    t = _truth_at(truth, "c1", m.pos)
    assert (m.cls == "u").all()
    assert (m.allele == t["alt_is_seg"].to_numpy()).mean() > 0.995
    assert m.pos.size > 0.9 * len(t)


def test_loci_collapse():
    n = 20
    rng = np.random.default_rng(1)
    carrier = rng.random(n) < 0.5
    ad_ref = np.where(carrier, 6, 12)[None, :].repeat(5, axis=0)
    ad_alt = np.where(carrier, 6, 0)[None, :].repeat(5, axis=0)
    obs = _obs(ad_ref, ad_alt, pos=[1000, 1060, 1149, 1150, 5000])
    m = markers.classify(obs, {f"o{i}": "offspring" for i in range(n)}, "f1", 150)
    assert m.pos.tolist() == [1000, 1060, 1149, 1150, 5000]
    assert m.locus.tolist() == [0, 0, 0, 1, 2]           # 3 SNVs within 150 bp of the first share one locus


def test_excess_depth_and_class_filters():
    n = 40
    rng = np.random.default_rng(2)
    carrier = rng.random((60, n)) < 0.5
    ad_ref = np.where(carrier, 5, 10)
    ad_alt = np.where(carrier, 5, 0)
    ad_ref[3] *= 4                                       # four times the usual depth in every sample
    ad_alt[3] *= 4
    c7 = np.arange(n) % 10 != 0                          # 36 carriers of 40 among neighbors at 1:1
    ad_ref[7], ad_alt[7] = np.where(c7, 5, 10), np.where(c7, 5, 0)
    ad_ref[9], ad_alt[9] = 10, 0                         # nobody carries the allele
    ad_ref[11], ad_alt[11] = 5, 5                        # everybody is heterozygous: a collapsed duplicate
    roles = {f"o{i}": "offspring" for i in range(n)}
    m = markers.classify(_obs(ad_ref, ad_alt), roles, "f1", 150)
    assert dict(zip(m.drop_pos.tolist(), m.drop_reason.tolist())) == {
        3000: "excess_depth", 7000: "local_ratio", 9000: "not_segregating", 11000: "all_heterozygous"}
    assert m.dropped == {"excess_depth": 1, "local_ratio": 1, "not_segregating": 1, "all_heterozygous": 1}
    assert m.fit["technology"] == "dna" and m.fit["genotype_error"] == fc.ERROR_PRIOR
    # expression data: depth says how much a gene is expressed, not how often it occurs in the genome
    m = markers.classify(_obs(ad_ref, ad_alt), roles, "f1", 150, technology="rna")
    assert "excess_depth" not in m.dropped and 3000 in m.pos and m.fit["technology"] == "rna"
    assert {7000, 9000, 11000} <= set(m.drop_pos.tolist())
    with pytest.raises(SystemExit, match="technology"):
        markers.classify(_obs(ad_ref, ad_alt), roles, "f1", 150, technology="protein")
    assert 0 < fc.LOCAL_RATIO_P < 0.05 and fc.NEIGHBOR_MARKERS >= 5 and not hasattr(fc, "MENDEL_P")


@pytest.mark.parametrize("ratio,n,parents", [(0.7, 100, False), (0.7, 200, False), (0.7, 400, False), (0.6, 100, False),
                                             (0.6, 200, True), (0.6, 400, False), (0.7, 200, True)])
def test_distorted_regions_keep_their_markers(tmp_path, ratio, n, parents):
    # selection on parent 1's gametes at the middle of the chromosome: 70:30 or 60:40 there, decaying outward
    size = 1_000_000
    vcf, truth = simulate_family("f1", n, {"c1": size}, 5e-4, 8.0, 0.005, seed=41, parents_in_vcf=parents,
                                 distortion={"chrom": "c1", "pos": size // 2, "ratio": ratio, "track": "parent1"},
                                 out=str(tmp_path / "s.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1")
    mk = truth.attrs["markers"]
    kept = np.isin(mk["pos"], m.pos)
    for kind in ("p1", "p2"):
        for b in range(size // 250_000):
            sel = ((mk["kind"] == kind) & (mk["pos"] // 250_000 == b)).to_numpy()
            assert sel.sum() > 30 and kept[sel].mean() >= 0.9
    assert "mendel" not in m.dropped


def test_region_fixed_in_the_sample(tmp_path):
    # every offspring inherited the same haplotype of parent 1 around one locus: parent 1's markers there say
    # nothing and are dropped; parent 2's stay; nothing fails
    from xocall.family import phase
    vcf, truth = simulate_family("f1", 60, {"c1": 1_000_000}, 1e-3, 10.0, 0.005, seed=3,
                                 distortion={"chrom": "c1", "pos": 500_000, "ratio": 1.0, "track": "parent1"},
                                 out=str(tmp_path / "x.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1")
    tracks = phase.phase_chrom(m, "f1")
    assert [t.name for t in tracks] == ["parent1", "parent2"]
    mk = truth.attrs["markers"]
    near = (np.abs(mk["pos"] - 500_000) < 10_000).to_numpy()
    far = (np.abs(mk["pos"] - 500_000) > 300_000).to_numpy()
    p1, p2 = (mk["kind"] == "p1").to_numpy(), (mk["kind"] == "p2").to_numpy()
    kept = np.isin(mk["pos"], m.pos)
    assert (near & p1).sum() >= 5 and kept[near & p1].sum() == 0
    assert kept[near & p2].mean() > 0.9 and kept[far & p1].mean() > 0.9
    assert m.dropped["not_segregating"] >= (near & p1).sum()


def test_technology_from_depths_and_the_depth_rule(tmp_path):
    kw = dict(decoys={"paralog": 40}, depth_cv=0.2)
    dna = simulate_family("f1", 30, {"c1": 1_000_000}, 1e-3, 12.0, 0.005, seed=51, locus_depth_cv=0.3,
                          out=str(tmp_path / "dna.vcf.gz"), **kw)
    rna = simulate_family("f1", 30, {"c1": 1_000_000}, 1e-3, 12.0, 0.005, seed=51,
                          expression={"gene_bp": 5000, "level_sd": 1.5, "skew": 0.1}, out=str(tmp_path / "rna.vcf.gz"), **kw)
    for name, (vcf, truth) in (("dna", dna), ("rna", rna)):
        roles = truth.attrs["roles"]
        obs = observe.read_vcf_chrom(vcf, "c1", list(roles))
        tech, why = markers.infer_technology([obs], roles)
        assert tech == name and why and "\n" not in why
        m = markers.classify(obs, roles, "f1", 150)                     # decides the same way on its own
        assert m.fit["technology"] == name
        mk = truth.attrs["markers"]
        good = mk[mk["kind"].isin(["p1", "p2"])]
        par = mk[mk["kind"] == "paralog"]
        # collapsed duplicates go by their genotypes (everyone heterozygous), in DNA and in expression data,
        # wherever there are reads to see it (two per offspring and site on average)
        deep = obs.pos[(obs.ad_ref + obs.ad_alt)[:, 2:].sum(axis=1) >= 60]
        seen = np.isin(par["pos"], deep)
        assert seen.sum() >= 10 and np.isin(par["pos"][seen], m.pos).mean() < 0.1
        if name == "rna":
            assert "excess_depth" not in m.dropped
            covered = np.isin(good["pos"], deep)
            assert np.isin(good["pos"][covered], m.pos).mean() > 0.9   # expressed genes keep their markers
            # read as DNA, the same file would lose the markers of its most expressed genes to the depth rule
            as_dna = markers.classify(obs, roles, "f1", 150, technology="dna")
            assert as_dna.dropped.get("excess_depth", 0) > 20
        else:
            assert np.isin(good["pos"], m.pos).mean() > 0.95


@pytest.mark.parametrize("cross,n", [("f1", 40), ("f2", 100)])
def test_low_depth_offspring_with_deep_parents_keep_markers(tmp_path, cross, n):
    # skim sequencing: half a read per offspring and site, parents at 20x. The parents name the markers;
    # the offspring cannot show one marker at a time that it segregates, and need not
    vcf, truth = simulate_family(cross, n, {"c1": 1_000_000}, 1e-3, 0.5, 0.005, seed=61, parent_depth=20.0,
                                 out=str(tmp_path / "skim.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", cross)
    assert m.pos.size > 0.95 * obs.pos.size
    t = _truth_at(truth, "c1", m.pos)
    if cross == "f1":
        assert (m.cls == t["kind"].to_numpy()).mean() > 0.99
        assert (m.allele == 1).all()                                    # the parents name the allele that segregates


def test_empty_and_unknown_inputs():
    obs = _obs(np.zeros((0, 4)), np.zeros((0, 4)))
    roles = {f"o{i}": "offspring" for i in range(4)}
    m = markers.classify(obs, roles, "f2", 150)
    assert m.pos.size == 0 and m.x.shape == (0, 4) and m.locus.size == 0
    with pytest.raises(SystemExit, match="cross"):
        markers.classify(obs, roles, "f9", 150)
    with pytest.raises(SystemExit, match="offspring"):
        markers.classify(obs, {"o0": "parent1"}, "f2", 150)


def test_genotype_calls_without_depths(tmp_path):
    # a VCF with GT only: calls count as calls, not as two reads (1:2:1 calls would otherwise look like one
    # heterozygous genotype sampled twice)
    vcf, truth = simulate_family("f2", 24, SIZES, 5e-4, None, 0.005, seed=17, out=str(tmp_path / "gt.vcf.gz"))
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in SIZES]
    assert all(o.gt_only for o in obs)
    assert markers.infer_cross(obs, roles)[0] == "f2"
    m = markers.classify(obs[0], roles, "f2", 150)
    assert m.fit["gt_only"] and m.pos.size > 0.98 * obs[0].pos.size
    hom_alt = (m.k == 2) & (m.allele[:, None] == 1)
    assert hom_alt.any() and (m.x[hom_alt] > 0.95).all()
    # presence designs: a called carrier and a called non-carrier are equally plain
    vcf, truth = simulate_family("f1", 24, SIZES, 5e-4, None, 0.005, seed=18, out=str(tmp_path / "gt1.vcf.gz"))
    obs, roles, m = _load(vcf, truth, "c1", "f1")
    assert np.allclose(np.abs(m.x[m.n > 0]), 1 - 2 * fc.ERROR_PRIOR, atol=0.02)


def test_low_depth_inbred_lines_keep_their_markers(tmp_path):
    # at about one read per line, "every line is heterozygous" must not explain two homozygous classes
    vcf, truth = simulate_family("ril", 60, SIZES, 1e-3, 1.0, 0.005, seed=7, parents_in_vcf=False,
                                 ref_is_parent1=False, out=str(tmp_path / "ril.vcf.gz"))
    for c in SIZES:
        obs, roles, m = _load(vcf, truth, c, "ril")
        assert m.fit["het_dispersion"] <= fc.HET_DISPERSION_MAX
        assert m.pos.size > 0.95 * obs.pos.size


def test_technology_is_recorded_and_a_given_one_wins(tmp_path):
    vcf, truth = simulate_family("f1", 20, {"c1": 1_000_000}, 1e-3, 15.0, 0.005, seed=44, parents_in_vcf=False,
                                 locus_depth_cv=0.7, out=str(tmp_path / "t.vcf.gz"))
    roles = truth.attrs["roles"]
    obs = observe.read_vcf_chrom(vcf, "c1", list(roles))
    m = markers.classify(obs, roles, "f1", 150)
    assert m.fit["technology"] in ("dna", "rna") and len(m.fit["technology_reason"]) > 10
    for tech in ("dna", "rna"):
        m = markers.classify(obs, roles, "f1", 150, tech)
        assert m.fit["technology"] == tech and m.fit["technology_reason"] == "given"
