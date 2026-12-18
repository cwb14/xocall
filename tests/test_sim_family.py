import subprocess
import time

import numpy as np
import pysam
import pytest

from xocall.run import find_exe
from xocall.simulate.family import simulate_family

SIZES = {"c1": 1_500_000, "c2": 800_000}


def _alt_dosage(vcf):
    """{chrom: (pos0, samples, dosage (m, n) int with -1 = missing, ploidy (n,))} from the GT fields."""
    out = {}
    with pysam.VariantFile(vcf) as vf:
        samples = list(vf.header.samples)
        rows = {}
        for rec in vf:
            gts = [rec.samples[s]["GT"] for s in samples]
            rows.setdefault(rec.chrom, []).append(
                (rec.pos - 1, [-1 if any(a is None for a in g) else sum(g) for g in gts], [len(g) for g in gts]))
    for c, r in rows.items():
        out[c] = (np.array([x[0] for x in r]), samples, np.array([x[1] for x in r]), np.array(r[0][2]))
    return out


def test_truth_matches_vcf(tmp_path):
    vcf, truth = simulate_family("f1", 12, SIZES, 1e-3, None, 0.0, seed=1, out=str(tmp_path / "f1.vcf.gz"))
    assert list(truth.columns) == ["chrom", "pos", "unit", "track"]
    assert set(truth["track"]) == {"parent1", "parent2"}
    mk = truth.attrs["markers"]
    dos = _alt_dosage(vcf)
    checked = 0
    for (chrom, track), g in truth.groupby(["chrom", "track"]):
        pos, samples, d, _ = dos[chrom]
        mc = mk[(mk["chrom"] == chrom) & (mk["kind"] == {"parent1": "p1", "parent2": "p2"}[track])]
        mpos = mc["pos"].to_numpy()
        row = np.searchsorted(pos, mpos)
        assert (pos[row] == mpos).all()
        for unit, gu in g.groupby("unit"):
            col = samples.index(unit)
            # the segregating allele is ALT or REF; the unit carries it when its haplotype equals the marker's
            seg = np.where(mc["alt_is_seg"].to_numpy(), d[row, col], 2 - d[row, col])
            state = np.where(seg == 1, mc["hap"].to_numpy(), 1 - mc["hap"].to_numpy())
            xo = np.sort(gu["pos"].to_numpy())
            cell = np.searchsorted(mpos, xo, side="left")           # markers left of the crossover
            for x, c in zip(xo, cell):
                if c == 0 or c == mpos.size or (cell == c).sum() != 1:
                    continue                                       # outside the markers, or two in one interval
                assert mpos[c - 1] < x <= mpos[c]
                assert state[c - 1] != state[c]
                checked += 1
            # and no change of state anywhere else: an interval changes state when it holds an odd number
            per_interval = np.bincount(cell, minlength=mpos.size + 1)[1:mpos.size]
            assert (np.diff(state) != 0).sum() == (per_interval % 2).sum()
    assert checked > 20


def test_truth_matches_vcf_f2_dosage(tmp_path):
    vcf, truth = simulate_family("f2", 10, SIZES, 1e-3, None, 0.0, seed=2, out=str(tmp_path / "f2.vcf.gz"),
                                 ref_is_parent1=False)
    assert set(truth["track"]) == {"cross"}
    mk = truth.attrs["markers"]
    assert 0.3 < mk["alt_is_seg"].mean() < 0.7
    dos = _alt_dosage(vcf)
    n = 0
    for (chrom, unit), g in truth.groupby(["chrom", "unit"]):
        pos, samples, d, _ = dos[chrom]
        mc = mk[mk["chrom"] == chrom]
        p2 = np.where(mc["alt_is_seg"].to_numpy(), d[:, samples.index(unit)], 2 - d[:, samples.index(unit)])
        for x in g["pos"]:
            c = np.searchsorted(pos, x, side="left")
            if 0 < c < pos.size and (np.searchsorted(pos, g["pos"], side="left") == c).sum() == 1:
                assert abs(int(p2[c]) - int(p2[c - 1])) == 1
                n += 1
    assert n > 10


@pytest.mark.parametrize("cross", ["f1", "f2", "bc", "ril", "dh", "gametes"])
@pytest.mark.parametrize("depth", [8.0, None])
def test_all_crosses_write_valid_vcf(tmp_path, cross, depth):
    vcf, truth = simulate_family(cross, 6, SIZES, 2e-4, depth, 0.01, seed=3, out=str(tmp_path / "x.vcf.gz"),
                                 decoys={"paralog": 3, "conversion": 2, "duplicate_sample": True})
    bcftools = find_exe("bcftools")
    names = subprocess.run([bcftools, "query", "-l", vcf], capture_output=True, text=True, check=True).stdout.split()
    roles = truth.attrs["roles"]
    assert names == list(roles)
    assert sum(r in ("offspring", "gametes") for r in roles.values()) == 7          # 6 + the duplicate
    assert [n for n, r in roles.items() if r.startswith("parent")] == ["P1", "P2"]
    body = subprocess.run([bcftools, "view", "-H", "-r", "c2", vcf], capture_output=True, text=True, check=True)
    lines = body.stdout.splitlines()
    mk = truth.attrs["markers"]
    assert len(lines) == (mk["chrom"] == "c2").sum() > 50
    f = lines[0].split("\t")
    assert f[8] == ("GT:AD" if depth else "GT")
    unit = f[9 + names.index(truth.attrs["duplicates"][0][0])]
    assert ("/" not in unit.split(":")[0]) == (cross == "gametes")
    if cross == "gametes":
        assert set(roles.values()) == {"parent1", "parent2", "gametes"}
    assert set(truth["unit"]) <= set(names) and len(truth) > 0
    assert truth.attrs["duplicates"][0][0] not in set(truth["unit"])


def test_decoys_are_planted_and_recorded(tmp_path):
    vcf, truth = simulate_family("f1", 20, SIZES, 1e-3, None, 0.0, seed=4, out=str(tmp_path / "d.vcf.gz"),
                                 decoys={"paralog": 25, "intercross": 40, "conversion": 6, "shared_break": 1})
    mk = truth.attrs["markers"]
    assert (mk["kind"] == "paralog").sum() == 25 and (mk["kind"] == "intercross").sum() == 40
    dos = _alt_dosage(vcf)
    for chrom, (pos, samples, d, _) in dos.items():
        mc = mk[mk["chrom"] == chrom]
        assert (d[(mc["kind"] == "paralog").to_numpy()] == 1).all()                 # heterozygous in everyone
        ic = d[(mc["kind"] == "intercross").to_numpy()][:, 2:]
        assert set(np.unique(ic)) == {0, 1, 2}
    conv = truth.attrs["conversions"]
    assert len(conv) == 6 and (conv["end"] - conv["start"] < 2000).all() and conv["n_markers"].between(1, 3).all()
    assert len(truth.attrs["shared_breaks"]) == 1


def test_interference_spaces_crossovers(tmp_path):
    gaps = {}
    for nu in (1.0, 8.0):
        _, truth = simulate_family("bc", 400, {"c1": 2_000_000}, 5e-5, None, 0.0, seed=5, interference_nu=nu,
                                   morgans=2.0, out=str(tmp_path / f"i{nu}.vcf.gz"))
        d = truth.sort_values(["unit", "pos"]).groupby("unit")["pos"].diff().dropna().to_numpy()
        gaps[nu] = d
        assert abs(len(truth) / 400 - 2.0) < 0.25                                   # 2 Morgans: 2 per gamete
    close = {nu: (g < 100_000).mean() for nu, g in gaps.items()}                    # pairs closer than 10 cM
    assert close[8.0] < 0.5 * close[1.0]


def test_same_seed_same_output_and_speed(tmp_path):
    t0 = time.time()
    a = simulate_family("f1", 60, {"c1": 5_000_000, "c2": 5_000_000}, 2e-3, 10.0, 0.01, seed=6,
                        out=str(tmp_path / "a.vcf.gz"), ase_dispersion=0.2)
    assert time.time() - t0 < 20
    b = simulate_family("f1", 60, {"c1": 5_000_000, "c2": 5_000_000}, 2e-3, 10.0, 0.01, seed=6,
                        out=str(tmp_path / "b.vcf.gz"), ase_dispersion=0.2)
    assert a[1].equals(b[1])
    with pysam.BGZFile(a[0]) as fa, pysam.BGZFile(b[0]) as fb:
        assert fa.read() == fb.read()


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="cross"):
        simulate_family("f3", 4, SIZES, 1e-4, None, 0.0, seed=1, out=str(tmp_path / "x.vcf.gz"))
    with pytest.raises(ValueError, match="decoy"):
        simulate_family("f2", 4, SIZES, 1e-4, None, 0.0, seed=1, out=str(tmp_path / "x.vcf.gz"),
                        decoys={"paralogs": 3})


def _counts(vcf):
    """(pos0, samples, ref reads (m, n), alt reads (m, n)) of the first chromosome from the AD fields."""
    with pysam.VariantFile(vcf) as vf:
        samples = list(vf.header.samples)
        rows = [(rec.pos - 1, [rec.samples[s]["AD"] for s in samples]) for rec in vf]
    ad = np.array([r[1] for r in rows])
    return np.array([r[0] for r in rows]), samples, ad[:, :, 0], ad[:, :, 1]


def test_marker_deserts(tmp_path):
    deserts = {"c1": [(300_000, 700_000), (1_000_000, 1_100_000)]}
    _, truth = simulate_family("f1", 6, SIZES, 1e-3, None, 0.0, seed=31, deserts=deserts,
                               out=str(tmp_path / "d.vcf.gz"))
    mk = truth.attrs["markers"]
    c1 = mk.loc[mk["chrom"] == "c1", "pos"].to_numpy()
    assert not ((c1 >= 300_000) & (c1 < 700_000)).any() and not ((c1 >= 1_000_000) & (c1 < 1_100_000)).any()
    assert (c1 < 300_000).sum() > 200 and ((c1 >= 700_000) & (c1 < 1_000_000)).sum() > 200
    assert (mk["chrom"] == "c2").sum() > 700                            # other chromosomes are untouched
    in_desert = truth[(truth["chrom"] == "c1") & truth["pos"].between(300_000, 699_999)]
    assert len(in_desert) > 0                                           # crossovers still fall into the desert


def test_recombination_landscape(tmp_path):
    # a tenth of the chromosome recombines 20 times as much as the rest: it holds 20 / 29 of the crossovers
    size = 2_000_000
    _, truth = simulate_family("bc", 600, {"c1": size}, 5e-5, None, 0.0, seed=32, morgans=1.0,
                               landscape={"c1": [(900_000, 1_100_000, 20.0)]}, out=str(tmp_path / "l.vcf.gz"))
    assert abs(len(truth) / 600 - 1.0) < 0.15                           # the genetic length stays 1 Morgan
    hot = truth["pos"].between(900_000, 1_099_999).mean()
    assert abs(hot - 20 / 29) < 0.06
    left = (truth["pos"] < 900_000).mean()
    assert abs(left - 4.5 / 29) < 0.05


def test_segregation_distortion(tmp_path):
    vcf, truth = simulate_family("f1", 400, {"c1": 1_000_000}, 5e-4, None, 0.0, seed=33,
                                 distortion={"chrom": "c1", "pos": 500_000, "ratio": 0.8, "track": "parent1"},
                                 out=str(tmp_path / "s.vcf.gz"))
    mk = truth.attrs["markers"]
    pos, samples, d, _ = _alt_dosage(vcf)["c1"]
    off = d[:, 2:]
    carried = {}
    for kind in ("p1", "p2"):
        sel = (mk["kind"] == kind).to_numpy()
        near = sel & (np.abs(pos - 500_000) < 20_000)
        far = sel & (pos < 30_000)
        hap0 = (mk["hap"].to_numpy() == 0)[:, None]
        share0 = np.where(hap0, off, 1 - off)                           # 1 where the offspring carries haplotype 0
        carried[kind] = (share0[near].mean(), share0[far].mean())
    assert abs(carried["p1"][0] - 0.8) < 0.05                           # the selected haplotype at the locus
    assert 0.5 < carried["p1"][1] < carried["p1"][0] - 0.05             # the skew decays with distance
    assert abs(carried["p2"][0] - 0.5) < 0.07                           # the other parent's meioses are fair
    assert truth.attrs["distortion"]["ratio"] == 0.8
    with pytest.raises(ValueError, match="ril"):
        simulate_family("ril", 4, SIZES, 1e-4, None, 0.0, seed=1, out=str(tmp_path / "x.vcf.gz"),
                        distortion={"chrom": "c1", "pos": 1, "ratio": 0.7})


def test_depth_varies_between_loci_and_collapsed_duplicates(tmp_path):
    kw = dict(decoys={"paralog": 40}, depth_cv=0.0)
    flat = simulate_family("f1", 30, {"c1": 1_000_000}, 1e-3, 20.0, 0.0, seed=34, out=str(tmp_path / "a.vcf.gz"), **kw)
    wavy = simulate_family("f1", 30, {"c1": 1_000_000}, 1e-3, 20.0, 0.0, seed=34, locus_depth_cv=0.5,
                           out=str(tmp_path / "b.vcf.gz"), **kw)
    spread = {}
    for name, (vcf, truth) in (("flat", flat), ("wavy", wavy)):
        pos, samples, r, a = _counts(vcf)
        site = (r + a)[:, 2:].sum(axis=1)
        par = (truth.attrs["markers"]["kind"] == "paralog").to_numpy()
        spread[name] = site[~par].std() / site[~par].mean()
        assert abs(site[par].mean() / site[~par].mean() - 2.0) < 0.3    # collapsed duplicates: twice the depth
        assert ((r[par] > 0) & (a[par] > 0)).mean() > 0.99              # and every sample heterozygous
    assert spread["flat"] < 0.06                                        # Poisson only: 1 / sqrt(600)
    assert abs(spread["wavy"] - 0.5) < 0.08                             # the same factor for every sample of a site


def test_expression_data_per_gene_depth_and_skew(tmp_path):
    vcf, truth = simulate_family("f2", 40, {"c1": 1_000_000}, 1e-3, 30.0, 0.0, seed=35, depth_cv=0.0,
                                 expression={"gene_bp": 10_000, "level_sd": 1.0, "skew": 0.2},
                                 out=str(tmp_path / "e.vcf.gz"))
    pos, samples, r, a = _counts(vcf)
    gene = pos // 10_000
    site = (r + a)[:, 2:].sum(axis=1).astype(float)
    level = np.array([site[gene == g].mean() for g in np.unique(gene)])
    assert np.log(level[level > 0]).std() > 0.7                         # expression differs between genes
    within = np.mean([site[gene == g].std() / max(site[gene == g].mean(), 1) for g in np.unique(gene)
                      if (gene == g).sum() > 3])
    assert within < 0.3                                                 # and is shared by the sites of a gene
    # allelic skew: in heterozygous offspring the share of reads of parent 2's allele is the same for every
    # carrier of a gene (it differs between genes), not drawn anew per sample
    mk = truth.attrs["markers"]
    seg_alt = mk["alt_is_seg"].to_numpy()
    het = (np.minimum(r, a) >= 3) & (r + a >= 8)           # three reads of the rarer allele: not a stray read
    het[:, :2] = False
    k = np.where(seg_alt[:, None], a, r)
    shares, own, rest = [], [], []
    for g in np.unique(gene):
        rows = gene == g
        tot = np.where(het[rows], (r + a)[rows], 0).sum(axis=0)
        got = np.where(het[rows], k[rows], 0).sum(axis=0)
        if tot.sum() < 200:
            continue
        shares.append(got.sum() / tot.sum())
        ok = tot >= 30                                                  # samples with enough reads to tell
        if ok.sum() >= 5:
            own.extend(got[ok] / tot[ok])                               # a sample's share against the share in
            rest.extend((got.sum() - got[ok]) / (tot.sum() - tot[ok]))  # all other samples of the same gene
    # genes differ in direction and size, and a sample leans the way the other carriers of the gene do; a skew
    # drawn anew per sample would leave every gene near 0.5 and the two shares unrelated
    # (gene shares spread with sd 0.22 at skew 0.2 and 30 reads add 0.09 of sampling: correlation near 0.9)
    assert np.std(shares) > 0.1 and len(own) > 200
    assert np.corrcoef(own, rest)[0, 1] > 0.5


@pytest.mark.parametrize("cross", ["f1", "f2", "bc"])
def test_runs_that_do_not_segregate(tmp_path, cross):
    # stretches where the parents are homozygous for different alleles (every offspring heterozygous) and
    # collapsed duplicates (every sample heterozygous at twice the depth), at the density of the other markers
    runs = {"c1": [(100_000, 103_000, "fixed"), (400_000, 430_000, "fixed"), (900_000, 1_200_000, "duplicate")]}
    vcf, truth = simulate_family(cross, 20, {"c1": SIZES["c1"]}, 1e-3, 20.0, 0.0, seed=37, runs=runs, depth_cv=0.0,
                                 out=str(tmp_path / "r.vcf.gz"))
    pos, samples, r, a = _counts(vcf)
    mk = truth.attrs["markers"]
    mk = mk[mk["chrom"] == "c1"].reset_index(drop=True)
    assert (mk["pos"].to_numpy() == pos).all()
    for start, end, kind in runs["c1"]:
        inside = ((pos >= start) & (pos < end))
        assert inside.sum() > 0.6 * (end - start) * 1e-3 or end - start < 10_000      # the usual density
        want = "fixed" if kind == "fixed" else "paralog"
        assert (mk["kind"].to_numpy()[inside] == want).all()
        off = slice(2, None)
        assert ((r[inside, off] > 0) & (a[inside, off] > 0)).mean() > 0.99      # every offspring heterozygous
        if kind == "fixed":                                              # parents homozygous, for different alleles
            assert a[inside, 0].sum() <= 0.01 * r[inside, 0].sum() and r[inside, 1].sum() <= 0.01 * a[inside, 1].sum()
            depth = (r + a)[:, off].sum(axis=1)
            assert abs(depth[inside].mean() / depth[~inside].mean() - 1.0) < 0.2
    with pytest.raises(ValueError, match="gametes"):
        simulate_family("gametes", 4, SIZES, 1e-4, None, 0.0, seed=1, out=str(tmp_path / "x.vcf.gz"), runs=runs)


def test_expression_with_a_fixed_allelic_balance(tmp_path):
    # every gene expresses one haplotype's allele at 80% in heterozygous offspring (which one, per marker)
    vcf, truth = simulate_family("f1", 30, {"c1": 1_000_000}, 1e-3, 40.0, 0.0, seed=37, depth_cv=0.0,
                                 expression={"gene_bp": 5000, "level_sd": 0.5, "balance": 0.8},
                                 out=str(tmp_path / "b.vcf.gz"))
    pos, samples, r, a = _counts(vcf)
    mk = truth.attrs["markers"]
    k = np.where(mk["alt_is_seg"].to_numpy()[:, None], a, r)[:, 2:]
    n = (r + a)[:, 2:]
    carrier = (k >= 2) & (n >= 20)
    share = k[carrier].sum() / n[carrier].sum()
    per_site = np.array([k[i][carrier[i]].sum() / max(n[i][carrier[i]].sum(), 1) for i in range(pos.size)
                         if carrier[i].sum() >= 5])
    # the segregating allele is the more expressed one at about half of the sites and the less expressed at the rest
    assert ((np.abs(per_site - 0.8) < 0.06) | (np.abs(per_site - 0.2) < 0.06)).mean() > 0.9
    assert 0.3 < share < 0.7 and 0.3 < (per_site > 0.5).mean() < 0.7
