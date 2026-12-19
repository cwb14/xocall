"""Checks around the family calls: offspring with too little data, too few crossovers, duplicates among nearly empty
libraries, reasons of stretches without calls, implausible maps, families too small, a missing parent."""
import os

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import cli, model
from xocall.biology import summary
from xocall.family import pipeline, qc
from xocall.samplesheet import Sample
from xocall.simulate.family import simulate_family

from test_family_e2e import _ref, _run

F2_SIZES = {f"c{i}": 8_000_000 for i in range(1, 6)}


def _thin(src: str, dst: str, share: dict, pooled: dict, seed: int) -> None:
    """Copy of a simulated VCF: samples in share keep that part of their reads; samples in pooled get reads that come
    from all offspring alike, pooled[sample] per site on average (a library empty but for reads of its neighbors)."""
    rng = np.random.default_rng(seed)
    with pysam.VariantFile(src) as vin, pysam.VariantFile(dst, "wz", header=vin.header) as vout:
        kids = [s for s in vin.header.samples if s not in ("P1", "P2")]
        for rec in vin:
            ad = np.array([rec.samples[k]["AD"] for k in kids])
            for s, f in share.items():
                rec.samples[s]["AD"] = tuple(int(x) for x in rng.binomial(rec.samples[s]["AD"], f))
            for s, depth in pooled.items():
                n = rng.poisson(depth)
                k = rng.binomial(n, ad[:, 1].sum() / max(ad.sum(), 1))
                rec.samples[s]["AD"] = (int(n - k), int(k))
            vout.write(rec)
    pysam.tabix_index(dst, preset="vcf", force=True)


@pytest.fixture(scope="module")
def f2_run(tmp_path_factory):
    """40 F2 plants at 1x, 0.2 markers per kb. o03, o05 and o08 hold 1 read per 1.5 to 3 Mb; o11 and o14 reads of all
    plants, a few hundred."""
    d = tmp_path_factory.mktemp("f2")
    ref, _ = _ref(d, {c: 1_000 for c in F2_SIZES})
    with open(ref + ".fai", "w") as fh:
        fh.write("".join(f"{c}\t{s}\t4\t60\t61\n" for c, s in F2_SIZES.items()))
    vcf, truth = simulate_family("f2", 40, F2_SIZES, 2e-4, 2.0, 0.002, seed=701, out=str(d / "a.vcf.gz"))
    names = [s for s in pysam.VariantFile(vcf).header.samples if s not in ("P1", "P2")]
    few, mixed = [names[i] for i in (2, 4, 7)], [names[i] for i in (10, 13)]
    _thin(vcf, str(d / "b.vcf.gz"), dict(zip(few, (1.5e-3, 1.5e-3, 3e-3))), dict.fromkeys(mixed, 0.3), 5)
    out = str(d / "out")
    assert _run(["family", "-r", ref, "--vcf", str(d / "b.vcf.gz"), "--parents", "P1,P2", "-o", out, "--cross", "f2",
                 "-t", "2"]) == 0
    return dict(out=out, few=few, mixed=mixed, truth=truth, meta=model.read_meta(out),
                samples=pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample"))


# 1. crossover counts --------------------------------------------------------------------------------

def test_too_few_crossovers_are_as_suspect_as_too_many():
    rng = np.random.default_rng(3)
    c = rng.poisson(15, 40)
    c[7], c[9] = 1, 45
    p, flagged = qc.outliers(c, np.ones(40))
    assert sorted(np.flatnonzero(flagged)) == [7, 9] and p[7] < 0.05 / 40
    # the same count in an offspring seen over a tenth of the genome is what the family's rate gives
    e = np.ones(40)
    e[7] = 0.1
    assert sorted(np.flatnonzero(qc.outliers(c, e)[1])) == [9]


@pytest.mark.parametrize("mean", [2, 10, 40])
def test_count_test_holds_its_level_on_both_sides(mean):
    rng = np.random.default_rng(mean)
    fam = sum(bool(qc.outliers(rng.poisson(mean, 60), np.ones(60))[1].any()) for _ in range(200))
    assert fam / 200 <= 0.08


def _blocks(rows):
    return pd.DataFrame(rows, columns=["chrom", "unit", "track", "start", "end", "state", "n_loci", "lod"])


def test_detectable_share():
    """One chromosome of 1 Mb. LOD 1,000 over it: a crossover is seen nearly everywhere. LOD 12: 250 kb are needed on
    each side; without other crossovers half of the chromosome is left, and with 2 crossovers per Mb the chance that
    none of them lies in those 500 kb is exp(-1). LOD 5 cannot hold LOD 3 on both sides."""
    b = _blocks([("c", u, "both", 0, 1_000_000, "1", 50, lod) for u, lod in (("a", 1000.0), ("b", 12.0), ("c", 5.0))])
    x = qc.detectable(b, {("c", "both"): 0.0}, ["a", "b", "c", "d"])
    assert x == pytest.approx([0.99, 0.5, 0.0, 0.0], abs=0.011)
    x = qc.detectable(b, {("c", "both"): 2e-6}, ["a", "b", "c", "d"])
    assert x[1] == pytest.approx(0.5 * np.exp(-1), abs=0.01)
    assert list(qc.too_little(np.array([0.9, 0.95, 0.5, 0.4, 0.0]))) == [False, False, False, True, True]
    assert not qc.too_little(np.array([0.2, 0.22, 0.18])).any()           # sparse markers: all alike


def test_nearly_empty_plants_are_flagged_and_counted_nowhere(f2_run):
    s, meta = f2_run["samples"], f2_run["meta"]
    for u in f2_run["few"]:
        assert "too_little_data" in s.loc[u, "flags"] and "so few reads" in s.loc[u, "flag_note"]
    for u in f2_run["mixed"]:
        assert "mixed_sample" in s.loc[u, "flags"] and "reads of several plants" in s.loc[u, "flag_note"]
    good = s.drop(index=f2_run["few"] + f2_run["mixed"])
    assert (good["flags"] == "none").all()
    assert set(meta.extra["flagged_samples"]) == set(f2_run["few"] + f2_run["mixed"])
    assert meta.extra["too_little_data"] == sorted(f2_run["few"])
    assert sum("3 of 40 offspring have too little data" in n for n in meta.notes) == 1
    ex = model.Exposure.load(os.path.join(f2_run["out"], "work", "exposure.npz"))
    assert ex.segments("c1")[2].max() <= 2 * 35


# 2. duplicates --------------------------------------------------------------------------------------

def test_nearly_empty_plants_are_no_duplicates(f2_run):
    d = f2_run["meta"].extra["duplicates"]
    assert d["merged"] == 0 and d["listed"] == [] and f2_run["samples"]["duplicate_of"].isna().all()
    assert d["compared"] == 37 * 36 // 2


def test_agreement_counts_only_where_both_could_have_differed():
    """a and b agree over 12 stretches of one Mb. With LOD 20 in each, they are one individual. A library whose whole
    chromosome makes LOD 13 shows its state in only a few of the stretches, whatever its block covers."""
    ends = np.arange(13) * 1_000_000
    rows = [("c", "a", "cross", s, e, "ab"[i % 2], 30, 20.0) for i, (s, e) in enumerate(zip(ends[:-1], ends[1:]))]
    same = rows + [(c, "b", *r) for c, _, *r in rows]
    v = qc.same_individual(_blocks(same), "a", "b", "dh")
    assert v["verdict"] == "duplicate" and v["segments"] == 12 and v["lod"] == pytest.approx(12 * np.log10(2))
    empty = rows + [(c, "b", *r[:4], 2, 3.3 if i < 4 else 2.0) for i, (c, _, *r) in enumerate(rows)]
    v = qc.same_individual(_blocks(empty), "a", "b", "dh")
    assert v["verdict"] == "possible" and v["segments"] == 4 and v["lod"] < 3


def test_two_plants_heterozygous_everywhere_are_not_one():
    rows = [(f"c{i}", u, "both", 0, 10_000_000, "1", 500, 150.0) for i in range(12) for u in "ab"]
    assert qc.same_individual(_blocks(rows), "a", "b", "f2")["verdict"] == "possible"
    rows[0] = rows[0][:5] + ("0",) + rows[0][6:]
    rows[1] = rows[1][:5] + ("0",) + rows[1][6:]
    assert qc.same_individual(_blocks(rows), "a", "b", "f2")["verdict"] == "duplicate"


# 3. reasons -----------------------------------------------------------------------------------------

def test_nocall_names_the_true_reason(tmp_path):
    ex = model.Exposure({"c1": 10_000, "c2": 1_000})
    ex.add("c1", 1_000, 6_000, 1.0)
    ex.add("c1", 9_500, 9_800, 1.0)
    pos = np.r_[np.arange(500, 6_100, 100), np.arange(6_200, 9_000, 10), np.arange(9_500, 9_900, 100)]
    status = np.where((pos < 6_200) | (pos >= 9_000), "kept", "segregation_not_shown").astype(object)
    status[np.flatnonzero(pos == 6_500)] = "kept"                        # one stray marker does not make it observed
    status[np.flatnonzero(pos == 6_520)] = "excess_depth"
    m = pd.DataFrame({"chrom": "c1", "pos": pos, "status": status})
    got = pipeline._nocall(ex, {}, {}, [], str(tmp_path), pipeline._sites_by_chrom(m, ex), {"c1": [(0, 10)]})
    rows = [x.split("\t") for x in (tmp_path / "details" / "nocall.bed").read_text().splitlines() if x[0] != "#"]
    assert rows == [["c1", "0", "1000", "no_observed_offspring"],
                    ["c1", "6000", "9500", "markers_left_out:segregation_not_shown"],
                    ["c1", "9800", "10000", "no_observed_offspring"], ["c2", "0", "1000", "no_sites"]]
    assert got == {"markers_left_out:segregation_not_shown": 3500, "no_observed_offspring": 1200, "no_sites": 1000}


def test_summary_says_why_stretches_show_no_crossover(tmp_path):
    ex = model.Exposure({"c1": 20_000_000})
    meta = model.RunMeta(design="family", cross="f2", n_units=12, meioses_per_unit=2, rate_unit="cM/Mb",
                         chrom_sizes={"c1": 20_000_000}, inputs=[], tools={}, notes=[],
                         extra={"nocall_bp": {"markers_left_out:segregation_not_shown": 13_000_000,
                                              "no_observed_offspring": 60_000, "shared_breakpoint": 20_000}})
    assert summary._unseen_reasons(meta) == (
        "13 Mb: variant sites, but they were left out, mostly because the offspring do not show that they are "
        "inherited; 60 kb: markers, but no offspring with enough reads beside them, as at chromosome ends; "
        "20 kb: more crossovers at one place than recombination can explain")
    meta.design = "genomes"
    assert summary._unseen_reasons(meta) == ""                           # the other commands keep their own sentence
    assert ex.nocall()["end"].sum() == 20_000_000


# 4. implausible maps --------------------------------------------------------------------------------

def _calls(rng, n, chroms, size, per_chrom, spread=0.0, false=0):
    """Crossovers of n offspring without interference; rates differ between offspring by `spread` (CV); `false` places
    per offspring that switch in and out, 60 kb long."""
    rows = []
    for u in range(n):
        rate = per_chrom * (rng.gamma(1 / spread ** 2, spread ** 2) if spread else 1.0)
        for c in range(chroms):
            x = list(rng.uniform(0, size, rng.poisson(rate)))
            for a in rng.uniform(0, 0.2 * size, rng.poisson(false / chroms)):
                x += [a, a + 60_000]
            rows += [dict(unit=f"u{u}", chrom=f"c{c}", track="cross", mid=int(m), start=int(m), end=int(m) + 1,
                          filter="PASS") for m in x]
    return pd.DataFrame(rows), {"cross": float(n) * chroms * size}


@pytest.mark.parametrize("name,n,chroms,size,per_chrom", [
    ("plant", 100, 5, 25_000_000, 0.8), ("yeast", 60, 16, 750_000, 5.5), ("honeybee", 40, 16, 14_000_000, 3.0)])
def test_implausible_maps_are_told_from_high_rates(name, n, chroms, size, per_chrom):
    rng = np.random.default_rng(len(name))
    hit = [qc.crowded(*_calls(rng, n, chroms, size, per_chrom, spread=0.3), n, "dh")["flagged"] for _ in range(60)]
    assert sum(hit) == 0
    scale = size / 25_000_000
    if name == "plant":                                  # one false stretch in every other offspring
        d = qc.crowded(*_calls(rng, n, chroms, size, per_chrom, false=0.5), n, "dh")
        assert d["flagged"] and d["pairs"] > 2 * d["expected"] and d["distance_bp"] > 60_000 * scale


def test_implausible_run_says_so_with_cause_and_remedy(tmp_path):
    """Doubled haploids at 5x, 2 of 3 with one stretch of 150 kb that shows the other parent, each at its own place:
    two false crossovers each."""
    sizes = {"c1": 12_000_000, "c2": 12_000_000}
    ref, _ = _ref(tmp_path, {c: 1_000 for c in sizes})
    with open(ref + ".fai", "w") as fh:
        fh.write("".join(f"{c}\t{s}\t4\t60\t61\n" for c, s in sizes.items()))
    vcf, _ = simulate_family("dh", 30, sizes, 2e-4, 5.0, 0.002, seed=705, out=str(tmp_path / "a.vcf.gz"))
    rng = np.random.default_rng(1)
    bad = [(f"c{1 + k % 2}", int(rng.uniform(1e6, 11e6)), k) for k in range(30) if k % 3]
    with pysam.VariantFile(vcf) as vin, pysam.VariantFile(str(tmp_path / "b.vcf.gz"), "wz", header=vin.header) as vout:
        kids = [s for s in vin.header.samples if s not in ("P1", "P2")]
        for rec in vin:
            for c, start, k in bad:
                if rec.contig == c and start <= rec.pos < start + 150_000:
                    rec.samples[kids[k]]["AD"] = rec.samples[kids[k]]["AD"][::-1]
            vout.write(rec)
    pysam.tabix_index(str(tmp_path / "b.vcf.gz"), preset="vcf", force=True)
    said = {}
    for name in ("a", "b"):
        out = str(tmp_path / name)
        assert _run(["family", "-r", ref, "--vcf", str(tmp_path / f"{name}.vcf.gz"), "--parents", ".,P2", "-o", out,
                     "--cross", "dh"]) == 0
        said[name] = [n for n in model.read_meta(out).notes if "too long to believe" in n]
    assert said["a"] == [] and len(said["b"]) == 1
    assert "repeats" in said["b"][0] and "give data of the other parent" in said["b"][0] and "mask" in said["b"][0]


# 5, 6. before mapping -------------------------------------------------------------------------------

def _sheet(tmp_path, n, parents=()):
    fq = tmp_path / "r.fq"
    fq.write_text("@r1\n" + "ACGT" * 25 + "\n+\n" + "I" * 100 + "\n")
    rows = [(p, role, fq) for p, role in parents] + [(f"o{i}", "offspring", fq) for i in range(n)]
    path = tmp_path / "s.tsv"
    path.write_text("sample\trole\tfile\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    return str(path)


@pytest.fixture
def no_mapping(monkeypatch):
    class Mapped(Exception):
        pass

    def stop(*a, **k):
        raise Mapped
    monkeypatch.setattr("xocall.align.reads_to_bam", stop)
    return Mapped


@pytest.mark.parametrize("cross,n,parents,refused", [
    ("f1", 10, (), True), ("f1", 15, (), False), ("f1", 10, (("P", "parent1"),), False), ("dh", 1, (), True),
    ("dh", 10, (), False), ("dh", 1, (("P", "parent1"),), False)])
def test_small_family_is_refused_before_mapping(tmp_path, no_mapping, cross, n, parents, refused):
    ref, _ = _ref(tmp_path, {"c1": 5_000})
    argv = ["family", "-r", ref, "-s", _sheet(tmp_path, n, parents), "-o", str(tmp_path / "out"), "--cross", cross]
    with pytest.raises(SystemExit if refused else no_mapping) as e:
        _run(argv)
    if refused:
        assert f"{n} offspring" in str(e.value) and not (tmp_path / "out").exists()


def test_small_family_of_unknown_cross():
    def kids(n):
        return [Sample(f"k{i}", "offspring", ["f.vcf"], "vcf") for i in range(n)]
    assert "too few to tell two outbred parents" in pipeline._check_size(kids(10), "auto")
    with pytest.raises(SystemExit, match="1 offspring"):
        pipeline._check_size(kids(1), "auto")


@pytest.mark.parametrize("cross,parents,said", [
    ("f2", (("Ler", "parent2"),), True), ("f2", (("Ler", "parent2"), ("Col", "parent1")), False), ("f2", (), False),
    ("f1", (("Ler", "parent2"),), False)])
def test_a_missing_parent_is_said_before_mapping(tmp_path, no_mapping, cross, parents, said):
    ref, _ = _ref(tmp_path, {"c1": 5_000})
    with pytest.raises(no_mapping):
        _run(["family", "-r", ref, "-s", _sheet(tmp_path, 20, parents), "-o", str(tmp_path / "out"), "--cross", cross])
    log = (tmp_path / "out" / "xocall.log").read_text()
    assert ("only Ler (parent2) is given" in log) == said
    assert ("if the reference genome is parent1, its FASTA can be given as parent1" in log) == said


def test_help_says_what_the_run_takes_for_granted(capsys):
    with pytest.raises(SystemExit):
        cli.main(["family", "-h"])
    text = " ".join(capsys.readouterr().out.split())
    for x in ("assumed to carry the other allele", "its FASTA can be given as that parent", "too_little_data"):
        assert x in text, x


def test_a_plant_heterozygous_everywhere_is_told_from_one_heterozygous_by_chance():
    """60 F2 plants on 5 chromosomes of 0.8 Morgans, their heterozygous share simulated; one shows nothing else. When
    false calls double the fitted map, the shares of the sibs still tell how far chance reaches."""
    rng = np.random.default_rng(4)
    p = qc.length_after_selfing(1, (0.8,) * 5)
    share = rng.choice(p.size, 60, p=p / p.sum()) / (p.size - 1)
    share[:2] = 1.0, 0.86
    for fitted in (0.8, 1.6):
        x = qc.het_all(4.0 * share, np.full(60, 4.0), [fitted] * 5)
        assert x[0] < 0.05 / 60 / 2 and (x[1:] > 0.05 / 60).all()
    assert np.isnan(qc.het_all([0.0, 1.0], [0.0, 2.0], [1.0])[0])
