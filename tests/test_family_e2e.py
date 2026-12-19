import os
import sys

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import cli, model
from xocall.simulate.family import simulate_family
from xocall.simulate.genome import mutate, random_genome, simulate_reads, write_fasta

from test_family_call import TOL

OUTPUTS = ["crossovers.tsv", "crossovers.bed", "details/short_tracts.tsv", "samples.tsv", "details/markers.tsv.gz", "details/blocks.tsv.gz",
           "details/power.tsv", "details/nocall.bed", "details/segregation.tsv", "details/shared_sites.tsv", "details/run.json", "work/exposure.npz",
           "xocall.log"]


def _run(argv, report=False):
    """cli.main; without the report step unless asked, so most tests do not depend on it."""
    with pytest.MonkeyPatch.context() as mp:
        if not report:
            mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(argv)


def _ref(tmp_path, sizes, seed=1):
    seqs = random_genome(sizes, seed=seed)
    path = str(tmp_path / "ref.fa")
    write_fasta(seqs, path)
    return path, seqs


def _recall(xo, truth, tracks=None):
    """Share of true crossovers (inside the called chromosome span) with a PASS call of the same unit
    (and track) at most TOL away."""
    p = xo[xo["filter"] == "PASS"]
    hit = 0
    for _, t in truth.iterrows():
        q = p[(p["chrom"] == t["chrom"]) & (p["unit"] == t["unit"])]
        if tracks:
            q = q[q["track"] == tracks.get(t["track"], t["track"])]
        hit += bool(((q["start"] - TOL <= t["pos"]) & (q["end"] + TOL >= t["pos"])).any())
    return hit / max(len(truth), 1)


def _inner(truth, sizes, margin=50_000):
    return truth[(truth["pos"] > margin) & (truth["pos"] < truth["chrom"].map(sizes) - margin)]


def test_vcf_without_parents_cli(tmp_path):
    sizes = {"c1": 2_000_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("f1", 20, sizes, 1e-3, 15.0, 0.005, seed=62, parents_in_vcf=False,
                                 out=str(tmp_path / "np.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "-o", out, "--cross", "f1"]) == 0
    xo = model.read_crossovers(out)
    assert set(xo["track"]) <= {"A", "B"} and len(xo) > 10
    meta = model.read_meta(out)
    assert any("parent identity unresolved" in n for n in meta.notes)
    # A and B each match one true parent
    p = xo[xo["filter"] == "PASS"]
    best = {}
    for name in ("A", "B"):
        best[name] = max(("parent1", "parent2"),
                         key=lambda t: _recall(p[p["track"] == name], _inner(truth[truth["track"] == t], sizes)))
    assert best["A"] != best["B"]
    assert _recall(xo, _inner(truth, sizes), tracks={best["A"]: "A", best["B"]: "B"}) >= 0.85


def _write_fastq_pair(seqs_a, seqs_b, depth, seed, path):
    """Reads of a diploid: half the depth from each haplotype, in one gzipped FASTQ."""
    a, b = path + ".a.fq.gz", path + ".b.fq.gz"
    simulate_reads(seqs_a, depth / 2, 150, 0.002, seed, a)
    simulate_reads(seqs_b, depth / 2, 150, 0.002, seed + 1, b)
    with open(path, "wb") as out:
        for f in (a, b):
            with open(f, "rb") as fh:
                out.write(fh.read())
            os.remove(f)


def test_reads_front_door(tmp_path):
    sizes = {f"chr{i}": 200_000 for i in range(1, 5)}
    ref_path, ref = _ref(tmp_path, sizes, seed=3)
    rng = np.random.default_rng(4)
    p2 = {c: mutate(s, np.sort(rng.choice(len(s), len(s) // 100, replace=False)), rng) for c, s in ref.items()}
    sheet = ["sample\trole\tfile"]
    for name, hap in (("P1", ref), ("P2", p2)):
        f = str(tmp_path / f"{name}.fq.gz")
        _write_fastq_pair(hap, hap, 12, 10 + len(sheet), f)
        sheet.append(f"{name}\tparent{name[1]}\t{f}")
    truth = []
    for i in range(6):
        rec = {}
        for c, s in ref.items():
            x = int(rng.integers(30_000, 170_000))
            first = rng.random() < 0.5
            left, right = (ref[c], p2[c]) if first else (p2[c], ref[c])
            rec[c] = left[:x] + right[x:]
            truth.append(dict(chrom=c, pos=x, unit=f"o{i + 1}", track="cross"))
        if i == 0:                                         # o1: two libraries of one plant, half the reads each
            for lib in range(2):
                f = str(tmp_path / f"o1_lib{lib}.fq.gz")
                _write_fastq_pair(ref, rec, 6, 300 + 5 * lib, f)
                sheet.append(f"o1\toffspring\t{f}")
            continue
        f = str(tmp_path / f"o{i + 1}.fq.gz")
        _write_fastq_pair(ref, rec, 12, 100 + 7 * i, f)
        sheet.append(f"o{i + 1}\toffspring\t{f}")
    (tmp_path / "samples.tsv").write_text("\n".join(sheet) + "\n")
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref_path, "-s", str(tmp_path / "samples.tsv"), "-o", out, "--cross", "bc",
                 "-t", "2"]) == 0
    xo = model.read_crossovers(out)
    truth = pd.DataFrame(truth)
    assert _recall(xo, truth) >= 0.8
    p = xo[xo["filter"] == "PASS"]
    assert len(p) <= len(truth) + 2
    assert os.path.exists(os.path.join(out, "work", "variants.bcf"))
    # the two libraries of o1 are one sample, with the reads of both
    with pysam.VariantFile(os.path.join(out, "work", "variants.bcf")) as vf:
        assert {"o1", "o1.lib1"} <= set(vf.header.samples)
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    assert list(st.index).count("o1") == 1 and len(st) == 6
    assert st.loc["o1", "informative_reads"] > 0.6 * st.loc[["o2", "o3", "o4", "o5", "o6"], "informative_reads"].median()
    assert _recall(xo, truth[truth["unit"] == "o1"]) >= 0.75


def _barcoded_bam(path, ref, p2, cells, depth, rng):
    """A coordinate-sorted, indexed BAM of single-cell reads (CB tag) from haploid gametes of the F1
    (reference x p2), one crossover at a random place on each chromosome in each cell."""
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": c, "LN": len(s)} for c, s in ref.items()]}
    truth, reads = [], []
    rl = 100
    for ci, cell in enumerate(cells):
        for k, (c, s) in enumerate(ref.items()):
            x = int(rng.integers(20_000, len(s) - 20_000))
            first = rng.random() < 0.5
            hap = (s[:x] + p2[c][x:]) if first else (p2[c][:x] + s[x:])
            truth.append(dict(chrom=c, pos=x, unit=cell, track="cross"))
            n = int(depth * len(s) / rl)
            for st in np.sort(rng.integers(0, len(s) - rl, n)):
                reads.append((k, int(st), hap[st:st + rl], cell))
    reads.sort(key=lambda r: (r[0], r[1]))
    tmp = path + ".unsorted.bam"
    with pysam.AlignmentFile(tmp, "wb", header=header) as out:
        for j, (k, st, seq, cell) in enumerate(reads):
            a = pysam.AlignedSegment(out.header)
            a.query_name = f"r{j}"
            a.reference_id = k
            a.reference_start = st
            a.mapping_quality = 60
            a.cigarstring = f"{rl}M"
            a.query_sequence = seq
            a.query_qualities = pysam.qualitystring_to_array("I" * rl)
            a.set_tag("CB", cell)
            out.write(a)
    os.replace(tmp, path)
    pysam.index(path)
    return pd.DataFrame(truth)


def test_barcoded_gametes_cli(tmp_path):
    sizes = {"c1": 300_000, "c2": 200_000}
    ref_path, ref = _ref(tmp_path, sizes, seed=5)
    rng = np.random.default_rng(6)
    snv = {c: np.sort(rng.choice(np.arange(100, len(s) - 100), len(s) // 300, replace=False)) for c, s in ref.items()}
    p2 = {c: mutate(s, snv[c], rng) for c, s in ref.items()}
    lines = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(s)}>" for c, s in ref.items()]
    lines += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
              "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1\tP2"]
    for c in ref:
        for p in snv[c]:
            lines.append(f"{c}\t{p + 1}\t.\t{ref[c][p]}\t{p2[c][p]}\t.\tPASS\t.\tGT\t0/0\t1/1")
    vcf = str(tmp_path / "parents.vcf")
    with open(vcf, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    vcf = pysam.tabix_index(vcf, preset="vcf", force=True)
    cells = [f"CELL{i:02d}" for i in range(40)]
    bam = str(tmp_path / "cells.bam")
    truth = _barcoded_bam(bam, ref, p2, cells, 1.0, rng)
    (tmp_path / "samples.tsv").write_text("sample\trole\tfile\n"
                                          f"P1\tparent1\t{vcf}\nP2\tparent2\t{vcf}\ncells\tgametes\t{bam}\n")
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref_path, "-s", str(tmp_path / "samples.tsv"), "-o", out, "-t", "2"]) == 0
    xo = model.read_crossovers(out)
    assert model.read_meta(out).cross == "gametes"
    assert set(xo["unit"]) <= set(cells)
    assert _recall(xo, _inner(truth, sizes, 25_000)) >= 0.85


def test_empty_inputs(tmp_path):
    sizes = {"c1": 100_000}
    ref, _ = _ref(tmp_path, sizes)
    names = ["P1", "P2"] + [f"o{i}" for i in range(5)]
    lines = ["##fileformat=VCFv4.2", "##contig=<ID=c1,length=100000>",
             '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
             "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + names)]
    for p in range(1_000, 90_000, 5_000):
        lines.append("\t".join(["c1", str(p), ".", "A", "C", ".", "PASS", ".", "GT:AD"] + ["1/1:0,10"] * len(names)))
    vcf = str(tmp_path / "flat.vcf")
    with open(vcf, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out]) == 0
    xo = model.read_crossovers(out)
    assert len(xo) == 0
    for f in ("samples.tsv", "details/nocall.bed", "details/run.json", "work/exposure.npz", "details/power.tsv"):
        assert os.path.exists(os.path.join(out, f)), f
    with open(os.path.join(out, "xocall.log")) as fh:
        assert "no site segregates" in fh.read()


def test_auto_cross_never_guesses_meioses(tmp_path):
    """Doubled haploids and late recombinant inbred lines look alike; the cross must then be given."""
    sizes = {"c1": 1_000_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("dh", 24, sizes, 1e-3, 10.0, 0.002, seed=64, out=str(tmp_path / "dh.vcf.gz"))
    with pytest.raises(SystemExit) as e:
        _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", str(tmp_path / "out")])
    assert "--cross" in str(e.value)
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", str(tmp_path / "out2"),
                 "--cross", "dh"]) == 0


def test_workers_hold_one_blas_thread(monkeypatch):
    from xocall.family import pipeline
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    assert pipeline._parallel(os.getenv, ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"], 2) == ["1"] * 3
    assert os.environ["OPENBLAS_NUM_THREADS"] == "8"


def test_unphased_chromosome_is_reported(tmp_path, monkeypatch):
    """A chromosome that cannot be phased is named in the notes and the log, and the others are called."""
    from xocall.family import phase
    sizes = {"c1": 1_000_000, "c2": 1_000_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("bc", 20, sizes, 1e-3, 10.0, 0.005, seed=68, out=str(tmp_path / "u.vcf.gz"))
    real = phase.phase_chrom

    def fake(m, cross, *a, **k):
        if m.chrom == "c2":
            m.fit["phase_note"] = "too few offspring for this depth"
            return []
        return real(m, cross, *a, **k)

    monkeypatch.setattr(phase, "phase_chrom", fake)
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "-t", "1"]) == 0
    meta = model.read_meta(out)
    assert any("c2 could not be phased" in x and "too few offspring" in x for x in meta.notes)
    xo = model.read_crossovers(out)
    assert set(xo["chrom"]) == {"c1"} and len(xo) > 5


@pytest.mark.parametrize("first", ["assembly", "reads"])
def test_one_name_mixing_kinds_is_refused(tmp_path, first):
    """Rows of one name are libraries of one individual. An assembly and reads (or a VCF column and reads)
    under one name cannot be summed: refused in either row order, with a message that names the sample."""
    sizes = {"c1": 5_000}
    ref, seqs = _ref(tmp_path, sizes)
    fq = tmp_path / "r.fq"
    fq.write_text("@r1\n" + seqs["c1"][:100] + "\n+\n" + "I" * 100 + "\n")
    rows = [("P", "parent1", ref), ("P", "parent1", str(fq))]
    if first == "reads":
        rows = rows[::-1]
    rows += [("Q", "parent2", str(fq)), ("kid", "offspring", str(fq))]
    (tmp_path / "s.tsv").write_text("sample\trole\tfile\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in rows))
    with pytest.raises(SystemExit, match=r"P .*assembly.*reads|P .*reads.*assembly"):
        _run(["family", "-r", ref, "-s", str(tmp_path / "s.tsv"), "-o", str(tmp_path / "out")])
