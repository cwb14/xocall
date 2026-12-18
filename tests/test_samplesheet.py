import gzip
import os

import pysam
import pytest

from xocall import samplesheet as ss

VCF = """##fileformat=VCFv4.2
##contig=<ID=c1,length=1000>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tC
c1\t10\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1
"""
FASTQ = "@r1\nACGT\n+\nIIII\n@r2\nTTGA\n+\nIIII\n"
FASTA = ">c1\nACGTACGT\n"


def _files(d):
    """Write one tiny file of each type; returns {label: (path, kind)}."""
    out = {}
    vcf = d / "x.vcf"
    vcf.write_text(VCF)
    out["vcf"] = (str(vcf), "vcf")
    pysam.tabix_compress(str(vcf), str(d / "x.vcf.gz"))
    out["vcf.gz"] = (str(d / "x.vcf.gz"), "vcf")
    with pysam.VariantFile(str(vcf)) as fin, pysam.VariantFile(str(d / "x.bcf"), "wb", header=fin.header) as fo:
        for rec in fin:
            fo.write(rec)
    out["bcf"] = (str(d / "x.bcf"), "vcf")
    hdr = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "c1", "LN": 1000}]}
    with pysam.AlignmentFile(str(d / "x.bam"), "wb", header=hdr):
        pass
    out["bam"] = (str(d / "x.bam"), "bam")
    (d / "x.sam").write_text("@HD\tVN:1.6\n@SQ\tSN:c1\tLN:1000\n")
    out["sam"] = (str(d / "x.sam"), "bam")
    (d / "x.fq").write_text(FASTQ)
    out["fastq"] = (str(d / "x.fq"), "fastq")
    with gzip.open(d / "x.fq.gz", "wt") as fh:
        fh.write(FASTQ)
    out["fastq.gz"] = (str(d / "x.fq.gz"), "fastq")
    (d / "x.fa").write_text(FASTA)
    out["fasta"] = (str(d / "x.fa"), "fasta")
    with gzip.open(d / "x.fa.gz", "wt") as fh:
        fh.write(FASTA)
    out["fasta.gz"] = (str(d / "x.fa.gz"), "fasta")
    return out


def test_sniff_types(tmp_path):
    for label, (path, kind) in _files(tmp_path).items():
        assert ss.sniff(path) == kind, label


def test_sniff_long_first_read(tmp_path):
    rec = "@long\n" + "ACGT" * 25_000 + "\n+\n" + "I" * 100_000 + "\n"
    (tmp_path / "long.fq").write_text(rec + FASTQ)
    with gzip.open(tmp_path / "long.fq.gz", "wt") as fh:
        fh.write(rec + FASTQ)
    assert ss.sniff(str(tmp_path / "long.fq")) == "fastq"
    assert ss.sniff(str(tmp_path / "long.fq.gz")) == "fastq"


def test_sniff_ignores_extension(tmp_path):
    p = tmp_path / "reads.txt"
    p.write_text(FASTQ)
    assert ss.sniff(str(p)) == "fastq"


def test_sniff_unknown_fails(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello\n")
    with pytest.raises(SystemExit, match="notes.txt"):
        ss.sniff(str(p))
    with pytest.raises(SystemExit, match="not found"):
        ss.sniff(str(tmp_path / "missing.fq"))


def _sheet(d, rows):
    p = d / "samples.tsv"
    p.write_text("sample\trole\tfile\tfile2\ttech\n" + "".join("\t".join(r) + "\n" for r in rows))
    return str(p)


def test_bad_role_fails(tmp_path):
    f = _files(tmp_path)
    sheet = _sheet(tmp_path, [("A", "parent3", f["fasta"][0], "", "")])
    with pytest.raises(SystemExit, match="parent3"):
        ss.load(sheet, {})
    sheet = _sheet(tmp_path, [("A", "line", f["fasta"][0], "", "")])
    with pytest.raises(SystemExit, match="line"):
        ss.load(sheet, {}, door="family")


def test_load_sheet(tmp_path):
    _files(tmp_path)
    (tmp_path / "x_R2.fq").write_text(FASTQ)
    sheet = _sheet(tmp_path, [
        ("P1", "parent1", "x.fa", "", ""),            # relative to the sheet's folder
        ("A", "parent2", "x.vcf.gz", "", ""),
        ("kid", "offspring", "x.fq", "x_R2.fq", "rna"),
    ])
    got = ss.load(sheet, {}, door="family")
    assert [(s.name, s.role, s.kind) for s in got] == [
        ("P1", "parent1", "fasta"), ("A", "parent2", "vcf"), ("kid", "offspring", "fastq")]
    assert got[1].column == "A" and got[0].column is None
    assert got[2].tech == "rna" and len(got[2].files) == 2
    assert all(os.path.isabs(p) for s in got for p in s.files)


def test_load_sheet_checks_vcf_column_and_files(tmp_path):
    f = _files(tmp_path)
    with pytest.raises(SystemExit, match="Z"):
        ss.load(_sheet(tmp_path, [("Z", "line", f["vcf"][0], "", "")]), {}, door="genomes")
    with pytest.raises(SystemExit, match="gone.fa"):
        ss.load(_sheet(tmp_path, [("L", "line", "gone.fa", "", "")]), {}, door="genomes")
    with pytest.raises(SystemExit, match="tech"):
        ss.load(_sheet(tmp_path, [("L", "line", f["fastq"][0], "", "illumina")]), {}, door="genomes")


def test_load_shortcuts(tmp_path):
    f = _files(tmp_path)
    got = ss.load(None, {"parent1": [f"A={f['vcf'][0]}"], "parent2": [f"B={f['vcf'][0]}"],
                         "offspring": [f["vcf"][0]]}, door="family")
    assert [(s.name, s.role, s.column) for s in got] == [
        ("A", "parent1", "A"), ("B", "parent2", "B"), ("C", "offspring", "C")]
    got = ss.load(None, {"line": [f["fasta"][0], f"mine={f['fastq.gz'][0]}"]}, door="genomes")
    assert [(s.name, s.kind) for s in got] == [("x", "fasta"), ("mine", "fastq")]


def test_load_door_requirements(tmp_path):
    f = _files(tmp_path)
    with pytest.raises(SystemExit, match="no samples"):
        ss.load(None, {}, door="genomes")
    with pytest.raises(SystemExit, match="pool"):
        ss.load(None, {"parent1": [f["fasta"][0]]}, door="pool")
    with pytest.raises(SystemExit, match="twice"):
        ss.load(None, {"line": [f["fasta"][0], f["fasta.gz"][0]]}, door="genomes")


def test_repeated_names_are_libraries_of_one_individual(tmp_path):
    _files(tmp_path)
    (tmp_path / "y.fq").write_text(FASTQ)
    rows = [("kid", "offspring", "x.fq", "", ""), ("kid", "offspring", "y.fq", "", ""),
            ("P", "parent1", "x.fa", "", "")]
    with pytest.raises(SystemExit, match="given twice"):
        ss.load(_sheet(tmp_path, rows), {}, door="family")              # the other doors keep the error
    got = ss.load(_sheet(tmp_path, rows), {}, door="family", repeats=True)
    assert [(s.name, os.path.basename(s.files[0])) for s in got] == [("kid", "x.fq"), ("kid", "y.fq"), ("P", "x.fa")]
    with pytest.raises(SystemExit, match="two roles"):
        ss.load(_sheet(tmp_path, [("kid", "offspring", "x.fq", "", ""), ("kid", "parent1", "y.fq", "", "")]), {},
                door="family", repeats=True)
    with pytest.raises(SystemExit, match="same VCF column"):
        ss.load(_sheet(tmp_path, [("A", "offspring", "x.vcf.gz", "", ""), ("A", "offspring", "x.vcf.gz", "", "")]),
                {}, door="family", repeats=True)
    two = [("P", "parent1", "x.fa", "", ""), ("P", "parent1", "y.fq", "", ""), ("kid", "offspring", "x.fq", "", "")]
    assert len(ss.load(_sheet(tmp_path, two), {}, door="family", repeats=True)) == 3   # one parent1, two files
