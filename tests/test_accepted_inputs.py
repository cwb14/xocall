"""Every kind of input listed in docs/inputs.md that no other test or the example runs from the command line:
a small simulated data set of that kind goes through `xocall genomes`, `family` or `pool`, and the run must
finish and find the crossovers that were put in."""
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import cli, model
from xocall.genomes import _constants as GK
from xocall.simulate.family import simulate_family
from xocall.simulate.genome import mutate, r2_path, random_genome, simulate_reads, write_fasta
from xocall.simulate.genomes import mosaic_assemblies
from xocall.simulate.pool import simulate_pool

PAD = 2_000                 # a true crossover counts as found inside a called interval padded by 2 kb
THREADS = "4"


def _run(argv):
    """cli.main without the report step (tables and figures are tested elsewhere)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main([str(a) for a in argv])


def _sheet(path, rows, cols=("sample", "role", "file")):
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    return str(path)


def _bam(ref_fa, fastq, out_bam, preset="sr"):
    """Reads aligned to the reference as a user would bring them: minimap2 | samtools sort, indexed."""
    mm = subprocess.Popen(["minimap2", "-a", "-x", preset, "-t", "2", ref_fa, fastq], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL)
    subprocess.run(["samtools", "sort", "-o", out_bam, "-"], stdin=mm.stdout, check=True, stderr=subprocess.DEVNULL)
    assert mm.wait() == 0
    pysam.index(out_bam)
    return out_bam


def _cram(ref_fa, bam, out_cram):
    """The BAM as CRAM, written against a copy of the reference that is then deleted: the CRAM can be read only with
    the reference the run is given (-r), not through the path written in its header."""
    copy = out_cram + ".ref.fa"
    shutil.copyfile(ref_fa, copy)
    subprocess.run(["samtools", "view", "-C", "-T", copy, "-o", out_cram, bam], check=True)
    pysam.index(out_cram)
    for f in (copy, copy + ".fai"):
        if os.path.exists(f):
            os.remove(f)
    return out_cram


@pytest.fixture
def no_reference_lookup(monkeypatch, tmp_path):
    """htslib finds no reference by itself (no download, no cache): a CRAM opens only with the one given."""
    monkeypatch.setenv("REF_PATH", str(tmp_path / "no_ref_path"))
    monkeypatch.setenv("REF_CACHE", str(tmp_path / "no_ref_cache"))


def _bcf(vcf, out):
    subprocess.run(["bcftools", "view", "-Ob", "-o", out, vcf], check=True)
    subprocess.run(["bcftools", "index", out], check=True)
    return out


def _found(xo, sites):
    """Share of (chrom, pos) sites inside a PASS interval padded by PAD."""
    p = xo[xo["filter"] == "PASS"]
    hit = [((p["chrom"] == c) & (p["start"] - PAD <= x) & (x <= p["end"] + PAD)).any() for c, x in sites]
    return sum(hit) / max(len(hit), 1)


def _log(out):
    with open(os.path.join(out, "xocall.log")) as fh:
        return fh.read()


def _read_table(path):
    with open(path) as fh:
        skip = 0
        while fh.readline().startswith("#"):
            skip += 1
    return pd.read_csv(path, sep="\t", skiprows=skip)


# ---------------------------------------------------------------- genomes

G_SIZES = {c: 300_000 for c in ("c1", "c2", "c3", "c4")}
G_BLOCKS = {"L1": {"c1": [(0, 1), (100_000, 0), (200_000, 2)], "c2": [(0, 0), (150_000, 1)],
                   "c3": [(0, 2), (120_000, 1), (230_000, 0)], "c4": [(0, 1), (140_000, 2)]},
            "L2": {"c1": [(0, 1), (160_000, 2)], "c2": [(0, 2), (90_000, 0), (210_000, 1)],
                   "c3": [(0, 2), (180_000, 0)], "c4": [(0, 0), (70_000, 1), (200_000, 2)]},
            "L3": {"c1": [(0, 0), (130_000, 2)], "c2": [(0, 1), (110_000, 2), (240_000, 0)],
                   "c3": [(0, 1), (90_000, 0)], "c4": [(0, 2), (160_000, 0), (250_000, 1)]}}
G_DIV = 0.008


@pytest.fixture(scope="module", autouse=True)
def few_plantings():
    """Planted crossovers are tested elsewhere; a small target keeps these runs short."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GK, "POWER_DETECTABLE", 40, raising=False)
        mp.setattr(GK, "POWER_ROW_MIN", 10, raising=False)
        yield


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    d = tmp_path_factory.mktemp("lines")
    ref = random_genome(G_SIZES, seed=31)
    seqs, truth = mosaic_assemblies(ref, G_BLOCKS, G_DIV, seed=32)
    write_fasta(ref, str(d / "ref.fa"))
    pysam.faidx(str(d / "ref.fa"))
    # an inbred line keeps some heterozygous sites (residual heterozygosity): one per 10 kb on its second copy
    rng = np.random.default_rng(33)
    second = {line: {c: mutate(s, np.sort(rng.choice(len(s), len(s) // 10_000, replace=False)), rng)
                     for c, s in seqs[line].items()} for line in seqs}
    return dict(dir=d, ref=ref, ref_fa=str(d / "ref.fa"), seqs=seqs, second=second, truth=truth)


def _line_reads(lines, line, depth, length, error, seed, path, paired=False):
    """Reads of an inbred line, half from each of its two nearly identical copies; with paired=True the
    second mates go to the _R2 file."""
    parts = []
    for k, hap in enumerate((lines["seqs"][line], lines["second"][line])):
        part = f"{path}.{k}_R1.fq.gz"
        simulate_reads(hap, depth / 2, length, error, seed + k, part, paired=paired)
        parts.append(part)
    outs = [(path, parts)] + ([(r2_path(path), [r2_path(x) for x in parts])] if paired else [])
    for target, srcs in outs:
        with open(target, "wb") as fh:
            for f in srcs:
                with open(f, "rb") as src:
                    shutil.copyfileobj(src, fh)
                os.remove(f)
    return path


def _ref_switches(truth, line):
    """Switches of a line where it turns from the reference's founder (0) to another one or back."""
    t = truth[truth["line"] == line]
    t = t[(t["left"] == 0) != (t["right"] == 0)]
    return list(zip(t["chrom"], t["pos"].astype(int)))


def test_genomes_sheet_with_paired_reads_bam_and_hifi(lines):
    """One sample sheet holding three kinds of reads: a short-read pair (file, file2), a BAM already on the
    reference, and HiFi reads (tech hifi)."""
    d = lines["dir"]
    _line_reads(lines, "L1", 12, 150, 0.002, 41, str(d / "L1_R1.fq.gz"), paired=True)
    bam = _bam(lines["ref_fa"], _line_reads(lines, "L2", 12, 150, 0.002, 43, str(d / "L2.fq.gz")), str(d / "L2.bam"))
    _line_reads(lines, "L3", 8, 8_000, 0.002, 45, str(d / "L3.fq.gz"))
    sheet = _sheet(d / "lines.tsv", [("L1", "line", d / "L1_R1.fq.gz", d / "L1_R2.fq.gz", "short"),
                                     ("L2", "line", bam, ".", "."),
                                     ("L3", "line", d / "L3.fq.gz", ".", "hifi")],
                   cols=("sample", "role", "file", "file2", "tech"))
    out = str(d / "out_sheet")
    assert _run(["genomes", "-r", lines["ref_fa"], "-s", sheet, "-o", out, "-t", THREADS]) == 0
    xo = model.read_crossovers(out)
    pt = _read_table(os.path.join(out, "details", "pairs.tsv")).set_index("pair")
    for line in ("L1", "L2", "L3"):
        assert pt.loc[f"{line}|ref", "called"]
        assert pt.loc[f"{line}|{line}", "type"] == "within sample"
        assert _found(xo, _ref_switches(lines["truth"], line)) >= 0.8, line
    log = _log(out)
    assert "-x map-hifi" in log and "-x sr" in log


def test_genomes_nanopore_reads_found_by_length(lines):
    """Long reads given with --reads and no tech are told from short reads by their length."""
    d = lines["dir"]
    _line_reads(lines, "L1", 8, 10_000, 0.005, 47, str(d / "L1.ont.fq.gz"))
    out = str(d / "out_ont")
    assert _run(["genomes", "-r", lines["ref_fa"], "--reads", f"L1={d / 'L1.ont.fq.gz'}", "-o", out,
                 "-t", THREADS]) == 0
    assert "-x map-ont" in _log(out)
    assert _found(model.read_crossovers(out), _ref_switches(lines["truth"], "L1")) >= 0.8


def test_genomes_rna_reads(lines):
    """RNA-seq reads (tech rna) are aligned with splicing; only expressed bases become callable. Here every
    base is 'expressed', so the crossovers of the line are still found."""
    d = lines["dir"]
    _line_reads(lines, "L2", 12, 150, 0.002, 49, str(d / "L2.rna.fq.gz"))
    sheet = _sheet(d / "rna.tsv", [("L2", "line", d / "L2.rna.fq.gz", "rna")], cols=("sample", "role", "file", "tech"))
    out = str(d / "out_rna")
    assert _run(["genomes", "-r", lines["ref_fa"], "-s", sheet, "-o", out, "-t", THREADS]) == 0
    assert "-x splice:sr" in _log(out)
    assert _found(model.read_crossovers(out), _ref_switches(lines["truth"], "L2")) >= 0.8


def test_genomes_diploid_reads_within_sample(lines):
    """Paired reads of one outbred diploid (haplotypes L1 and L2), given as --reads NAME=R1,R2: its two
    haplotypes are compared with each other (the 'within sample' pair), where identical stretches are runs
    without heterozygous sites."""
    d, seqs = lines["dir"], lines["seqs"]
    for k, line in enumerate(("L1", "L2")):
        simulate_reads(seqs[line], depth=10, length=150, error=0.002, seed=46 + k, path=str(d / f"h{k}_R1.fq.gz"),
                       paired=True)
    for mate in ("R1", "R2"):
        with open(d / f"D1_{mate}.fq.gz", "wb") as fh:
            for k in range(2):
                with open(d / f"h{k}_{mate}.fq.gz", "rb") as src:
                    shutil.copyfileobj(src, fh)
    out = str(d / "out_diploid")
    assert _run(["genomes", "-r", lines["ref_fa"], "--reads", f"D1={d / 'D1_R1.fq.gz'},{d / 'D1_R2.fq.gz'}",
                 "-o", out, "-t", THREADS]) == 0
    pt = _read_table(os.path.join(out, "details", "pairs.tsv")).set_index("pair")
    assert pt.loc["D1|D1", "type"] == "within sample" and pt.loc["D1|D1", "called"]
    # switches of the L1-L2 pair: where the two haplotypes turn from the same founder to different ones
    sites = []
    for c in G_SIZES:
        cuts = sorted({s for line in ("L1", "L2") for s, _ in G_BLOCKS[line][c]} - {0})
        for x in cuts:
            f = [[g for s, g in G_BLOCKS[line][c] if s <= p][-1] for line in ("L1", "L2") for p in (x - 1, x)]
            if (f[0] == f[2]) != (f[1] == f[3]):
                sites.append((c, x))
    xo = model.read_crossovers(out)
    assert _found(xo[xo["unit"] == "D1|D1"], sites) >= 0.8


def test_genomes_reads_of_a_fully_inbred_line(lines):
    """Reads of a line from one copy only, whose few heterozygous sites are read errors: the line against
    the reference is called and its within-sample pair left out as an inbred line."""
    d = lines["dir"]
    simulate_reads(lines["seqs"]["L2"], depth=12, length=150, error=0.002, seed=42, path=str(d / "L2.one.fq.gz"))
    out = str(d / "out_one_copy")
    assert _run(["genomes", "-r", lines["ref_fa"], "--reads", f"L2={d / 'L2.one.fq.gz'}", "-o", out,
                 "-t", THREADS]) == 0
    pt = _read_table(os.path.join(out, "details", "pairs.tsv")).set_index("pair")
    assert pt.loc["L2|ref", "called"] and not pt.loc["L2|L2", "called"]
    assert "as in an inbred line" in pt.loc["L2|L2", "reason"]
    assert _found(model.read_crossovers(out), _ref_switches(lines["truth"], "L2")) >= 0.8


def _diploid_vcf(path, ref, columns, phased=True, swap_at=None):
    """Variants-only VCF (GT only) of columns given as {name: (haplotype 1, haplotype 2)}, each {chrom: seq}.
    With phased, GT is written a|b, else a/b. swap_at = (chrom, pos): a switch error in the phase of every
    column, its two haplotypes exchanged from pos on."""
    names = list(columns)
    txt = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(x)}>" for c, x in ref.items()]
    txt += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names)]
    sep = "|" if phased else "/"
    for c, x in ref.items():
        r = np.frombuffer(x.encode(), "S1")
        haps = [[np.frombuffer(columns[n][k][c].encode(), "S1") for k in (0, 1)] for n in names]
        diff = np.flatnonzero(np.any([q != r for h in haps for q in h], axis=0))
        for p in diff:
            alts, gts = [], []
            for h in haps:
                ks = []
                for q in h:
                    if q[p] == r[p]:
                        ks.append(0)
                        continue
                    if q[p].decode() not in alts:
                        alts.append(q[p].decode())
                    ks.append(alts.index(q[p].decode()) + 1)
                if swap_at is not None and c == swap_at[0] and p >= swap_at[1]:
                    ks = ks[::-1]
                gts.append(f"{ks[0]}{sep}{ks[1]}")
            txt.append(f"{c}\t{p + 1}\t.\t{r[p].decode()}\t{','.join(alts)}\t50\tPASS\t.\tGT\t" + "\t".join(gts))
    with open(path, "w") as fh:
        fh.write("\n".join(txt) + "\n")
    return pysam.tabix_index(path, preset="vcf", force=True)


def test_genomes_phased_diploid_vcf_column(lines):
    """A VCF column of a diploid with phase (GT 0|1; haplotypes L1 and L3) beside a line (L2, homozygous):
    the column becomes two haplotypes, D1.1 and D1.2, compared with each other, the line and the reference,
    and each finds the crossovers of its own haplotype. A switch error in the phase (the two haplotypes
    exchanged from c1:50,000 on, where L1 comes from founder 1 like L2 and L3 from founder 0 like the
    reference) mirrors D1.1 and D1.2 against the same genomes there: those events are flagged phase_switch,
    and the run says so."""
    d, seqs = lines["dir"], lines["seqs"]
    cols = {"D1": (seqs["L1"], seqs["L3"]), "L2": (seqs["L2"], seqs["L2"])}
    vcf = _diploid_vcf(str(d / "phased.vcf"), lines["ref"], cols, swap_at=("c1", 50_000))
    out = str(d / "out_phased")
    assert _run(["genomes", "-r", lines["ref_fa"], "--vcf", vcf, "-o", out, "-t", THREADS]) == 0
    pt = _read_table(os.path.join(out, "details", "pairs.tsv")).set_index("pair")
    assert {"D1.1|ref", "D1.2|ref", "D1.1|D1.2", "L2|ref"} <= set(pt.index) and "D1|ref" not in pt.index
    assert pt.loc["D1.1|ref", "called"] and pt.loc["D1.2|ref", "called"]
    # its two haplotypes are compared too (on this reference in 300-kb pieces the caller cannot tell that pair)
    assert pt.loc["D1.1|D1.2", "status"] in ("called", "cannot tell")
    xo = model.read_crossovers(out)
    away = lambda sites: [(c, x) for c, x in sites if c != "c1"]      # noqa: E731  (c1 holds the phase error)
    for hap, line in (("D1.1", "L1"), ("D1.2", "L3")):
        sites = away(_ref_switches(lines["truth"], line))
        shown = xo["pairs"].astype(str).str.split(",").map(lambda ps, h=hap: f"{h}|ref" in ps)
        assert len(sites) >= 2 and _found(xo[shown], sites) >= 0.8
    flagged = xo[xo["filter"] == "phase_switch"]
    assert len(flagged) and (flagged["chrom"] == "c1").all()
    assert ((flagged["start"] - PAD <= 50_000) & (50_000 <= flagged["end"] + PAD)).all()
    notes = model.read_meta(out).notes
    assert any("D1 is heterozygous" in n and "two haplotypes, D1.1 and D1.2" in n for n in notes)
    assert any("switch errors in the phasing of D1" in n for n in notes) and "phase_switch" in _log(out)


def test_genomes_unphased_diploid_vcf_column(lines, tmp_path):
    """The same diploid without phase (GT 0/1): its heterozygous sites are left out and the log and the notes
    say so; given alone, nothing can be compared and the run stops with what to give instead."""
    d, seqs = lines["dir"], lines["seqs"]
    cols = {"D1": (seqs["L1"], seqs["L3"]), "L2": (seqs["L2"], seqs["L2"])}
    vcf = _diploid_vcf(str(d / "unphased.vcf"), lines["ref"], cols, phased=False)
    out = str(d / "out_unphased")
    assert _run(["genomes", "-r", lines["ref_fa"], "--vcf", vcf, "-o", out, "-t", THREADS]) == 0
    said = [n for n in model.read_meta(out).notes if n.startswith("D1 is heterozygous at")]
    assert len(said) == 1 and "and not phased: those sites are left out; give phased genotypes" in said[0]
    assert said[0] in _log(out)
    with pytest.raises(SystemExit, match="every line given is a heterozygous VCF column without phase"):
        _run(["genomes", "-r", lines["ref_fa"], "--vcf", f"D1={vcf}", "-o", str(tmp_path / "o"), "-t", THREADS])


def test_genomes_gvcf(lines):
    """One gVCF per line (reference blocks with END, as GATK writes them): the callable bases are measured."""
    d, ref = lines["dir"], lines["ref"]
    args = []
    for line in ("L1", "L3"):
        head = (["##fileformat=VCFv4.2", '##ALT=<ID=NON_REF,Description="Any other allele">',
                 '##INFO=<ID=END,Number=1,Type=Integer,Description="End of the block">',
                 '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                 '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">',
                 '##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description="Minimum depth in the block">']
                + [f"##contig=<ID={c},length={len(s)}>" for c, s in ref.items()]
                + [f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{line}"])
        rows = []
        for c, s in ref.items():
            r = np.frombuffer(s.encode(), "S1")
            q = np.frombuffer(lines["seqs"][line][c].encode(), "S1")
            prev = 0
            for p in np.flatnonzero(q != r):
                if p > prev:
                    rows.append(f"{c}\t{prev + 1}\t.\t{s[prev]}\t<NON_REF>\t.\t.\tEND={p}\tGT:DP:MIN_DP\t0/0:20:15")
                rows.append(f"{c}\t{p + 1}\t.\t{s[p]}\t{q[p].decode()},<NON_REF>\t50\t.\t.\tGT:DP:MIN_DP\t1/1:20:20")
                prev = p + 1
            rows.append(f"{c}\t{prev + 1}\t.\t{s[prev]}\t<NON_REF>\t.\t.\tEND={len(s)}\tGT:DP:MIN_DP\t0/0:20:15")
        path = str(d / f"{line}.g.vcf")
        with open(path, "w") as fh:
            fh.write("\n".join(head + rows) + "\n")
        args += ["--vcf", f"{line}={pysam.tabix_index(path, preset='vcf', force=True)}"]
    out = str(d / "out_gvcf")
    assert _run(["genomes", "-r", lines["ref_fa"], *args, "-o", out, "-t", THREADS]) == 0
    assert model.read_meta(out).extra["callable"] == "measured"
    xo = model.read_crossovers(out)
    for line in ("L1", "L3"):
        assert _found(xo, _ref_switches(lines["truth"], line)) >= 0.8, line


def test_genomes_cram(lines, no_reference_lookup):
    """Short reads of a line as CRAM, decoded with the reference given to the run."""
    d = lines["dir"]
    bam = _bam(lines["ref_fa"], _line_reads(lines, "L2", 12, 150, 0.002, 51, str(d / "L2.cr.fq.gz")), str(d / "L2.cr.bam"))
    cram = _cram(lines["ref_fa"], bam, str(d / "L2.cram"))
    out = str(d / "out_cram")
    assert _run(["genomes", "-r", lines["ref_fa"], "--reads", f"L2={cram}", "-o", out, "-t", THREADS]) == 0
    assert _found(model.read_crossovers(out), _ref_switches(lines["truth"], "L2")) >= 0.8


def test_genomes_rna_long_reads(lines):
    """Long RNA reads (tech rna-long) are aligned with splicing (minimap2 -x splice)."""
    d = lines["dir"]
    _line_reads(lines, "L3", 8, 3_000, 0.002, 53, str(d / "L3.rnalong.fq.gz"))
    sheet = _sheet(d / "rnalong.tsv", [("L3", "line", d / "L3.rnalong.fq.gz", "rna-long")],
                   cols=("sample", "role", "file", "tech"))
    out = str(d / "out_rnalong")
    assert _run(["genomes", "-r", lines["ref_fa"], "-s", sheet, "-o", out, "-t", THREADS]) == 0
    assert re.search(r"-x splice(?![:\w])", _log(out))
    assert _found(model.read_crossovers(out), _ref_switches(lines["truth"], "L3")) >= 0.8


@pytest.fixture(scope="module")
def lines_vcf(lines):
    """The three lines as homozygous columns of one variants-only VCF."""
    seqs = lines["seqs"]
    return _diploid_vcf(str(lines["dir"] / "lines.vcf"), lines["ref"], {x: (seqs[x], seqs[x]) for x in ("L1", "L2", "L3")},
                        phased=False)


def _nocall(out):
    return pd.read_csv(os.path.join(out, "details", "nocall.bed"), sep="\t", header=None, names=["chrom", "start", "end", "why"])


def test_genomes_mask_on_the_command_line(lines, lines_vcf):
    """--mask BED: the masked stretch (0-based, half-open) is never callable; the crossovers elsewhere are found."""
    d = lines["dir"]
    mask = d / "mask.bed"
    mask.write_text("c2\t20000\t60000\n")
    out = str(d / "out_mask")
    assert _run(["genomes", "-r", lines["ref_fa"], "--vcf", lines_vcf, "--mask", mask, "-o", out, "-t", THREADS]) == 0
    nc = _nocall(out)
    assert ((nc["chrom"] == "c2") & (nc["start"] <= 20_000) & (nc["end"] >= 60_000)).any()
    xo = model.read_crossovers(out)
    for line in ("L1", "L2", "L3"):
        assert _found(xo, _ref_switches(lines["truth"], line)) >= 0.8, line


def test_genomes_bcf(lines, lines_vcf):
    """The lines' variant calls as BCF."""
    d = lines["dir"]
    bcf = _bcf(lines_vcf, str(d / "lines.bcf"))
    out = str(d / "out_bcf")
    assert _run(["genomes", "-r", lines["ref_fa"], "--vcf", bcf, "-o", out, "-t", THREADS]) == 0
    xo = model.read_crossovers(out)
    for line in ("L1", "L2", "L3"):
        assert _found(xo, _ref_switches(lines["truth"], line)) >= 0.8, line


def test_genomes_all_sites_vcf(lines):
    """An all-sites VCF (every base listed, ALT '.' where nothing varies): callable bases are measured, and a stretch
    the file does not list is not callable."""
    d, ref, seqs = lines["dir"], lines["ref"], lines["seqs"]
    gap = ("c2", 30_000, 70_000)                  # 0-based, half-open: positions 30,001-70,000 are not listed
    names = ("L1", "L3")
    txt = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(x)}>" for c, x in ref.items()]
    txt += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names)]
    for c, x in ref.items():
        r = np.frombuffer(x.encode(), "S1")
        q = [np.frombuffer(seqs[n][c].encode(), "S1") for n in names]
        varies = np.any([h != r for h in q], axis=0)
        for p in range(len(r)):
            if c == gap[0] and gap[1] <= p < gap[2]:
                continue
            if not varies[p]:
                txt.append(f"{c}\t{p + 1}\t.\t{x[p]}\t.\t50\tPASS\t.\tGT\t0/0\t0/0")
                continue
            alts = list(dict.fromkeys(h[p].decode() for h in q if h[p] != r[p]))
            gts = ["0/0" if h[p] == r[p] else "{0}/{0}".format(alts.index(h[p].decode()) + 1) for h in q]
            txt.append(f"{c}\t{p + 1}\t.\t{x[p]}\t{','.join(alts)}\t50\tPASS\t.\tGT\t" + "\t".join(gts))
    path = str(d / "allsites.vcf")
    with open(path, "w") as fh:
        fh.write("\n".join(txt) + "\n")
    vcf = pysam.tabix_index(path, preset="vcf", force=True)
    out = str(d / "out_allsites")
    assert _run(["genomes", "-r", lines["ref_fa"], "--vcf", vcf, "-o", out, "-t", THREADS]) == 0
    assert model.read_meta(out).extra["callable"] == "measured"
    nc = _nocall(out)
    assert ((nc["chrom"] == gap[0]) & (nc["start"] <= gap[1]) & (nc["end"] >= gap[2])).any()
    xo = model.read_crossovers(out)
    for line in names:
        assert _found(xo, _ref_switches(lines["truth"], line)) >= 0.8, line


# ---------------------------------------------------------------- family

F_SIZES = {"c1": 1_500_000, "c2": 1_000_000}


def _ref(d, sizes, seed):
    seqs = random_genome(sizes, seed=seed)
    path = str(d / "ref.fa")
    write_fasta(seqs, path)
    pysam.faidx(path)
    return path, seqs


def _drop_samples(vcf, drop, out):
    subprocess.run(["bcftools", "view", "-s", "^" + ",".join(drop), "-Oz", "-o", out, vcf], check=True)
    pysam.tabix_index(out, preset="vcf", force=True)
    return out


def _family_recall(out, truth, sizes, margin=50_000):
    xo = model.read_crossovers(out)
    t = truth[(truth["pos"] > margin) & (truth["pos"] < truth["chrom"].map(sizes) - margin)]
    p = xo[xo["filter"] == "PASS"]
    hit = [((p["chrom"] == r.chrom) & (p["unit"] == r.unit) & (p["start"] - PAD <= r.pos)
            & (r.pos <= p["end"] + PAD)).any() for r in t.itertuples(index=False)]
    return sum(hit) / max(len(hit), 1)


def test_family_one_parent_given(tmp_path):
    """A backcross VCF holding the recurrent parent only: '--parents P1,.'."""
    ref, _ = _ref(tmp_path, F_SIZES, 51)
    vcf, truth = simulate_family("bc", 24, F_SIZES, 1e-3, 8.0, 0.005, seed=52, out=str(tmp_path / "bc.vcf.gz"))
    one = _drop_samples(vcf, ["P2"], str(tmp_path / "bc_p1.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", one, "--parents", "P1,.", "--cross", "bc", "-o", out,
                 "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85


def _without_contig_lines(vcf, out):
    """The VCF as plain text without its ##contig header lines (as some callers and hand-made files write it)."""
    text = subprocess.run(["bcftools", "view", vcf], check=True, capture_output=True, text=True).stdout
    with open(out, "w") as fh:
        fh.writelines(x for x in text.splitlines(keepends=True) if not x.startswith("##contig"))
    return out


def test_family_vcf_without_contig_lines(tmp_path):
    """A VCF without ##contig lines runs when its records use the reference's names; with other names the run
    stops and lists the names of both sides."""
    ref, _ = _ref(tmp_path, F_SIZES, 63)
    vcf, truth = simulate_family("f2", 24, F_SIZES, 1e-3, 8.0, 0.005, seed=64, out=str(tmp_path / "f2.vcf.gz"))
    plain = _without_contig_lines(vcf, str(tmp_path / "f2_nocontig.vcf"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", plain, "--parents", "P1,P2", "--cross", "f2", "-o", out,
                 "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85
    other = str(tmp_path / "renamed.vcf")
    with open(plain) as src, open(other, "w") as fh:
        fh.writelines(x if x.startswith("#") else "chrom_" + x for x in src)
    with pytest.raises(SystemExit) as e:
        _run(["family", "-r", ref, "--vcf", other, "--parents", "P1,P2", "-o", str(tmp_path / "o2"), "-t", THREADS])
    assert "reference: c1, c2" in str(e.value) and "chrom_c1, chrom_c2" in str(e.value)


def test_family_vcf_split_by_chromosome_with_parents(tmp_path):
    """One VCF per chromosome (--vcf repeated) with --parents: each parent is one sample, named in every file."""
    ref, _ = _ref(tmp_path, F_SIZES, 65)
    vcf, truth = simulate_family("f2", 24, F_SIZES, 1e-3, 8.0, 0.005, seed=66, out=str(tmp_path / "f2.vcf.gz"))
    parts = []
    for c in F_SIZES:
        part = str(tmp_path / f"f2.{c}.vcf.gz")
        subprocess.run(["bcftools", "view", "-r", c, "-Oz", "-o", part, vcf], check=True)
        pysam.tabix_index(part, preset="vcf", force=True)
        parts += ["--vcf", part]
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, *parts, "--parents", "P1,P2", "--cross", "f2", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85
    assert set(model.read_crossovers(out)["unit"]).isdisjoint({"P1", "P2"})


def test_family_relatives_instead_of_parents(tmp_path):
    """An outcross (f1) whose parents were not sequenced; a relative of each parent names the two maps."""
    ref, _ = _ref(tmp_path, F_SIZES, 53)
    vcf, truth = simulate_family("f1", 24, F_SIZES, 1e-3, 15.0, 0.005, seed=54, parents_in_vcf=False,
                                 relatives={"relative1": 0.3, "relative2": 0.3}, out=str(tmp_path / "f1.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--relative1", "R1", "--relative2", "R2", "--cross", "f1",
                 "-o", out, "-t", THREADS]) == 0
    xo = model.read_crossovers(out)
    assert set(xo["track"]) <= {"parent1", "parent2"}
    assert _family_recall(out, truth, F_SIZES) >= 0.85
    p = xo[xo["filter"] == "PASS"]
    for track in ("parent1", "parent2"):         # each map is the right parent's
        t = truth[truth["track"] == track]
        assert _found(p[p["track"] == track], list(zip(t["chrom"], t["pos"]))) >= 0.8


def _relative_apart(tmp_path, alt):
    """The family of test_family_relatives_instead_of_parents as two files: the sibs, and the relative of parent 1
    alone, whose ALT column is written by alt(ALT)."""
    ref, _ = _ref(tmp_path, F_SIZES, 53)
    both, truth = simulate_family("f1", 24, F_SIZES, 1e-3, 15.0, 0.005, seed=54, parents_in_vcf=False,
                                  relatives={"relative1": 0.3}, out=str(tmp_path / "f1.vcf.gz"))
    sibs, rel = str(tmp_path / "sibs.vcf.gz"), str(tmp_path / "rel.vcf")
    subprocess.run(["bcftools", "view", "-s", "^R1", "-Oz", "-o", sibs, both], check=True)
    text = subprocess.run(["bcftools", "view", "-s", "R1", both], check=True, capture_output=True, text=True).stdout
    with open(rel, "w") as fh:
        for line in text.splitlines():
            if not line.startswith("#"):
                f = line.split("\t")
                f[4] = alt(f[4])
                keys, values = f[8].split(":"), f[9].split(":")
                if "," in f[4]:
                    values[keys.index("AD")] += ",0"
                f[9] = ":".join(values)
                line = "\t".join(f)
            fh.write(line + "\n")
    with pysam.VariantFile(sibs) as vf:
        names = list(vf.header.samples)
    sheet = _sheet(tmp_path / "s.tsv", [(n, "offspring", sibs) for n in names] + [("R1", "relative1", rel)])
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "-s", sheet, "--cross", "f1", "-o", out, "-t", THREADS]) == 0
    return out, truth


def test_family_relative_in_an_uncalled_mpileup_file(tmp_path):
    """The relative's own file straight from bcftools mpileup: every site lists the placeholder allele <*>."""
    out, truth = _relative_apart(tmp_path, lambda a: a + ",<*>")
    xo = model.read_crossovers(out)
    assert set(xo["track"]) <= {"parent1", "parent2"}
    p = xo[xo["filter"] == "PASS"]
    for track in ("parent1", "parent2"):
        t = truth[truth["track"] == track]
        assert _found(p[p["track"] == track], list(zip(t["chrom"], t["pos"]))) >= 0.8


def test_family_file_without_a_usable_site_is_reported(tmp_path):
    out, _ = _relative_apart(tmp_path, lambda a: a + "," + next(b for b in "ACGT" if b != a))
    notes = model.read_meta(out).notes
    assert any("rel.vcf" in n and "no usable site" in n and "R1" in n for n in notes)
    assert any("parent identity unresolved" in n and "do not tell" in n for n in notes)


def test_family_gametes_genotyped_in_a_vcf(tmp_path):
    """Haploid gametes (sperm, pollen nuclei, microspores) genotyped one by one: haploid VCF columns."""
    ref, _ = _ref(tmp_path, F_SIZES, 55)
    vcf, truth = simulate_family("gametes", 30, F_SIZES, 1e-3, 4.0, 0.005, seed=56, out=str(tmp_path / "g.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "-t", THREADS]) == 0
    assert model.read_meta(out).cross == "gametes"
    assert _family_recall(out, truth, F_SIZES) >= 0.85


def test_family_genotypes_only(tmp_path):
    """A VCF with genotypes only (GT, no read counts), as from a SNP array or an imputed panel."""
    ref, _ = _ref(tmp_path, F_SIZES, 57)
    vcf, truth = simulate_family("f2", 24, F_SIZES, 1e-3, None, 0.005, seed=58, out=str(tmp_path / "gt.vcf.gz"))
    with pysam.VariantFile(vcf) as vf:
        assert list(vf.header.formats) == ["GT"]
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "--cross", "f2", "-o", out,
                 "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85


def test_family_rna_allele_counts(tmp_path):
    """Allele counts from RNA-seq of the offspring (genes at uneven depth): the run says it treats them as
    expression data and still finds the crossovers."""
    ref, _ = _ref(tmp_path, F_SIZES, 59)
    vcf, truth = simulate_family("bc", 24, F_SIZES, 1e-3, 20.0, 0.005, seed=60, out=str(tmp_path / "rna.vcf.gz"),
                                 expression={"gene_bp": 3_000, "level_sd": 1.0, "skew": 0.05})
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "--cross", "bc", "-o", out,
                 "-t", THREADS]) == 0
    assert "technology: rna" in _log(out)
    assert _family_recall(out, truth, F_SIZES) >= 0.8


def test_family_bcf(tmp_path):
    """The family's VCF as BCF."""
    ref, _ = _ref(tmp_path, F_SIZES, 67)
    vcf, truth = simulate_family("f2", 24, F_SIZES, 1e-3, 8.0, 0.005, seed=68, out=str(tmp_path / "f2.vcf.gz"))
    bcf = _bcf(vcf, str(tmp_path / "f2.bcf"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", bcf, "--parents", "P1,P2", "--cross", "f2", "-o", out,
                 "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85


def test_family_inbred_cross_without_parents(tmp_path):
    """An F2 whose parents were not sequenced: the offspring alone give the map."""
    ref, _ = _ref(tmp_path, F_SIZES, 69)
    vcf, truth = simulate_family("f2", 24, F_SIZES, 1e-3, 8.0, 0.005, seed=70, parents_in_vcf=False,
                                 out=str(tmp_path / "f2.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--cross", "f2", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, truth, F_SIZES) >= 0.85


R_SIZES = {"c1": 250_000, "c2": 250_000}


@pytest.fixture(scope="module")
def backcross(tmp_path_factory):
    """Six backcross plants (reference parent x F1) with one crossover per chromosome, and the parents'
    genomes as FASTA."""
    d = tmp_path_factory.mktemp("bc_reads")
    ref_fa, ref = _ref(d, R_SIZES, 61)
    rng = np.random.default_rng(62)
    p2 = {c: mutate(s, np.sort(rng.choice(len(s), len(s) // 100, replace=False)), rng) for c, s in ref.items()}
    write_fasta(ref, str(d / "P1.fa"))
    write_fasta(p2, str(d / "P2.fa"))
    plants, truth = {}, []
    for i in range(6):
        rec = {}
        for c, s in ref.items():
            x = int(rng.integers(40_000, 210_000))
            left, right = (ref[c], p2[c]) if rng.random() < 0.5 else (p2[c], ref[c])
            rec[c] = left[:x] + right[x:]
            truth.append(dict(chrom=c, pos=x, unit=f"o{i + 1}"))
        plants[f"o{i + 1}"] = rec
    return dict(dir=d, ref_fa=ref_fa, ref=ref, p2=p2, plants=plants, truth=pd.DataFrame(truth))


def _diploid_reads(a, b, depth, length, error, seed, path):
    """Reads of a diploid: half the depth from each haplotype, in one gzipped FASTQ."""
    with open(path, "wb") as fh:
        for k, hap in enumerate((a, b)):
            part = f"{path}.{k}.fq.gz"
            simulate_reads(hap, depth / 2, length, error, seed + k, part)
            with open(part, "rb") as src:
                shutil.copyfileobj(src, fh)
            os.remove(part)
    return path


def test_family_bam_and_long_reads_with_parent_assemblies(backcross):
    """Parents given as genome assemblies; offspring as BAM files on the reference (short reads) and as
    nanopore reads (tech ont)."""
    d, ref = backcross["dir"], backcross["ref"]
    rows = [("P1", "parent1", d / "P1.fa", "."), ("P2", "parent2", d / "P2.fa", ".")]
    for i, (name, hap) in enumerate(backcross["plants"].items()):
        if i < 3:
            fq = _diploid_reads(ref, hap, 12, 150, 0.002, 70 + 2 * i, str(d / f"{name}.fq.gz"))
            rows.append((name, "offspring", _bam(backcross["ref_fa"], fq, str(d / f"{name}.bam")), "."))
        else:
            fq = _diploid_reads(ref, hap, 10, 8_000, 0.005, 70 + 2 * i, str(d / f"{name}.ont.fq.gz"))
            rows.append((name, "offspring", fq, "ont"))
    sheet = _sheet(d / "bc.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_bam")
    assert _run(["family", "-r", backcross["ref_fa"], "-s", sheet, "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


def test_family_rna_reads(backcross):
    """RNA-seq reads of the offspring (tech rna), with the parents as assemblies."""
    d, ref = backcross["dir"], backcross["ref"]
    rows = [("P1", "parent1", d / "P1.fa", "."), ("P2", "parent2", d / "P2.fa", ".")]
    for i, (name, hap) in enumerate(backcross["plants"].items()):
        rows.append((name, "offspring", _diploid_reads(ref, hap, 12, 150, 0.002, 90 + 2 * i,
                                                       str(d / f"{name}.rna.fq.gz")), "rna"))
    sheet = _sheet(d / "rna.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_rna")
    assert _run(["family", "-r", backcross["ref_fa"], "-s", sheet, "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert "splice:sr" in _log(out)
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


def _bc_diff_sites(backcross):
    """(chrom, 0-based pos, ref base, parent-2 base) where parent 2 differs from the reference (parent 1)."""
    for c, s in backcross["ref"].items():
        r = np.frombuffer(s.encode(), "S1")
        q = np.frombuffer(backcross["p2"][c].encode(), "S1")
        for p in np.flatnonzero(q != r):
            yield c, int(p), r[p].decode(), q[p].decode()


def _bc_vcf(backcross, path, columns, seed):
    """A variants-only VCF (GT:AD) at the sites where the parents differ. columns: {name: (haplotype 1,
    haplotype 2)}, each {chrom: seq}; 10 reads a site, drawn from the two haplotypes."""
    rng = np.random.default_rng(seed)
    head = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(x)}>" for c, x in backcross["ref"].items()]
    head += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
             "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(columns)]
    rows = []
    for c, p, r, a in _bc_diff_sites(backcross):
        f = []
        for h1, h2 in columns.values():
            alt = int(rng.binomial(10, ((h1[c][p] == a) + (h2[c][p] == a)) / 2))
            f.append(f"{'0/0' if not alt else '1/1' if alt == 10 else '0/1'}:{10 - alt},{alt}")
        rows.append(f"{c}\t{p + 1}\t.\t{r}\t{a}\t50\tPASS\t.\tGT:AD\t" + "\t".join(f))
    with open(path, "w") as fh:
        fh.write("\n".join(head + rows) + "\n")
    return pysam.tabix_index(path, preset="vcf", force=True)


def test_family_offspring_reads_with_parents_as_vcf_columns(backcross):
    """Offspring as reads (FASTQ); the parents as two columns of a VCF."""
    d, ref = backcross["dir"], backcross["ref"]
    pv = _bc_vcf(backcross, str(d / "parents.vcf"), {"P1": (ref, ref), "P2": (backcross["p2"], backcross["p2"])}, 101)
    rows = [("P1", "parent1", pv, "."), ("P2", "parent2", pv, ".")]
    for i, (name, hap) in enumerate(backcross["plants"].items()):
        rows.append((name, "offspring", _diploid_reads(ref, hap, 12, 150, 0.002, 110 + 2 * i,
                                                       str(d / f"{name}.pv.fq.gz")), "."))
    sheet = _sheet(d / "pv.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_pv")
    assert _run(["family", "-r", backcross["ref_fa"], "-s", sheet, "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


@pytest.fixture(scope="module")
def bc_vcf(backcross):
    """The backcross offspring as columns of a VCF, without the parents."""
    ref = backcross["ref"]
    return _bc_vcf(backcross, str(backcross["dir"] / "offspring.vcf"),
                   {n: (ref, hap) for n, hap in backcross["plants"].items()}, 102)


def test_family_offspring_vcf_with_the_reference_and_an_assembly_as_parents(backcross, bc_vcf):
    """--parents takes files: the reference FASTA itself as parent 1 and an assembly as parent 2."""
    d = backcross["dir"]
    out = str(d / "out_refasm")
    assert _run(["family", "-r", backcross["ref_fa"], "--vcf", bc_vcf, "--parents",
                 f"{backcross['ref_fa']},{d / 'P2.fa'}", "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


def test_family_offspring_vcf_with_a_parent_as_reads(backcross, bc_vcf):
    """A parent given as reads (FASTQ) beside an offspring VCF; the other as an assembly."""
    d = backcross["dir"]
    simulate_reads(backcross["p2"], depth=15, length=150, error=0.002, seed=103, path=str(d / "P2.reads.fq.gz"))
    out = str(d / "out_preads")
    assert _run(["family", "-r", backcross["ref_fa"], "--vcf", bc_vcf, "--parents",
                 f"{d / 'P1.fa'},{d / 'P2.reads.fq.gz'}", "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


def test_family_gametes_flag(backcross):
    """--gametes BAM: single-cell reads of gametes of the F1, one barcode (CB tag) per cell; parents as VCF columns."""
    d, ref, p2 = backcross["dir"], backcross["ref"], backcross["p2"]
    pv = _bc_vcf(backcross, str(d / "parents_g.vcf"), {"P1": (ref, ref), "P2": (p2, p2)}, 104)
    rng = np.random.default_rng(105)
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": c, "LN": len(s)} for c, s in ref.items()]}
    truth, reads, rl = [], [], 100
    for cell in (f"CELL{i:02d}" for i in range(30)):
        for k, (c, s) in enumerate(ref.items()):
            x = int(rng.integers(30_000, len(s) - 30_000))
            hap = (s[:x] + p2[c][x:]) if rng.random() < 0.5 else (p2[c][:x] + s[x:])
            truth.append(dict(chrom=c, pos=x, unit=cell))
            reads += [(k, int(st), hap[st:st + rl], cell) for st in rng.integers(0, len(s) - rl, len(s) // rl)]
    reads.sort(key=lambda r: (r[0], r[1]))
    bam = str(d / "cells.bam")
    with pysam.AlignmentFile(bam, "wb", header=header) as fh:
        for j, (k, st, seq, cell) in enumerate(reads):
            a = pysam.AlignedSegment(fh.header)
            a.query_name, a.reference_id, a.reference_start, a.mapping_quality = f"r{j}", k, st, 60
            a.cigarstring, a.query_sequence = f"{rl}M", seq
            a.query_qualities = pysam.qualitystring_to_array("I" * rl)
            a.set_tag("CB", cell)
            fh.write(a)
    pysam.index(bam)
    out = str(d / "out_gametes")
    assert _run(["family", "-r", backcross["ref_fa"], "--gametes", bam, "--parents", f"P1={pv},P2={pv}", "-o", out,
                 "-t", THREADS]) == 0
    assert model.read_meta(out).cross == "gametes"
    assert _family_recall(out, pd.DataFrame(truth), R_SIZES, margin=30_000) >= 0.8


def test_family_rna_long_reads(backcross):
    """Long RNA reads of the offspring (tech rna-long), with the parents as assemblies."""
    d, ref = backcross["dir"], backcross["ref"]
    rows = [("P1", "parent1", d / "P1.fa", "."), ("P2", "parent2", d / "P2.fa", ".")]
    for i, (name, hap) in enumerate(backcross["plants"].items()):
        rows.append((name, "offspring", _diploid_reads(ref, hap, 10, 3_000, 0.005, 120 + 2 * i,
                                                       str(d / f"{name}.rnalong.fq.gz")), "rna-long"))
    sheet = _sheet(d / "rnalong.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_rnalong")
    assert _run(["family", "-r", backcross["ref_fa"], "-s", sheet, "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert re.search(r"-x splice(?![:\w])", _log(out))
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


def test_family_cram(backcross, no_reference_lookup):
    """Offspring reads as CRAM, decoded with the reference given to the run; the parents as assemblies."""
    d, ref = backcross["dir"], backcross["ref"]
    rows = [("P1", "parent1", d / "P1.fa", "."), ("P2", "parent2", d / "P2.fa", ".")]
    for i, (name, hap) in enumerate(backcross["plants"].items()):
        fq = _diploid_reads(ref, hap, 12, 150, 0.002, 130 + 2 * i, str(d / f"{name}.cr.fq.gz"))
        bam = _bam(backcross["ref_fa"], fq, str(d / f"{name}.cr.bam"))
        rows.append((name, "offspring", _cram(backcross["ref_fa"], bam, str(d / f"{name}.cram")), "."))
    sheet = _sheet(d / "cram.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_cram")
    assert _run(["family", "-r", backcross["ref_fa"], "-s", sheet, "--cross", "bc", "-o", out, "-t", THREADS]) == 0
    assert _family_recall(out, backcross["truth"], R_SIZES, margin=20_000) >= 0.8


# ---------------------------------------------------------------- pool

P_SIZES = {"chr1": 250_000, "chr2": 250_000}


@pytest.fixture(scope="module")
def pollen(tmp_path_factory):
    d = tmp_path_factory.mktemp("pollen")
    ref = random_genome(P_SIZES, seed=81)
    paths = simulate_pool(ref, hap_div=0.005, n_reads=300, read_len=15_000, error=0.01, co_rate_per_bp=2e-5,
                          chimera_frac=0.01, seed=82, outdir=str(d))
    pysam.faidx(paths["ref"])
    hap = {}
    for k in ("hap1", "hap2"):
        with pysam.FastaFile(paths[k]) as fa:
            hap[k] = {c: fa.fetch(c) for c in fa.references}
    t = pd.read_csv(paths["truth"], sep="\t")
    t = t[t["read"].str.startswith("pool") & (t["kind"] == "crossover")]
    return dict(paths, dir=d, ref_seqs=ref, haps=hap, truth=t)


def _pool_ok(out, truth, recall=0.6):
    """Most true crossover reads are called (those whose switch lies near a read end cannot be), and the
    called ones are true."""
    xo = model.read_crossovers(out)
    called = set(xo.loc[xo["filter"] == "PASS", "unit"].astype(str))
    true = set(truth["read"])
    assert len(called & true) >= recall * len(true)
    assert len(called - true) <= 0.05 * max(len(called), 1)


def _variant_rows(pollen):
    """(chrom, 0-based pos, ref base, alt base, which haplotype carries alt) where the haplotypes differ."""
    for c, s in pollen["ref_seqs"].items():
        r = np.frombuffer(s.encode(), "S1")
        h1 = np.frombuffer(pollen["haps"]["hap1"][c].encode(), "S1")
        h2 = np.frombuffer(pollen["haps"]["hap2"][c].encode(), "S1")
        for p in np.flatnonzero((h1 != r) | (h2 != r)):
            alt, which = (h1[p], 1) if h1[p] != r[p] else (h2[p], 2)
            yield c, int(p), r[p].decode(), alt.decode(), which


def _write_vcf(path, pollen, samples, fmt, gts, contigs=True):
    head = (["##fileformat=VCFv4.2", '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">']
            + [f"##contig=<ID={c},length={len(s)}>" for c, s in pollen["ref_seqs"].items() if contigs]
            + ["\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + samples)])
    rows = [f"{c}\t{p + 1}\t.\t{r}\t{a}\t50\tPASS\t.\t{fmt}\t" + "\t".join(gts(which))
            for c, p, r, a, which in _variant_rows(pollen)]
    with open(path, "w") as fh:
        fh.write("\n".join(head + rows) + "\n")
    return pysam.tabix_index(path, preset="vcf", force=True) if contigs else path


def test_pool_hifi_sheet(pollen):
    """A sample sheet with tech hifi for the pool and no tech for the control (accurate long reads)."""
    d = pollen["dir"]
    rows = [("pollen", "pool", pollen["pool"], "hifi"), ("leaf", "control", pollen["control"], "."),
            ("P1", "parent1", pollen["hap1"], "."), ("P2", "parent2", pollen["hap2"], ".")]
    sheet = _sheet(d / "hifi.tsv", rows, cols=("sample", "role", "file", "tech"))
    out = str(d / "out_hifi")
    assert _run(["pool", "-r", pollen["ref"], "-s", sheet, "-o", out, "-t", THREADS]) == 0
    assert "-x map-hifi" in _log(out) and "-x lr:hq" in _log(out)
    _pool_ok(out, pollen["truth"])


def test_pool_parents_as_vcf_columns(pollen):
    """Both parents as two columns of one VCF (name=FILE picks the column)."""
    d = pollen["dir"]
    vcf = _write_vcf(str(d / "parents.vcf"), pollen, ["P1", "P2"], "GT",
                     lambda w: ("1/1", "0/0") if w == 1 else ("0/0", "1/1"))
    out = str(d / "out_vcf")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent1", f"P1={vcf}",
                 "--parent2", f"P2={vcf}", "-o", out, "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def test_pool_parent_vcf_without_contig_lines(pollen):
    """The parents' VCF as plain text without ##contig lines (an indexed file has its names in the index): its
    records name the sequences."""
    d = pollen["dir"]
    vcf = _write_vcf(str(d / "parents_nocontig.vcf"), pollen, ["P1", "P2"], "GT",
                     lambda w: ("1/1", "0/0") if w == 1 else ("0/0", "1/1"), contigs=False)
    out = str(d / "out_nocontig")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent1", f"P1={vcf}",
                 "--parent2", f"P2={vcf}", "-o", out, "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def test_pool_parent_vcf_with_haploid_genotypes(pollen):
    """Inbred parents called with ploidy 1 (GT 1 or 0): a haploid call k is read as homozygous k/k."""
    d = pollen["dir"]
    vcf = _write_vcf(str(d / "parents_haploid.vcf"), pollen, ["P1", "P2"], "GT",
                     lambda w: ("1", "0") if w == 1 else ("0", "1"))
    out = str(d / "out_haploid")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent1", f"P1={vcf}",
                 "--parent2", f"P2={vcf}", "-o", out, "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def test_pool_phased_vcf_of_the_individual(pollen):
    """No parents: the pooled individual's own phased heterozygous SNVs (GT 0|1 or 1|0, PS)."""
    d = pollen["dir"]
    vcf = _write_vcf(str(d / "phased.vcf"), pollen, ["F1"], "GT:PS", lambda w: ("1|0:1" if w == 1 else "0|1:1",))
    out = str(d / "out_phased")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--phased-vcf", vcf, "-o", out,
                 "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def test_pool_parent_short_reads(pollen):
    """Parents as short reads (FASTQ): their genotypes are called from the reads."""
    d = pollen["dir"]
    for k in ("hap1", "hap2"):
        simulate_reads(pollen["haps"][k], depth=15, length=150, error=0.002, seed=83 if k == "hap1" else 84,
                       path=str(d / f"{k}.fq.gz"))
    out = str(d / "out_reads")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent1", d / "hap1.fq.gz",
                 "--parent2", d / "hap2.fq.gz", "-o", out, "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def test_pool_one_parent_assembly(pollen):
    """One parent's assembly alone: the reference stands in for the other parent (here the haplotypes are
    built so that parent 1 carries the reference allele wherever parent 2 differs from it)."""
    d = pollen["dir"]
    out = str(d / "out_one")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent2", pollen["hap2"],
                 "-o", out, "-t", THREADS]) == 0
    assert "the reference stands in" in _log(out)
    # only the sites where parent 2 differs are markers, so fewer reads are informative
    _pool_ok(out, pollen["truth"], recall=0.5)


def test_pool_parents_as_bam(pollen):
    """Parents as short reads already aligned to the reference (BAM)."""
    d = pollen["dir"]
    bams = []
    for k, seed in (("hap1", 85), ("hap2", 86)):
        fq = str(d / f"{k}.b.fq.gz")
        simulate_reads(pollen["haps"][k], depth=15, length=150, error=0.002, seed=seed, path=fq)
        bams.append(_bam(pollen["ref"], fq, str(d / f"{k}.bam")))
    out = str(d / "out_parent_bam")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollen={pollen['pool']}", "--parent1", bams[0],
                 "--parent2", bams[1], "-o", out, "-t", THREADS]) == 0
    _pool_ok(out, pollen["truth"])


def _halves(path, a, b):
    """The reads of a FASTQ dealt alternately into two gzipped FASTQ files."""
    import gzip
    with pysam.FastxFile(path) as src, gzip.open(a, "wt") as fa, gzip.open(b, "wt") as fb:
        for i, r in enumerate(src):
            (fa if i % 2 == 0 else fb).write(str(r) + "\n")
    return a, b


def test_pool_several_pools_and_controls(pollen):
    """Two --pool and two --control files (four libraries, each its own sample): each is counted, and together they
    find the crossover reads."""
    d = pollen["dir"]
    pa, pb = _halves(pollen["pool"], str(d / "pool_a.fq.gz"), str(d / "pool_b.fq.gz"))
    ca, cb = _halves(pollen["control"], str(d / "leaf_a.fq.gz"), str(d / "leaf_b.fq.gz"))
    out = str(d / "out_several")
    assert _run(["pool", "-r", pollen["ref"], "--pool", f"pollenA={pa}", "--pool", f"pollenB={pb}",
                 "--control", f"leafA={ca}", "--control", f"leafB={cb}", "--parent1", pollen["hap1"],
                 "--parent2", pollen["hap2"], "-o", out, "-t", THREADS]) == 0
    smp = _read_table(os.path.join(out, "samples.tsv")).set_index("sample")
    assert set(smp.index) == {"pollenA", "pollenB", "leafA", "leafB"}
    assert (smp.loc[["pollenA", "pollenB"], "role"] == "pool").all() and (smp.loc[["leafA", "leafB"], "role"]
                                                                          == "control").all()
    xo = model.read_crossovers(out)
    assert set(xo.loc[xo["filter"] == "PASS", "sample"]) == {"pollenA", "pollenB"}
    _pool_ok(out, pollen["truth"])


def test_pool_rna_refused(pollen, tmp_path):
    sheet = _sheet(tmp_path / "s.tsv", [("pollen", "pool", pollen["pool"], "rna"),
                                        ("P1", "parent1", pollen["hap1"], "."), ("P2", "parent2", pollen["hap2"], ".")],
                   cols=("sample", "role", "file", "tech"))
    with pytest.raises(SystemExit) as e:
        _run(["pool", "-r", pollen["ref"], "-s", sheet, "-o", tmp_path / "out", "-t", "1"])
    assert "RNA" in str(e.value) and "DNA" in str(e.value)
