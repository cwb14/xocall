import numpy as np
import pandas as pd
import pysam

from xocall.pool import reads
from xocall.run import Run
from xocall.samplesheet import Sample
from xocall.simulate.genome import mutate, random_genome, simulate_reads, write_fasta


def _grid(lo, hi, avoid=()):
    """SNV positions every 50 bp in [lo, hi), keeping 100 bp away from each (start, end) in avoid."""
    g = np.arange(lo, hi, 50)
    for s, e in avoid:
        g = g[(g < s - 100) | (g >= e + 100)]
    return g


def test_marker_sites_from_parent_assemblies(tmp_path):
    ref = random_genome({"c1": 30_000, "c2": 20_000}, seed=11)
    rng = np.random.default_rng(5)
    dele = (10_000, 10_500)          # parent 2 lacks these reference bases of c1
    dup = (5_000, 7_000)             # parent 1 holds a second copy of these bases of c2
    s1, s2 = {}, {}
    for c, avoid in (("c1", [dele]), ("c2", [dup])):
        g = rng.permutation(_grid(200, len(ref[c]) - 200, avoid))
        s1[c], s2[c] = np.sort(g[:60]), np.sort(g[60:120])
    inside = np.arange(dele[0] + 100, dele[1] - 100, 50)            # parent-1 SNVs inside the deletion
    s1["c1"] = np.sort(np.r_[s1["c1"], inside])
    dup_in = np.arange(dup[0] + 150, dup[1] - 150, 100)             # SNVs of both parents in the duplicate
    s1["c2"] = np.sort(np.r_[s1["c2"], dup_in[::2]])
    s2["c2"] = np.sort(np.r_[s2["c2"], dup_in[1::2]])
    m1 = {c: mutate(ref[c], s1[c], rng) for c in ref}
    m2 = {c: mutate(ref[c], s2[c], rng) for c in ref}
    asm1 = dict(m1, extra=m1["c2"][dup[0]:dup[1]])
    asm2 = dict(m2, c1=m2["c1"][:dele[0]] + m2["c1"][dele[1]:])
    write_fasta(ref, str(tmp_path / "ref.fa"))
    write_fasta(asm1, str(tmp_path / "p1.fa"))
    write_fasta(asm2, str(tmp_path / "p2.fa"))
    p1 = Sample(name="P1", role="parent1", files=[str(tmp_path / "p1.fa")], kind="fasta")
    p2 = Sample(name="P2", role="parent2", files=[str(tmp_path / "p2.fa")], kind="fasta")
    run = Run(str(tmp_path / "out"), "pool", False)
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), p1, p2, None, ["c1", "c2"], 2)
    assert list(sites.columns[:4]) == ["chrom", "pos", "a1", "a2"]
    expected = {(c, int(p)) for c in ref for p in np.r_[s1[c], s2[c]]}
    expected -= {("c1", int(p)) for p in inside}                    # not callable in parent 2
    expected -= {("c2", int(p)) for p in dup_in}                    # parent 1 has two copies: masked
    got = set(zip(sites["chrom"], sites["pos"].astype(int)))
    assert got == expected
    for c, p, a1, a2 in sites[["chrom", "pos", "a1", "a2"]].itertuples(index=False):
        assert (a1, a2) == (m1[c][p], m2[c][p]) and a1 != a2
    assert (sites["ps"] == 0).all()


def _other(seq, p):
    """A base unlike the reference at p - 1, p and p + 1, so an off-by-one read-out cannot match it."""
    return next(b for b in "ACGT" if b not in seq[p - 1:p + 2])


def test_read_alleles_coordinates(tmp_path):
    ref = random_genome({"c1": 2000, "c2": 500}, seed=3)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    seq = ref["c1"]
    site_pos = [100, 205, 300, 450, 700]
    a2 = {p: _other(seq, p) for p in site_pos}
    sites = pd.DataFrame({"chrom": ["c2"] + ["c1"] * 5, "pos": [50] + site_pos,
                          "a1": [ref["c2"][50]] + [seq[p] for p in site_pos],
                          "a2": [_other(ref["c2"], 50)] + [a2[p] for p in site_pos], "ps": 0})
    hap2 = list(seq)
    for p in site_pos:
        hap2[p] = a2[p]
    hap2 = "".join(hap2)
    # read A, forward: 5 soft-clipped bases, ref [50,150), 3 inserted bases, ref [150,440), ref [440,460)
    # deleted (site 450 has no base), ref [460,800); the base at site 300 is neither allele
    qa = list("TTTTT" + hap2[50:150] + "GGG" + hap2[150:440] + hap2[460:800])
    q300 = 5 + 100 + 3 + (300 - 150)
    assert qa[q300] == a2[300]
    qa[q300] = next(b for b in "ACGT" if b not in (seq[300], a2[300]))
    qa = "".join(qa)
    c2read = ref["c2"][:50] + _other(ref["c2"], 50) + ref["c2"][51:200]
    lines = ["@HD\tVN:1.6\tSO:unsorted", "@SQ\tSN:c1\tLN:2000", "@SQ\tSN:c2\tLN:500"]
    sam = [  # name, flag, chrom, POS (1-based), MAPQ, CIGAR, seq, tags
        ("readA", 0, "c1", 51, 60, "5S100M3I290M20D340M", qa, ""),
        ("readB", 16, "c1", 1, 60, "400M", seq[:400], "\tSA:Z:c2,100,+,200M200S,60,0;"),
        ("readC", 256, "c1", 1, 60, "1000M", hap2[:1000], ""),
        ("readD", 0, "c1", 1, 5, "1000M", hap2[:1000], ""),
        ("readE", 2048, "c1", 1, 60, "1000M", hap2[:1000], ""),
        ("readF", 0, "c2", 1, 60, "200M", c2read, ""),
    ]
    for name, flag, chrom, pos, mq, cig, s, tags in sam:
        lines.append(f"{name}\t{flag}\t{chrom}\t{pos}\t{mq}\t{cig}\t*\t0\t0\t{s}\t*{tags}")
    (tmp_path / "r.sam").write_text("\n".join(lines) + "\n")
    bam = str(tmp_path / "r.bam")
    pysam.sort("-o", bam, str(tmp_path / "r.sam"))
    pysam.index(bam)
    stats = {}
    got = {n: (i.tolist(), a.tolist(), s) for n, i, a, s in reads.read_alleles(bam, "c1", sites, stats=stats)}
    assert got == {"readA": ([0, 1, 4], [1, 1, 1], False),     # index among c1 sites: 100, 205, 700
                   "readB": ([0, 1, 2], [0, 0, 0], True)}
    assert stats["neither"] == 1 and stats["no_base"] == 1 and stats["low_mapq"] == 1
    got = [(n, i.tolist(), a.tolist(), s) for n, i, a, s in reads.read_alleles(bam, "c2", sites)]
    assert got == [("readF", [0], [1], False)]
    # the pileup used for parents given as reads counts the same bases as pysam's count_coverage
    keep = lambda r: not (r.flag & 0xF04) and r.mapping_quality >= 20
    with pysam.AlignmentFile(bam) as bf:
        for c, n in (("c1", 2000), ("c2", 500)):
            want = np.array(bf.count_coverage(c, 0, n, quality_threshold=0, read_callback=keep))
            assert np.array_equal(reads.base_counts(bf, c, 0, n), want)
            assert np.array_equal(np.concatenate([reads.base_counts(bf, c, s, min(n, s + 300))
                                                  for s in range(0, n, 300)], axis=1), want)


def _vcf(path, rows, samples):
    head = ["##fileformat=VCFv4.2", "##contig=<ID=c1,length=1000>",
            '##INFO=<ID=END,Number=1,Type=Integer,Description="End">', '##FILTER=<ID=LowQual,Description="Low quality">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">',
            "#" + "\t".join(["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + samples)]
    path.write_text("\n".join(head + ["\t".join(map(str, r)) for r in rows]) + "\n")


def test_marker_sites_from_phased_vcf(tmp_path):
    ref = random_genome({"c1": 1000}, seed=2)
    s = ref["c1"]
    write_fasta(ref, str(tmp_path / "ref.fa"))
    alt = {p: _other(s, p) for p in (100, 205, 300, 400)}
    x, y = [b for b in "ACGT" if b != s[600]][:2]
    rows = [  # POS is 1-based: POS 101 is the 0-based base 100
        ("c1", 101, ".", s[100], alt[100], ".", "PASS", ".", "GT:PS", "0|1:101"),
        ("c1", 206, ".", s[205], alt[205], ".", "PASS", ".", "GT:PS", "1|0:101"),
        ("c1", 301, ".", s[300], alt[300], ".", "PASS", ".", "GT:PS", "0/1:."),          # unphased
        ("c1", 401, ".", s[400], alt[400], ".", "PASS", ".", "GT:PS", "1|1:101"),        # homozygous
        ("c1", 501, ".", s[500] + "A", s[500], ".", "PASS", ".", "GT:PS", "0|1:101"),    # indel
        ("c1", 601, ".", s[600], f"{x},{y}", ".", "PASS", ".", "GT:PS", "2|1:601"),     # two alt alleles
    ]
    _vcf(tmp_path / "ph.vcf", rows, ["ind"])
    run = Run(str(tmp_path / "out"), "pool", False)
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), None, None, str(tmp_path / "ph.vcf"), ["c1"], 1)
    got = [tuple(r) for r in sites[["pos", "a1", "a2", "ps"]].itertuples(index=False)]
    assert got == [(100, s[100], alt[100], 101), (205, alt[205], s[205], 101), (600, y, x, 601)]


def test_marker_sites_from_parent_vcf(tmp_path):
    ref = random_genome({"c1": 1000}, seed=2)
    s = ref["c1"]
    write_fasta(ref, str(tmp_path / "ref.fa"))
    alt = {p: _other(s, p) for p in (100, 200, 300, 400, 500)}
    rows = [("c1", p + 1, ".", s[p], alt[p], ".", "PASS", ".", "GT", g1, g2)
            for p, g1, g2 in ((100, "0/0", "1/1"), (200, "1/1", "0/0"), (300, "0/1", "1/1"),
                              (400, "./.", "1/1"), (500, "1/1", "1/1"))]
    rows.append(("c1", 601, ".", s[600] + "A", s[600], ".", "PASS", ".", "GT", "0/0", "1/1"))
    rows.append(("c1", 701, ".", s[700], _other(s, 700), ".", "LowQual", ".", "GT", "0/0", "1/1"))  # filtered
    vcf = tmp_path / "par.vcf"
    _vcf(vcf, rows, ["P1", "P2"])
    p1 = Sample(name="P1", role="parent1", files=[str(vcf)], kind="vcf", column="P1")
    p2 = Sample(name="P2", role="parent2", files=[str(vcf)], kind="vcf", column="P2")
    run = Run(str(tmp_path / "out"), "pool", False)
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 1)
    got = [tuple(r) for r in sites[["pos", "a1", "a2"]].itertuples(index=False)]
    assert got == [(100, s[100], alt[100]), (200, alt[200], s[200])]
    # one parent only: the reference stands in for the other
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), None, p2, None, ["c1"], 1)
    got = [tuple(r) for r in sites[["pos", "a1", "a2"]].itertuples(index=False)]
    assert got == [(p, s[p], alt[p]) for p in (100, 300, 400, 500)]


def test_marker_sites_from_variants_only_vcfs(tmp_path):
    """Two variants-only VCFs (one per parent) list only where each parent differs from the reference: a
    site missing from one file is taken as homozygous reference in that parent (assumed); sites a file lists
    otherwise (filtered, heterozygous) are not used. Records must pass (FILTER PASS or '.')."""
    ref = random_genome({"c1": 1000}, seed=2)
    s = ref["c1"]
    write_fasta(ref, str(tmp_path / "ref.fa"))
    alt = {p: _other(s, p) for p in (100, 200, 300, 400, 500, 600, 700, 800)}
    row = lambda p, g, f="PASS": ("c1", p + 1, ".", s[p], alt[p], ".", f, ".", "GT", g)
    _vcf(tmp_path / "p1.vcf", [row(100, "1/1"), row(200, "1/1", "LowQual"), row(300, "0/1"), row(500, "1/1"),
                               row(800, "1/1")], ["P1"])
    _vcf(tmp_path / "p2.vcf", [row(300, "1/1"), row(400, "1/1"), row(500, "1/1"), row(600, "1/1", "."),
                               row(800, "1/1", "LowQual")], ["P2"])
    p1 = Sample(name="P1", role="parent1", files=[str(tmp_path / "p1.vcf")], kind="vcf")
    p2 = Sample(name="P2", role="parent2", files=[str(tmp_path / "p2.vcf")], kind="vcf")
    run = Run(str(tmp_path / "out"), "pool", False)
    info = {}
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 1, info)
    got = [tuple(r) for r in sites[["pos", "a1", "a2"]].itertuples(index=False)]
    # 100: parent 2 assumed reference; 200: filtered in parent 1; 300: heterozygous in parent 1; 400, 600:
    # parent 1 assumed reference; 500: both the same; 800: filtered in parent 2
    assert got == [(100, alt[100], s[100]), (400, s[400], alt[400]), (600, s[600], alt[600])]
    assert info == {"callable": "assumed"}
    # a 0/0 genotype does not make a file an all-sites one: it may be another sample's variant in a file of several
    rows = [(*row(100, "1/1")[:-1], "1/1", "0/0"), (*row(400, "0/0")[:-1], "0/0", "1/1"),
            (*row(500, "1/1")[:-1], "1/1", "0/0")]
    _vcf(tmp_path / "lines.vcf", rows, ["P1", "Z"])
    p1 = Sample(name="P1", role="parent1", files=[str(tmp_path / "lines.vcf")], kind="vcf", column="P1")
    info = {}
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 1, info)
    assert sites["pos"].tolist() == [100, 300, 400, 600] and info == {"callable": "assumed"}


def test_marker_sites_from_all_sites_vcfs(tmp_path):
    """A file with invariant records (ALT '.' or <NON_REF>) lists every site it knows: a site it lists as invariant,
    alone or within a gVCF stretch, carries the reference base, and one it does not list is not used. The log says how
    each file was read, and warns when most of one parent's sites are lost that way."""
    ref = random_genome({"c1": 1000}, seed=2)
    s = ref["c1"]
    write_fasta(ref, str(tmp_path / "ref.fa"))
    pos = (100, 200, 300, 400, 500, 600)
    row = lambda p, alt, g, i=".": ("c1", p + 1, ".", s[p], alt, ".", "PASS", i, "GT", g)
    _vcf(tmp_path / "all.vcf", [row(50, _other(s, 50), "1/1"), row(100, ".", "0/0"),
                                row(250, "<NON_REF>", "0/0", "END=351"),
                                row(600, _other(s, 600) + ",<NON_REF>", "1/1")], ["P1"])
    _vcf(tmp_path / "p2.vcf", [row(p, _other(s, p), "1/1") for p in pos], ["P2"])
    p1, p2 = (Sample(name=n, role=r, files=[str(tmp_path / f)], kind="vcf")
              for n, r, f in (("P1", "parent1", "all.vcf"), ("P2", "parent2", "p2.vcf")))
    sites = reads.marker_sites(Run(str(tmp_path / "out"), "pool", False), str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 1)
    assert sites["pos"].tolist() == [50, 100, 300]                  # 200, 400, 500 unknown in parent 1; 600 alike
    log = (tmp_path / "out" / "xocall.log").read_text()
    assert "variant and invariant sites" in log and "variant sites only" in log and "are lost" not in log
    _vcf(tmp_path / "all.vcf", [row(50, _other(s, 50), "1/1"), row(100, ".", "0/0")], ["P1"])
    reads.marker_sites(Run(str(tmp_path / "out2"), "pool", False), str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 1)
    assert "5 of the 6 sites where parent2 P2 differs" in (tmp_path / "out2" / "xocall.log").read_text()


def test_marker_sites_from_parent_reads(tmp_path):
    ref = random_genome({"c1": 30_000}, seed=9)
    rng = np.random.default_rng(1)
    g = rng.permutation(_grid(300, 29_700))
    s1, s2 = np.sort(g[:60]), np.sort(g[60:120])
    m1 = {"c1": mutate(ref["c1"], s1, rng)}
    m2 = {"c1": mutate(ref["c1"], s2, rng)}
    write_fasta(ref, str(tmp_path / "ref.fa"))
    simulate_reads(m1, 30, 150, 0.01, 1, str(tmp_path / "p1.fq.gz"))
    simulate_reads(m2, 30, 150, 0.01, 2, str(tmp_path / "p2.fq.gz"))
    p1 = Sample(name="P1", role="parent1", files=[str(tmp_path / "p1.fq.gz")], kind="fastq")
    p2 = Sample(name="P2", role="parent2", files=[str(tmp_path / "p2.fq.gz")], kind="fastq")
    run = Run(str(tmp_path / "out"), "pool", False)
    sites = reads.marker_sites(run, str(tmp_path / "ref.fa"), p1, p2, None, ["c1"], 2)
    truth = set(np.r_[s1, s2].tolist())
    got = set(sites["pos"].tolist())
    assert got <= truth and len(got) >= 0.95 * len(truth)
    for p, a1, a2 in sites[["pos", "a1", "a2"]].itertuples(index=False):
        assert (a1, a2) == (m1["c1"][p], m2["c1"][p])


def test_parse_cs_coordinates():
    # PAF target start 100 is 0-based: 10 matches, a>g at base 110, 5 matches, 2 deleted (116, 117),
    # 3 matches, 2 inserted (no target bases), 2 matches -> alignment end 123
    end, (ds, de), sp, sr, sq = reads.parse_cs(":10*ag:5-cc:3+tt:2", 100)
    assert end == 123 and (ds, de) == ([116], [118])
    assert (sp, sr, sq) == ([110], ["A"], ["G"])
