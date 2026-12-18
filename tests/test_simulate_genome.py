import gzip

import numpy as np

from xocall.simulate import genome as sg


def _fastq(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        lines = fh.read().splitlines()
    assert len(lines) % 4 == 0
    return [(lines[i][1:], lines[i + 1], lines[i + 3]) for i in range(0, len(lines), 4) if lines[i + 2] == "+"]


def test_random_genome_and_mutate():
    seqs = sg.random_genome({"a": 1000, "b": 10}, seed=1)
    assert {k: len(v) for k, v in seqs.items()} == {"a": 1000, "b": 10}
    assert set(seqs["a"]) == set("ACGT")
    assert sg.random_genome({"a": 1000, "b": 10}, seed=1) == seqs
    pos = np.array([0, 17, 999])
    mut = sg.mutate(seqs["a"], pos, np.random.default_rng(2))
    diff = [i for i, (x, y) in enumerate(zip(seqs["a"], mut)) if x != y]
    assert diff == [0, 17, 999] and len(mut) == 1000


def test_write_fasta(tmp_path):
    seqs = {"a": "ACGT" * 40, "b": "TT"}
    for name in ("x.fa", "x.fa.gz"):
        p = str(tmp_path / name)
        sg.write_fasta(seqs, p)
        op = gzip.open if name.endswith(".gz") else open
        with op(p, "rt") as fh:
            text = fh.read()
        assert text.startswith(">a\n") and "".join(text.split(">b\n")[0].split("\n")[1:]) == seqs["a"]


def test_simulate_reads_single(tmp_path):
    seqs = sg.random_genome({"a": 20_000, "b": 5_000}, seed=3)
    p = str(tmp_path / "r.fq.gz")
    sg.simulate_reads(seqs, depth=10, length=100, error=0.0, seed=4, path=p)
    reads = _fastq(p)
    assert len(reads) == 2500
    for name, s, q in reads[:200]:
        chrom, start, strand = name.split(":")[1:4]
        start = int(start)
        ref = seqs[chrom][start:start + 100]
        assert s == (ref if strand == "+" else sg.revcomp(ref)) and len(q) == 100


def test_simulate_reads_paired_and_errors(tmp_path):
    seqs = sg.random_genome({"a": 50_000}, seed=5)
    p = str(tmp_path / "s_R1.fastq")
    sg.simulate_reads(seqs, depth=6, length=150, error=0.02, seed=6, path=p, paired=True)
    assert sg.r2_path(p) == str(tmp_path / "s_R2.fastq")
    assert sg.r2_path("/x/reads.fq.gz") == "/x/reads_R2.fq.gz"
    r1, r2 = _fastq(p), _fastq(sg.r2_path(p))
    assert len(r1) == len(r2) == 1000 and [x[0] for x in r1] == [x[0] for x in r2]
    mism = n = 0
    for (name, s1, _), (_, s2, _) in zip(r1, r2):
        chrom, start, strand, end = name.split(":")[1:5]
        frag = seqs[chrom][int(start):int(end)]
        if strand == "-":
            frag = sg.revcomp(frag)
        a, b = frag[:150], sg.revcomp(frag)[:150]
        mism += sum(x != y for x, y in zip(s1, a)) + sum(x != y for x, y in zip(s2, b))
        n += 300
    assert 0.01 < mism / n < 0.03
