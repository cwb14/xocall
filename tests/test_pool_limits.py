"""What a pool run says about its own limits and inputs: the kind of reads, parents as alignments, reads that cannot
show a crossover, the share of false calls seen in where the calls switch, and the rate around recurrent sites."""
import gzip
import subprocess
import sys

import numpy as np
import pandas as pd
import pysam
import pytest
from scipy import stats

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.pool import call, pipeline, power, qc, reads
from xocall.samplesheet import Sample
from xocall.simulate.genome import mutate, random_genome, simulate_reads, write_fasta
from xocall.simulate.pool import simulate_pool


def _run(*argv):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(["pool", *map(str, argv)])


def _fastq(path, lengths, q):
    with gzip.open(path, "wt") as fh:
        for i, n in enumerate(lengths):
            fh.write(f"@r{i}\n{'A' * n}\n+\n{chr(33 + q) * n}\n")
    return str(path)


def test_preset_from_lengths_and_qualities(tmp_path):
    """The preset follows the bases, not the first reads: short fragments ahead of long reads change nothing. Long reads
    of low quality are nanopore reads of the old kind, a declared technology is taken as it is."""
    preset = lambda p, tech=None: reads._preset(Sample(name="s", role="pool", files=[p], kind="fastq", tech=tech))
    mixed = [200] * 1500 + [9000] * 300
    good, noisy = _fastq(tmp_path / "a.fq.gz", mixed, 25), _fastq(tmp_path / "b.fq.gz", mixed, 10)
    short = _fastq(tmp_path / "c.fq.gz", [150] * 2000, 35)
    assert [preset(x) for x in (good, noisy, short)] == ["lr:hq", "map-ont", "sr"]
    assert [preset(good, t) for t in ("hifi", "ont", "short")] == ["map-hifi", "map-ont", "sr"]
    with pytest.raises(SystemExit, match="RNA"):
        preset(good, "rna")


def test_technology_in_the_flag(tmp_path):
    """NAME=FILE:TECH splits off a known technology only; a file whose own name ends in ':ont' stays a file."""
    assert pipeline._spec("leaf=a.fq.gz:hifi") == ("leaf=a.fq.gz", "hifi")
    assert pipeline._spec("leaf=a.fq.gz") == ("leaf=a.fq.gz", None) and pipeline._spec("x:y.fq") == ("x:y.fq", None)
    odd = tmp_path / "x:ont"
    odd.write_text("")
    assert pipeline._spec(str(odd)) == (str(odd), None)


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("limits")
    g = random_genome({"c": 250_000}, seed=91)
    return d, g, simulate_pool(g, hap_div=0.006, n_reads=400, read_len=12_000, error=0.01, co_rate_per_bp=1e-5,
                               chimera_frac=0.0, seed=92, outdir=str(d / "sim"))


def _table(out, name):
    return pd.read_csv(out / name, sep="\t", comment="#" if name.endswith("tsv") else None)


def test_parent_alignment_equals_assembly(pool):
    """A parent given as the PAF of its assembly (minimap2 -c --cs -x asm10) gives the same markers and calls as the
    assembly itself."""
    d, _, p = pool
    paf = {}
    for k in ("hap1", "hap2"):
        paf[k] = str(d / f"{k}.paf")
        with open(paf[k], "w") as fh:
            subprocess.run(["minimap2", "-c", "--cs", "-x", "asm10", "-t", "2", p["ref"], p[k]], stdout=fh,
                           stderr=subprocess.DEVNULL, check=True)
    for name, q in (("fa", p), ("paf", paf)):
        assert _run("-r", p["ref"], "--pool", p["pool"], "--parent1", f"P1={q['hap1']}", "--parent2", f"P2={q['hap2']}",
                    "-o", d / name, "-t", 2) == 0
    a, b = (_table(d / x, "details/markers.bed.gz") for x in ("fa", "paf"))
    assert len(a) > 1000 and a.equals(b)
    a, b = (_table(d / x, "crossovers.tsv") for x in ("fa", "paf"))
    assert len(a) > 10 and a.equals(b)


def test_parent_reads_same_with_any_threads(pool):
    """The parents' reads are counted in several processes: the markers do not depend on how many."""
    d, g, p = pool
    for i, k in enumerate(("hap1", "hap2")):
        with pysam.FastaFile(p[k]) as fa:
            simulate_reads({c: fa.fetch(c) for c in fa.references}, 25, 150, 0.002, 95 + i, str(d / f"{k}.fq.gz"))
    for t in (1, 4):
        assert _run("-r", p["ref"], "--pool", p["pool"], "--parent1", d / "hap1.fq.gz", "--parent2", d / "hap2.fq.gz",
                    "-o", d / f"t{t}", "-t", t) == 0
    a, b = (_table(d / f"t{t}", "details/markers.bed.gz") for t in (1, 4))
    assert len(a) > 1000 and a.equals(b)


def test_refusal_names_the_cause(tmp_path):
    """Parents that are identical over nearly the whole genome: the run stops, says how little it could have shown, and
    names identical sequence, not read length, as the reason."""
    g = random_genome({"c": 400_000}, seed=93)
    rng = np.random.default_rng(94)
    h2 = {"c": mutate(g["c"], np.sort(rng.choice(np.arange(200_000, 206_000), 40, replace=False)), rng)}
    p = simulate_pool(g, hap_div=0.005, n_reads=300, read_len=10_000, error=0.01, co_rate_per_bp=0.0, chimera_frac=0.0,
                      seed=95, outdir=str(tmp_path / "sim"))
    write_fasta(g, str(tmp_path / "a.fa"))
    write_fasta(h2, str(tmp_path / "b.fa"))
    with pytest.raises(SystemExit) as e:
        _run("-r", p["ref"], "--pool", p["pool"], "--parent1", tmp_path / "a.fa", "--parent2", tmp_path / "b.fa",
             "-o", tmp_path / "out", "-t", 2)
    msg = str(e.value)
    assert "Mb of informative span" in msg and "the two haplotypes are identical" in msg
    assert int(msg.split("% of the analyzed")[0].split()[-1]) > 90


def test_false_share_from_short_sides():
    """Calls that switch where planted crossovers do show no false share; calls piled up near the read ends do, the
    interval holds their true share, and the shortest side is raised to about where the pile ends."""
    rng = np.random.default_rng(96)
    planted = rng.uniform(2000, 12_000, 1000)
    piled = np.r_[rng.uniform(2000, 12_000, 120), rng.uniform(2000, 3000, 80)]
    bad = power.side_test(piled, planted)
    raised = np.mean([power.shortest_side(rng.uniform(2000, 12_000, 200), planted, 2000) > 2000 for _ in range(200)])
    assert raised < 2 * K.SIDE_ALPHA                    # without false calls the side is raised at the test's level
    assert bad.p < 1e-4 and bad.lo < 0.4 < bad.hi and bad.cut == np.median(planted)
    assert 2500 < power.shortest_side(piled, planted, 2000) < 3500
    assert np.isnan(power.side_test([], planted).false_share) and power.shortest_side([], planted, 2000) == 2000


def test_undecided_reads_count_at_a_site():
    """A stretch with few markers that a share of the reads of one parent carry with the other parent's alleles: one or
    two of these reads may be called, most only lean, and together they show the place to be wrong."""
    al = np.r_[np.zeros(40, np.int8), np.ones(2, np.int8)]
    pos = np.r_[np.arange(40) * 300, 14_500, 16_500]
    ev = call.evidence(*call.collapse(pos, al), 0.01)
    weak = call.decide(ev, 0.0, 1e-3)
    assert weak["kind"] != "crossover" and weak["interval"] is None
    assert weak["lean"] is not None and 11_700 <= weak["lean"][0] < weak["lean"][1] <= 14_501
    res = call.combine([(0, ev)], 0.0, 1e-3)
    assert res["lean"] == weak["lean"]
    assert call.decide(call.evidence(*call.collapse(pos, al * 0), 0.01), 0.0, 1e-3)["lean"] is None
    # one called read and 7 that lean, of 38: beyond a hotspot of 2 cM; the called read alone is not
    p, _ = qc.site_test([8, 1], [38, 38], [2800, 2800], 1e-9)
    assert qc.site_flags([8, 1], p)[0].tolist() == [True, False]


def test_background_without_recurrent_sites():
    """Reads that switch at recurrent sites do not raise the rate these sites are tested against: 10 sites of 20 reads
    among 100 single crossovers leave the rate of the 100."""
    k, n = np.r_[np.full(10, 20), np.ones(100, int)], np.full(110, 40)
    rho = qc.site_background(300.0, k, 1e8, k, n, np.full(110, 500.0))
    assert rho == pytest.approx(100 / 1e8)
    assert qc.site_background(100.0, np.ones(100), 1e8, np.ones(100, int), np.full(100, 40), np.full(100, 500.0)) == 1e-6


def test_lower_limit_of_the_rate():
    """With certain reads the lower limit agrees with no crossover at k = 0, and at k = 20 it lies between the exact
    Poisson limit's neighbors."""
    n, span = 40_000, 15_000.0

    def blocks(k):
        t = np.full((n, call.N_TERMS), -np.inf)
        t[:, 0], t[:, 3] = 0.0, np.r_[np.full(k, 60.0), np.full(n - k, -60.0)]
        return lambda: [(t, np.full(n, span))]

    assert call.rate_limits([(blocks(0), 0.0)], 0)[0] == 0
    lo, hi = call.rate_limits([(blocks(20), 0.0)], 20)
    assert lo * n * span == pytest.approx(stats.chi2.ppf(0.05, 40) / 2, rel=0.06) and hi > 20 / (n * span) > lo


def test_warning_when_undecided_reads_disagree(pool, monkeypatch):
    """When the rate with undecided reads lies above the rate from the calls by more than their intervals, the run says so
    and what it points to; here it is made to see such a difference."""
    d, _, p = pool
    args = ("-r", p["ref"], "--pool", p["pool"], "--parent1", p["hap1"], "--parent2", p["hap2"], "-t", 2)
    asked = []
    for name, lo in (("apart", 0.5), ("alike", 0.0)):
        monkeypatch.setattr(power, "minus", lambda a, b, lo=lo: asked.append((a, b)) or power.Rate(3.0, lo, 9.0))
        assert _run(*args, "-o", d / name) == 0
        said = [n for n in model.read_meta(str(d / name)).notes if "points to wrong markers" in n]
        assert len(said) == (lo > 0) and all("Use the rate from the called reads" in n for n in said)
    e = model.read_meta(str(d / "apart")).extra
    assert (asked[0][0].value, asked[0][1].value) == (e["with_undecided_cm_per_mb"], e["cm_per_mb"])


def test_preset_from_the_whole_file(tmp_path):
    """Two sequencing runs joined in one file, the second the larger and noisy: reads from places all over the file show
    it, plain, joined gzip files and bgzip alike; a file compressed in one piece is read from its start, and the log says
    so. A small file is read whole."""
    n, first, second = 2000, [1500] * 4000, [1500] * 12_000
    a, b = _fastq(tmp_path / "a.gz", first, 25), _fastq(tmp_path / "b.gz", second, 12)
    packed = [(tmp_path / f).read_bytes() for f in ("a.gz", "b.gz")]
    text = b"".join(gzip.decompress(x) for x in packed)
    (tmp_path / "joined.gz").write_bytes(b"".join(packed))
    (tmp_path / "plain.fq").write_bytes(text)
    with pysam.BGZFile(str(tmp_path / "bg.gz"), "w") as fh:
        fh.write(text)
    with gzip.open(tmp_path / "one.gz", "wb") as fh:
        fh.write(text)
    for f, places in (("plain.fq", 20), ("bg.gz", 20), ("joined.gz", 6), ("one.gz", 1)):
        length, error, which = reads._read_sample(str(tmp_path / f), n)
        noisy = (error > 0.03).mean()
        assert (length == 1500).all()
        if f == "one.gz":
            assert which == "first 2,000 reads" and noisy == 0
        else:
            assert "places of the file" in which and (f == "joined.gz" and noisy > 0.3 or 0.65 < noisy < 0.85), (f, noisy)
    assert reads._read_sample(a, 10_000)[2] == "all 4,000 reads"


def test_report_says_what_the_rate_is(pool):
    """summary.md says that the rate may be too high without a control, with numbers written out, and how many reads
    fit neither parent; methods.md says how reads were called. The figure's files are made from the same run."""
    d, _, p = pool
    out = d / "report"
    assert cli.main(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", f"Hil-2={p['hap1']}",
                     "--parent2", f"Far-1={p['hap2']}", "-o", str(out), "-t", "2"]) == 0
    summary, methods = ((out / f).read_text() for f in ("summary.md", "methods.md"))
    said = "without a control the rate may be too high"
    assert said in summary and said in (out / "xocall.log").read_text() and "upper limit" not in summary
    assert "e+0" not in summary
    assert "from sequencing errors alone" in summary and "posterior odds" not in summary
    assert "sum of every informative read" not in methods and "as the overall rate of" in methods
    assert "explained it better than none" in methods and " kb inside its outermost markers" in methods
    assert model.read_meta(str(out)).extra["parent_names"] == {"parent1": "Hil-2", "parent2": "Far-1"}


def test_phased_vcf_says_which_column_it_reads():
    """--phased-vcf reads the first sample column of the file: its help and docs/inputs.md say so."""
    import argparse
    import os
    ap = argparse.ArgumentParser(prog="xocall pool")
    pipeline.add_arguments(ap)
    text = " ".join(ap.format_help().split())
    assert "first sample column" in text
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "inputs.md")) as fh:
        assert "first sample column" in fh.read()
