import gc
import gzip
import math
import os
import pickle
import re
import sys
import weakref

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.pool import pipeline, power
from xocall.report import pipeline as report
from xocall.report import tables
from xocall.simulate.genome import random_genome
from xocall.simulate.pool import simulate_pool
from scipy import stats

OUTPUTS = ["crossovers.tsv", "crossovers.bed", "details/complex_reads.tsv", "samples.tsv", "details/markers.bed.gz",
           "details/markers_dropped.bed.gz", "details/power.tsv", "details/nocall.bed", "details/reads_evidence.tsv.gz", "details/run.json",
           "work/exposure.npz", "work/planted.tsv", "xocall.log"]


def _run(argv):
    """cli.main with the report step absent, so these tests do not depend on it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(argv)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("poolsim")
    ref = random_genome({f"chr{i}": 200_000 for i in range(1, 5)}, seed=21)
    paths = simulate_pool(ref, hap_div=0.005, n_reads=600, read_len=20_000, error=0.05,
                          co_rate_per_bp=1e-5, chimera_frac=0.05, seed=4, outdir=str(d))
    sheet = d / "samples.tsv"
    sheet.write_text("sample\trole\tfile\ttech\n"
                     f"pollen\tpool\t{paths['pool']}\tont\n"
                     f"leaf\tcontrol\t{paths['control']}\tont\n"
                     f"P1\tparent1\t{paths['hap1']}\t.\n"
                     f"P2\tparent2\t{paths['hap2']}\t.\n")
    out = str(d / "out")
    rc = _run(["pool", "-r", paths["ref"], "-s", str(sheet), "-o", out, "-t", "4"])
    return dict(paths, out=out, rc=rc, dir=d)


def _truth(sim):
    t = pd.read_csv(sim["truth"], sep="\t")
    return t[t["read"].str.startswith("pool")]


def _windows(out, sample="pollen", bam=None):
    """Read name -> list of (chrom, window start, window end): the switch positions open to a crossover, per
    phase set of the markers the read covers (first marker + MIN_SIDE_BP to last marker + 1 - MIN_SIDE_BP),
    from the read's alignment and markers.bed.gz (the markers used, with their phase sets)."""
    m = pd.read_csv(os.path.join(out, "details", "markers.bed.gz"), sep="\t", skiprows=1, header=None)
    sites = {c: (g[1].to_numpy(), g[5].to_numpy()) for c, g in m.groupby(0)}
    win = {}
    with pysam.AlignmentFile(bam or os.path.join(out, "work", f"{sample}.bam")) as bf:
        for a in bf:
            if a.is_secondary or a.is_supplementary or a.is_unmapped:
                continue
            p, ps = sites.get(a.reference_name, (np.zeros(0), np.zeros(0)))
            sel = (p >= a.reference_start) & (p < a.reference_end)
            for v in np.unique(ps[sel]):
                q = p[sel & (ps == v)]
                win.setdefault(a.query_name, []).append((a.reference_name, q[0] + K.MIN_SIDE_BP,
                                                         q[-1] + 1 - K.MIN_SIDE_BP))
    return win


def _in_window(win, read, pos):
    return any(s <= pos < e for _, s, e in win.get(read, []))


def test_simulated_pool(sim):
    assert sim["rc"] == 0
    out = sim["out"]
    for f in OUTPUTS:
        assert os.path.exists(os.path.join(out, f)), f
    truth = _truth(sim)
    planted = truth[truth["kind"] == "crossover"]
    xo = model.read_crossovers(out)
    assert (xo["design"] == "pool").all() and (xo["filter"] == "PASS").all() and (xo["track"].fillna("") == "").all()
    with open(os.path.join(out, "xocall.log")) as fh:
        last = fh.read().rstrip().splitlines()[-1]
    assert last.endswith(f"done: {len(xo):,} crossover reads in {os.path.join(out, 'crossovers.tsv')}")
    assert set(xo["left_state"]) | set(xo["right_state"]) <= {"parent1", "parent2"}
    # at the rate of this pool, 1,000 cM/Mb, a read that just passes is 1,000 times as likely a crossover as not
    assert (xo["posterior"] >= 0.99).all() and (xo["lod"] > 0).all()
    called, true = set(xo["unit"]), set(planted["read"])
    assert len(true) >= 80
    # recall over the crossovers a read can show: those in its window (within MIN_SIDE_BP of the ends of a
    # read's markers a switch is not callable by design)
    win = _windows(out)
    callable_ = {r.read for r in planted.itertuples() if _in_window(win, r.read, r.pos)}
    assert len(callable_) >= 0.6 * len(true)
    recall = len(called & callable_) / len(callable_)
    precision = len(called & true) / len(called)
    assert recall >= 0.85 and precision >= 0.95
    # no conversion tract is called, wherever it lies (also at read ends)
    conv = truth[truth["kind"] == "conversion"]
    assert len(conv) >= 5 and not (set(conv["read"]) & called)
    # chimeras are set aside by the supplementary rule, never counted
    cx = tables.read_table(os.path.join(out, "details", "complex_reads.tsv"))
    chim = set(truth.loc[truth["kind"] == "chimera", "read"])
    assert not (chim & called)
    assert len(chim & set(cx.loc[cx["reason"] == "supplementary", "read"])) >= 0.8 * len(chim)
    # called intervals hold the true breakpoint, and both states match the planted haplotypes
    m = xo.merge(planted, left_on="unit", right_on="read", suffixes=("", "_t"))
    assert ((m["chrom"] == m["chrom_t"]) & (m["start"] <= m["pos"]) & (m["pos"] <= m["end"])).mean() >= 0.9
    assert ((xo["start"] <= xo["mid"]) & (xo["mid"] <= xo["end"])).all()
    assert (m["left_state"] == "parent" + m["left"].astype(str)).mean() >= 0.95
    bed = pd.read_csv(os.path.join(out, "crossovers.bed"), sep="\t", header=None)
    ok = xo[xo["filter"] == "PASS"]                     # the BED holds the calls that passed every filter
    assert sorted(zip(bed[1], bed[2])) == sorted(zip(ok["start"], ok["end"]))
    meta = model.read_meta(out)
    assert (meta.design, meta.rate_unit, meta.meioses_per_unit) == ("pool", "cM/Mb", 1)
    samples = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    pool = samples[samples["role"] == "pool"].iloc[0]
    assert meta.n_units == pool["informative_reads"] == meta.extra["informative_reads"]
    assert pool["crossover_reads"] == (xo["filter"] == "PASS").sum() == len(xo)
    assert pool["recurrent_switch_reads"] == 0 and (xo["site_reads"] >= 1).all()
    assert ((xo["site_share"] > 0) & (xo["site_share"] <= 0.5)).all()
    ex = model.Exposure.load(os.path.join(out, "work", "exposure.npz"))
    span = sum(ex.in_windows(c, np.array([0, n])).sum() for c, n in ex.chrom_sizes.items())
    # the rate is the called reads over the span and over the chance that a crossover in it is called, and so are the
    # windows: their exposure is the span times that chance
    assert pool["informative_span_bp"] == meta.extra["informative_span_bp"] and 0.85 < pool["power"] <= 1
    assert span == pytest.approx(pool["informative_span_bp"] * pool["power"], rel=1e-5)
    assert pool["called_per_mb"] == pytest.approx(1e6 * len(xo) / pool["informative_span_bp"], rel=1e-5)
    assert pool["crossovers_per_mb"] == pytest.approx(1e6 * len(xo) / span, rel=1e-5)
    assert meta.extra["cm_per_mb"] == pytest.approx(100 * 1e6 * len(xo) / span)
    assert pool["crossovers_per_mb_lower"] < pool["crossovers_per_mb"] < pool["crossovers_per_mb_upper"]
    assert pool["power_lower"] < pool["power"] < pool["power_upper"]
    # the second rate, from all reads, undecided ones too: here the same within the intervals
    assert pool["with_undecided_per_mb"] == pytest.approx(
        1e6 * pool["expected_crossovers"] / pool["informative_span_bp"], rel=1e-5)
    assert pool["crossovers_per_mb_lower"] < pool["with_undecided_per_mb"] < pool["crossovers_per_mb_upper"]
    assert any("with undecided reads" in n and "disagree" not in n for n in meta.notes)
    # reads called without a crossover, as the plantings tell: never more than the bar lets through
    assert 0 < pool["expected_false_calls"] < 1e-8 * K.CALL_RATE_CM * pool["informative_span_bp"]
    assert 0 < pool["em_iterations"] < K.EM_MAX_ITER and pool["end_switch_rate"] >= 0
    # the planted rate lies in the interval
    true = 1e6 * len(callable_) / pool["informative_span_bp"]
    assert pool["crossovers_per_mb_lower"] < true < pool["crossovers_per_mb_upper"]
    assert 0.003 < meta.extra["fitted_error"] < 0.05
    power = tables.read_table(os.path.join(out, "details", "power.tsv"))
    assert list(power.columns) == ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi",
                                   "median_width", "false_hit", "scope"]
    total, power = power.iloc[-1], power.iloc[:-1]
    assert total["chrom"] == "all" and total["scope"] == "run" and (power["scope"] == "sequence").all()
    assert total["n_planted"] == power["n_planted"].sum() and total["n_detectable"] == power["n_detectable"].sum()
    assert len(power) == 4 and (power["n_planted"] == K.PLANTED_PER_CHROM).all()
    assert (power["false_hit"] <= 0.05).all()
    # recall is not held to a set value; planted crossovers (anywhere in the reads' informative span) are
    # found as often as the simulated ones there, within binomial error
    n = total["n_detectable"]
    hits = sum(1 for r in m.itertuples() if r.start <= r.pos <= r.end and r.unit in callable_)
    real = hits / len(callable_)
    se = math.sqrt(real * (1 - real) * (1 / n + 1 / len(callable_)))
    assert total["recall_lo"] < total["recall"] < total["recall_hi"]
    assert abs(total["recall"] - real) <= 3 * se, (total["recall"], real)
    # planted.tsv: one row per planting, the same counts
    with open(os.path.join(out, "work", "planted.tsv")) as fh:
        assert fh.readline().startswith("# intervals are 0-based, half-open")
    pl = tables.read_table(os.path.join(out, "work", "planted.tsv"))
    assert list(pl.columns) == ["chrom", "pos", "detectable", "found", "start", "end", "called", "sample"]
    by = pl.groupby("chrom")[["detectable", "found"]].sum()
    assert by["detectable"].tolist() == power["n_detectable"].tolist()
    assert np.allclose(by["found"] / by["detectable"], power["recall"], rtol=1e-5)
    f = pl[pl["found"]]
    assert ((f["start"] <= f["pos"]) & (f["pos"] <= f["end"])).all() and pl.loc[~pl["found"], "start"].isna().all()
    assert np.allclose((f["end"] - f["start"]).groupby(f["chrom"]).median(), power["median_width"])


def test_control_subtracts_background(sim):
    out = sim["out"]
    meta = model.read_meta(out)
    samples = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    ctl = samples[samples["role"] == "control"].iloc[0]
    fp = ctl["crossover_reads"] / ctl["informative_span_bp"] / ctl["power"] * 1e6
    assert meta.extra["control_fp_per_Mb"] == pytest.approx(fp)        # false crossovers per Mb of span
    assert fp == pytest.approx(ctl["crossovers_per_mb"])
    raw = meta.extra["cm_per_mb"]
    assert 100 * fp < 0.1 * raw                                   # a clean control: little background
    assert meta.extra["cm_per_mb_minus_control"] == pytest.approx(max(0.0, raw - 100 * fp))
    assert not any("library chimeras" in n for n in meta.notes)
    # the expected false count covers miscalls only: library background is beyond it and measured by the control
    false_note = [n for n in meta.notes if n.startswith("the false calls expected")]
    assert len(false_note) == 1 and "measured by the control" in false_note[0] and "none given" not in false_note[0]
    # how reads are called and summed is method text, not a note; notes are sentences with numbers written out
    assert "planted into the sample's own reads" in meta.extra["methods_calls"] and not any("posterior odds" in n for n in meta.notes)
    assert all(n.endswith(".") for n in meta.notes) and not any("e+0" in n for n in meta.notes)
    assert meta.extra["parent_names"] == {"parent1": "P1", "parent2": "P2"}
    # a "control" as recombinant as the pool takes the whole rate away (floored at 0)
    bam = os.path.join(out, "work", "pollen.bam")
    out2 = str(sim["dir"] / "out_same")
    rc = _run(["pool", "-r", sim["ref"], "--pool", f"pollen={bam}", "--control", f"leaf={bam}",
               "--parent1", sim["hap1"], "--parent2", sim["hap2"], "-o", out2, "-t", "2"])
    assert rc == 0
    m2 = model.read_meta(out2)
    assert 100 * m2.extra["control_fp_per_Mb"] == pytest.approx(m2.extra["cm_per_mb"])
    assert m2.extra["cm_per_mb_minus_control"] == 0
    assert len(model.read_crossovers(out2)) == len(model.read_crossovers(out))
    # no control: the rate is reported with the plain warning
    out3 = str(sim["dir"] / "out_noctl")
    rc = _run(["pool", "-r", sim["ref"], "--pool", f"pollen={bam}",
               "--parent1", sim["hap1"], "--parent2", sim["hap2"], "-o", out3, "-t", "2"])
    m3 = model.read_meta(out3)
    assert rc == 0 and m3.extra["control_fp_per_Mb"] is None
    assert any("library chimeras" in n for n in m3.notes)
    assert any("false calls expected" in n and "none given" in n for n in m3.notes)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp("poolsmall")
    ref = random_genome({"a": 20_000, "b": 20_000}, seed=5)
    return d, ref


def test_short_reads_refused(small):
    d, ref = small
    p = simulate_pool(ref, hap_div=0.005, n_reads=1500, read_len=150, error=0.01, co_rate_per_bp=0.0,
                      chimera_frac=0.0, seed=2, outdir=str(d / "short"))
    with pytest.raises(SystemExit, match="informative span"):
        _run(["pool", "-r", p["ref"], "--pool", p["pool"], "--parent1", p["hap1"], "--parent2", p["hap2"],
              "-o", str(d / "short_out"), "-t", "2"])


def test_empty_inputs(small):
    d, ref = small
    p = simulate_pool(ref, hap_div=0.005, n_reads=60, read_len=5000, error=0.01, co_rate_per_bp=1e-4,
                      chimera_frac=0.0, seed=3, outdir=str(d / "empty"))
    out = str(d / "empty_out")
    # the same assembly for both parents: no site separates them, so nothing can be called
    rc = _run(["pool", "-r", p["ref"], "--pool", p["pool"], "--parent1", f"A={p['hap1']}",
               "--parent2", f"B={p['hap1']}", "-o", out, "-t", "2"])
    assert rc == 0
    for f in OUTPUTS:
        assert os.path.exists(os.path.join(out, f)), f
    assert len(model.read_crossovers(out)) == 0
    meta = model.read_meta(out)
    assert meta.n_units == 0 and any("no marker" in n for n in meta.notes)
    nc = pd.read_csv(os.path.join(out, "details", "nocall.bed"), sep="\t", header=None)
    assert sorted(zip(nc[0], nc[1], nc[2])) == [("a", 0, 20_000), ("b", 0, 20_000)]
    samples = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert samples["crossover_reads"].tolist() == [0]
    assert len(tables.read_table(os.path.join(out, "details", "power.tsv"))) == 0
    with gzip.open(os.path.join(out, "details", "reads_evidence.tsv.gz"), "rt") as fh:
        assert fh.read().split("\n")[0] == "sample\tread\tchrom\tkind\tpos\tallele"


def test_reads_evidence_written(sim):
    out = sim["out"]
    xo = model.read_crossovers(out)
    ev = pd.read_csv(os.path.join(out, "details", "reads_evidence.tsv.gz"), sep="\t")
    assert list(ev.columns) == ["sample", "read", "chrom", "kind", "pos", "allele"]
    assert set(ev["sample"]) == {"pollen"}
    assert set(ev["kind"]) == {"crossover", "parental"} and set(ev["allele"]) <= {1, 2}
    assert set(ev.loc[ev["kind"] == "crossover", "read"]) == set(xo["unit"])
    for r in xo.itertuples():
        e = ev[(ev["read"] == r.unit) & (ev["kind"] == "crossover")]
        assert (e["chrom"] == r.chrom).all()
        left, right = e[e["pos"] < r.start], e[e["pos"] >= r.end]
        assert len(left) == r.support_left and len(right) == r.support_right
        assert (left["allele"] == int(r.left_state[-1])).mean() > 0.8
        assert (right["allele"] == int(r.right_state[-1])).mean() > 0.8
        near = ev[(ev["kind"] == "parental") & (ev["chrom"] == r.chrom)].groupby("read")["pos"].agg(["min", "max"])
        assert ((near["min"] < r.end) & (near["max"] >= r.start)).any()     # parental neighbors drawn
    n_parental = ev.loc[ev["kind"] == "parental", "read"].nunique()
    assert 0 < n_parental <= K.EVIDENCE_NEIGHBORS * len(xo)
    # the neighbor choice: at most the cap per crossover, only reads that overlap its interval
    rng = np.random.default_rng(0)
    rs = np.arange(0, 100_000, 1000)
    re_ = rs + 20_000
    picks = pipeline.pick_neighbors(np.array([50_000, 118_000]), np.array([51_200, 118_500]), rs, re_,
                                    K.EVIDENCE_NEIGHBORS, rng)
    assert len(picks[0]) == K.EVIDENCE_NEIGHBORS and len(set(picks[0].tolist())) == K.EVIDENCE_NEIGHBORS
    assert all(rs[i] < 51_200 and re_[i] > 50_000 for i in picks[0])     # 21 reads overlap: capped at 20
    assert picks[1].tolist() == [99]                                    # only the last read overlaps


def test_chunks_and_resume(sim):
    """Chromosomes cut into stretches of about CHUNK_READS reads give the same calls as whole chromosomes;
    the alleles are cached per stretch, so a run that lost one stretch reads only that one again."""
    out = sim["out"]
    work = os.path.join(out, "work")
    out2 = str(sim["dir"] / "out_chunks")
    argv = ["pool", "-r", sim["ref"], "--pool", f"pollen={os.path.join(work, 'pollen.bam')}",
            "--control", f"leaf={os.path.join(work, 'leaf.bam')}", "--parent1", sim["hap1"],
            "--parent2", sim["hap2"], "-o", out2, "-t", "4"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(K, "CHUNK_READS", 40)                      # about 150 reads per chromosome: 4 stretches
        assert _run(argv) == 0
        caches = sorted(f for f in os.listdir(os.path.join(out2, "work")) if f.startswith("alleles.pollen."))
        assert len([f for f in caches if f.endswith(".npz")]) >= 12
        a, b = model.read_crossovers(out), model.read_crossovers(out2)
        assert list(zip(a["unit"], a["start"], a["end"])) == list(zip(b["unit"], b["start"], b["end"]))
        assert np.allclose(a["posterior"], b["posterior"], rtol=1e-3)      # at the rate, which the plantings give
        sa = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
        sb = pd.read_csv(os.path.join(out2, "samples.tsv"), sep="\t")
        counts = ["reads", "informative_reads", "crossover_reads", "complex_reads", "informative_span_bp"]
        assert sa[counts].equals(sb[counts])
        assert np.allclose(sa["expected_crossovers"], sb["expected_crossovers"], rtol=1e-6)
        ca = tables.read_table(os.path.join(out, "details", "complex_reads.tsv"))
        cb = tables.read_table(os.path.join(out2, "details", "complex_reads.tsv"))
        assert sorted(ca["read"]) == sorted(cb["read"])
        ea = pd.read_csv(os.path.join(out, "details", "reads_evidence.tsv.gz"), sep="\t")
        eb = pd.read_csv(os.path.join(out2, "details", "reads_evidence.tsv.gz"), sep="\t")
        key = lambda e: sorted(map(tuple, e.loc[e["kind"] == "crossover"].to_numpy().tolist()))
        assert key(ea) == key(eb)
        # resume: one stretch's cache lost
        lost = [f for f in caches if f.endswith(".npz")][1]
        os.remove(os.path.join(out2, "work", lost))
        assert _run(argv) == 0
        with open(os.path.join(out2, "xocall.log")) as fh:
            log = fh.read().split("xocall 0.")[-1]
        assert "pollen: reading alleles at the markers (1 of" in log and "leaf: reading alleles" not in log
        c = model.read_crossovers(out2)
        assert list(zip(c["unit"], c["start"], c["end"])) == list(zip(b["unit"], b["start"], b["end"]))


def _spy_jobs(mp, calls):
    """Record every job of a run with one thread: (function, its sequences, size of the result)."""
    for what in ("_extract", "_call_chunk", "_plant_chunk"):
        def spy(job, real=getattr(pipeline, what), what=what):
            r = real(job)
            calls.append((what, tuple(p.chrom for p in job["pieces"]), len(pickle.dumps(r))))
            return r
        mp.setattr(pipeline, what, spy)


def test_plant_once_after_last_round(sim):
    """Crossovers are planted once, after the last phase-break round (no round uses the numbers), in the
    workers on each stretch's own parental reads (_plant_chunk), which return a few numbers per planting
    whatever the number of reads. A forced phase break makes two rounds here. power.tsv lists every
    sequence, its plantings summing to the run's total."""
    calls, forced = [], []
    real_flags = pipeline.qc.site_flags

    def flags(k, p):                                   # flag the first site with 2+ reads, once
        f, m = real_flags(k, p)
        if not forced and (np.asarray(k) >= 2).any():
            f = np.zeros(len(f), bool)
            f[int(np.flatnonzero(np.asarray(k) >= 2)[0])] = True
            forced.append(1)
        return f, m

    out = str(sim["dir"] / "out_plant")
    bam = os.path.join(sim["out"], "work", "pollen.bam")
    with pytest.MonkeyPatch.context() as mp:
        _spy_jobs(mp, calls)
        mp.setattr(pipeline.qc, "site_flags", flags)
        assert _run(["pool", "-r", sim["ref"], "--pool", f"pollen={bam}", "--parent1", sim["hap1"],
                     "--parent2", sim["hap2"], "-o", out, "-t", "1"]) == 0
    assert forced
    chroms = [(f"chr{i}",) for i in range(1, 5)]
    assert [c[:2] for c in calls] == ([("_extract", c) for c in chroms] + [("_call_chunk", c) for c in chroms] * 2
                                      + [("_plant_chunk", c) for c in chroms])
    assert all(c[2] < 60 * K.PLANTED_PER_CHROM + 4096 for c in calls if c[0] == "_plant_chunk")
    pw = tables.read_table(os.path.join(out, "details", "power.tsv"))
    assert pw["chrom"].tolist() == ["chr1", "chr2", "chr3", "chr4", "all"]
    assert pw["n_planted"].tolist() == [K.PLANTED_PER_CHROM] * 4 + [4 * K.PLANTED_PER_CHROM]


def test_run_without_crossovers(tmp_path):
    """No crossover in the reads: planted ones are found all the same, since the bar does not follow the fitted rate, so
    power.tsv shows what the data could have found, and the run states the largest rate it can exclude: 3.7 over the
    informative span and the smallest chance of a call."""
    p = simulate_pool(random_genome({"c": 200_000}, seed=41), hap_div=0.005, n_reads=400, read_len=20_000, error=0.01,
                      co_rate_per_bp=0.0, chimera_frac=0.0, seed=42, outdir=str(tmp_path / "sim"))
    out = str(tmp_path / "out")
    assert _run(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", p["hap1"], "--parent2",
                 p["hap2"], "-o", out, "-t", "1"]) == 0
    assert len(model.read_crossovers(out)) == 0
    pw = tables.read_table(os.path.join(out, "details", "power.tsv"))
    assert pw["recall"].iloc[-1] > 0.8
    r = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    assert r["crossovers_per_mb"] == 0
    assert r["crossovers_per_mb_upper"] == pytest.approx(
        stats.chi2.ppf(0.975, 2) / 2 / r["informative_span_bp"] / r["power_lower"] * 1e6, rel=1e-4)
    meta = model.read_meta(out)
    assert meta.extra["cm_per_mb_upper"] == pytest.approx(100 * r["crossovers_per_mb_upper"], rel=1e-4)
    assert any(n.startswith("the rate, 0 cM/Mb (95% interval 0 to ") for n in meta.notes)
    with open(os.path.join(out, "xocall.log")) as fh:
        assert "done: 0 crossover reads in" in fh.read().splitlines()[-1]
    # summary.md and methods.md say it too, and speak of no window rates
    report.build(out)
    text, methods = ((tmp_path / "out" / f).read_text() for f in ("summary.md", "methods.md"))
    top = re.search(r"the rate is below ([\d.]+) cM/Mb \(upper end of the 95% interval\)", text)
    assert top and float(top[1]) == pytest.approx(meta.extra["cm_per_mb_upper"], rel=0.01)
    assert f"The rate is below {top[1]} cM/Mb" in methods and "window" not in methods


def _content(out, f):
    with (gzip.open if f.endswith(".gz") else open)(os.path.join(out, f), "rb") as fh:
        return fh.read()


def test_small_sequences_packed_and_resumed(tmp_path):
    """Sequences with few reads are packed whole into jobs: the BAM is opened once per job and the number of
    work files follows the number of jobs, not of sequences; a sequence with many reads keeps a job of its
    own. Every output is the same as with a job per sequence, also for sequences named 'all' and 's#3' and for a
    run that was stopped and resumed. The exposure and nocall.bed of a packed sequence are those of a run on that
    sequence alone: sharing one axis with others moves nothing (lengths are not multiples of the exposure bins)."""
    sizes = {"big": 400_123, **{f"s{i}" if i != 3 else "s#3": 30_000 + 137 * i for i in range(12)}, "all": 30_071,
             "last": 300_000}
    p = simulate_pool(random_genome(sizes, seed=31), hap_div=0.005, n_reads=700, read_len=12_000, error=0.02,
                      co_rate_per_bp=2e-5, chimera_frac=0.03, seed=32, outdir=str(tmp_path / "sim"))
    work = lambda out: os.listdir(os.path.join(out, "work"))

    def run(name, jobs, pool, calls=None, opened=None, extract=None, chroms=tuple(sizes), sites=True):
        out = str(tmp_path / name)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(K, "PACK_JOBS", jobs)
            if extract is not None:
                mp.setattr(pipeline, "_extract", extract)
            if not sites:
                mp.setattr(pipeline.qc, "site_flags", lambda k, p: (np.zeros(len(k), bool), len(k)))
            if calls is not None:
                _spy_jobs(mp, calls)
            if opened is not None:
                real = pysam.AlignmentFile
                mp.setattr(pysam, "AlignmentFile", lambda *a, **k: (opened.append(1), real(*a, **k))[1])
            assert _run(["pool", "-r", p["ref"], "--pool", f"pollen={pool}", "--parent1", p["hap1"], "--parent2",
                         p["hap2"], "--chroms", ",".join(chroms), "-o", out, "-t", "1"]) == 0
        return out

    bam = os.path.join(run("map", 4, p["pool"]), "work", "pollen.bam")
    calls, opened = {4: [], 1000: []}, {4: [], 1000: []}
    packed, single = (run(f"out{j}", j, bam, calls[j], opened[j]) for j in (4, 1000))
    packs, alone = ([c[1] for c in calls[j] if c[0] == "_extract"] for j in (4, 1000))
    assert packs[0] == ("big",) and packs[-1] == ("last",) and [c for x in packs for c in x] == list(sizes)
    assert len(packs) <= 6 and alone == [(c,) for c in sizes]
    assert len(opened[1000]) - len(opened[4]) == len(alone) - len(packs)
    files = [len([f for f in work(o) if ".pollen." in f]) for o in (packed, single)]
    assert files[0] / len(packs) == files[1] / len(alone)
    same = ["crossovers.tsv", "crossovers.bed", "details/complex_reads.tsv", "samples.tsv", "details/markers.bed.gz",
            "details/markers_dropped.bed.gz", "details/nocall.bed", "details/reads_evidence.tsv.gz"]
    assert len(model.read_crossovers(packed)) >= 40
    assert [f for f in same if _content(packed, f) != _content(single, f)] == []
    pw = tables.read_table(os.path.join(packed, "details", "power.tsv"))
    assert pw["chrom"].tolist() == [*sizes, "all"] and pw.index[pw["scope"] == "run"].tolist() == [len(sizes)]
    ex = model.Exposure.load(os.path.join(packed, "work", "exposure.npz"))
    gaps = lambda o: pd.read_csv(os.path.join(o, "details", "nocall.bed"), sep="\t", header=None, dtype={0: str})
    for i, c in enumerate(("big", "s0", "s#3", "s11", "all")):
        # without the site test: a sequence alone has a background rate of its own
        o = run(f"one{i}", 1000, bam, chroms=(c,), sites=False)
        one = model.Exposure.load(os.path.join(o, "work", "exposure.npz"))
        (a0, b0, w0), (a1, b1, w1) = ex.segments(c), one.segments(c)      # weights: times each run's chance of a call
        assert np.array_equal(a0, a1) and np.array_equal(b0, b1) and np.allclose(w0 * w1.sum(), w1 * w0.sum()), c
        a, b = (g[g[0] == c].reset_index(drop=True) for g in (gaps(packed), gaps(o)))
        assert len(a) and a.equals(b), c
    # stopped while reading alleles: the next run keeps those it has and ends with the same outputs
    done, real_extract = [], pipeline._extract

    def stop(job):
        if len(done) == 2:
            raise KeyboardInterrupt
        done.append(job)
        return real_extract(job)

    with pytest.raises(KeyboardInterrupt):
        run("stopped", 4, bam, extract=stop)
    again = []
    out = run("stopped", 4, bam, again)
    assert [c[1] for c in again if c[0] == "_extract"] == packs[2:]
    assert [f for f in [*same, "details/power.tsv", "work/planted.tsv"] if _content(packed, f) != _content(out, f)] == []


@pytest.mark.parametrize("value", ["0", "-3000", "1.5", "x"])
def test_window_below_one_refused(value, capsys):
    """A landscape window is a whole number of bp, 1 or more; anything else is refused by name."""
    with pytest.raises(SystemExit):
        cli.main(["pool", "-r", "ref.fa", "-o", "out", f"--window={value}"])
    err = capsys.readouterr().err
    assert "--window" in err and f"give a whole number of bp, 1 or more (got {value})" in err


def test_window_rounded(small):
    """The pool door sums exposure on a 1-kb grid, so a landscape window is rounded to the nearest multiple
    of EXPOSURE_BIN_BP (at least one bin), with a log line."""
    B = K.EXPOSURE_BIN_BP
    assert [pipeline._round_window(w) for w in (1500, 1499, 400, 12_345, 2000)] == [2 * B, B, B, 12 * B, 2 * B]
    d, ref = small
    p = simulate_pool(ref, hap_div=0.005, n_reads=60, read_len=5000, error=0.01, co_rate_per_bp=1e-4,
                      chimera_frac=0.0, seed=3, outdir=str(d / "window"))
    out = str(d / "window_out")
    seen = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline, "_report", lambda run, outdir, features, window: seen.append(window))
        assert _run(["pool", "-r", p["ref"], "--pool", p["pool"], "--parent1", f"A={p['hap1']}",
                     "--parent2", f"B={p['hap1']}", "-o", out, "-t", "1", "--window", "1500"]) == 0
    assert seen == [2 * B]
    with open(os.path.join(out, "xocall.log")) as fh:
        assert f"--window 1,500 bp rounded to {2 * B:,} bp" in fh.read()


def _array(i):
    return np.full(1000, i)


def test_imap_frees_results():
    """Each finished job's result is dropped by _imap once the caller moves on, so stretch results do not
    pile up until the last job is done."""
    refs = []
    for i, r in pipeline._imap(_array, list(range(6)), 2):
        assert r[0] == i
        refs.append(weakref.ref(r))
        del r
        gc.collect()
        assert all(x() is None for x in refs[:-1])


def test_exposure_bins_exact():
    """Read windows summed on the EXPOSURE_BIN_BP grid, stretch by stretch, against the exact step
    function: the same total, the same exposure in every window aligned to the grid (as all landscape
    windows are), at most one bin's worth off at each edge of other windows, and no-call stretches at
    bin resolution."""
    rng = np.random.default_rng(5)
    size = 1_234_567
    s = rng.integers(0, size - 30_000, 5000)
    e = s + rng.integers(1, 30_000, 5000)
    s[:10], e[:10] = 400_000, 400_000 + rng.integers(1, 3000, 10)       # a thin stretch with a few windows
    keep = (s < 300_000) | (s > 330_000)                                 # and a gap with none
    s, e = s[keep], e[keep]
    exact = model.Exposure({"c": size})
    exact.add("c", s, e)
    grid = {"c": np.zeros(-(-size // K.EXPOSURE_BIN_BP))}
    for part in np.array_split(np.argsort(s), 3):                        # three stretches add up
        b0, v = pipeline._bins(s[part], e[part])
        grid["c"][b0:b0 + v.size] += v
    binned = pipeline._exposure_from_bins(grid, {"c": size})
    total = (e - s).sum()
    assert binned.in_windows("c", [0, size])[0] == pytest.approx(total, rel=1e-12)
    for w in (1000, 10_000, 100_000):
        edges = np.r_[np.arange(0, size, w), size]
        assert np.allclose(binned.in_windows("c", edges), exact.in_windows("c", edges), rtol=1e-9, atol=1e-6)
    edges = np.r_[np.arange(0, size, 12_345), size]
    _, _, lv = exact.segments("c")
    off = np.abs(binned.in_windows("c", edges) - exact.in_windows("c", edges)).max()
    assert off <= 2 * K.EXPOSURE_BIN_BP * lv.max()
    nb, ne = binned.nocall(), exact.nocall()
    covered_b = sum(int(r.end - r.start) for r in nb.itertuples())
    covered_e = sum(int(r.end - r.start) for r in ne.itertuples())
    assert covered_b <= covered_e and covered_e - covered_b <= 2 * K.EXPOSURE_BIN_BP * len(ne)
