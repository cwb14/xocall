"""xocall genomes from the command line: assemblies, existing alignments (PAF), reads and VCF; empty runs;
resuming; the minimum block from gene annotation; the clock calibrated by a family run."""
import logging
import math
import os
import time

import numpy as np
import pandas as pd
import pytest

from xocall import cli, layout, model
from xocall.genomes import _constants as K
from xocall.genomes import caller, events, pairs, pipeline
from xocall.report import tables
from xocall.run import Run
from xocall.simulate.genome import random_genome, simulate_reads, write_fasta
from xocall.simulate.genomes import mosaic_assemblies

SIZES = {c: 300_000 for c in ("c1", "c2", "c3", "c4")}
BLOCKS = {"L1": {"c1": [(0, 1), (100_000, 0), (200_000, 2)], "c2": [(0, 0), (150_000, 1)],
                 "c3": [(0, 2), (120_000, 1), (230_000, 0)], "c4": [(0, 1), (140_000, 2)]},
          "L2": {"c1": [(0, 1), (160_000, 2)], "c2": [(0, 2), (90_000, 0), (210_000, 1)],
                 "c3": [(0, 2), (180_000, 0)], "c4": [(0, 0), (70_000, 1), (200_000, 2)]}}
DIV = 0.008
PAD = 2_000            # a planted switch counts as found inside a called interval padded by 2 kb


def founder(blocks, line, chrom, pos):
    segs = blocks[line].get(chrom, [(0, 0)])
    return [f for s, f in segs if s <= pos][-1]


def separating(blocks, truth, pairs):
    """Planted switches (chrom, pos) that change the identical/divergent state of at least one pair."""
    out = set()
    for r in truth.itertuples(index=False):
        for a, b in pairs:
            if r.line not in (a, b):
                continue
            other = b if r.line == a else a
            fo = (lambda p: 0) if other == "ref" else (lambda p, o=other: founder(blocks, o, r.chrom, p))
            if (r.left == fo(r.pos - 1)) != (r.right == fo(r.pos)):
                out.add((r.chrom, int(r.pos)))
    return sorted(out)


def found(xo, sites, pad=PAD):
    return [((xo["chrom"] == c) & (xo["start"] - pad <= p) & (p <= xo["end"] + pad)).any() for c, p in sites]


def events_at(xo, sites, pad=PAD):
    """Number of called events whose interval, padded, holds each site."""
    return [int(((xo["chrom"] == c) & (xo["start"] - pad <= p) & (p <= xo["end"] + pad)).sum()) for c, p in sites]


def false_events(xo, sites, pad=PAD):
    n = 0
    for r in xo.itertuples(index=False):
        if not any(c == r.chrom and r.start - pad <= p <= r.end + pad for c, p in sites):
            n += 1
    return n


def run_cli(*argv):
    return cli.main(["genomes", *map(str, argv)])


def read_table(path):
    """A TSV after its leading '#' lines."""
    skip = 0
    with open(path) as fh:
        while fh.readline().startswith("#"):
            skip += 1
    return pd.read_csv(path, sep="\t", skiprows=skip)


def write_vcf(path, ref, lines):
    """Variants-only VCF (GT only) of lines given as {name: {chrom: seq}}; POS is 1-based."""
    names = list(lines)
    txt = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(s)}>" for c, s in ref.items()]
    txt += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names)]
    for c, s in ref.items():
        r = np.frombuffer(s.encode(), "S1")
        seqs = [np.frombuffer(lines[n][c].encode(), "S1") for n in names]
        diff = np.flatnonzero(np.any([q != r for q in seqs], axis=0) & np.isin(r, [b"A", b"C", b"G", b"T"]))
        for p in diff:
            alts = []
            gts = []
            for q in seqs:
                if q[p] == r[p]:
                    gts.append("0/0")
                    continue
                a = q[p].decode()
                if a not in alts:
                    alts.append(a)
                k = alts.index(a) + 1
                gts.append(f"{k}/{k}")
            txt.append(f"{c}\t{p + 1}\t.\t{r[p].decode()}\t{','.join(alts)}\t50\tPASS\t.\tGT\t" + "\t".join(gts))
    with open(path, "w") as fh:
        fh.write("\n".join(txt) + "\n")
    import pysam
    return pysam.tabix_index(path, preset="vcf", force=True)


@pytest.fixture(scope="module", autouse=True)
def few_plantings():
    """Planted crossovers are tested in test_genomes_power.py; here a target of 40 detectable plantings per
    pair keeps the runs short (a first round of 80, then more), each chromosome in a row of its own."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline.K, "POWER_DETECTABLE", 40)
        mp.setattr(pipeline.K, "POWER_ROW_MIN", 10)
        yield


@pytest.fixture(scope="module")
def two_lines(tmp_path_factory):
    d = tmp_path_factory.mktemp("two_lines")
    ref = random_genome(SIZES, seed=5)
    seqs, truth = mosaic_assemblies(ref, BLOCKS, DIV, seed=6)
    write_fasta(ref, str(d / "ref.fa"))
    for line in seqs:
        write_fasta({f"{line}_{c}": s for c, s in seqs[line].items()}, str(d / f"{line}.fa"))
    out = d / "out"
    code = run_cli("-r", d / "ref.fa", "--asm", d / "L1.fa", "--asm", f"L2={d / 'L2.fa'}", "-o", out, "-t", 2)
    return dict(dir=d, ref=ref, seqs=seqs, truth=truth, out=out, code=code)


def test_two_assemblies(two_lines):
    out = two_lines["out"]
    assert two_lines["code"] == 0
    for f in ("crossovers.tsv", "crossovers.bed", "details/pairs.tsv", "details/blocks.tsv.gz", "details/switches.tsv.gz", "details/tracts.tsv",
              "details/clock.tsv", "details/power.tsv", "details/nocall.bed", "details/run.json", "work/exposure.npz", "work/pair.L1__ref.npz",
              "work/pair.L2__ref.npz", "work/pair.L1__L2.npz"):
        assert os.path.exists(out / f), f
    xo = model.read_crossovers(str(out))
    pairs = [("L1", "ref"), ("L2", "ref"), ("L1", "L2")]
    sites = separating(BLOCKS, two_lines["truth"], pairs)
    assert len(sites) == 11
    hit = found(xo, sites)
    assert sum(hit) >= 0.85 * len(sites)
    assert false_events(xo, sites) <= 0.1 * len(xo)
    # planted crossovers lie at least one minimum block apart: each found one is one event, never split
    assert all(n == 1 for n in events_at(xo, sites) if n)
    psw = tables.read_table(str(out / "details" / "switches.tsv.gz"))
    assert set(psw["event_id"]) == set(xo["event_id"]) and set(psw["pair"]) <= {"L1|ref", "L2|ref", "L1|L2"}
    # lineages: a crossover on one line's branch is shown by that line's two pairs and carries its name; one
    # shown by a single pair (the third founder hides it from the other) is not forced into a lineage
    def at(chrom, pos):
        m = (xo["chrom"] == chrom) & (xo["start"] - PAD <= pos) & (pos <= xo["end"] + PAD)
        return xo[m].iloc[0]
    assert at("c1", 100_000).lineage == "L1" and at("c1", 100_000)["filter"] == "PASS"
    assert at("c2", 90_000).lineage == "L2" and at("c2", 90_000).pairs == "L2|ref,L1|L2"
    # L1 recombines between two founders that both differ from the reference: L1|ref and L2|ref stay
    # divergent (uninformative), only L1|L2 switches, so L1 or L2
    c3 = at("c3", 120_000)
    assert c3["filter"] == "PASS" and c3.pairs == "L1|L2" and c3.lineage == "unresolved"
    assert c3.lineage_candidates == "L1;L2" and c3.n_pairs_uninformative == 2
    assert c3.unresolved_reason == "several splits fit"
    assert set(xo["filter"]) <= {"PASS", "inconsistent_pairs"}
    # every unresolved lineage says why, in the table, the log and run.json
    named = xo["lineage"] != "unresolved"
    assert (xo.loc[named, "unresolved_reason"] == "").all()
    why = xo.loc[~named, "unresolved_reason"].value_counts().to_dict()
    assert len(why) and set(why) <= set(events.REASONS)
    meta = model.read_meta(str(out))
    by = meta.extra["n_unresolved_by_reason"]
    assert list(by) == list(events.REASONS) and {k: v for k, v in by.items() if v} == why
    assert sum(v for k, v in by.items() if k != events.NO_SPLIT) == meta.extra["n_pass_unresolved"]
    for name, p in meta.extra["pairs"].items():
        assert {"note", "n_eff", "stretches", "mosaic_lod_min", "status"} <= set(p) and p["status"] == "called"
        assert p["fold_at_least"] in (True, False) and p["note"] == ""          # no note: empty in both tables
        assert meta.extra["calibration"][name]["calibration"] == "not calibrated"
    assert meta.extra["calibration_run"]["calibration"] == "not calibrated"
    with open(out / "details" / "pairs.tsv") as fh:
        rows = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#")]
    assert {r[rows[0].index("note")] for r in rows[1:]} == {""}
    # the interval (calibrated LOD drop) holds the core (1.5-LOD), and the header says what each is
    assert ((xo["start"] <= xo["core_start"]) & (xo["core_start"] < xo["core_end"])
            & (xo["core_end"] <= xo["end"])).all()
    with open(out / "crossovers.tsv") as fh:
        head = fh.readline()
    assert head.startswith("# intervals are 0-based, half-open") and "core_start, core_end" in head
    assert "not calibrated" in head and "LOD drop 3" in head
    # said plainly where users read: the notes (so summary.md) and methods.md (through run.json)
    said = [x for x in meta.notes if x.startswith("Switch intervals were not calibrated")]
    assert len(said) == 1 and "Switch intervals were not calibrated" in (out / "summary.md").read_text()
    assert "not calibrated" in meta.extra["methods_intervals"]
    with open(out / "xocall.log") as fh:
        text = fh.read()
    for k, v in why.items():
        assert k == events.NO_SPLIT or f"{v:,} {k}" in text
    n_pass = int((xo["filter"] == "PASS").sum())
    assert text.rstrip().splitlines()[-1].endswith(f"done: {n_pass:,} distinct crossovers in "
                                                   f"{os.path.join(str(out), 'crossovers.tsv')}")
    # crossovers.bed: the same 0-based half-open intervals as crossovers.tsv
    bed = pd.read_csv(out / "crossovers.bed", sep="\t", header=None, names=["chrom", "start", "end", "name", "score"])
    ok = xo[xo["filter"] == "PASS"]                     # the BED holds the calls that passed every filter
    assert bed["start"].tolist() == ok["start"].tolist() and bed["end"].tolist() == ok["end"].tolist()
    assert (bed["end"] > bed["start"]).all() and bed["name"].tolist() == ok["event_id"].tolist()
    pt = read_table(out / "details" / "pairs.tsv")
    assert pt["pair"].tolist() == ["L1|ref", "L2|ref", "L1|L2"] and pt["called"].all()
    assert (pt["switches"] > 0).all()
    assert list(pt.columns) == pipeline.PAIR_COLUMNS
    assert (pt["mosaic_lod"] >= 3).all()                       # a pair is called only from LOD 3
    assert (pt["status"] == "called").all() and (pt["n_eff"] > 10).all() and (pt["stretches"] >= 5).all()
    assert pt["note"].isna().all()                             # none rests on few stretches
    # the contrast of the two rates and its interval, as the caller measured it
    assert ((pt["fold_lo"] <= pt["fold"]) & (pt["fold"] <= pt["fold_hi"]) & (pt["fold_lo"] >= K.MIN_FOLD)).all()
    for _, r in pt.iterrows():
        p = meta.extra["pairs"][r["pair"]]
        assert [round(r[k], 3) for k in ("fold", "fold_lo", "fold_hi")] == \
            [round(float(f"{p[k]:.6g}"), 3) for k in ("fold", "fold_lo", "fold_hi")]
    # 40 plantings per pair and chromosome are too few to calibrate the intervals: LOD drop 3
    assert (pt["drop_identical"] == K.SUPPORT_LOD_FALLBACK).all() and (pt["calibration"] == "not calibrated").all()
    assert (pt["drop_divergent"] == K.SUPPORT_LOD_FALLBACK).all()
    assert ((pt["coverage_core"] <= pt["coverage"]) & (pt["coverage"] <= 1)).all()
    blocks = tables.read_table(str(out / "details" / "blocks.tsv.gz"))
    assert list(blocks.columns) == ["chrom", "pair", "unit", "start", "end", "state", "n_snv", "callable", "rate",
                                    "lod", "extent", "prob",
                                    "filter"]
    with np.load(out / "work" / "pair.L1__ref.npz") as z:
        assert {"c1|pos", "c1|cs", "c1|ce"} <= set(z.files)
        assert np.all(np.diff(z["c1|pos"]) > 0) and z["c1|cs"].size == z["c1|ce"].size
    assert meta.design == "genomes" and meta.rate_unit == "distinct crossovers per callable Mb"
    assert meta.meioses_per_unit is None and meta.extra["callable"] == "measured"
    assert meta.extra["min_block"] == 20_000
    assert {"tracks", "pairs", "events", "outputs", "power"} <= set(meta.extra["peak_memory_mb"])
    ex = model.Exposure.load(str(out / "work" / "exposure.npz"))
    s, e, w = ex.segments("c1")
    assert set(np.unique(w)) <= {0.0, 1.0} and ((e - s)[w > 0]).sum() > 250_000     # union, weight 1
    with open(out / "details" / "power.tsv") as fh:
        head = fh.readline()
    assert head.startswith("# found: a new switch") and "own call" in head
    pw = tables.read_table(str(out / "details" / "power.tsv"))
    assert list(pw.columns) == ["pair", "chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi",
                                "interval_coverage", "interval_coverage_lo", "interval_coverage_hi", "median_width",
                                "false_hit", "n_detectable_any", "recall_any", "recall_any_lo", "recall_any_hi",
                                "n_planted_any", "scope"]
    # each pair planted in rounds until 40 were detectable (the fixture's target), shared by callable length:
    # a row per chromosome; the last row is the run's, its counts the sums
    pw["n_planted_any"] = pd.to_numeric(pw["n_planted_any"])
    seq, last = pw.iloc[:-1], pw.iloc[-1]
    assert (seq["scope"] == "sequence").all() and (last["pair"], last["chrom"], last["scope"]) == ("all", "all", "run")
    for k in ("n_planted", "n_detectable", "n_detectable_any", "n_planted_any"):
        assert last[k] == seq[k].sum()
    planting = meta.extra["planting"]
    for p, x in planting.items():
        rows = seq[seq["pair"] == p]
        assert x["planted"] == rows["n_planted_any"].sum() and x["detectable"] == rows["n_detectable"].sum()
        assert x["reached"] and x["detectable"] >= 40 and x["rounds"] >= 1 and rows["n_planted_any"].sum() >= 80
        assert len(list((out / "work" / "pairs").glob(f"{p.replace('|', '__')}.*.power.tsv"))) == x["rounds"]
    assert not any("ceiling" in n for n in meta.notes)
    assert last["recall_lo"] <= last["recall"] <= last["recall_hi"]
    tr = tables.read_table(str(out / "details" / "tracts.tsv"))
    assert set(tr["pair"]) <= {"L1|ref", "L2|ref", "L1|L2"} and len(tr) > 0
    inner = tr[tr["interior"]]
    assert inner["left_event"].isin(xo["event_id"]).all() and inner["right_event"].isin(xo["event_id"]).all()
    ck = tables.read_table(str(out / "details" / "clock.tsv"))
    assert ck["pair"].tolist()[-1] == "all"
    assert ck.set_index("pair").loc["all", "breakpoints"] == (xo["filter"] == "PASS").sum()
    assert "pairs called: 3 of 3" in text


def test_resume_skips_alignment(two_lines):
    out = two_lines["out"]
    before = model.read_crossovers(str(out))
    d = two_lines["dir"]
    assert run_cli("-r", d / "ref.fa", "--asm", d / "L1.fa", "--asm", f"L2={d / 'L2.fa'}", "-o", out, "-t", 2) == 0
    with open(out / "xocall.log") as fh:
        text = fh.read()
    assert "reusing finished step 'asm_to_paf.L1.paf'" in text and "reusing finished step 'asm_to_paf.L2.paf'" in text
    assert "reusing finished step 'track.L1'" in text and "reusing finished step 'pair.L1__ref'" in text
    after = model.read_crossovers(str(out))
    assert after[["chrom", "start", "end", "lineage"]].equals(before[["chrom", "start", "end", "lineage"]])


def test_changed_caller_redoes_the_pairs(two_lines, monkeypatch):
    """The checkpoint of a pair carries the caller's model version: after the caller changes, a rerun in
    the same folder calls the pairs again instead of reusing their old results."""
    out, d = two_lines["out"], two_lines["dir"]
    seen = os.path.getsize(out / "xocall.log")
    monkeypatch.setattr(pipeline.K, "CALLER_MODEL", pipeline.K.CALLER_MODEL + 1)
    assert run_cli("-r", d / "ref.fa", "--asm", d / "L1.fa", "--asm", f"L2={d / 'L2.fa'}", "-o", out, "-t", 2) == 0
    with open(out / "xocall.log") as fh:
        text = fh.read()[seen:]
    assert "reusing finished step 'track.L1'" in text
    assert "step 'pair.L1__ref': inputs or parameters changed, redoing it" in text
    assert "reusing finished step 'pair.L1__ref'" not in text


def test_changed_track_building_redoes_the_tracks(two_lines, monkeypatch):
    """The mask and every track carry the track model's version in their checkpoint key (not the package
    version): after track building changes, a rerun rebuilds them; the alignments are kept."""
    out, d = two_lines["out"], two_lines["dir"]
    seen = os.path.getsize(out / "xocall.log")
    monkeypatch.setattr(pipeline.K, "TRACK_MODEL", pipeline.K.TRACK_MODEL + 1)
    assert run_cli("-r", d / "ref.fa", "--asm", d / "L1.fa", "--asm", f"L2={d / 'L2.fa'}", "-o", out, "-t", 2) == 0
    with open(out / "xocall.log") as fh:
        text = fh.read()[seen:]
    assert "reusing finished step 'asm_to_paf.L1.paf'" in text
    for step in ("mask", "track.L1", "track.L2"):
        assert f"step '{step}': inputs or parameters changed, redoing it" in text


def test_changed_power_scoring_redoes_the_power(two_lines, monkeypatch):
    """The power table of a pair carries the version of how plantings are scored: after the scoring
    changes, a rerun measures the power again; the pairs are kept."""
    out, d = two_lines["out"], two_lines["dir"]
    args = ("-r", d / "ref.fa", "--asm", d / "L1.fa", "--asm", f"L2={d / 'L2.fa'}", "-o", out, "-t", 2)
    assert run_cli(*args) == 0                                  # the folder up to date with the present code
    seen = os.path.getsize(out / "xocall.log")
    monkeypatch.setattr(pipeline.K, "POWER_MODEL", pipeline.K.POWER_MODEL + 1)
    assert run_cli(*args) == 0
    with open(out / "xocall.log") as fh:
        text = fh.read()[seen:]
    assert "reusing finished step 'pair.L1__ref'" in text
    for step in ("power.L1__ref.1", "power.L2__ref.1", "power.L1__L2.1"):
        assert f"step '{step}': inputs or parameters changed, redoing it" in text


def test_finished_pairs_survive_an_interrupt(two_lines, tmp_path, monkeypatch):
    """A run that stops while calling pairs keeps every pair finished before it stopped: the rerun reuses
    those and calls the rest."""
    d, aln = two_lines["dir"], two_lines["out"] / "work" / "aln"
    out = tmp_path / "out"
    args = ("-r", d / "ref.fa", "--paf", f"L1={aln / 'L1.paf'}", "--paf", f"L2={aln / 'L2.paf'}", "-o", out, "-t", 1)
    call = pipeline.pairs.call_pair

    def stop_at_third(tag, *a, **k):
        if tag == "L1|L2":
            raise RuntimeError("stopped")
        return call(tag, *a, **k)
    monkeypatch.setattr(pipeline.pairs, "call_pair", stop_at_third)
    with pytest.raises(RuntimeError, match="stopped"):
        run_cli(*args)
    assert os.path.exists(out / "work" / "pair.L1__ref.done") and os.path.exists(out / "work" / "pair.L2__ref.done")
    assert not os.path.exists(out / "work" / "pair.L1__L2.done")
    monkeypatch.setattr(pipeline.pairs, "call_pair", call)
    seen = os.path.getsize(out / "xocall.log")
    assert run_cli(*args) == 0
    with open(out / "xocall.log") as fh:
        text = fh.read()[seen:]
    assert "reusing finished step 'pair.L1__ref'" in text and "reusing finished step 'pair.L2__ref'" in text
    assert "calling 1 pair(s) of haplotypes" in text


def wait_for(path, limit):
    """True once path exists; False after limit seconds without it."""
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 >= limit:
            return False
        time.sleep(0.05)
    return True


def test_each_job_is_marked_when_it_finishes(tmp_path):
    """Worker jobs: each one is handed back (its checkpoint marked) as soon as it finishes, not after the
    slowest: the first job waits for a file written only once the other two were handed back. Results come
    back in job order."""
    run = Run(str(tmp_path / "o"), "genomes", False)
    flag, seen = tmp_path / "flag", []

    def on_done(i, res):
        seen.append(i)
        if {1, 2} <= set(seen):
            flag.touch()
    got = pipeline._run_jobs(run, wait_for, [(str(flag), 60), (str(tmp_path / "x"), 0), (str(tmp_path / "y"), 0)], 2,
                             on_done=on_done)
    assert seen[-1] == 0 and sorted(seen) == [0, 1, 2] and got == [True, False, False]


def fail_or_finish(flag, path):
    """Worker job: without a path, write flag and fail; with one, wait for flag, then half a second, then
    write path and return it."""
    if path is None:
        open(flag, "w").close()
        raise RuntimeError("job failed")
    wait_for(flag, 60)
    time.sleep(0.5)
    open(path, "w").close()
    return path


def test_jobs_finishing_after_a_failure_are_marked(tmp_path):
    """Worker jobs that finish after another job failed are still handed back (their checkpoints marked),
    then the failure is raised."""
    run = Run(str(tmp_path / "o"), "genomes", False)
    flag, seen = str(tmp_path / "flag"), []
    jobs = [(flag, None), (flag, str(tmp_path / "a")), (flag, str(tmp_path / "b"))]
    with pytest.raises(RuntimeError, match="job failed"):
        pipeline._run_jobs(run, fail_or_finish, jobs, 3, on_done=lambda i, res: seen.append(i))
    assert sorted(seen) == [1, 2] and os.path.exists(tmp_path / "a") and os.path.exists(tmp_path / "b")


def test_planting_stops_at_the_ceiling_and_says_so(two_lines, tmp_path, monkeypatch):
    """A pair whose detectable plantings fall short of the target when the ceiling is reached stops there,
    and the notes (so summary.md) and the log say how precise its recall is; a rerun reuses every round."""
    monkeypatch.setattr(K, "POWER_DETECTABLE", 1000)
    monkeypatch.setattr(K, "POWER_PLANTS_MAX", 50)
    d, aln = two_lines["dir"], two_lines["out"] / "work" / "aln"
    out = tmp_path / "out"
    args = ("-r", d / "ref.fa", "--paf", f"L1={aln / 'L1.paf'}", "--paf", f"L2={aln / 'L2.paf'}", "-o", out, "-t", 2)
    assert run_cli(*args) == 0
    meta = model.read_meta(str(out))
    for x in meta.extra["planting"].values():
        assert x["planted"] == 50 and x["rounds"] == 1 and not x["reached"] and x["detectable"] < 1000
    said = [n for n in meta.notes if n.startswith("Planted crossovers stopped at the ceiling of 50 per pair")]
    assert len(said) == 1 and "recall to +-" in said[0] and "pair L1|ref" in said[0]
    assert said[0] in (out / "summary.md").read_text() and said[0] in (out / "xocall.log").read_text()
    before = (out / "details" / "power.tsv").read_text()
    assert run_cli(*args) == 0
    assert (out / "details" / "power.tsv").read_text() == before
    assert "reusing finished step 'power.L1__ref.1'" in (out / "xocall.log").read_text()


def test_intervals_calibrated_on_planted_crossovers(two_lines, tmp_path, monkeypatch):
    """With enough planted junctions each pair gets its own LOD drop, the smallest at which 95% of one half
    of its found junctions lie inside the interval, measured on the other half; the switch intervals and
    the events are made at that drop, the 1.5-LOD core kept beside them."""
    monkeypatch.setattr(K, "CALIBRATION_MIN_JUNCTIONS", 10)
    d, aln = two_lines["dir"], two_lines["out"] / "work" / "aln"
    out = tmp_path / "out"
    assert run_cli("-r", d / "ref.fa", "--paf", f"L1={aln / 'L1.paf'}", "--paf", f"L2={aln / 'L2.paf'}", "-o", out,
                   "-t", 2) == 0
    pt = read_table(out / "details" / "pairs.tsv").set_index("pair")
    meta = model.read_meta(str(out))
    run = meta.extra["calibration_run"]
    alike = run["pairs_differ_p"] >= K.CALIBRATION_DIFFER_P
    labels = {"run", "pair", "pair, at least run", "run (too few planted junctions of its own)"}
    assert (pt["calibration"] == "run").all() if alike else set(pt["calibration"]) <= labels
    assert run["calibration"] == "run"
    for side in ("drop_identical", "drop_divergent"):
        assert pt[side].isin(power_grid()).all() and (not alike or (pt[side] == run[side]).all())
    assert run["n_choose"] >= 10 and run["coverage_lo"] <= run["coverage"] <= run["coverage_hi"]
    assert abs(run["miss_identical"] + run["miss_divergent"] - (1 - run["coverage"])) < 1e-9
    for name, c in meta.extra["calibration"].items():
        assert c["drop_identical"] == pt.loc[name, "drop_identical"] and c["n_measure"] >= 5
        assert c["drop_divergent"] == pt.loc[name, "drop_divergent"]
        assert abs(c["coverage"] - pt.loc[name, "coverage"]) < 1e-6
    psw = tables.read_table(str(out / "details" / "switches.tsv.gz"))
    assert ((psw["start"] <= psw["core_start"]) & (psw["core_end"] <= psw["end"])).all()
    for name, g in psw.groupby("pair"):
        r = pipeline._load(str(out / "work" / "pairs" / f"{name.replace('|', '__')}.pkl"))
        want = pipeline.power.switch_intervals(r.units, r.blocks, r.switches, 20_000,
                                               pt.loc[name, "drop_identical"], pt.loc[name, "drop_divergent"])
        assert g["start"].tolist() == want["start"].tolist() and g["end"].tolist() == want["end"].tolist()
        assert g["core_start"].tolist() == want["core_start"].tolist()
    with open(out / "xocall.log") as fh:
        text = fh.read()
    assert "switch intervals: LOD drop" in text and "on the identical side" in text and "not calibrated" not in text
    # every planted junction, for the figure: found ones with their switch at the pair's drop and its core
    pl = tables.read_table(str(out / "work" / "planted.tsv"))
    pw = read_table(out / "details" / "power.tsv")
    pw = pw[pw["scope"] != "run"]
    # the detectable ones only (the others are counted in power.tsv)
    assert list(pl.columns) == pipeline.PLANTED_COLUMNS and len(pl) == pw["n_detectable"].sum()
    assert pl["detectable"].all() and set(pl["use"]) == {"choose", "measure"}
    f = pl[pl["found"]]
    assert ((f["start"] <= f["core_start"]) & (f["core_end"] <= f["end"])).all()
    assert pl[~pl["found"]]["start"].isna().all()
    for name, g in f.groupby("pair"):
        m = g[g["use"] == "measure"]
        inside = ((m["start"] <= m["pos"]) & (m["pos"] < m["end"])).mean()
        assert abs(inside - pt.loc[name, "coverage"]) < 1e-6


def test_events_take_the_calibrated_intervals(two_lines, tmp_path, monkeypatch):
    """Switches and events carry the intervals at the calibrated drops, not the cores: with drops above the
    core's (forced here, 3 on the identical side and 5 on the divergent side), every switch of switches.tsv
    is the pair's interval at those drops and a crossover shown by one pair has its switch's interval."""
    real = pipeline.power.calibrate

    def wider(tables):
        cal, run = real(tables)
        for x in list(cal.values()) + [run]:
            x.update(drop_identical=3.0, drop_divergent=5.0)
        return cal, run
    monkeypatch.setattr(pipeline.power, "calibrate", wider)
    d, aln = two_lines["dir"], two_lines["out"] / "work" / "aln"
    out = tmp_path / "out"
    assert run_cli("-r", d / "ref.fa", "--paf", f"L1={aln / 'L1.paf'}", "--paf", f"L2={aln / 'L2.paf'}", "-o", out,
                   "-t", 2) == 0
    psw = tables.read_table(str(out / "details" / "switches.tsv.gz"))
    for name, g in psw.groupby("pair"):
        r = pipeline._load(str(out / "work" / "pairs" / f"{name.replace('|', '__')}.pkl"))
        want = pipeline.power.switch_intervals(r.units, r.blocks, r.switches, 20_000, 3.0, 5.0)
        assert g["start"].tolist() == want["start"].tolist() and g["end"].tolist() == want["end"].tolist()
    assert ((psw["start"] < psw["core_start"]) | (psw["end"] > psw["core_end"])).mean() > 0.5
    xo = model.read_crossovers(str(out)).set_index("event_id")
    assert len(xo) == psw["event_id"].nunique() > 5
    for eid, g in psw.groupby("event_id"):                   # the intersection of its switches, or their hull
        smax, emin = g["start"].max(), g["end"].min()
        want = (smax, emin) if smax < emin else (g["start"].min(), g["end"].max())
        assert (xo.loc[eid, "start"], xo.loc[eid, "end"]) == want


def test_planted_table_keeps_whole_positions(tmp_path):
    """Positions of planted junctions on long chromosomes are written as whole numbers; a junction that joins
    two places of one state is left out (counted in power.tsv only)."""
    n = len(power_grid()) - 1
    jt = pipeline.power._junction_table([
        ("c1", 0, 0, 276_071_800, 12_000_003, "right", True, True, 1.5, 1.5, 1.5, 276_071_200, 276_072_300,
         ",".join(["276071200"] + ["276070100"] * n), ",".join(["276072300"] + ["276073400"] * n)),
        ("c1", 1, 1, 276_500_001, 9, "left", True, False, np.nan, np.nan, np.nan, None, None, "", ""),
        ("c1", 2, 0, 276_600_001, 5, "both", False, False, np.nan, np.nan, np.nan, None, None, "", "")])
    cal = {"A|ref": dict(drop_identical=2.0, drop_divergent=K.SUPPORT_LOD, calibration="run")}
    pl = pipeline._planted_table({"A|ref": jt}, cal)
    pipeline._write_tsv(pl, str(tmp_path / "p.tsv"), ["x"])
    back = tables.read_table(str(tmp_path / "p.tsv"))
    # the identical side is on the right: the end at the identical side's drop, the start at the other's
    assert back.loc[0, ["pos", "start", "end", "core_start", "core_end"]].tolist() == \
        [276_071_800, 276_071_200, 276_073_400, 276_071_200, 276_072_300]
    assert back.loc[1, "pos"] == 276_500_001 and back.loc[1, ["start", "core_start"]].isna().all()
    assert back["source"].tolist() == [12_000_003, 9] and back["detectable"].all()
    assert back["use"].tolist() == ["choose", "measure"]


def power_grid():
    return [float(x) for x in pipeline.power.drops()]


def cannot_tell(monkeypatch):
    """Make the caller answer "cannot tell" (a reference too short to tell) for every pair it would call."""
    real = caller.valley

    def fake(units, W=K.WINDOW_BP, chroms=None):
        v, info = real(units, W, chroms)
        if info["bimodal"]:
            info.update(bimodal=False, cannot_tell=True, reason="cannot tell whether this pair is a mosaic of "
                        "identical and divergent stretches: the reference sequences are too short")
            v = float("nan")
        return v, info
    monkeypatch.setattr(caller, "valley", fake)


def test_pairs_the_caller_cannot_tell(two_lines, tmp_path, monkeypatch):
    """Pairs the caller cannot tell are not called and say why (pairs.tsv, summary). With --call-uncertain
    they are called, marked uncertain in pairs.tsv and in their events, and the log, run.json and summary
    state what is assumed."""
    cannot_tell(monkeypatch)
    d, aln = two_lines["dir"], two_lines["out"] / "work" / "aln"
    args = ["-r", d / "ref.fa", "--paf", f"L1={aln / 'L1.paf'}", "--paf", f"L2={aln / 'L2.paf'}", "-t", 1]
    assert run_cli(*args, "-o", tmp_path / "no") == 0
    pt = read_table(tmp_path / "no" / "details" / "pairs.tsv")
    assert (pt["status"] == "cannot tell").all() and not pt["called"].any()
    assert pt["reason"].str.startswith("cannot tell").all()
    with open(tmp_path / "no" / "summary.md") as fh:
        text = fh.read()
    assert all(f"Pair {p} was not called: cannot tell" in text for p in pt["pair"])
    out = tmp_path / "yes"
    assert run_cli(*args, "-o", out, "--call-uncertain") == 0
    pt = read_table(out / "details" / "pairs.tsv")
    assert (pt["status"] == "uncertain").all() and pt["called"].all() and pt["reason"].str.startswith("cannot").all()
    xo = model.read_crossovers(str(out))
    assert len(xo) > 5 and xo["uncertain"].all()
    meta = model.read_meta(str(out))
    said = [n for n in meta.notes if "--call-uncertain" in n]
    assert len(said) == 1 and "one interbreeding population" in said[0]
    assert "short pieces" in said[0] and "differ too little" in said[0]          # both cases the caller cannot tell
    assert all(meta.extra["pairs"][p]["status"] == "uncertain" for p in pt["pair"])
    with open(out / "xocall.log") as fh:
        assert layout.point(said[0]) in fh.read()
    with open(out / "summary.md") as fh:
        assert layout.point(said[0]) in fh.read()


def test_call_uncertain_help_names_both_cases():
    import argparse
    ap = argparse.ArgumentParser()
    pipeline.add_arguments(ap)
    text = " ".join(ap.format_help().split())
    assert "short pieces" in text and "differ too little" in text


def _blocky(L, blk, sd, mean, seed):
    """Divergent everywhere: SNV rate log-normal (SD sd log10) between blocks of blk bp, no identical part."""
    rng = np.random.default_rng(seed)
    rates = [mean * 10 ** rng.normal(0, sd) for _ in range(L // blk)]
    pos = [rng.integers(k * blk, (k + 1) * blk, rng.poisson(r * blk)) for k, r in enumerate(rates)]
    return np.unique(np.concatenate(pos)).astype(np.int64)


def _pieces(L, pos, bp):
    """One sequence of L bp on a reference in pieces of bp, each a reference sequence of its own."""
    from xocall.intervals import iv_cum
    out = []
    for k, a in enumerate(range(0, L, bp)):
        e = min(L, a + bp)
        s_, e_ = np.array([0]), np.array([e - a])
        out.append(pairs.Unit(f"ctg{k}", str(k), s_, e_, iv_cum(s_, e_), e - a, pos[(pos >= a) & (pos < e)] - a))
    return out


def test_caller_calls_what_it_cannot_tell_only_when_asked():
    """The caller's own verdict: a genome divergent everywhere with 1-Mb rate blocks, on a reference in
    100-kb pieces, cannot be told from a mosaic; asked to, the caller calls it and keeps its reason. The
    same genome in one piece is no mosaic, and asking changes nothing."""
    L = 20_000_000
    pos = _blocky(L, 1_000_000, 0.5, 2e-3, seed=5)
    no = pairs._call_units("ctg_ref", _pieces(L, pos, 100_000), 20_000, 3.0, False)
    yes = pairs._call_units("ctg_ref", _pieces(L, pos, 100_000), 20_000, 3.0, False, call_uncertain=True)
    assert not no.called and no.params["cannot_tell"] and no.reason.startswith("cannot tell")
    assert yes.called and yes.params["cannot_tell"] and yes.reason.startswith("cannot tell") and len(yes.blocks)
    one = pairs._call_units("chr_ref", _pieces(L, pos, L), 20_000, 3.0, False, call_uncertain=True)
    assert not one.called and not one.params["cannot_tell"] and "cannot tell" not in one.reason


def test_paf_input(two_lines, tmp_path):
    """Alignments a user already holds (minimap2 -c --cs PAF) give the same crossovers as the assemblies."""
    d, out = two_lines["dir"], two_lines["out"]
    new = tmp_path / "from_paf"
    assert run_cli("-r", d / "ref.fa", "--paf", f"L1={out / 'work' / 'aln' / 'L1.paf'}",
                   "--paf", f"L2={out / 'work' / 'aln' / 'L2.paf'}", "-o", new, "-t", 2) == 0
    a = model.read_crossovers(str(out))
    b = model.read_crossovers(str(new))
    cols = ["chrom", "start", "end", "unit", "lineage", "filter"]
    assert a[cols].equals(b[cols])


def test_single_line_reads(tmp_path):
    ref = random_genome(SIZES, seed=11)
    seqs, truth = mosaic_assemblies(ref, {"L1": BLOCKS["L1"]}, DIV, seed=12)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    simulate_reads(seqs["L1"], depth=15, length=150, error=0.002, seed=13, path=str(tmp_path / "L1.fq.gz"))
    out = tmp_path / "out"
    assert run_cli("-r", tmp_path / "ref.fa", "--reads", tmp_path / "L1.fq.gz", "-o", out, "-t", 2) == 0
    xo = model.read_crossovers(str(out))
    sites = separating({"L1": BLOCKS["L1"]}, truth, [("L1", "ref")])
    assert len(sites) == 4
    assert sum(found(xo, sites)) >= 0.85 * len(sites)
    assert false_events(xo, sites) <= 0.1 * max(len(xo), 1)
    # one line against the reference: no third haplotype orients a crossover, so every one is unresolved
    assert (xo["filter"] == "PASS").all() and (xo["lineage"] == "unresolved").all()
    assert (xo["lineage_candidates"] == "L1;ref").all() and (xo["unresolved_reason"] == "equal split").all()
    with open(out / "xocall.log") as fh:
        text = fh.read()
    assert "0 assigned to one lineage" in text and f"{len(xo):,} unresolved ({len(xo):,} equal split)" in text
    pt = read_table(out / "details" / "pairs.tsv").set_index("pair")
    assert list(pt.index) == ["L1|ref", "L1|L1"]
    assert pt.loc["L1|ref", "called"] and pt.loc["L1|L1", "type"] == "within sample"
    assert not pt.loc["L1|L1", "called"] and len(str(pt.loc["L1|L1", "reason"])) > 10   # an inbred line


def test_vcf_input(tmp_path):
    ref = random_genome(SIZES, seed=21)
    seqs, truth = mosaic_assemblies(ref, BLOCKS, DIV, seed=22)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    vcf = write_vcf(str(tmp_path / "lines.vcf"), ref, seqs)
    out = tmp_path / "out"
    assert run_cli("-r", tmp_path / "ref.fa", "--vcf", vcf, "-o", out, "-t", 2) == 0
    xo = model.read_crossovers(str(out))
    sites = separating(BLOCKS, truth, [("L1", "ref"), ("L2", "ref"), ("L1", "L2")])
    assert sum(found(xo, sites)) >= 0.85 * len(sites)
    assert false_events(xo, sites) <= 0.1 * len(xo)
    meta = model.read_meta(str(out))
    assert meta.extra["callable"] == "assumed"
    assert sum("assumed" in n for n in meta.notes) == 1


def test_names_that_look_like_numbers_or_na(tmp_path):
    """A chromosome named NA and lines named 001 and 2.10 keep their names in every table, also when a rerun
    reads its finished steps back (power counts, junction tables)."""
    ref = random_genome(SIZES, seed=21)
    seqs, _ = mosaic_assemblies(ref, BLOCKS, DIV, seed=22)
    rename = {"c1": "NA"}
    ref = {rename.get(c, c): v for c, v in ref.items()}
    seqs = {{"L1": "001", "L2": "2.10"}[n]: {rename.get(c, c): v for c, v in x.items()} for n, x in seqs.items()}
    write_fasta(ref, str(tmp_path / "ref.fa"))
    vcf = write_vcf(str(tmp_path / "lines.vcf"), ref, seqs)
    out = tmp_path / "out"
    for _ in range(2):                                       # the second run reads its finished steps back
        assert run_cli("-r", tmp_path / "ref.fa", "--vcf", vcf, "-o", out, "-t", 2) == 0
    xo = model.read_crossovers(str(out))
    assert "NA" in set(xo["chrom"]) and xo["chrom"].map(type).eq(str).all()
    names = {p for ps in xo["pairs"] for p in ps.split(",")}
    assert names <= {"001|ref", "2.10|ref", "001|2.10"}
    assert xo["track"].isin(["001", "2.10", "ref", events.UNRESOLVED]).all()
    assert {"001", "2.10"} & set(xo["track"])
    pw = tables.read_table(str(out / "details" / "power.tsv"))
    assert "NA" in set(pw["chrom"]) and {"001|ref", "2.10|ref"} <= set(pw["pair"])
    jt = pipeline.power.read_junctions(str(out / "work" / "pairs" / "001__ref.1.junctions.tsv.gz"))
    assert "NA" in set(jt["chrom"])
    pt = tables.read_table(str(out / "details" / "pairs.tsv"))
    assert set(pt["pair"]) == {"001|ref", "2.10|ref", "001|2.10"}


def test_reference_gaps_are_masked(tmp_path):
    """A 50-kb run of N in the reference inside a divergent stretch: a VCF lists no variant there, but the
    run is not callable, so it makes no identical block and no switch."""
    sizes = {c: 600_000 for c in ("c1", "c2", "c3")}
    ref = random_genome(sizes, seed=31)
    ref["c1"] = ref["c1"][:200_000] + "N" * 50_000 + ref["c1"][250_000:]
    blocks = {"L1": {"c1": [(0, 1), (400_000, 0)], "c2": [(0, 0), (300_000, 1)], "c3": [(0, 1), (250_000, 0)]}}
    seqs, truth = mosaic_assemblies(ref, blocks, DIV, seed=32)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    vcf = write_vcf(str(tmp_path / "L1.vcf"), ref, seqs)
    out = tmp_path / "out"
    assert run_cli("-r", tmp_path / "ref.fa", "--vcf", vcf, "-o", out, "-t", 2) == 0
    bl = tables.read_table(str(out / "details" / "blocks.tsv.gz"))
    c1 = bl[bl["chrom"] == "c1"]
    assert not ((c1["state"] == "I") & (c1["start"] < 250_000) & (c1["end"] > 200_000)).any()
    xo = model.read_crossovers(str(out))
    near = (xo["chrom"] == "c1") & (xo["start"] < 255_000) & (xo["end"] > 195_000)
    assert not near.any()
    assert all(found(xo, [("c1", 400_000), ("c2", 300_000), ("c3", 250_000)]))
    nc = pd.read_csv(out / "details" / "nocall.bed", sep="\t", header=None, names=["chrom", "start", "end", "reason"])
    assert ((nc["chrom"] == "c1") & (nc["start"] <= 200_000) & (nc["end"] >= 250_000)).any()
    touching = (nc["chrom"].shift() == nc["chrom"]) & (nc["start"] == nc["end"].shift())
    assert not touching.any()                                  # touching stretches are merged


def test_empty_inputs(tmp_path):
    """Two lines identical to the reference (a few private SNVs, no mosaic): every pair is skipped with its
    reason, no crossovers, and the run still finishes with every table."""
    ref = random_genome(SIZES, seed=41)
    seqs, _ = mosaic_assemblies(ref, {"L1": {}, "L2": {}}, DIV, seed=42, private=2e-4)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    for line in seqs:
        write_fasta({f"{line}_{c}": s for c, s in seqs[line].items()}, str(tmp_path / f"{line}.fa"))
    out = tmp_path / "out"
    assert run_cli("-r", tmp_path / "ref.fa", "--asm", tmp_path / "L1.fa", "--asm", tmp_path / "L2.fa",
                   "-o", out, "-t", 2) == 0
    with open(out / "crossovers.tsv") as fh:
        head = fh.read().splitlines()
    assert head[0].startswith("#") and head[1].split("\t")[:3] == ["chrom", "start", "end"] and len(head) == 2
    pt = read_table(out / "details" / "pairs.tsv")
    assert len(pt) == 3 and not pt["called"].any()
    assert not (pt["mosaic_lod"] >= 3).any()                    # below LOD 3, or NA where never computed
    reasons = pt["reason"].tolist()
    assert all(isinstance(r, str) and len(r) > 10 for r in reasons)
    meta = model.read_meta(str(out))
    with open(out / "xocall.log") as fh:
        text = fh.read()
    for pair, r in zip(pt["pair"], reasons):
        assert r in text
        assert any(pair in n and r in n for n in meta.notes)
    for f in ("details/pairs.tsv", "details/blocks.tsv.gz", "details/tracts.tsv", "details/clock.tsv", "details/power.tsv", "details/nocall.bed", "work/exposure.npz"):
        assert os.path.exists(out / f), f
    assert tables.read_table(str(out / "details" / "blocks.tsv.gz")).empty


def test_min_block_from_genes(tmp_path):
    """--features with genes: the minimum block is the 99th percentile of gene length (GFF3 is 1-based,
    closed: 101..200 is 100 bp). Too few genes: the default."""
    gff = tmp_path / "genes.gff3"
    with open(gff, "w") as fh:
        fh.write("##gff-version 3\n")
        for i in range(1, 201):
            fh.write(f"c1\t.\tgene\t101\t{100 + 100 * i}\t.\t+\t.\tID=g{i}\n")
            fh.write(f"c1\t.\texon\t101\t{150 + 100 * i}\t.\t+\t.\tParent=g{i}\n")
        fh.write("other\t.\tgene\t1\t900000\t.\t+\t.\tID=far\n")
    lengths = 100 * np.arange(1, 201)
    assert pipeline.gene_length_quantile([str(gff)], ["c1"]) == int(math.ceil(np.quantile(lengths, 0.99)))
    small = tmp_path / "few.gff3"
    with open(small, "w") as fh:
        fh.write("c1\t.\tgene\t1\t500\t.\t+\t.\tID=g\n")
    assert pipeline.gene_length_quantile([str(small)], ["c1"]) is None


def test_map_calibrates_clock(tmp_path):
    """--map: the mean cM/Mb of a family run (PASS crossovers per observing meiosis and Mb) becomes the
    recombination rate per bp per generation: 1 cM/Mb = 1e-8."""
    fam = tmp_path / "fam"
    os.makedirs(fam / "work")
    ex = model.Exposure({"c1": 2_000_000})
    ex.add("c1", [0], [2_000_000], weight=50.0)        # 50 meioses observe 2 Mb
    ex.save(str(fam / "work" / "exposure.npz"))
    xo = model.empty_crossovers()
    rows = [dict(chrom="c1", start=10_000 * i, end=10_000 * i + 100, mid=10_000 * i + 50, width=100,
                 design="family", unit=f"o{i}", track="parent1", left_state="a", right_state="b",
                 support_left=5, support_right=5, lod=5.0, filter="PASS" if i < 40 else "low_support",
                 event_id=f"x{i}") for i in range(45)]
    model.write_crossovers(pd.concat([xo, pd.DataFrame(rows)]), str(fam))
    model.write_meta(model.RunMeta(design="family", cross="f1", n_units=25, meioses_per_unit=2.0,
                                   rate_unit="cM/Mb", chrom_sizes={"c1": 2_000_000}), str(fam))
    cm_mb, r = pipeline.rec_rate_from_run(str(fam))
    assert math.isclose(cm_mb, 100 * 40 / 100.0)       # 40 crossovers / (50 meioses x 2 Mb) = 0.4 M/Mb
    assert math.isclose(r, cm_mb * 1e-8)
    gen = tmp_path / "gen"
    os.makedirs(gen)
    model.write_meta(model.RunMeta(design="genomes", cross=None, n_units=1, meioses_per_unit=None,
                                   rate_unit="distinct crossovers per callable Mb", chrom_sizes={}), str(gen))
    with pytest.raises(SystemExit, match="family or pool"):
        pipeline.rec_rate_from_run(str(gen))


def test_bad_names_fail_plainly(tmp_path):
    ref = random_genome({"c1": 50_000}, seed=1)
    write_fasta(ref, str(tmp_path / "ref.fa"))
    write_fasta({"x": ref["c1"]}, str(tmp_path / "a.fa"))
    with pytest.raises(SystemExit, match="reserved"):
        run_cli("-r", tmp_path / "ref.fa", "--asm", f"ref={tmp_path / 'a.fa'}", "-o", tmp_path / "o")
    with pytest.raises(SystemExit, match=r"\|"):
        run_cli("-r", tmp_path / "ref.fa", "--asm", f"a|b={tmp_path / 'a.fa'}", "-o", tmp_path / "o2")


def test_phase_switches_are_mirrored_switches_of_two_haplotypes():
    """A switch error in a phased column exchanges its haplotypes D.1 and D.2 from one place on: both switch
    there against the same genome, in opposite directions, and only those events are flagged. A crossover
    both inherited (where they are identical) turns them the same way; a switch of one of them alone, a pair
    with another genome, or their own pair is not a phase error."""
    from xocall.genomes.pipeline import _phase_switches
    rows = [("c1", "D.1|ref", 49_000, 50_500, "D>I", "xo1"), ("c1", "D.2|ref", 49_500, 50_200, "I>D", "xo2"),
            ("c1", "L|D.1", 49_000, 50_100, "I>D", "xo3"), ("c1", "D.2|L", 50_000, 51_000, "D>I", "xo3"),
            ("c1", "D.1|ref", 120_000, 121_000, "I>D", "xo4"), ("c1", "D.2|ref", 120_200, 120_800, "I>D", "xo4"),
            ("c1", "D.1|ref", 200_000, 201_000, "I>D", "xo5"), ("c1", "D.1|D.2", 200_000, 201_000, "D>I", "xo5"),
            ("c2", "D.2|ref", 200_100, 200_900, "D>I", "xo6"), ("c1", "D.2|L", 300_000, 301_000, "I>D", "xo7"),
            ("c1", "D.1|ref", 300_000, 301_000, "D>I", "xo8")]
    psw = pd.DataFrame(rows, columns=["chrom", "pair", "start", "end", "ori", "event_id"])
    assert _phase_switches(psw, {"D": ("D.1", "D.2")}, 20_000) == {"D": {"xo1", "xo2", "xo3"}}
    assert _phase_switches(psw, {}, 20_000) == {}


def test_the_default_log_keeps_per_pair_detail_for_verbose(two_lines, tmp_path, capfd, monkeypatch):
    """Without -v the screen shows how many pairs were called and one line on the switch intervals; each
    pair's fit, its intervals and its plantings appear with -v (and always in xocall.log). Enough plantings
    to calibrate the intervals."""
    monkeypatch.setattr(K, "POWER_DETECTABLE", 1000)
    d = two_lines["dir"]
    capfd.readouterr()
    assert run_cli("-r", d / "ref.fa", "--asm", d / "L1.fa", "-o", tmp_path / "o", "-t", 2) == 0
    screen = capfd.readouterr().err
    assert "pairs called: 1 of 1" in screen
    assert len([x for x in screen.splitlines() if "] switch intervals:" in x]) == 1
    for detail in ("[L1|ref]", "switch intervals of", "switch intervals as written", "planted per pair"):
        assert detail not in screen, detail
    with open(tmp_path / "o" / "xocall.log") as fh:
        text = fh.read()
    assert "[L1|ref]" in text and "switch intervals as written" in text and "planted per pair" in text


def test_the_work_folder_keeps_only_what_resuming_and_the_report_read(two_lines):
    """A finished run keeps no copy of reference pieces (made only to measure an assembly's divergence), its
    planting tables (read when a run resumes) are compressed, and work/planted.tsv holds the detectable
    plantings the report reads."""
    work = two_lines["out"] / "work"
    names = [str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()]
    assert not [n for n in names if n.endswith("divergence_pieces.fa")]
    assert [n for n in names if n.endswith(".junctions.tsv.gz")] and not [n for n in names if n.endswith(".tsv")
                                                                         and "junctions" in n]
    assert tables.read_table(str(work / "planted.tsv"))["detectable"].all()


def test_a_pair_with_more_than_two_levels_is_cautioned():
    """Many flagged switches, or too few of the others expected to be real, give a caution; a few flagged ones do not."""
    from xocall.genomes.pairs import PairResult

    def said(n, flagged, lo, hi=1.0):
        return pipeline._many_levels(PairResult("A|ref", True, "", dict(flagged=flagged, precision_lo=lo, precision_hi=hi),
                                                pd.DataFrame(), pd.DataFrame(index=range(n)), []))
    assert said(0, 0, None) == said(100, 0, 0.99) == said(100, 10, 0.9) == ""
    assert "40 of its 100 switches" in said(100, 40, 0.95) and "between about 95% and 100%" in said(100, 40, 0.95)
    assert "more than two levels" in said(100, 2, 0.8) and "None is left" in said(6, 6, None)
    assert said(3, 0, 0.1) == "it has only 3 switches, too few to say what share are crossovers since a recent ancestor"
    assert "The other 5: too few to say" in said(8, 3, 0.1) and "4 of its 8" in said(8, 4, 0.1)


def test_a_clean_pair_is_not_said_to_have_flagged_switches():
    """A pair with none of its switches flagged whose range of real switches starts below MIN_PRECISION: the caution
    says what the range is and does not speak of switches flagged."""
    from xocall.genomes.pairs import PairResult
    r = PairResult("L2|ref", True, "", dict(flagged=0, precision_lo=0.7, precision_hi=1.0), pd.DataFrame(),
                   pd.DataFrame(index=range(4)), [])
    said = pipeline._many_levels(r)
    assert said and "flagged" not in said.replace("none of its 4 switches is flagged", "")
    assert "0 of its" not in said and "The other 4" not in said
    assert said.startswith("none of its 4 switches is flagged") and "between about 70% and 100%" in said


def test_the_range_of_real_switches_of_a_run():
    """The pairs count by their passing switches; a pair without any does not count."""
    from xocall.genomes.pairs import PairResult

    def pair(n, flagged, lo, hi):
        return PairResult("p", True, "", dict(flagged=flagged, precision_lo=lo, precision_hi=hi), pd.DataFrame(),
                          pd.DataFrame(index=range(n)), [])
    called = dict(a=pair(40, 10, 0.6, 1.0), b=pair(10, 0, 1.0, 1.0), c=pair(5, 5, None, None))
    assert np.allclose(pipeline._run_real(called), [0.7, 1.0])
    assert "between about 70% and 100%" in pipeline._methods_filter(called)
    assert pipeline._run_real(dict(c=called["c"])) is None and pipeline._methods_filter({}) == pipeline.METHOD_FILTER


def test_a_run_without_shared_ancestry_says_so(tmp_path):
    """Two unrelated genomes: the summary opens with what that means, counts the long stretches with few SNVs, and gives
    no other reason for the empty windows."""
    ref = random_genome({"c1": 3_000_000}, seed=5)
    rng = np.random.default_rng(6)
    rate = np.repeat(5e-3 * 10 ** rng.normal(0, 0.4, 30), 100_000)          # SNV rate drawn anew every 100 kb
    rate[700_000:860_000] = 1e-5
    seq = np.frombuffer(ref["c1"].encode(), dtype=np.uint8).copy()
    at = np.flatnonzero(rng.random(seq.size) < rate)
    seq[at] = np.frombuffer(b"ACGT", dtype=np.uint8)[(np.searchsorted(np.frombuffer(b"ACGT", dtype=np.uint8), seq[at]) +
                                                     rng.integers(1, 4, at.size)) % 4]
    seqs = {"L1": {"c1": seq.tobytes().decode()}}
    write_fasta(ref, str(tmp_path / "ref.fa"))
    write_fasta(seqs["L1"], str(tmp_path / "L1.fa"))
    assert run_cli("-r", tmp_path / "ref.fa", "--asm", tmp_path / "L1.fa", "-o", tmp_path / "out", "-t", 2) == 0
    text = (tmp_path / "out" / "summary.md").read_text()
    assert "- No recent shared ancestry found between L1 and the reference: xocall genomes needs lines that share long " \
           "identical stretches. 1 stretch of 100 kb or more holds under a tenth of their typical SNV rate" in text
    assert text.index("No recent shared ancestry") < text.index("0 distinct historical crossovers")
    for wrong in ("observed too thinly", "no markers", "Recombination clock", "not available"):
        assert wrong not in text
    assert "Pair L1|ref was not called" in text and "Lines that share recent ancestry" in text


def test_help_names_reads_depth_and_the_minimum_block(capsys):
    with pytest.raises(SystemExit):
        run_cli("--help")
    text = " ".join(capsys.readouterr().out.split())
    for said in ("PacBio HiFi or Nanopore", "read lengths", "About 5x is enough", "within-sample pair NAME|NAME",
                 "99th percentile of their length", "20000 bp"):
        assert said in text, said
