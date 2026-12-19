"""The pool door on simulated pools whose markers carry faults: markers wrong in every read, and a phase error."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pysam
import pytest
from scipy import stats

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.pool import qc
from xocall.simulate.genome import random_genome, write_fasta
from xocall.simulate.pool import simulate_pool


def _run(argv):
    """cli.main with the report step absent, so these tests do not depend on it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(argv)


def _windows(out, bam):
    """Read name -> windows (start, end) per phase set of the markers used (markers.bed.gz)."""
    m = pd.read_csv(os.path.join(out, "details", "markers.bed.gz"), sep="\t", skiprows=1, header=None)
    sites = {c: (g[1].to_numpy(), g[5].to_numpy()) for c, g in m.groupby(0)}
    win = {}
    with pysam.AlignmentFile(bam) as bf:
        for a in bf:
            if a.is_secondary or a.is_supplementary or a.is_unmapped:
                continue
            p, ps = sites.get(a.reference_name, (np.zeros(0), np.zeros(0)))
            sel = (p >= a.reference_start) & (p < a.reference_end)
            for v in np.unique(ps[sel]):
                q = p[sel & (ps == v)]
                win.setdefault(a.query_name, []).append((q[0] + K.MIN_SIDE_BP, q[-1] + 1 - K.MIN_SIDE_BP))
    return win


def _in_window(truth, win):
    xo = truth[(truth["kind"] == "crossover") & truth["read"].str.startswith("pool")]
    return {r.read for r in xo.itertuples() if any(s <= r.pos < e for s, e in win.get(r.read, []))}


def _garwood(k):
    return stats.chi2.ppf(0.025, 2 * k) / 2, stats.chi2.ppf(0.975, 2 * k + 2) / 2


@pytest.fixture(scope="module")
def bad(tmp_path_factory):
    d = tmp_path_factory.mktemp("badmarkers")
    ref = random_genome({"c1": 500_000, "c2": 500_000}, seed=41)
    p = simulate_pool(ref, hap_div=0.001, n_reads=4000, read_len=20_000, error=0.02, co_rate_per_bp=2.5e-6,
                      chimera_frac=0.0, seed=42, outdir=str(d), bad_marker_share=0.03, bad_marker_runs=(1, 3))
    out = str(d / "out")
    rc = _run(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", p["hap1"],
               "--parent2", p["hap2"], "-o", out, "-t", "4"])
    return dict(p, out=out, rc=rc, dir=d)


def test_bad_markers_dropped(bad):
    """3% of the marker sites wrong in every read (half singly, half in runs of three, 1-kb spacing): all
    are dropped, no good marker is, and the calls and the rate are those of a clean pool."""
    assert bad["rc"] == 0
    out = bad["out"]
    planted_bad = pd.read_csv(bad["bad_markers"], sep="\t")
    dropped = pd.read_csv(os.path.join(out, "details", "markers_dropped.bed.gz"), sep="\t")
    assert list(dropped.columns) == ["#chrom", "start", "end", "a1", "a2", "phase_set", "reason", "reads",
                                     "observed", "expected"]
    assert len(planted_bad) >= 20
    assert set(zip(dropped["#chrom"], dropped["start"])) == set(zip(planted_bad["chrom"], planted_bad["pos"]))
    # swapped alleles keep the allele balance, so these fall to the disagreement check
    assert (dropped["reason"] == "disagreement").all()
    assert (dropped["observed"] >= 0.8 * dropped["reads"]).all()
    assert (dropped["expected"] < 0.1 * dropped["reads"]).all()
    meta = model.read_meta(out)
    assert meta.extra["markers_dropped"] == len(planted_bad)
    assert any("markers dropped" in n for n in meta.notes)
    used = pd.read_csv(os.path.join(out, "details", "markers.bed.gz"), sep="\t", skiprows=1, header=None)
    assert not set(zip(used[0], used[1])) & set(zip(planted_bad["chrom"], planted_bad["pos"]))
    truth = pd.read_csv(bad["truth"], sep="\t")
    callable_ = _in_window(truth, _windows(out, os.path.join(out, "work", "pollen.bam")))
    xo = model.read_crossovers(out)
    called = set(xo["unit"])
    assert len(called - callable_) <= 0.05 * len(called)
    sm = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    assert len(called & callable_) / len(callable_) == pytest.approx(sm["power"], abs=0.1)
    for x in ("crossovers_per_mb", "with_undecided"):
        assert sm[x + "_lower"] <= 1e6 * len(callable_) / sm["informative_span_bp"] <= sm[x + "_upper"], x
    assert not any("wrong markers. Use" in n for n in meta.notes)


def test_bad_markers_without_check(bad):
    """The same pool with the disagreement check switched off (and the recurrent-site test, which catches
    some of the bad runs too): reads ending in a run of bad markers lean toward a crossover. Summed over all reads
    they inflate the second rate far beyond the planted one, but hardly any is called, so the rate from the calls stays
    right, and a note says which to use."""
    out = str(bad["dir"] / "nocheck")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qc, "bad_markers", lambda t, x, e: (np.zeros(len(t), bool), np.ones(len(t))))
        mp.setattr(qc, "site_flags", lambda k, p: (np.zeros(len(k), bool), len(k)))
        rc = _run(["pool", "-r", bad["ref"], "--pool", f"pollen={os.path.join(bad['out'], 'work', 'pollen.bam')}",
                   "--parent1", bad["hap1"], "--parent2", bad["hap2"], "-o", out, "-t", "4"])
    assert rc == 0
    truth = pd.read_csv(bad["truth"], sep="\t")
    callable_ = _in_window(truth, _windows(out, os.path.join(bad["out"], "work", "pollen.bam")))
    called = set(model.read_crossovers(out)["unit"])
    sm = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    true = 1e6 * len(callable_) / sm["informative_span_bp"]
    assert len(called - callable_) <= 0.05 * len(called)
    assert sm["crossovers_per_mb_lower"] <= true <= sm["crossovers_per_mb_upper"]
    assert sm["expected_crossovers"] > _garwood(len(callable_))[1] + 20 and sm["with_undecided_lower"] > true
    assert any("points to wrong markers. Use the rate from the called reads" in n for n in model.read_meta(out).notes)


@pytest.fixture(scope="module")
def phase(tmp_path_factory):
    """A pool at 200x (3,000 reads of 20 kb on 300 kb) whose parent assemblies swap haplotypes after
    150 kb: a phase error that every spanning read shows as a switch."""
    d = tmp_path_factory.mktemp("phaseerror")
    ref = random_genome({"c1": 300_000}, seed=51)
    p = simulate_pool(ref, hap_div=0.005, n_reads=3000, read_len=20_000, error=0.02, co_rate_per_bp=5e-6,
                      chimera_frac=0.0, seed=52, outdir=str(d))
    with pysam.FastaFile(p["hap1"]) as f1, pysam.FastaFile(p["hap2"]) as f2:
        h1, h2 = f1.fetch("c1"), f2.fetch("c1")
    cut = 150_000
    write_fasta({"c1": h1[:cut] + h2[cut:]}, str(d / "p1.fa"))
    write_fasta({"c1": h2[:cut] + h1[cut:]}, str(d / "p2.fa"))
    out = str(d / "out")
    rc = _run(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", str(d / "p1.fa"),
               "--parent2", str(d / "p2.fa"), "-o", out, "-t", "4"])
    return dict(p, out=out, rc=rc, cut=cut, dir=d)


def test_phase_error_flagged(phase):
    """At 200x nearly every read spanning the phase error switches there, far more than a hotspot carries:
    its reads are flagged recurrent_switch, the site is noted (a likely phase error), the phase set is
    broken there, and no PASS crossover sits at it."""
    assert phase["rc"] == 0
    out, cut = phase["out"], phase["cut"]
    xo = model.read_crossovers(out)
    flagged = xo[xo["filter"] == "recurrent_switch"]
    assert len(flagged) > 50
    assert ((flagged["start"] <= cut) & (flagged["end"] >= cut - 1)).mean() > 0.9
    assert (flagged["site_share"] > 0.5).all() and (flagged["site_reads"] >= len(flagged) * 0.5).all()
    ok = xo[xo["filter"] == "PASS"]
    assert not ((ok["start"] <= cut) & (ok["end"] >= cut)).sum() > 1
    assert (ok["site_share"] < 0.5).all()
    meta = model.read_meta(out)
    br = meta.extra["phase_breaks"]
    assert len(br) == 1 and br[0]["chrom"] == "c1" and br[0]["start"] <= cut <= br[0]["end"]
    assert br[0]["p"] < K.SITE_ALPHA / br[0]["tested"] and br[0]["switching"] > 50
    assert K.HOTSPOT_MAX_CM / 100 < br[0]["max_share"] < 0.1
    assert any("recurrent switch site" in n and "phase error" in n for n in meta.notes)
    # the site's markers form a phase set of their own, between the sets on either side
    m = pd.read_csv(os.path.join(out, "details", "markers.bed.gz"), sep="\t", skiprows=1, header=None)
    sets = [m.loc[m[1] < br[0]["start"], 5], m.loc[(m[1] >= br[0]["start"]) & (m[1] <= br[0]["end"]), 5],
            m.loc[m[1] > br[0]["end"], 5]]
    assert [x.nunique() for x in sets] == [1, 1, 1] and len({x.iloc[0] for x in sets}) == 3
    # the marker check, redone within the broken phase sets, keeps the good markers around the site
    dropped = pd.read_csv(os.path.join(out, "details", "markers_dropped.bed.gz"), sep="\t")
    assert not (abs(dropped["start"] - cut) < 10_000).any()
    sm = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    assert sm["recurrent_switch_reads"] == len(flagged) and sm["crossover_reads"] == len(ok)


def test_phase_error_rate(phase):
    """With the phase error flagged and its phase set broken, the EM count holds the planted crossovers
    in the read windows within its 95% Poisson interval."""
    out = phase["out"]
    truth = pd.read_csv(phase["truth"], sep="\t")
    callable_ = _in_window(truth, _windows(out, os.path.join(out, "work", "pollen.bam")))
    sm = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    lo, hi = _garwood(sm["expected_crossovers"])
    assert len(callable_) > 100
    assert lo <= len(callable_) <= hi, (sm["expected_crossovers"], len(callable_))
    with open(os.path.join(out, "details", "run.json")) as fh:
        assert json.load(fh)["extra"]["phase_breaks"]


def test_phase_error_not_breakable(phase):
    """If the phase sets could not be broken, the same site would be found again: the run stops there,
    keeps those reads flagged recurrent_switch and warns that they are left in the rate."""
    d, cut = phase["dir"], phase["cut"]
    out = str(d / "out_nobreak")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qc, "phase_set_breaks", lambda pos, ps, breaks: np.asarray(ps, dtype=np.int64).copy())
        rc = _run(["pool", "-r", phase["ref"], "--pool", f"pollen={os.path.join(phase['out'], 'work', 'pollen.bam')}",
                   "--parent1", str(d / "p1.fa"), "--parent2", str(d / "p2.fa"), "-o", out, "-t", "4"])
    assert rc == 0
    xo = model.read_crossovers(out)
    flagged = xo[xo["filter"] == "recurrent_switch"]
    assert len(flagged) > 50 and ((flagged["start"] <= cut) & (flagged["end"] >= cut - 1)).mean() > 0.9
    assert len(model.read_meta(out).extra["phase_breaks"]) == 1
    with open(os.path.join(out, "xocall.log")) as fh:
        log = fh.read()
    assert log.count("checking, fitting and calling again") == 1 and "left in the rate" in log
