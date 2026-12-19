"""The pool door on a simulated pool with artifacts that make only part of the spanning reads switch: two
stretches wrong in one haplotype (the individual is homozygous there, the parents say heterozygous) and one
site where 20% of the spanning reads switch, at 200x."""
import gzip
import os
import sys

import numpy as np
import pandas as pd
import pysam
import pytest
from scipy import stats

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.simulate.genome import random_genome
from xocall.simulate.pool import _reads, _Source, simulate_pool

SHORT, LONG, SITE = (100_000, 106_000), (200_000, 240_000), 400_000


def _run(argv):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        return cli.main(argv)


@pytest.fixture(scope="module")
def runm(tmp_path_factory):
    d = tmp_path_factory.mktemp("runm")
    ref = random_genome({"c2": 500_000}, seed=61)
    p = simulate_pool(ref, hap_div=0.001, n_reads=5000, read_len=20_000, error=0.02, co_rate_per_bp=1e-6,
                      chimera_frac=0.0, seed=62, outdir=str(d),
                      one_hap_segments=(("c2",) + SHORT, ("c2",) + LONG), artifact_sites=(("c2", SITE, 0.2),))
    out = str(d / "out")
    rc = _run(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--parent1", p["hap1"],
               "--parent2", p["hap2"], "-o", out, "-t", "4"])
    return dict(p, out=out, rc=rc)


def test_artifact_flips_haplotype(tmp_path):
    """The simulator's artifact flips the read's haplotype from the artifact position on, relative to
    whatever the read carries there: a crossover after it stays visible as a second switch, one before it
    leaves the artifact visible, and truth.tsv gives the haplotypes the read shows on each side of every
    event. Haplotype 1 is all A and haplotype 2 all C, so each base shows its haplotype (T and G on the
    reverse strand)."""
    L = 60_000
    rng = np.random.default_rng(81)
    src = _Source({1: {"c": np.zeros(L, np.uint8)}, 2: {"c": np.ones(L, np.uint8)}}, rng)
    truth = pd.DataFrame(_reads(src, "pool", 400, 20_000, 0.0, 5e-5, 0.0, False, str(tmp_path / "r.fq.gz"), rng,
                                (("c", 30_000, 1.0),)))
    with gzip.open(tmp_path / "r.fq.gz", "rt") as fh:
        lines = fh.read().split("\n")
    both = {"before": 0, "after": 0}
    for name, seq in zip(lines[0::4], lines[1::4]):
        b = np.frombuffer(seq.encode(), np.uint8)
        lab = np.where((b == ord("A")) | (b == ord("T")), 1, 2)
        if ((b == ord("T")) | (b == ord("G"))).any():
            lab = lab[::-1]                                     # reverse strand: back to reference order
        sw = np.flatnonzero(np.diff(lab)) + 1
        ev = truth[truth["read"] == name[1:]].sort_values("pos")
        if ev.empty:
            assert sw.size == 0
            continue
        assert sw.size == len(ev), (name, sw, ev)
        assert np.array_equal(np.diff(sw), np.diff(ev["pos"].to_numpy()))
        assert lab[0] == ev["left"].iloc[0] and lab[-1] == ev["right"].iloc[-1]
        assert (ev["right"].to_numpy()[:-1] == ev["left"].to_numpy()[1:]).all()
        if set(ev["kind"]) == {"crossover", "artifact"}:
            both["after" if ev["kind"].iloc[-1] == "crossover" else "before"] += 1
    assert both["before"] >= 10 and both["after"] >= 10, both


def _windows(out, bam):
    m = pd.read_csv(os.path.join(out, "details", "markers.bed.gz"), sep="\t", skiprows=1, header=None)
    p, ps = m[1].to_numpy(), m[5].to_numpy()
    win = {}
    with pysam.AlignmentFile(bam) as bf:
        for a in bf:
            if a.is_secondary or a.is_supplementary or a.is_unmapped:
                continue
            sel = (p >= a.reference_start) & (p < a.reference_end)
            for v in np.unique(ps[sel]):
                q = p[sel & (ps == v)]
                win.setdefault(a.query_name, []).append((q[0] + K.MIN_SIDE_BP, q[-1] + 1 - K.MIN_SIDE_BP))
    return win


def test_one_haplotype_stretches_dropped(runm):
    """Every marker of both stretches is dropped for its allele balance, and almost no other marker."""
    assert runm["rc"] == 0
    out = runm["out"]
    sites = pd.read_csv(os.path.join(out, "work", "markers.tsv.gz"), sep="\t")
    inside = sites[((sites["pos"] >= SHORT[0]) & (sites["pos"] < SHORT[1])) |
                   ((sites["pos"] >= LONG[0]) & (sites["pos"] < LONG[1]))]
    dropped = pd.read_csv(os.path.join(out, "details", "markers_dropped.bed.gz"), sep="\t")
    bal = dropped[dropped["reason"] == "allele_balance"]
    assert len(inside) >= 35 and set(inside["pos"]) <= set(bal["start"])
    assert len(dropped) - len(inside) <= 3
    assert (bal["observed"] >= 0.9 * bal["reads"]).all()
    meta = model.read_meta(out)
    assert meta.extra["markers_dropped_balance"] == len(bal)
    assert any("allele balance" in n for n in meta.notes)


def test_partial_artifact_flagged_and_rate(runm):
    """The 20% site is flagged recurrent_switch. Every flagged read is an artifact read or carries a real
    crossover inside the interval of these reads (which no rule can tell apart); the artifact reads are flagged
    as often as real crossovers in the same read windows are called (within the binomial 99% interval);
    the PASS calls left at the stretches' edges or at the site are real crossovers; the EM count holds
    the planted crossovers in the read windows within its 95% Poisson interval; and the PASS calls that
    are not planted crossovers are within the 99% Poisson bound of the expected false calls."""
    out = runm["out"]
    xo = model.read_crossovers(out)
    meta = model.read_meta(out)
    br = meta.extra["phase_breaks"]
    site = [b for b in br if b["start"] - 1500 <= SITE <= b["end"] + 1500]
    assert len(site) == 1
    flagged = xo[xo["filter"] == "recurrent_switch"]
    truth = pd.read_csv(runm["truth"], sep="\t")
    art = truth[truth["kind"] == "artifact"]
    xt = truth[(truth["kind"] == "crossover") & truth["read"].str.startswith("pool")]
    hold = flagged[(flagged["start"] <= site[0]["end"] + 1) & (flagged["end"] >= site[0]["start"] - 1)]
    at_site = set(xt["read"][(xt["pos"] >= hold["start"].median() - 1) & (xt["pos"] <= hold["end"].median() + 1)])
    assert set(flagged["unit"]) <= set(art["read"]) | at_site
    m = pd.read_csv(os.path.join(out, "work", "markers.tsv.gz"), sep="\t")["pos"].to_numpy()
    span = {}                                              # read windows before the phase set is broken
    with pysam.AlignmentFile(os.path.join(out, "work", "pollen.bam")) as bf:
        for a in bf:
            if not (a.is_secondary or a.is_supplementary or a.is_unmapped):
                q = m[(m >= a.reference_start) & (m < a.reference_end)]
                if q.size:
                    span[a.query_name] = (q[0] + K.MIN_SIDE_BP, q[-1] + 1 - K.MIN_SIDE_BP)
    inside = lambda df: {r.read for r in df.itertuples()
                         if r.read in span and span[r.read][0] <= r.pos < span[r.read][1]}
    a_in, x_in = inside(art), inside(xt)
    rate = len(x_in & set(xo["unit"])) / len(x_in)
    assert len(a_in & set(flagged["unit"])) >= stats.binom.ppf(0.005, len(a_in), rate), (len(a_in), rate)
    ok = xo[xo["filter"] == "PASS"]
    for x in (SHORT[0], SHORT[1], LONG[0], LONG[1], SITE):      # PASS calls left there are real crossovers
        near = ok[(ok["start"] <= x + 1500) & (ok["end"] >= x - 1500)]
        assert near["unit"].isin(set(xt["read"])).all(), x
    win = _windows(out, os.path.join(out, "work", "pollen.bam"))
    callable_ = {r.read for r in xt.itertuples() if any(s <= r.pos < e for s, e in win.get(r.read, []))}
    sm = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").iloc[0]
    k = sm["expected_crossovers"]
    lo, hi = stats.chi2.ppf(0.025, 2 * k) / 2, stats.chi2.ppf(0.975, 2 * k + 2) / 2
    assert lo <= len(callable_) <= hi, (k, len(callable_))
    assert (~ok["unit"].isin(set(xt["read"]))).sum() <= stats.poisson.ppf(0.99, sm["expected_false_calls"])
    assert sm["recurrent_switch_reads"] == len(flagged)
