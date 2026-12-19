"""The chance of a call window by window (pool/windows.py): taken from the plantings of a window, borrowed from the run
where these are few, and carried with its uncertainty into window rates and the test for hot and cold windows."""
import os

import numpy as np
import pandas as pd
import pytest

from xocall import cli, model
from xocall.biology import hotspots, landscape
from xocall.pool import _constants as K
from xocall.pool import power, windows
from xocall.report import figure_compare, pipeline, tables
from xocall.simulate.genome import random_genome
from xocall.simulate.pool import simulate_pool

W = 100_000


def test_windows_borrow_in_proportion():
    """Windows that differ keep their own share when it rests on many plantings and move to the run's share the fewer they
    have; one without plantings gets the run's share and the spread between windows as its interval. Windows that do not
    differ all get the run's share, with a narrow interval."""
    rng = np.random.default_rng(1)
    p = np.tile([0.9, 0.5], 40)
    d = np.full(80, 200)
    d[:6] = [2000, 2000, 20, 20, 2, 0]
    c = np.round(d * p).astype(int)
    c[4] = 0
    t = windows.local(c, d, 0.7)
    assert list(t.columns) == windows.COLUMNS and t["n_planted"].tolist() == d.tolist()
    far = (t["chance"] - 0.7).abs()
    assert far[0] > 0.19 and far[1] > 0.19 and 0.1 < far[2] < far[0] and 0.1 < far[3] < far[1]
    assert t["chance"][5] == pytest.approx(0.7, abs=0.01) and t["chance_lo"][5] < 0.5 and t["chance_hi"][5] > 0.85
    assert 0.2 < t["chance"][4] < 0.7                                 # two plantings, none called: a step, not all the way
    assert (t["chance_lo"] < t["chance"]).all() and (t["chance"] < t["chance_hi"]).all()
    assert t["exposure_rsd"][0] < t["exposure_rsd"][2] < t["exposure_rsd"][5]
    same = windows.local(rng.binomial(100, 0.7, 80), np.full(80, 100), 0.7)
    assert (same["chance"] - 0.7).abs().max() < 0.05 and same["exposure_rsd"].max() < 0.07
    every = windows.local([5, 0], [5, 0], 1.0)
    assert every["chance"].between(0.8, 1).all() and (every["exposure_rsd"] > 0).all()


def test_interval_of_the_chance_covers():
    """Over windows whose chances spread like those of real pools, the 95% intervals hold the true chance in 95%."""
    rng = np.random.default_rng(2)
    held = []
    for _ in range(40):
        p = rng.beta(4, 2, 50)
        d = rng.poisson(20, 50)
        c = rng.binomial(d, p)
        t = windows.local(c, d, c.sum() / d.sum())
        held.append(((t["chance_lo"] <= p) & (p <= t["chance_hi"])).mean())
    assert 0.92 < np.mean(held) < 0.98


def _false_regions(rng, p, mean, runs, rsd=True, hot=None):
    """Simulated flat pools of windows with chances p and `mean` calls on average: the share of runs in which any window is
    called hot or cold; with hot, the share in which that window, at 5 times the mean rate, is called hot."""
    n, span = 0, np.full(p.size, mean / p.mean())
    for _ in range(runs):
        rate = np.ones(p.size)
        if hot is not None:
            rate[hot] = 5
        calls = rng.poisson(span * p * rate)
        d = rng.poisson(power.numbers(calls.sum())[0] / p.size / 2, p.size)
        c = rng.binomial(d, p)
        t = windows.local(c, d, c.sum() / d.sum())
        land = pd.DataFrame({"chrom": "c", "start": np.arange(p.size) * W, "end": np.arange(1, p.size + 1) * W, "count": calls,
                             "exposure": span * t["chance"], "evaluable": True, **({windows.RSD: t[windows.RSD]} if rsd else {})})
        call = hotspots.window_tests(land)["call"]
        n += call.iloc[hot] == "hot" if hot is not None else call.isin(["hot", "cold"]).any()
    return n / runs


def test_flat_pools_show_no_regions():
    """Flat rate, the chance of a call 0.93 and 0.46 in turn: at most 5% of 200 pools show any hot or cold window (and
    three standard errors), where a test that takes the chances for certain shows more. A window at 5 times the mean rate
    is found, also where markers are sparse."""
    p = np.tile([0.93, 0.46], 50)
    share = _false_regions(np.random.default_rng(3), p, 20, 200)
    assert share <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 200)
    assert _false_regions(np.random.default_rng(3), p, 20, 200, rsd=False) > share
    for hot in (0, 1):
        assert _false_regions(np.random.default_rng(4), p, 20, 40, hot=hot) > 0.9


def _run(path, called=True):
    """A finished pool run of one 2-Mb sequence covered by 1,000 reads: the calls of 40 crossovers per window, of which 0.9
    are called in even windows and 0.45 in odd ones, and 200 plantings per window called at the same shares."""
    d = str(path)
    os.makedirs(os.path.join(d, "work"))
    n, rng = 20, np.random.default_rng(5)
    chance = np.where(np.arange(n) % 2, 0.45, 0.9)
    k = np.round(40 * chance).astype(int)
    start = np.concatenate([i * W + rng.integers(0, W - 10, c) for i, c in enumerate(k)])
    xo = pd.DataFrame({"chrom": "c", "start": start, "end": start + 10, "mid": start + 5, "width": 10, "design": "pool",
                       "unit": [f"r{i}" for i in range(start.size)], "track": "pool", "left_state": "parent1",
                       "right_state": "parent2", "support_left": 9, "support_right": 9, "lod": 9.0, "filter": "PASS",
                       "event_id": [f"e{i}" for i in range(start.size)], "sample": "a", "posterior": 0.99})
    model.write_crossovers(xo, d)
    ex = model.Exposure({"c": n * W, "bare": 50_000})
    ex.add("c", [0], [n * W], 1000 * chance.mean())
    ex.save(os.path.join(d, "work", "exposure.npz"))
    pos = np.repeat(np.arange(n) * W, 200) + np.tile(np.arange(200) * (W // 200), n)
    hit = np.tile(np.arange(200) / 200, n) < np.repeat(chance, 200)
    pl = pd.DataFrame({"chrom": "c", "pos": pos, "detectable": True, "found": hit, "start": np.where(hit, pos, -1),
                       "end": np.where(hit, pos + 10, -1), "called": hit, "sample": "a"})
    with open(os.path.join(d, "work", "planted.tsv"), "w") as fh:
        fh.write("# rows\n")
        pl[[*pl.columns] if called else [*pl.columns][:6]].to_csv(fh, sep="\t", index=False)
    pd.DataFrame({"sample": ["a"], "role": "pool", "informative_span_bp": n * W * 1000, "crossover_reads": start.size,
                  "expected_crossovers": start.size, "crossovers_per_mb": start.size / 1350, "power": chance.mean(),
                  "power_lower": 0.66, "power_upper": 0.69}).to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    model.write_meta(model.RunMeta(design="pool", cross=None, n_units=1000, meioses_per_unit=1, rate_unit="cM/Mb",
                                   chrom_sizes={"c": n * W, "bare": 50_000}, inputs={}, tools={}, notes=[],
                                   extra=dict(cm_per_mb=40.0, cm_per_mb_lower=33.0, cm_per_mb_upper=45.0, power=0.675,
                                              with_undecided_cm_per_mb=41.0, informative_span_bp=n * W * 1000)), d)
    return d


def test_report_uses_the_chance_of_each_window(tmp_path):
    """Even and odd windows with the same true rate (40 per 100 Mb) and half the chance in the odd ones: the report gives
    them one rate, no region, the chance and the plantings of each window with their description, and a comparison reads
    the same landscape. A run made before the calls of the plantings were recorded keeps the chance of the whole run."""
    d = _run(tmp_path / "new")
    run = pipeline.compute_run(d, window=W)
    pipeline.write_run(run)
    land = tables.read_table(os.path.join(d, "landscape.tsv"))
    c = land[land["chrom"] == "c"]
    rate = c["rate"].to_numpy(float)
    assert np.allclose(rate, 40, rtol=0.05) and not len(run["hot"]) and not len(run["cold"])
    assert c["n_planted"].eq(200).all() and np.allclose(c["chance"].astype(float), np.tile([0.9, 0.45], 10), atol=0.02)
    assert (c["rate_lo"] < 40).all() and (c["rate_hi"] > 40).all()
    with open(os.path.join(d, "landscape.tsv")) as fh:
        head = "".join(x for x in fh if x.startswith("#"))
    assert all(x in head for x in (windows.COLUMNS))
    assert np.allclose(figure_compare.relative_landscape(pipeline.load_run(d))["rate"].dropna(),
                       pd.to_numeric(land["rate"], errors="coerce").dropna(), rtol=1e-4)
    gmap = run["map"]
    assert gmap["cM"].max() == pytest.approx(40 * 2, rel=0.03)
    text, methods = ((tmp_path / "new" / f).read_text() for f in ("summary.md", "methods.md"))
    assert "chance of a call in each window (4" in text and "corrected by the same share" not in text
    assert "beta-binomial" in methods and "With undecided reads" in methods
    for old in ("sum of every informative read", "confidently called", "exact Poisson 95%", "exact Poisson test"):
        assert old not in methods, old
    assert ";" not in methods and ":" not in methods
    old = pipeline.compute_run(_run(tmp_path / "old", called=False), window=W)
    assert windows.RSD not in old["landscape"].columns and old["landscape"]["rate"].max() > 50


def test_windows_with_few_markers_are_evaluated(tmp_path):
    """A window read as deeply as the others is evaluated even where a call is less than half as likely: what is left out is
    sequence with few reads. Where no window is so, the table is landscape.compute's on the corrected exposure."""
    d = _run(tmp_path / "a")
    path = os.path.join(d, "work", "planted.tsv")
    t = tables.read_table(path)
    odd = (t["pos"] // W) == 7
    rows = np.flatnonzero(odd & t["called"])
    t.loc[rows[20:], "called"] = False
    t.to_csv(path, sep="\t", index=False)
    ex, background = model.Exposure.load(os.path.join(d, "work", "exposure.npz")), 0.5
    run = {"crossovers": model.read_crossovers(d), "exposure": ex, "meta": model.read_meta(d), "work": os.path.join(d, "work"),
           "samples": pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t")}
    land, seen = windows.compute(run, W, background)
    plain = landscape.compute(run["crossovers"], seen, run["meta"], W, background=background)
    assert land["chance"][7] < 0.2 and not plain["evaluable"][7] and land["evaluable"][7] and land["rate"][7] > 100
    ok = plain["evaluable"]
    assert ok.sum() == 19
    for c in ("count", "count_raw", "exposure", "rate", "rate_raw"):
        assert np.allclose(land[c][ok], plain[c][ok]), c
    assert (land["rate_lo"][ok] <= plain["rate_lo"][ok]).all() and (land["rate_hi"][ok] >= plain["rate_hi"][ok]).all()


def test_windows_of_whole_chromosomes(tmp_path):
    """Where the window is longer than the chromosomes the report speaks of whole chromosomes, not of windows of that
    length, and of no test for hot and cold regions."""
    d = _run(tmp_path / "whole")
    pipeline.write_run(pipeline.compute_run(d, window=10_000_000))
    text, methods = ((tmp_path / "whole" / f).read_text() for f in ("summary.md", "methods.md"))
    assert "10 Mb" not in text + methods and "windows of a whole chromosome" in methods
    assert "each window is a whole chromosome" in text and "Windows were not tested" in methods
    assert "two-sided" not in methods and "80% power" not in methods


def test_interval_covers_the_uncertain_chance():
    """The interval of a window rate adds the uncertainty of the window's chance to that of its count; with no call, the
    upper limit is taken at the smallest chance."""
    land = pd.DataFrame({"rate": [10.0, 0.0], "rate_lo": [8.0, 0.0], "rate_hi": [12.0, 4.0]})
    ch = pd.DataFrame({"n_planted": 9, "chance": [0.5, 0.5], "chance_lo": [0.25, 0.25], "chance_hi": [0.75, 0.75],
                       windows.RSD: 0.2})
    s = pd.DataFrame({"role": ["pool"], "power": [0.6], "power_lower": [0.6], "power_upper": [0.6],
                      "informative_span_bp": [1.0]})
    t = windows.widen(land, ch, s)
    assert t["rate_hi"][1] == pytest.approx(8.0) and t["rate_lo"][1] == 0
    assert t["rate_hi"][0] == pytest.approx(10 * np.exp(np.hypot(np.log(1.2), np.log(2))))
    assert t["rate_lo"][0] == pytest.approx(10 * np.exp(-np.hypot(np.log(1.25), np.log(1.5))))


def test_plantings_follow_the_calls():
    """Twice as many plantings as calls once these pass the standard number, in all and in one sequence, so that every
    window has its part; they are shared by span."""
    assert power.numbers(10) == (K.PLANTED_TOTAL, K.PLANTED_PER_CHROM)
    assert power.numbers(10_000) == (20_000, 20_000)
    got = power.allocate({"a": 3e8, "b": 1e8}, np.random.default_rng(1), *power.numbers(10_000))
    assert got == {"a": 15_000, "b": 5000}


def test_run_records_plantings_and_control_calls(tmp_path):
    """A pool and a control that is as recombinant: work/planted.tsv holds the plantings of the pool with their calls, the
    crossover reads of the control are written to their own table, and the report corrects window by window."""
    p = simulate_pool(random_genome({"c": 300_000}, seed=81), hap_div=0.006, n_reads=500, read_len=12_000, error=0.01,
                      co_rate_per_bp=1e-5, chimera_frac=0.0, seed=82, outdir=str(tmp_path / "sim"))
    out = str(tmp_path / "out")
    assert cli.main(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--control", f"leaf={p['pool']}", "--parent1",
                     p["hap1"], "--parent2", p["hap2"], "-o", out, "-t", "2", "--window", "100000"]) == 0
    pl = tables.read_table(os.path.join(out, "work", "planted.tsv"))
    assert list(pl.columns) == power.PLANTED_COLUMNS and set(pl["sample"]) == {"pollen"}
    yes = lambda c: pl[c].astype(str).eq("True")
    assert (yes("called") | ~yes("found")).all() and (yes("detectable") | ~yes("called")).all()
    xo, ctl = model.read_crossovers(out), tables.read_table(os.path.join(out, "details", "control_crossovers.tsv"))
    assert list(ctl.columns) == list(xo.columns) and set(ctl["sample"]) == {"leaf"} and set(xo["sample"]) == {"pollen"}
    assert sorted(ctl["unit"]) == sorted(xo["unit"]) and len(xo) > 20
    assert set(windows.COLUMNS) <= set(tables.read_table(os.path.join(out, "landscape.tsv")).columns)


def test_plantings_with_a_hash_in_names(tmp_path):
    """Pangenome names hold '#' (sample#1#chr1): the row is read whole, only leading comment lines are skipped."""
    (tmp_path / "planted.tsv").write_text("# planted crossovers\nchrom\tpos\tdetectable\tcalled\tsample\n"
                                          "HG1#1#chr1\t500\tTrue\tTrue\tpollen#2\n")
    p = windows._plantings(str(tmp_path))
    assert p["chrom"].tolist() == ["HG1#1#chr1"] and p["sample"].tolist() == ["pollen#2"] and p["called"].all()
