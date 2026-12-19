import gzip
import os
import re
import shutil
import socket
import subprocess

import numpy as np
import pandas as pd
import pytest

from matplotlib.colors import to_rgb

from xocall import __version__, model
from xocall.report import figure as F
from xocall.biology import _constants as K
from xocall.report import figure_pool, pipeline, tables
from test_figure import check_files, texts, ticks

pytestmark = pytest.mark.filterwarnings("error")

W = 100_000            # landscape window of the synthetic runs (bp)
READ = 18_000          # read length of the synthetic runs (bp)
SPACING = 700          # marker spacing (bp)
SIDE = 2_000           # no switch this close to a read's end
EVIDENCE = ["sample", "read", "chrom", "kind", "pos", "allele"]


def _alleles(rng, n, h, err=0.02):
    a = np.full(n, h, np.int64)
    flip = rng.random(n) < err
    a[flip] = 3 - a[flip]
    return a


POWER = 0.8                # chance that a crossover in the informative span is called


def make_pool_run(path, sizes, *, seed=0, per_mb=40, control=True, evidence=True, door_tables=True,
                  planted=None, n_flagged=2, n_parental=12, depth=80, n_crossovers=None, samples=("pollen",),
                  old_power=False, old_rate=False):
    """A finished pool run written from scratch: markers every ~SPACING bp, crossover reads (one switch each,
    at least SIDE from the read's ends) with their interval between the two loci around the switch, up to
    n_parental parental reads overlapping each interval, written read by read into reads_evidence.tsv.gz as
    the door does (a stretch's crossover reads, then its parental reads); n_flagged reads flagged
    recurrent_switch; complex reads of both reasons; samples.tsv with a leaf control when control; power.tsv
    with its row 'all'. n_crossovers: total crossover reads instead of per_mb (spread over the sequences).
    planted: None, or 'table' for work/planted.tsv (chrom, pos, detectable, found, start, end). power.tsv as the
    door writes it now (a '#' header line, a last column scope, the run row's recall weighted by span), or as
    older runs wrote it (old_power). old_rate: samples.tsv and the exposure of runs whose rate summed every read's
    crossover probability; now it is the called reads over the span and POWER, the chance of a call."""
    rng = np.random.default_rng(seed)
    path = str(path)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    marks, xo, ev, cx, power, plant = {}, [], [], [], [], []
    total = sum(sizes.values())
    k = 0
    for c, size in sizes.items():
        m = np.arange(300, size - 300, SPACING) + rng.integers(-150, 150, size=len(range(300, size - 300, SPACING)))
        marks[c] = np.unique(np.clip(m, 0, size - 1))
        n = (int(round(per_mb * size / 1e6)) if n_crossovers is None
             else n_crossovers // len(sizes) + (k < n_crossovers % len(sizes)))
        k += 1
        if size < READ + 1000:
            n = 0
        par_rows = []
        for i in range(n):
            s = int(rng.integers(0, size - READ))
            loci = marks[c][(marks[c] >= s) & (marks[c] < s + READ)]
            x = int(rng.integers(s + SIDE, s + READ - SIDE))
            left, right = loci[loci < x], loci[loci >= x]
            if left.size < 3 or right.size < 3:
                continue
            h = int(rng.integers(1, 3))
            al = np.r_[_alleles(rng, left.size, h), _alleles(rng, right.size, 3 - h)]
            name = f"read_{c}_{i}"
            for p_, a_ in zip(loci, al):
                ev.append(("pollen", name, c, "crossover", int(p_), int(a_)))
            st, en = int(left[-1]) + 1, int(right[0]) + 1
            filt = "recurrent_switch" if k == 1 and i < n_flagged else "PASS"      # at one site of the first
            xo.append((c, st, en, (st + en) // 2, en - st, "pool", name, "", f"parent{h}", f"parent{3 - h}",
                       int(left.size), int(right.size), float(rng.uniform(3, 15)), filt, f"pollen:{name}",
                       "pollen", float(rng.uniform(0.96, 1.0))))
            for j in range(n_parental):
                ps = int(rng.integers(max(0, x - READ + 1000), max(1, x - 1000)))
                pl = marks[c][(marks[c] >= ps) & (marks[c] < ps + READ)]
                hp = int(rng.integers(1, 3))
                par_rows += [("pollen", f"par_{c}_{i}_{j}", c, "parental", int(p_), int(a_))
                             for p_, a_ in zip(pl, _alleles(rng, pl.size, hp))]
        ev += par_rows
        cx += [("pollen", f"cx_{c}_{j}", c, 1000 * j, 1000 * j + READ, "multiple_switches", 20) for j in range(3)]
        cx += [("pollen", f"sp_{c}_{j}", c, 2000 * j, 2000 * j + READ, "supplementary", 0) for j in range(2)]
        cx += [("leaf", f"lf_{c}_0", c, 0, READ, "supplementary", 0)]
        power.append((c, 200, 100, 0.6, 0.5, 0.7, 900.0, 0.0))
        for j in range(30):
            pos = int(rng.integers(SIDE, size - SIDE))
            det, found = j % 3 != 0, j % 3 == 1 or (j % 5 == 0 and k == 1)   # found: 60% on the first, else 50%
            found = det and found
            w = int(rng.integers(300, 4000))
            plant.append((c, pos, det, found, pos - w // 2 if found else None, pos + w // 2 if found else None))
    cols = model.CROSSOVER_COLUMNS + ["sample", "posterior"]
    xot = pd.DataFrame(xo, columns=cols) if xo else model.empty_crossovers().assign(sample="", posterior=0.0)
    model.write_crossovers(xot, path)
    ex = model.Exposure(sizes)
    for c, size in sizes.items():
        ex.add(c, [0], [size], depth if old_rate else depth * POWER)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    span = depth * total
    n_pass = int((xot["filter"] == "PASS").sum()) if len(xot) else 0
    cm = 100 * (n_pass * (1.15 if old_rate else 1 / POWER)) / span * 1e6
    extra = {"read_n50": 20_000, "informative_span_bp": span, "cm_per_mb": cm, "crossover_reads": n_pass,
             "recurrent_switch_reads": int(min(n_flagged, len(xot))), "control_fp_per_Mb": 0.02 if control else None,
             "cm_per_mb_minus_control": max(0.0, cm - 2.0) if control else None, "posterior_odds": 20.0,
             "phase_breaks": [{"sample": "pollen", "chrom": list(sizes)[0], "start": 1, "end": 2}] if n_flagged else []}
    model.write_meta(model.RunMeta(design="pool", cross=None, n_units=int(span // READ), meioses_per_unit=1,
                                   rate_unit="cM/Mb", chrom_sizes=sizes, extra=extra,
                                   notes=[] if control else ["no control sample: rates include library chimeras"]),
                     path)
    with gzip.open(os.path.join(path, "markers.bed.gz"), "wt") as fh:
        fh.write("#chrom\tstart\tend\ta1\ta2\tphase_set\n")
        for c, m in marks.items():
            for p_ in m:
                fh.write(f"{c}\t{p_}\t{p_ + 1}\tA\tG\t0\n")
    with open(os.path.join(path, "nocall.bed"), "w") as fh:
        for c, size in sizes.items():
            fh.write(f"{c}\t0\t300\tno informative read span\n")
    if evidence:
        with gzip.open(os.path.join(path, "reads_evidence.tsv.gz"), "wt") as fh:
            pd.DataFrame(ev, columns=EVIDENCE).to_csv(fh, sep="\t", index=False)
    if door_tables:
        with open(os.path.join(path, "complex_reads.tsv"), "w") as fh:
            fh.write(model.TSV_HEADER + "\n")
            pd.DataFrame(cx, columns=["sample", "read", "chrom", "start", "end", "reason", "n_loci"]).to_csv(
                fh, sep="\t", index=False)
        # the door's upper limit: about 3 crossovers over the span with none called
        up = max(cm / 100 * 1.3, 3.0 / span * 1e6)
        rows = [("pollen", "pool", 9000, int(span // READ), n_pass, n_flagged, 5 * len(sizes), span,
                 cm / 100, n_pass / span * 1e6, 0.87, 0.01, 0.0, n_pass * 1.15, 0.1, 0.001, 20, up)]
        if control:
            rows.append(("leaf", "control", 9000, int(span // READ), 1, 0, len(sizes), span, 0.02,
                         1 / span * 1e6, 1.0, 0.01, 0.0, 0.02 * span / 1e6, 0.1, 0.001, 20, 0.05))
        st = pd.DataFrame(rows, columns=["sample", "role", "reads", "informative_reads", "crossover_reads",
                                    "recurrent_switch_reads", "complex_reads", "informative_span_bp",
                                    "crossovers_per_mb", "called_per_mb", "called_share", "fitted_error",
                                    "error_sd", "expected_crossovers", "expected_false_calls",
                                    "end_switch_rate", "em_iterations", "crossovers_per_mb_upper"])
        if not old_rate:
            st = st.drop(columns="called_share").assign(power=POWER, crossovers_per_mb_lower=0.7 * st["crossovers_per_mb"])
        st.to_csv(os.path.join(path, "samples.tsv"), sep="\t", index=False)
        pw = pd.DataFrame(power, columns=["chrom", "n_planted", "n_detectable", "recall", "recall_lo",
                                          "recall_hi", "median_width", "false_hit"])
        rec = 0.6
        if plant:
            # the run row as the door gives it: each sequence by its share of the informative span (depth x size)
            pt = pd.DataFrame(plant, columns=["chrom", "pos", "detectable", "found", "start", "end"])
            g = pt[pt["detectable"]].groupby("chrom")["found"].agg(["sum", "size"])
            sp = np.array([depth * sizes[c] for c in g.index], float)
            rec = float((sp * g["sum"] / g["size"]).sum() / sp.sum())
        tot = pd.DataFrame([("all", pw["n_planted"].sum(), pw["n_detectable"].sum(), rec, rec - 0.05, rec + 0.05,
                             900.0, 0.0)], columns=pw.columns)
        out = pd.concat([pw.assign(scope="sequence"), tot.assign(scope="run")])
        with open(os.path.join(path, "power.tsv"), "w") as fh:
            if old_power:
                out.drop(columns="scope").to_csv(fh, sep="\t", index=False)
            else:
                fh.write("# last row (all; scope run): the share of crossovers found if they were spread evenly over "
                         "the informative read span\n")
                out.to_csv(fh, sep="\t", index=False)
    if planted == "table":
        with open(os.path.join(path, "work", "planted.tsv"), "w") as fh:
            fh.write(model.TSV_HEADER + "\n")
            pd.DataFrame(plant, columns=["chrom", "pos", "detectable", "found", "start", "end"]).to_csv(
                fh, sep="\t", index=False, na_rep="NA")
    return path


def _draw(d, make):
    run = pipeline.load_run(d)
    with F.rc_context(F.style()):
        return run, make(run)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_pool_run(tmp_path_factory.mktemp("p") / "run", {"c1": 1_500_000, "c2": 1_000_000})
    pipeline.build([d], window=W)
    return d


def test_report_writes_each_figure(full):
    check_files(full, ["crossovers", "reads", "control", "resolution"])


def test_ticks_sit_where_the_crossover_reads_are(full):
    run, fig = _draw(full, figure_pool.crossovers)
    xo = F.passed(run)
    assert np.allclose(ticks(fig), sorted(xo["mid"].astype(float)))
    assert "crossover reads" in texts(fig) and f"({len(xo):,} reads)" in fig.caption


def test_rows_are_every_crossover_read_and_reads_without_one_used_once(full):
    run = pipeline.load_run(full)
    xo = figure_pool._pool_xo(run).reset_index(drop=True)
    cross, partner = figure_pool.read_evidence(run["files"]["reads_evidence"], xo)
    assert set(cross) == set(zip(xo["sample"], xo["unit"]))
    mid = xo["mid"].to_numpy(float)
    for i, (pos, al) in partner.items():                        # a partner spans its crossover's interval, one parent
        assert pos.min() <= xo["start"][i] and pos.max() + 1 >= xo["end"][i]
    for (s, u), (pos, al) in cross.items():
        i = int(np.flatnonzero((xo["unit"] == u).to_numpy())[0])
        left, right = al[pos < mid[i]], al[pos >= mid[i]]
        a = int(np.round(np.median(left)))
        assert np.mean(left == a) > 0.7 and np.mean(right == a) < 0.3                            # one switch
    _, fig = _draw(full, figure_pool.reads)
    shown = texts(fig)
    assert f"{len(cross):,}\ncrossover reads" in shown and f"{len(partner):,} reads\nwithout one" in shown
    assert "distance from the crossover (kb)" in shown


def test_one_streamed_pass_whatever_the_chunk_size(full, monkeypatch):
    run = pipeline.load_run(full)
    xo = figure_pool._pool_xo(run).reset_index(drop=True)
    whole = figure_pool.read_evidence(run["files"]["reads_evidence"], xo)
    monkeypatch.setattr(K, "CHUNK_ROWS", 37)
    parts = figure_pool.read_evidence(run["files"]["reads_evidence"], xo)
    for a, b in zip(whole, parts):
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k][0], b[k][0]) and np.array_equal(a[k][1], b[k][1]) for k in a)


def test_reads_painted_between_markers_in_their_parents_pale_hue():
    x = np.array([-900.0, -500.0, -100.0, 100.0, 500.0])
    al = np.array([1, 1, 1, 2, 2], np.int8)
    img = figure_pool._rows([(x, al)], 1000.0, 200)[0]
    blue, red = np.array(to_rgb(F.BLUE)), np.array(to_rgb(F.VERMILLION))
    assert np.allclose(img[10], blue) and np.allclose(img[50], blue) and np.allclose(img[150], red)
    assert np.allclose(img[30], F.pale(F.BLUE, 0.3)) and np.allclose(img[130], F.pale(F.VERMILLION, 0.3))
    assert np.allclose(img[100], 1.0) and np.allclose(img[5], 1.0)          # the switch and beyond the read: white


def test_without_control_or_evidence_those_figures_are_left_out(tmp_path):
    d = make_pool_run(tmp_path / "p", {"c1": 1_000_000}, control=False, evidence=False)
    pipeline.build([d], window=W)
    have = set(os.listdir(d))
    assert {"crossovers.pdf", "resolution.pdf"} <= have and not {"control.pdf", "reads.pdf"} & have


def test_control_bars_are_the_rates_of_the_samples_table(full):
    run, fig = _draw(full, figure_pool.control)
    s = run["samples"]
    bars = [p.get_height() for p in fig.canvas.fig.axes[0].patches]
    assert np.allclose(bars, 100 * s["crossovers_per_mb"].to_numpy(float))
    assert {"pollen", "leaf", "cM per Mb"} <= set(texts(fig))


@pytest.mark.parametrize("case", ["one", "none", "scaffolds"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "scaffolds":
        rng = np.random.default_rng(2)
        sizes = {f"s{i}": int(n) for i, n in enumerate(rng.integers(40_000, 900_000, size=120))}
        d = make_pool_run(tmp_path / "p", sizes, n_crossovers=60)
    else:
        d = make_pool_run(tmp_path / "p", {"c1": 800_000}, n_crossovers=1 if case == "one" else 0, n_flagged=0)
    pipeline.build([d], window=W)
    assert os.path.exists(os.path.join(d, "summary.md"))
    assert os.path.exists(os.path.join(d, "crossovers.pdf")) == (case != "none")


def test_parents_are_called_by_their_names(tmp_path):
    import json
    d = make_pool_run(tmp_path / "p", {"c1": 1_000_000})
    p = os.path.join(d, "details", "run.json")
    with open(p) as fh:
        meta = json.load(fh)
    meta["extra"]["parent_names"] = {"parent2": "Far-1"}
    with open(p, "w") as fh:
        json.dump(meta, fh)
    pipeline.build([d], window=W)
    _, fig = _draw(d, figure_pool.reads)
    assert {"parent 1", "Far-1"} <= set(texts(fig))
